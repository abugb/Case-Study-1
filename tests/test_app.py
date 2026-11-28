import base64
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image
import pytest


def test_startup_requires_hf_token(tmp_path):
    env = os.environ.copy()
    env.pop("HF_TOKEN", None)
    app_path = tmp_path / "app.py"
    app_path.write_text((Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8"), encoding="utf-8")
    code = """
import runpy
import sys
runpy.run_path(sys.argv[1], run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(app_path)],
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode != 0
    assert "HF_TOKEN is required" in result.stderr


@pytest.mark.parametrize("environment_token", [None, "environment-test-token"])
def test_startup_loads_adjacent_dotenv_from_another_directory(tmp_path, environment_token):
    app_dir = tmp_path / "product"
    app_dir.mkdir()
    app_path = app_dir / "app.py"
    app_path.write_text((Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8"), encoding="utf-8")
    (app_dir / ".env").write_text("HF_TOKEN=file-test-token\n", encoding="utf-8")
    env = os.environ.copy()
    env.pop("HF_TOKEN", None)
    env.pop("PYTHON_DOTENV_DISABLED", None)
    if environment_token is not None:
        env["HF_TOKEN"] = environment_token
    code = """
import runpy
import sys
app = runpy.run_path(sys.argv[1], run_name='dotenv_test')
assert app['require_hf_token']() == sys.argv[2]
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(app_path), environment_token or "file-test-token"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("token", [None, "", "   "])
def test_missing_hf_token_fails_before_inference(app, monkeypatch, drawing, token):
    if token is None:
        monkeypatch.delenv("HF_TOKEN")
    else:
        monkeypatch.setenv("HF_TOKEN", token)
    with pytest.raises(RuntimeError, match="HF_TOKEN is required"):
        app.process_drawing(drawing)


def test_transparent_sketch_is_composited_onto_white(app):
    image = Image.new("RGBA", (2, 2), (0, 0, 0, 0))
    image.putpixel((1, 0), (0, 0, 0, 255))
    prepared = app.extract_and_prepare_image({"composite": image})
    assert prepared.mode == "RGB"
    assert prepared.getpixel((0, 0)) == (255, 255, 255)
    assert prepared.getpixel((1, 0)) == (0, 0, 0)


@pytest.mark.parametrize("sketch", [None, {}, {"composite": None}])
def test_empty_sketch_does_not_run_inference(app, remote_client, sketch):
    assert app.process_drawing(sketch) == "Sketchpad is empty"
    remote_client.chat.completions.create.assert_not_called()


@pytest.mark.parametrize("with_metrics", [False, True])
def test_remote_request_includes_png_history_and_token_limit(app, remote_client, drawing, with_metrics):
    remote_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=" A Tiger "))],
        usage=SimpleNamespace(prompt_tokens=150, completion_tokens=5),
    )
    result = app.process_drawing(drawing, incorrect_guesses=["A Cat"], return_metrics=with_metrics)
    if with_metrics:
        guess, metrics = result
        assert app.REMOTE_MODEL in metrics
        assert "150 in / 5 out" in metrics
    else:
        guess = result
    assert guess == "A Tiger"
    request = remote_client.chat.completions.create.call_args.kwargs
    assert request["max_tokens"] == app.MAX_NEW_TOKENS == 64
    assert request["model"] == app.REMOTE_MODEL
    messages = request["messages"]
    data_url = messages[0]["content"][1]["image_url"]["url"]
    prefix, encoded = data_url.split(",", 1)
    assert prefix == "data:image/png;base64"
    with Image.open(BytesIO(base64.b64decode(encoded))) as decoded:
        assert decoded.size == drawing.size
        assert decoded.tobytes() == drawing.tobytes()
    assert messages[1] == {"role": "assistant", "content": "A Cat"}
    assert '"A Cat"' in messages[2]["content"]


@pytest.mark.parametrize("status_code,expected", [(402, "HTTP 402"), (503, "HTTP 503")])
def test_remote_http_error_returns_friendly_message(app, remote_client, drawing, status_code, expected):
    error = RuntimeError("API error")
    error.response = SimpleNamespace(status_code=status_code)
    remote_client.chat.completions.create.side_effect = error
    guess, metrics = app.process_drawing(drawing, return_metrics=True)
    assert guess.startswith("⚠️")
    assert expected in guess
    assert app.REMOTE_MODEL in metrics


def test_remote_timeout_or_empty_returns_friendly_message(app, remote_client, drawing):
    remote_client.chat.completions.create.side_effect = TimeoutError("timed out")
    assert app.process_drawing(drawing) == "⚠️ Remote API unavailable or timed out."

    remote_client.chat.completions.create.side_effect = None
    remote_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="   "))],
        usage=None,
    )
    assert app.process_drawing(drawing) == "⚠️ Remote model returned an empty response."


@pytest.mark.parametrize("handler", ["make_initial_guess", "handle_incorrect"])
@pytest.mark.parametrize("changed", [False, True])
def test_history_tracks_the_submitted_drawing(app, monkeypatch, drawing, handler, changed):
    previous = ["A Cat", "A Dog"]
    previous_hash = app.get_drawing_hash(Image.new("RGB", drawing.size, "red") if changed else drawing)
    process = Mock(return_value=("A Tree", "metrics"))
    monkeypatch.setattr(app, "process_drawing", process)
    result = getattr(app, handler)(drawing, previous, previous_hash)
    guess, metrics, feedback, history, markdown, current_hash, cached = result
    expected_previous = [] if changed else previous
    assert (guess, metrics) == ("A Tree", "metrics")
    assert feedback["visible"]
    assert history == expected_previous + [guess]
    assert "**A Tree** (Current Guess)" in markdown
    if not changed:
        assert "~~A Cat~~ (Incorrect)" in markdown
    assert current_hash == app.get_drawing_hash(drawing)
    assert cached is drawing
    assert process.call_args.kwargs["incorrect_guesses"] == expected_previous


def test_guess_again_uses_cached_drawing(app, monkeypatch, drawing):
    process = Mock(return_value=("A Tree", ""))
    monkeypatch.setattr(app, "process_drawing", process)
    result = app.handle_incorrect(None, ["A Cat"], "drawing-hash", drawing)
    assert process.call_args.args[0] is drawing
    assert result[3] == ["A Cat", "A Tree"]


def test_failed_retry_preserves_history(app, monkeypatch, drawing):
    monkeypatch.setattr(app, "process_drawing", Mock(return_value=("⚠️ Remote API unavailable or timed out.", "")))
    result = app.handle_incorrect(drawing, ["A Cat"], app.get_drawing_hash(drawing), drawing)
    assert result[2]["visible"]
    assert result[3] == ["A Cat"]


def test_correct_feedback_marks_last_guess(app):
    feedback, history, markdown = app.handle_correct(["A Cat", "A Tree"])
    assert not feedback["visible"]
    assert history == ["A Cat", "A Tree"]
    assert "~~A Cat~~ (Incorrect)" in markdown
    assert "**A Tree** (Correct!)" in markdown


def test_empty_submission_and_reset_clear_round(app):
    for result in (app.make_initial_guess(None), app.handle_incorrect(None), app.reset_round()):
        assert not result[2]["visible"]
        assert result[1] == ""
        assert result[3:] == ([], "", None, None)


def test_gradio_endpoint_and_reset_events_are_wired(app):
    endpoint = next(fn for fn in app.demo.fns.values() if fn.api_name == "process_drawing")
    assert endpoint.inputs == [app.sketchpad]
    assert endpoint.outputs == [app.guess_output]
    events = {(component, event): fn for fn in app.demo.fns.values() for component, event in fn.targets}
    assert (app.sketchpad._id, "change") not in events
    clear_event = events[(app.sketchpad._id, "clear")]
    assert clear_event.fn is app.reset_round
    assert clear_event.outputs == app.feedback_outputs
