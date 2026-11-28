import base64
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image
import pytest


def test_startup_requires_google_cloud_project(tmp_path):
    env = os.environ.copy()
    env.pop("GOOGLE_CLOUD_PROJECT", None)
    env.pop("GOOGLE_SERVICE_ACCOUNT_JSON", None)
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
    assert "GOOGLE_CLOUD_PROJECT is required" in result.stderr


@pytest.mark.parametrize("environment_project", [None, "env-project"])
def test_startup_loads_adjacent_dotenv_from_another_directory(tmp_path, environment_project):
    app_dir = tmp_path / "product"
    app_dir.mkdir()
    app_path = app_dir / "app.py"
    app_path.write_text((Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8"), encoding="utf-8")
    (app_dir / ".env").write_text("GOOGLE_CLOUD_PROJECT=file-project\n", encoding="utf-8")
    env = os.environ.copy()
    env.pop("GOOGLE_CLOUD_PROJECT", None)
    env.pop("GOOGLE_SERVICE_ACCOUNT_JSON", None)
    env.pop("PYTHON_DOTENV_DISABLED", None)
    if environment_project is not None:
        env["GOOGLE_CLOUD_PROJECT"] = environment_project
    code = """
import runpy
import sys
app = runpy.run_path(sys.argv[1], run_name='dotenv_test')
assert app['require_vertex_config']()['project'] == sys.argv[2]
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(app_path), environment_project or "file-project"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_missing_project_fails_before_inference(app, monkeypatch, drawing):
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_SERVICE_ACCOUNT_JSON", raising=False)
    with pytest.raises(RuntimeError, match="GOOGLE_CLOUD_PROJECT is required"):
        app.process_drawing(drawing)


@pytest.mark.parametrize("encode_b64", [False, True])
def test_service_account_json_provides_credentials_and_project(app, monkeypatch, encode_b64):
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    payload = json.dumps({"project_id": "sa-project", "type": "service_account"})
    if encode_b64:
        payload = base64.b64encode(payload.encode("utf-8")).decode("ascii")
    monkeypatch.setenv("GOOGLE_SERVICE_ACCOUNT_JSON", payload)
    fake_creds = object()
    from_info = Mock(return_value=fake_creds)
    monkeypatch.setattr(app.service_account.Credentials, "from_service_account_info", from_info)

    config = app.require_vertex_config()
    assert config["project"] == "sa-project"
    assert config["location"] == "global"
    assert config["credentials"] is fake_creds
    from_info.assert_called_once()


def test_invalid_service_account_json_raises(app, monkeypatch):
    monkeypatch.setenv("GOOGLE_SERVICE_ACCOUNT_JSON", "{not-json")
    with pytest.raises(RuntimeError, match="valid JSON"):
        app.require_vertex_config()


def test_transparent_sketch_is_composited_onto_white(app):
    image = Image.new("RGBA", (2, 2), (0, 0, 0, 0))
    image.putpixel((1, 0), (0, 0, 0, 255))
    prepared = app.extract_and_prepare_image({"composite": image})
    assert prepared.mode == "RGB"
    assert prepared.getpixel((0, 0)) == (255, 255, 255)
    assert prepared.getpixel((1, 0)) == (0, 0, 0)


@pytest.mark.parametrize("sketch", [None, {}, {"composite": None}])
def test_empty_sketch_does_not_run_inference(app, vertex_client, sketch):
    client, _ = vertex_client
    assert app.process_drawing(sketch) == "Sketchpad is empty"
    client.models.generate_content.assert_not_called()


@pytest.mark.parametrize("with_metrics", [False, True])
def test_vertex_request_includes_png_history_and_token_limit(app, vertex_client, drawing, with_metrics):
    client, factory = vertex_client
    client.models.generate_content.return_value = SimpleNamespace(
        text=" A Tiger ",
        usage_metadata=SimpleNamespace(prompt_token_count=150, candidates_token_count=5),
    )
    result = app.process_drawing(drawing, incorrect_guesses=["A Cat"], return_metrics=with_metrics)
    if with_metrics:
        guess, metrics = result
        assert app.VERTEX_MODEL in metrics
        assert "150 in / 5 out" in metrics
    else:
        guess = result
    assert guess == "A Tiger"
    assert factory.call_args.kwargs == {
        "vertexai": True,
        "project": "unit-test-project",
        "location": "global",
        "credentials": None,
    }
    request = client.models.generate_content.call_args.kwargs
    assert request["model"] == app.VERTEX_MODEL
    assert request["config"].max_output_tokens == app.MAX_NEW_TOKENS == 64
    contents = request["contents"]
    assert len(contents) == 3
    image_part = contents[0].parts[1]
    assert image_part.inline_data.mime_type == "image/png"
    with Image.open(BytesIO(image_part.inline_data.data)) as decoded:
        assert decoded.size == drawing.size
        assert decoded.tobytes() == drawing.tobytes()
    assert contents[1].role == "model"
    assert contents[1].parts[0].text == "A Cat"
    assert contents[2].role == "user"
    assert '"A Cat"' in contents[2].parts[0].text


@pytest.mark.parametrize("status_code,expected", [(403, "HTTP 403"), (429, "HTTP 429")])
def test_vertex_http_error_returns_friendly_message(app, vertex_client, drawing, status_code, expected):
    client, _ = vertex_client
    error = RuntimeError("API error")
    error.code = status_code
    client.models.generate_content.side_effect = error
    guess, metrics = app.process_drawing(drawing, return_metrics=True)
    assert guess.startswith("⚠️")
    assert expected in guess
    assert app.VERTEX_MODEL in metrics


def test_vertex_timeout_or_empty_returns_friendly_message(app, vertex_client, drawing):
    client, _ = vertex_client
    client.models.generate_content.side_effect = TimeoutError("timed out")
    assert app.process_drawing(drawing) == "⚠️ Vertex AI unavailable: TimeoutError."

    client.models.generate_content.side_effect = None
    client.models.generate_content.return_value = SimpleNamespace(text="   ", usage_metadata=None)
    assert app.process_drawing(drawing) == "⚠️ Vertex AI returned an empty response."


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
    monkeypatch.setattr(app, "process_drawing", Mock(return_value=("⚠️ Vertex AI unavailable: TimeoutError.", "")))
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
