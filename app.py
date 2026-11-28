import base64
import binascii
import hashlib
import json
import os
import time
from io import BytesIO
from pathlib import Path
from PIL import Image
from dotenv import load_dotenv

import gradio as gr
from google import genai
from google.genai import types
from google.oauth2 import service_account

VERTEX_MODEL = os.environ.get("VERTEX_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
DEFAULT_VERTEX_LOCATION = "global"
MAX_NEW_TOKENS = 64
CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


def _parse_service_account_info(sa_json):
    raw = sa_json.strip()
    if not raw.startswith("{"):
        try:
            raw = base64.b64decode("".join(raw.split()), validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError) as exc:
            raise RuntimeError(
                "GOOGLE_SERVICE_ACCOUNT_JSON must be valid JSON or base64-encoded JSON."
            ) from exc
    try:
        info = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "GOOGLE_SERVICE_ACCOUNT_JSON must be valid JSON or base64-encoded JSON."
        ) from exc
    if not isinstance(info, dict):
        raise RuntimeError("GOOGLE_SERVICE_ACCOUNT_JSON must be a JSON object.")
    return info


def require_vertex_config():
    project = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
    location = os.environ.get("GOOGLE_CLOUD_LOCATION", DEFAULT_VERTEX_LOCATION).strip() or DEFAULT_VERTEX_LOCATION
    sa_json = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()

    credentials = None
    if sa_json:
        info = _parse_service_account_info(sa_json)
        credentials = service_account.Credentials.from_service_account_info(
            info,
            scopes=[CLOUD_PLATFORM_SCOPE],
        )
        if not project:
            project = str(info.get("project_id", "")).strip()

    if not project:
        raise RuntimeError(
            "GOOGLE_CLOUD_PROJECT is required (or provide a service account JSON with project_id)."
        )

    return {
        "project": project,
        "location": location,
        "credentials": credentials,
    }


load_dotenv(Path(__file__).resolve().with_name(".env"), override=False)
require_vertex_config()


def format_metrics_markdown(latency_ms, in_tokens=None, out_tokens=None):
    lat_str = f"{round(latency_ms, 1)} ms" if latency_ms is not None else "N/A"
    in_str = str(in_tokens) if in_tokens is not None else "N/A"
    out_str = str(out_tokens) if out_tokens is not None else "N/A"
    return f"**Latency:** {lat_str} &nbsp;|&nbsp; **Tokens:** {in_str} in / {out_str} out"


def extract_and_prepare_image(sketch):
    if sketch is None:
        return None
    if isinstance(sketch, Image.Image):
        return sketch if sketch.mode == "RGB" else sketch.convert("RGB")
    if not isinstance(sketch, dict) or sketch.get("composite") is None:
        return None
    img = sketch["composite"].convert("RGBA")
    background = Image.new("RGBA", img.size, (255, 255, 255, 255))
    return Image.alpha_composite(background, img).convert("RGB")


def get_drawing_hash(sketch):
    img = extract_and_prepare_image(sketch)
    if img is None:
        return None
    return hashlib.md5(img.tobytes()).hexdigest()


def image_to_png_bytes(image):
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    return buffered.getvalue()


def is_error_response(response):
    return response == "Sketchpad is empty" or response.startswith("⚠️")


def append_incorrect_guesses(contents, base_prompt, incorrect_guesses):
    for idx, prev_guess in enumerate(incorrect_guesses):
        contents.append(
            types.Content(
                role="model",
                parts=[types.Part.from_text(text=prev_guess)],
            )
        )
        previous_list = ", ".join(f'"{g}"' for g in incorrect_guesses[: idx + 1])
        contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=(
                            f"{base_prompt} The following answers are incorrect: {previous_list}. "
                            "Do not guess close variations of them unless all other possibilities have been exhausted."
                        )
                    )
                ],
            )
        )


def _drawing_info(sketch, last_hash):
    img = extract_and_prepare_image(sketch)
    if img is None:
        return None, None, True
    cur_hash = get_drawing_hash(img)
    return img, cur_hash, cur_hash != last_hash


def _feedback(guess, metrics_md, visible, history, hist_md, last_drawing, img):
    return (guess, metrics_md, gr.update(visible=visible), history, hist_md, last_drawing, img)


def process_drawing(
    sketch,
    incorrect_guesses=None,
    return_metrics=False,
):
    config = require_vertex_config()
    base_prompt = (
        "Identify the subject the user intended to draw. "
        "Reply with only your guess as the subject's name. "
        "Do not describe the image or add colors, features, or an explanation."
    )
    img = extract_and_prepare_image(sketch)
    if img is None:
        return ("Sketchpad is empty", "") if return_metrics else "Sketchpad is empty"
    incorrect_guesses = incorrect_guesses or []

    png_bytes = image_to_png_bytes(img)
    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=base_prompt),
                types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
            ],
        )
    ]
    append_incorrect_guesses(contents, base_prompt, incorrect_guesses)
    try:
        client = genai.Client(
            vertexai=True,
            project=config["project"],
            location=config["location"],
            credentials=config["credentials"],
        )
        t0 = time.perf_counter()
        response = client.models.generate_content(
            model=VERTEX_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(max_output_tokens=MAX_NEW_TOKENS),
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        content = getattr(response, "text", None)
        if not content or not content.strip():
            err = "⚠️ Vertex AI returned an empty response."
            return (err, f"**Model:** Vertex AI (`{VERTEX_MODEL}`)") if return_metrics else err
        guess = content.strip()
        usage = getattr(response, "usage_metadata", None)
        metrics_md = format_metrics_markdown(
            latency_ms,
            getattr(usage, "prompt_token_count", None) if usage is not None else None,
            getattr(usage, "candidates_token_count", None) if usage is not None else None,
        )
        metrics_md = f"**Model:** Vertex AI (`{VERTEX_MODEL}`)\n\n{metrics_md}"
        return (guess, metrics_md) if return_metrics else guess
    except Exception as exc:
        code = getattr(exc, "code", None)
        if not isinstance(code, int):
            code = getattr(getattr(exc, "response", None), "status_code", None)
        err = (
            f"⚠️ Vertex AI HTTP {code}."
            if isinstance(code, int)
            else f"⚠️ Vertex AI unavailable: {type(exc).__name__}."
        )
        return (err, f"**Model:** Vertex AI (`{VERTEX_MODEL}`)") if return_metrics else err


def format_history_markdown(history, correct=False):
    if not history:
        return ""
    lines = ["### Guess History"]
    for i, guess in enumerate(history, 1):
        if i == len(history):
            status = "Correct!" if correct else "Current Guess"
            lines.append(f"{i}. **{guess}** ({status})")
        else:
            lines.append(f"{i}. ~~{guess}~~ (Incorrect)")
    return "\n\n".join(lines)


def make_initial_guess(sketch, history=None, last_drawing=None):
    img, current_hash, drawing_changed = _drawing_info(sketch, last_drawing)
    if img is None:
        return _feedback("Sketchpad is empty", "", False, [], "", None, None)

    history_to_use = [] if drawing_changed else (history or [])

    guess, metrics_md = process_drawing(
        img,
        incorrect_guesses=history_to_use,
        return_metrics=True,
    )

    if is_error_response(guess):
        return _feedback(guess, metrics_md, False, [], "", None, None)

    new_history = history_to_use + [guess]
    return _feedback(
        guess,
        metrics_md,
        True,
        new_history,
        format_history_markdown(new_history, correct=False),
        current_hash,
        img,
    )


def handle_correct(history):
    return (gr.update(visible=False), history, format_history_markdown(history, correct=True))


def handle_incorrect(sketch, history=None, last_drawing=None, cached_image=None):
    if cached_image is not None and last_drawing is not None:
        img = cached_image
        current_hash = last_drawing
        drawing_changed = False
    else:
        img, current_hash, drawing_changed = _drawing_info(sketch, last_drawing)
        if img is None:
            return _feedback("Sketchpad is empty", "", False, [], "", None, None)

    history_to_use = [] if drawing_changed else (history or [])
    if not drawing_changed and not history_to_use:
        return _feedback("", "", False, [], "", current_hash, img)

    new_guess, metrics_md = process_drawing(
        img,
        incorrect_guesses=history_to_use,
        return_metrics=True,
    )

    if is_error_response(new_guess):
        return _feedback(
            new_guess,
            metrics_md,
            bool(history_to_use),
            history_to_use,
            format_history_markdown(history_to_use, correct=False),
            current_hash,
            img,
        )

    new_history = history_to_use + [new_guess]
    return _feedback(
        new_guess,
        metrics_md,
        True,
        new_history,
        format_history_markdown(new_history, correct=False),
        current_hash,
        img,
    )


def reset_round():
    return _feedback("", "", False, [], "", None, None)


brush = gr.Brush(
    default_size=4,
    default_color="#000000",
    color_mode="defaults",
)

with gr.Blocks(title="VLM Guess the Drawing") as demo:
    gr.Markdown(
        """
        # VLM Guess the Drawing
        Draw an object on the sketchpad, then prompt the model to identify it!
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            sketchpad = gr.Sketchpad(
                type="pil",
                label="Draw something",
                brush=brush,
            )
            guess_btn = gr.Button("Guess Drawing", variant="primary", size="lg")

        with gr.Column(scale=1):
            guess_output = gr.Textbox(
                label="VLM's Guess",
                placeholder="The model's guess will appear here...",
                interactive=False,
            )
            metrics_output = gr.Markdown(value="", elem_id="metrics-output")

            with gr.Row(visible=False) as feedback_group:
                correct_btn = gr.Button("Correct", variant="success", size="lg")
                incorrect_btn = gr.Button("Incorrect (Guess Again)", variant="stop", size="lg")

            history_output = gr.Markdown(label="Guess History")
            history_state = gr.State([])
            last_drawing_state = gr.State(None)
            cached_image_state = gr.State(None)

    feedback_outputs = [
        guess_output,
        metrics_output,
        feedback_group,
        history_state,
        history_output,
        last_drawing_state,
        cached_image_state,
    ]

    guess_btn.click(
        fn=make_initial_guess,
        inputs=[sketchpad, history_state, last_drawing_state],
        outputs=feedback_outputs,
    )

    correct_btn.click(
        fn=handle_correct,
        inputs=[history_state],
        outputs=[feedback_group, history_state, history_output],
    )

    incorrect_btn.click(
        fn=handle_incorrect,
        inputs=[sketchpad, history_state, last_drawing_state, cached_image_state],
        outputs=feedback_outputs,
    )

    sketchpad.clear(
        fn=reset_round,
        outputs=feedback_outputs,
    )

    api_btn = gr.Button(visible=False)
    api_btn.click(
        fn=process_drawing,
        inputs=[sketchpad],
        outputs=guess_output,
        api_name="process_drawing",
    )


if __name__ == "__main__":
    server_name = os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0")
    server_port = int(os.environ.get("PORT") or os.environ.get("GRADIO_SERVER_PORT") or "7860")
    demo.launch(server_name=server_name, server_port=server_port)
