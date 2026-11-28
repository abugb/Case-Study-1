import base64
import hashlib
import os
import time
from io import BytesIO
from pathlib import Path
from PIL import Image
from dotenv import load_dotenv

import gradio as gr
from huggingface_hub import InferenceClient

REMOTE_MODEL = "Qwen/Qwen3-VL-235B-A22B-Instruct"
MAX_NEW_TOKENS = 64
REMOTE_TIMEOUT_SECONDS = 5


def require_hf_token():
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN is required. Set it before starting the app.")
    return token


load_dotenv(Path(__file__).resolve().with_name(".env"), override=False)
require_hf_token()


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


def image_to_data_url(image):
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def is_error_response(response):
    return response == "Sketchpad is empty" or response.startswith("⚠️")


def append_incorrect_guesses(messages, base_prompt, incorrect_guesses):
    for idx, prev_guess in enumerate(incorrect_guesses):
        messages.append({"role": "assistant", "content": prev_guess})
        previous_list = ", ".join(f'"{g}"' for g in incorrect_guesses[: idx + 1])
        messages.append({
            "role": "user",
            "content": (
                f"{base_prompt} The following answers are incorrect: {previous_list}. "
                "Do not guess close variations of them unless all other possibilities have been exhausted."
            ),
        })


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
    token = require_hf_token()
    base_prompt = (
        "Identify the subject the user intended to draw. "
        "Reply with only your guess as the subject's name. "
        "Do not describe the image or add colors, features, or an explanation."
    )
    img = extract_and_prepare_image(sketch)
    if img is None:
        return ("Sketchpad is empty", "") if return_metrics else "Sketchpad is empty"
    incorrect_guesses = incorrect_guesses or []

    data_url = image_to_data_url(img)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": base_prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
    ]
    append_incorrect_guesses(messages, base_prompt, incorrect_guesses)
    try:
        client = InferenceClient(token=token, model=REMOTE_MODEL, timeout=REMOTE_TIMEOUT_SECONDS)
        t0 = time.perf_counter()
        response = client.chat.completions.create(
            model=REMOTE_MODEL,
            messages=messages,
            max_tokens=MAX_NEW_TOKENS,
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        content = response.choices[0].message.content
        if not content or not content.strip():
            err = "⚠️ Remote model returned an empty response."
            return (err, f"**Model:** Remote (`{REMOTE_MODEL}`)") if return_metrics else err
        guess = content.strip()
        usage = response.usage
        metrics_md = format_metrics_markdown(
            latency_ms,
            usage.prompt_tokens if usage is not None else None,
            usage.completion_tokens if usage is not None else None,
        )
        metrics_md = f"**Model:** Remote (`{REMOTE_MODEL}`)\n\n{metrics_md}"
        return (guess, metrics_md) if return_metrics else guess
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        err = (
            f"⚠️ Remote API HTTP {status}."
            if isinstance(status, int)
            else "⚠️ Remote API unavailable or timed out."
        )
        return (err, f"**Model:** Remote (`{REMOTE_MODEL}`)") if return_metrics else err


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
