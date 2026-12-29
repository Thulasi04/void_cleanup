import base64, json, os, subprocess, sys
import httpx
from .video_processor import VOID

SCRIPTS = VOID / "VLM-MASK-REASONER"


def check_setup():
    if not os.getenv("GEMINI_API_KEY"):
        raise ValueError("Set GEMINI_API_KEY or disable automatic effects.")
    for script in ("stage2_vlm_analysis.py", "stage3a_generate_grey_masks_v2.py", "stage4_combine_masks.py"):
        if not (SCRIPTS / script).is_file():
            raise ValueError("Install VLM-MASK-REASONER in models/void or disable automatic effects.")
    try:
        subprocess.run([os.getenv("VLM_PYTHON", sys.executable), "-c",
                        "import openai; from sam3.model_builder import build_sam3_image_model"],
                       cwd=VOID, check=True, timeout=90)
    except (OSError, subprocess.SubprocessError):
        raise ValueError("Set VLM_PYTHON to an environment with OpenAI and SAM3 or disable automatic effects.") from None


def analyze(folder, description, progress):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError(
            "Missing GEMINI_API_KEY. Use manual mode with a clean background description."
        )
    model = os.getenv("GEMINI_MODEL", "gemini-3-pro-preview")
    instruction = "Remove all black-masked subjects. Include their shadows, reflections and physical interactions in affected regions."
    config = folder / "config.json"
    config.write_text(
        json.dumps(
            [
                dict(
                    video_path=str(folder / "input_video.mp4"),
                    output_dir=str(folder),
                    instruction=instruction,
                )
            ]
        )
    )
    for script, extra, out in [
        ("stage2_vlm_analysis.py", ["--model", model], "vlm_analysis.json"),
        ("stage3a_generate_grey_masks_v2.py", [], "grey_mask.mp4"),
    ]:
        progress(script)
        subprocess.run(
            [
                os.getenv("VLM_PYTHON", sys.executable),
                SCRIPTS / script,
                "--config",
                config,
                *extra,
            ],
            check=True,
            cwd=VOID,
        )
        if not (folder / out).exists():
            raise ValueError(
                f"{script} produced no {out}. Check Gemini model access and SAM 3 installation."
            )
    if description:
        return description
    content = [
        dict(
            type="text",
            text=instruction
            + " Describe only the remaining scene in one sentence for video inpainting. Image two is the removal mask.",
        )
    ]
    for name in ["first_frame.jpg", "target.png"]:
        data = base64.b64encode((folder / name).read_bytes()).decode()
        mime = "jpeg" if name.endswith("jpg") else "png"
        content.append(
            dict(
                type="image_url", image_url=dict(url=f"data:image/{mime};base64,{data}")
            )
        )
    response = httpx.post(
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        headers={"Authorization": "Bearer " + key},
        json=dict(model=model, messages=[dict(role="user", content=content)]),
        timeout=120,
    )
    return (
        response.raise_for_status().json()["choices"][0]["message"]["content"].strip()
    )
