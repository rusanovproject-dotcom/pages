#!/usr/bin/env python3
"""
Generate 7 ad reference images for NeuroShtab launch — one per target segment.
Reads REPLICATE_API_TOKEN from openclaw/.env.
Saves to ./output/
"""

import replicate
import requests
import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

# Load token from openclaw/.env
_openclaw_env = Path(__file__).resolve().parents[4] / "openclaw" / ".env"
load_dotenv(_openclaw_env)

OUTPUT_DIR = Path(__file__).parent / "output"

PHOTO_STYLE = (
    "photorealistic, editorial photography style, natural cinematic lighting, "
    "shallow depth of field, 35mm lens, authentic real people, not stock photo, "
    "no text overlays, no watermarks, high detail, 4k quality"
)

IMAGES = [
    {
        "filename": "01-psychologist.png",
        "aspect_ratio": "9:16",
        "prompt": (
            "A Russian woman in her late 30s, professional psychologist, sitting alone at a desk late at night. "
            "Dark room lit only by laptop screen. On screen: someone else's Instagram profile with many followers. "
            "She holds her phone to her chin, expression of quiet sadness and frustration. "
            "Professional blouse slightly wrinkled. Coffee cup on desk. Bookshelves behind her. "
            "Cinematic dark mood, blue-tinted screen glow on her face. "
            + PHOTO_STYLE
        ),
    },
    {
        "filename": "02-producer.png",
        "aspect_ratio": "9:16",
        "prompt": (
            "A Russian woman in her early 30s, content producer, sitting at kitchen table in the evening. "
            "She stares at her smartphone with a worried, contemplative expression. "
            "Telegram messenger chat visible on the screen. "
            "Warm kitchen light, casual but professional look, slight tension in her posture. "
            "She's just received difficult news — someone chose a competitor. "
            "Realistic, moody, authentic. "
            + PHOTO_STYLE
        ),
    },
    {
        "filename": "03-marketer.png",
        "aspect_ratio": "9:16",
        "prompt": (
            "A Russian man in his mid 30s, marketing consultant, sitting at office desk. "
            "His laptop shows a Word document with only two paragraphs of text — his portfolio. "
            "His expression is ironic resignation — he knows it looks bad but doesn't know how to fix it. "
            "Business casual shirt. Clean desk, daytime, natural window light. "
            "Leaning back slightly in chair, arms crossed loosely. "
            + PHOTO_STYLE
        ),
    },
    {
        "filename": "04-lawyer.png",
        "aspect_ratio": "9:16",
        "prompt": (
            "A Russian woman in her early 40s, corporate lawyer, standing near office window. "
            "Professional suit, slight tiredness in her face. She's holding a thick paper document. "
            "Behind her: bookshelves full of legal books, diplomas on wall. "
            "Her expression says: I have no time for marketing myself, I barely have time for this. "
            "Cool office lighting, serious authoritative presence. "
            + PHOTO_STYLE
        ),
    },
    {
        "filename": "05-freelancer.png",
        "aspect_ratio": "9:16",
        "prompt": (
            "A Russian man in his early 30s, freelance graphic designer, sitting at a large monitor. "
            "Screen shows Behance portfolio page with many design works. "
            "He rests his forehead on his hand, staring at the screen with frustration. "
            "Creative workspace: drawing tablet, coffee, design books. "
            "His work is great on screen but he looks stuck and invisible. "
            "Casual style — t-shirt, headphones around neck. Evening light. "
            + PHOTO_STYLE
        ),
    },
    {
        "filename": "06-nutritionist.png",
        "aspect_ratio": "9:16",
        "prompt": (
            "A Russian woman in her mid 30s, professional nutritionist, wearing a white medical coat. "
            "She's in a medical office, looking at her phone with a conflicted expression. "
            "On the phone screen: a bright colorful Instagram page of a blogger nutritionist with many followers. "
            "Medical diploma visible on wall behind her, anatomy poster. "
            "Her expression shows a mix of professional pride and quiet frustration — "
            "she knows she's more qualified, but she's invisible. "
            + PHOTO_STYLE
        ),
    },
    {
        "filename": "07-tutor.png",
        "aspect_ratio": "9:16",
        "prompt": (
            "A Russian woman in her early 40s, experienced English tutor and teacher. "
            "She sits at a desk covered with textbooks and worksheets, holding her phone. "
            "On the phone: a Telegram channel of a younger teacher — she just discovered it. "
            "Her expression is a mix of surprise and quiet disappointment. "
            "Reading glasses, cardigan, warm home office with books. "
            "Afternoon light through curtains. Authentic, not glamorous. "
            + PHOTO_STYLE
        ),
    },
]


def generate_image(img_config):
    filename = img_config["filename"]
    filepath = OUTPUT_DIR / filename

    if filepath.exists() and filepath.stat().st_size > 50_000:
        print(f"[SKIP] {filename} already exists", flush=True)
        return {"file": filename, "success": True, "skipped": True}

    print(f"[START] {filename}...", flush=True)
    try:
        output = replicate.run(
            "black-forest-labs/flux-1.1-pro",
            input={
                "prompt": img_config["prompt"],
                "aspect_ratio": img_config["aspect_ratio"],
                "output_format": "png",
                "output_quality": 95,
                "safety_tolerance": 5,
                "prompt_upsampling": True,
            }
        )

        url = str(output)
        print(f"[DL] {filename}...", flush=True)
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        filepath.write_bytes(resp.content)
        size_kb = filepath.stat().st_size / 1024
        print(f"[OK] {filename} — {size_kb:.0f} KB", flush=True)
        return {"file": filename, "success": True, "size_kb": size_kb}

    except Exception as e:
        print(f"[ERR] {filename}: {e}", flush=True)
        return {"file": filename, "success": False, "error": str(e)}


def main():
    token = os.getenv("REPLICATE_API_TOKEN")
    if not token:
        print(f"ERROR: REPLICATE_API_TOKEN not found. Checked: {_openclaw_env}")
        sys.exit(1)

    idx = int(sys.argv[1]) if len(sys.argv) > 1 else None

    if idx is not None:
        result = generate_image(IMAGES[idx])
        print(result)
        return

    results = []
    for i, img in enumerate(IMAGES):
        if i > 0:
            print("[WAIT] 10s...", flush=True)
            time.sleep(10)
        results.append(generate_image(img))

    print("\n=== DONE ===")
    for r in results:
        status = "OK" if r["success"] else f"FAIL: {r.get('error', '?')}"
        print(f"  {r['file']}: {status}")
    ok = sum(1 for r in results if r["success"])
    print(f"\n{ok}/{len(IMAGES)} generated")


if __name__ == "__main__":
    main()
