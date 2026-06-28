#!/usr/bin/env python3
"""
Generate ad reference images through Google Vertex AI Gemini Image.

This is intentionally separate from gen_ad_refs.py, which uses Replicate/Flux.
Credentials are read from ai-office-v2/secrets/atlas-vertex-sa.json by default.
"""

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

import requests
from google.auth.transport.requests import Request
from google.oauth2 import service_account


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CREDENTIALS = ROOT / "ai-office-v2" / "secrets" / "atlas-vertex-sa.json"
OUTPUT_DIR = Path(__file__).parent / "output-vertex"

PROJECT_ID = os.getenv("GCP_PROJECT_ID", "atlas-vertex")
LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "global")
MODEL = os.getenv("VERTEX_IMAGE_MODEL", "gemini-2.5-flash-image")

PHOTO_STYLE = (
    "Photorealistic editorial photography, authentic Russian environment, "
    "natural cinematic lighting, 35mm lens, shallow depth of field, high detail. "
    "No text overlays, no captions, no logos, no watermarks, not stock photo."
)

IMAGES = [
    {
        "filename": "01-psychologist.png",
        "aspect_ratio": "9:16",
        "prompt": (
            "Generate a vertical ad reference image. A Russian woman in her late 30s, "
            "professional psychologist, sitting alone at a desk late at night. Dark room "
            "lit by laptop screen. The laptop suggests she is comparing herself to a more "
            "popular expert online, but no readable text is visible. She holds her phone "
            "near her chin, with quiet sadness and frustration. Bookshelves behind her, "
            "coffee cup on desk, slightly wrinkled professional blouse. Blue screen glow. "
            + PHOTO_STYLE
        ),
    },
    {
        "filename": "02-producer.png",
        "aspect_ratio": "9:16",
        "prompt": (
            "Generate a vertical ad reference image. A Russian woman in her early 30s, "
            "content producer, sitting at a kitchen table in the evening. She stares at "
            "her smartphone with a worried, contemplative expression, as if a client chose "
            "a competitor. Warm kitchen light, casual professional look, slight tension in "
            "her posture. The phone interface is visible only as abstract chat bubbles, "
            "no readable text. Realistic, moody, authentic. "
            + PHOTO_STYLE
        ),
    },
    {
        "filename": "03-marketer.png",
        "aspect_ratio": "9:16",
        "prompt": (
            "Generate a vertical ad reference image. A Russian man in his mid 30s, "
            "marketing consultant, sitting at an office desk. His laptop shows a plain "
            "document page with only a couple of vague grey lines, representing a weak "
            "portfolio, with no readable text. His expression is ironic resignation: he "
            "knows it looks bad but does not know how to fix it. Business casual shirt, "
            "clean desk, daytime natural window light, leaning back slightly, arms loosely "
            "crossed. "
            + PHOTO_STYLE
        ),
    },
    {
        "filename": "04-lawyer.png",
        "aspect_ratio": "9:16",
        "prompt": (
            "Generate a vertical ad reference image. A Russian woman in her early 40s, "
            "corporate lawyer, standing near an office window. Professional suit, slight "
            "tiredness in her face, holding a thick paper document. Bookshelves full of "
            "legal books and framed diplomas behind her, but no readable text. Her expression "
            "says she has no time to market herself because she is overloaded with client work. "
            "Cool office lighting, serious authoritative presence. "
            + PHOTO_STYLE
        ),
    },
    {
        "filename": "05-freelancer.png",
        "aspect_ratio": "9:16",
        "prompt": (
            "Generate a vertical ad reference image. A Russian man in his early 30s, "
            "freelance graphic designer, sitting at a large monitor in a creative workspace. "
            "The screen shows an abstract portfolio grid with beautiful design thumbnails, "
            "no readable text. He rests his forehead on one hand, frustrated: the work is "
            "good, but he feels invisible. Drawing tablet, coffee, design books, casual "
            "t-shirt, headphones around neck, evening light. "
            + PHOTO_STYLE
        ),
    },
    {
        "filename": "06-nutritionist.png",
        "aspect_ratio": "9:16",
        "prompt": (
            "Generate a vertical ad reference image. A Russian woman in her mid 30s, "
            "professional nutritionist in a white medical coat, standing in a modest medical "
            "office. She looks at her phone with a conflicted expression, comparing herself "
            "to a bright influencer page shown only as colorful abstract blocks, no readable "
            "text. Medical diploma and anatomy poster behind her, no readable text. She looks "
            "qualified but overlooked. "
            + PHOTO_STYLE
        ),
    },
    {
        "filename": "07-tutor.png",
        "aspect_ratio": "9:16",
        "prompt": (
            "Generate a vertical ad reference image. A Russian woman in her early 40s, "
            "experienced English tutor, sitting at a desk covered with textbooks and worksheets. "
            "She holds her phone and looks surprised and quietly disappointed, as if she just "
            "found a younger teacher's popular channel. Phone content is abstract, no readable "
            "text. Reading glasses, cardigan, warm home office with books, afternoon light "
            "through curtains. Authentic, not glamorous. "
            + PHOTO_STYLE
        ),
    },
]


def access_token(credentials_path: Path) -> str:
    credentials = service_account.Credentials.from_service_account_file(
        credentials_path,
        scopes=["https://www.googleapis.com/auth/cloud-platform"],
    )
    credentials.refresh(Request())
    return credentials.token


def extract_image_bytes(response_json: dict) -> bytes:
    candidates = response_json.get("candidates") or []
    for candidate in candidates:
        content = candidate.get("content") or {}
        for part in content.get("parts") or []:
            inline_data = part.get("inlineData") or part.get("inline_data")
            if inline_data and inline_data.get("data"):
                return base64.b64decode(inline_data["data"])
    raise RuntimeError("No inline image data returned by Vertex")


def generate_image(img_config: dict, token: str, overwrite: bool = False) -> dict:
    filename = img_config["filename"]
    filepath = OUTPUT_DIR / filename

    if filepath.exists() and filepath.stat().st_size > 50_000 and not overwrite:
        print(f"[SKIP] {filename} already exists", flush=True)
        return {"file": filename, "success": True, "skipped": True}

    api_host = "aiplatform.googleapis.com" if LOCATION == "global" else f"{LOCATION}-aiplatform.googleapis.com"
    endpoint = (
        f"https://{api_host}/v1/"
        f"projects/{PROJECT_ID}/locations/{LOCATION}/publishers/google/"
        f"models/{MODEL}:generateContent"
    )
    payload = {
        "contents": {
            "role": "USER",
            "parts": [{"text": img_config["prompt"]}],
        },
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"],
            "imageConfig": {"aspectRatio": img_config["aspect_ratio"]},
        },
    }

    print(f"[START] {filename} via {MODEL}...", flush=True)
    resp = requests.post(
        endpoint,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        data=json.dumps(payload),
        timeout=180,
    )
    if not resp.ok:
        raise RuntimeError(f"Vertex error {resp.status_code}: {resp.text[:1000]}")

    image_bytes = extract_image_bytes(resp.json())
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    filepath.write_bytes(image_bytes)
    size_kb = filepath.stat().st_size / 1024
    print(f"[OK] {filename} - {size_kb:.0f} KB", flush=True)
    return {"file": filename, "success": True, "size_kb": size_kb}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--idx", type=int, help="Generate only one image by zero-based index")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--credentials", type=Path, default=DEFAULT_CREDENTIALS)
    parser.add_argument("--prompt-file", type=Path, help="Generate one image from a custom prompt file")
    parser.add_argument("--headline", help="Replace {HEADLINE} in the custom prompt")
    parser.add_argument("--filename", default="custom.png", help="Output filename for --prompt-file")
    parser.add_argument("--aspect-ratio", default="1:1", help="Aspect ratio for --prompt-file")
    parser.add_argument("--list", action="store_true", help="List planned images and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.list:
        for i, img in enumerate(IMAGES):
            print(f"{i}: {img['filename']} ({img['aspect_ratio']})")
        return

    if not args.credentials.exists():
        print(f"ERROR: credentials file not found: {args.credentials}", file=sys.stderr)
        sys.exit(1)

    token = access_token(args.credentials)
    if args.prompt_file:
        prompt = args.prompt_file.read_text()
        if args.headline:
            prompt = prompt.replace("{HEADLINE}", args.headline)
        selected = [{
            "filename": args.filename,
            "aspect_ratio": args.aspect_ratio,
            "prompt": prompt,
        }]
    else:
        selected = [IMAGES[args.idx]] if args.idx is not None else IMAGES

    results = []
    for i, img in enumerate(selected):
        if i > 0:
            print("[WAIT] 4s...", flush=True)
            time.sleep(4)
        try:
            results.append(generate_image(img, token, overwrite=args.overwrite))
        except Exception as exc:
            print(f"[ERR] {img['filename']}: {exc}", flush=True)
            results.append({"file": img["filename"], "success": False, "error": str(exc)})

    print("\n=== DONE ===")
    for result in results:
        status = "OK" if result["success"] else f"FAIL: {result.get('error', '?')}"
        print(f"  {result['file']}: {status}")

    ok = sum(1 for result in results if result["success"])
    print(f"\n{ok}/{len(results)} generated")


if __name__ == "__main__":
    main()
