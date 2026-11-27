import argparse
import glob
import json
import os
import re
import time

import cv2
from PIL import Image
from ultralytics import YOLO

from common import MODEL_PATH, IMAGE_EXTS, get_gemini_client

PROMPT = (
    "I am analyzing a robotic perception task. "
    "The object class is identified as '{cls}'.\n\n"
    "I have provided two images:\n"
    "1. The visual appearance (Color Crop).\n"
    "2. The segmentation mask array visualized (Black & White).\n\n"
    "Based on the exact shape of the mask array and the visual texture:\n"
    "- Describe the object's condition.\n"
    "- Verify if the segmentation mask accurately covers the object or if it missed parts.\n"
    "- Say whether the class '{cls}' is correct. If it is wrong, say what the object really is.\n"
    "Keep the answer under 120 words."
)

parser = argparse.ArgumentParser(description="Send the top YOLO object of each test image to Gemini and save the answers.")
parser.add_argument("--source", default="test_images", help="folder of test images")
parser.add_argument("--output", default="gemini_results", help="folder to save the results in")
parser.add_argument("--model", default="gemini-3-flash-preview", help="Gemini model name")
parser.add_argument("--delay", type=float, default=13, help="seconds between requests (free tier allows 5 per minute)")
parser.add_argument("--redo", action="store_true", help="ask Gemini again even for images that already have an answer")
args = parser.parse_args()

client = get_gemini_client()
if client is None:
    raise SystemExit(1)

model = YOLO(MODEL_PATH)
crop_dir = os.path.join(args.output, "crops")
os.makedirs(crop_dir, exist_ok=True)

paths = sorted(p for p in glob.glob(os.path.join(args.source, "*")) if p.lower().endswith(IMAGE_EXTS))
json_path = os.path.join(args.output, "gemini_results.json")

previous = {}
if os.path.exists(json_path) and not args.redo:
    with open(json_path) as f:
        previous = {item["image"]: item for item in json.load(f)["results"] if not item["gemini"].startswith("ERROR")}


def ask_gemini(contents, retries=3):
    for attempt in range(retries + 1):
        try:
            return client.models.generate_content(model=args.model, contents=contents).text.strip()
        except Exception as e:
            message = str(e)
            if "429" in message and attempt < retries:
                wait = re.search(r"retry in ([\d.]+)s", message)
                wait = float(wait.group(1)) + 2 if wait else 30
                print(f"  rate limited, waiting {wait:.0f}s and retrying...")
                time.sleep(wait)
            else:
                return f"ERROR: {message.splitlines()[0][:200]}"


results = []
asked = 0

for path in paths:
    name = os.path.splitext(os.path.basename(path))[0]
    frame = cv2.imread(path)
    r = model(frame, verbose=False)[0]

    if r.boxes is None or len(r.boxes) == 0 or r.masks is None:
        print(f"[{name}] no object found, skipped")
        continue

    x1, y1, x2, y2 = r.boxes.xyxy[0].cpu().numpy().astype(int)
    cls = model.names[int(r.boxes.cls[0])]
    conf = float(r.boxes.conf[0])
    mask = cv2.resize(r.masks.data[0].cpu().numpy(), (frame.shape[1], frame.shape[0]))

    if name in previous:
        print(f"[{name}] already answered, kept")
        results.append(previous[name])
        continue

    rgb_crop = frame[y1:y2, x1:x2]
    mask_crop = (mask[y1:y2, x1:x2] * 255).astype("uint8")
    cv2.imwrite(os.path.join(crop_dir, f"{name}_crop.jpg"), rgb_crop)
    cv2.imwrite(os.path.join(crop_dir, f"{name}_mask.png"), mask_crop)

    if asked > 0:
        time.sleep(args.delay)
    asked += 1
    print(f"[{name}] YOLO: {cls} ({conf:.2f}) -> asking Gemini...")
    answer = ask_gemini([
        PROMPT.format(cls=cls),
        Image.fromarray(cv2.cvtColor(rgb_crop, cv2.COLOR_BGR2RGB)),
        Image.fromarray(mask_crop),
    ])
    print(answer, "\n")

    results.append({"image": name, "yolo_class": cls, "confidence": round(conf, 2), "gemini": answer})

with open(json_path, "w") as f:
    json.dump({"model": args.model, "results": results}, f, indent=2)

with open(os.path.join(args.output, "gemini_results.md"), "w") as f:
    f.write(f"# Gemini analysis results ({args.model})\n\n")
    for item in results:
        f.write(f"## {item['image']}: YOLO says **{item['yolo_class']}** ({item['confidence']:.2f})\n\n")
        f.write(f"| Colour crop | Mask |\n|---|---|\n")
        f.write(f"| <img src=\"crops/{item['image']}_crop.jpg\" height=\"160\"> "
                f"| <img src=\"crops/{item['image']}_mask.png\" height=\"160\"> |\n\n")
        f.write(item["gemini"] + "\n\n---\n\n")

print(f"Saved {len(results)} results to '{args.output}/'")
