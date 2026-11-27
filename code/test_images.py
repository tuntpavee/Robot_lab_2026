import argparse
import glob
import os

import cv2
import numpy as np
from ultralytics import YOLO

from common import MODEL_PATH, IMAGE_EXTS

parser = argparse.ArgumentParser(description="Run YOLO segmentation on a folder of images and save the results.")
parser.add_argument("--source", default="test_images", help="folder of test images")
parser.add_argument("--output", default="results", help="folder to save the results in")
parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
args = parser.parse_args()

model = YOLO(MODEL_PATH)
os.makedirs(args.output, exist_ok=True)

paths = sorted(p for p in glob.glob(os.path.join(args.source, "*")) if p.lower().endswith(IMAGE_EXTS))
print(f"Testing {len(paths)} images from '{args.source}'\n")
print("| Image | Objects found | Top object | Confidence | Mask area |")
print("|---|---|---|---|---|")

panels = []
for path in paths:
    frame = cv2.imread(path)
    if frame is None:
        continue
    name = os.path.splitext(os.path.basename(path))[0]
    r = model(frame, conf=args.conf, verbose=False)[0]

    annotated = r.plot()
    mask_view = np.zeros_like(frame)

    if r.masks is not None and len(r.boxes) > 0:
        names = [model.names[int(c)] for c in r.boxes.cls]
        top_mask = cv2.resize(r.masks.data[0].cpu().numpy(), (frame.shape[1], frame.shape[0]))
        mask_view[top_mask > 0.5] = 255
        area = (top_mask > 0.5).mean()
        counts = {n: names.count(n) for n in dict.fromkeys(names)}
        found = ", ".join(f"{c} {n}" for n, c in counts.items())
        print(f"| {name} | {found} | {names[0]} | {float(r.boxes.conf[0]):.2f} | {area:.0%} |")
        label = f"Top object mask: {names[0]}"
    else:
        print(f"| {name} | none | - | - | - |")
        label = "No object found"

    cv2.putText(mask_view, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    panel = np.hstack([annotated, mask_view])
    cv2.imwrite(os.path.join(args.output, f"{name}_result.jpg"), panel)

    h = 300
    panels.append(cv2.resize(annotated, (int(annotated.shape[1] * h / annotated.shape[0]), h)))

if panels:
    rows, row, width = [], [], 0
    for p in panels:
        if width + p.shape[1] > 1500 and row:
            rows.append(row)
            row, width = [], 0
        row.append(p)
        width += p.shape[1]
    rows.append(row)
    max_w = max(sum(p.shape[1] for p in r) for r in rows)
    lines = [np.hstack(r + [np.zeros((300, max_w - sum(p.shape[1] for p in r), 3), np.uint8)]) for r in rows]
    cv2.imwrite(os.path.join(args.output, "overview.jpg"), np.vstack(lines))

print(f"\nSaved results to '{args.output}/'")
