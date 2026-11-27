# Robot_lab_2026: YIMBOT Vision System

Robot perception with **YOLO instance segmentation + Gemini**. A camera feed (or images / video) runs through **YOLO26n-seg**, which finds objects and draws a pixel mask for each one. The most confident object's colour crop and mask are then sent to **Google Gemini**, which describes the object's condition and checks whether the mask covers it correctly. You can also label detections live and get a confusion matrix at the end of the session.

<p align="center">
  <img src="images/overview.jpg" alt="YOLO segmentation results on the test images" width="820">
</p>

---

## How it works

```
camera / image / video
        │
        ▼
YOLO26n-seg  ──►  boxes + class names + pixel masks
        │
        ├─► live window with masks drawn
        ├─► 'c': you confirm or correct the label  ──►  confusion matrix + report
        │
        ▼  (on quit, most confident object)
colour crop + mask crop  ──►  Gemini  ──►  condition + "does the mask fit?" check
```

---

## Test results

`code/test_images.py` runs the model on every image in `test_images/` and saves the results in `images/`.

| Image | Objects found | Top object | Confidence | Mask area |
|---|---|---|---|---|
| bus | 4 person, 1 bus | person | 0.92 | 6% |
| dog | 1 dog | dog | 0.48 | 19% |
| elephant | 1 elephant, 1 person | elephant | 0.58 | 2% |
| food_bowls | 1 broccoli, 3 bowl | broccoli | 0.79 | 16% |
| giraffes | 2 giraffe | giraffe | 0.94 | 7% |
| horses | 2 horse, 1 person | horse | 0.69 | 4% |
| umbrella | 1 person, 1 umbrella | person | 0.95 | 28% |
| vase | 1 vase | vase | 0.89 | 7% |
| zebra | 1 zebra | zebra | 0.95 | 32% |

*Mask area* is how much of the image the top object's mask covers.

**Observations**

- Large, clear animals are found with high confidence (zebra 0.95, giraffe 0.94), and their masks follow the outline closely.
- Small or partly hidden objects get lower confidence: the elephant in the jungle (0.58) and the second giraffe behind a tree (0.26).
- **False positive:** the "dog" (0.48) in the shoe-rack photo is actually a fluffy hat. This is the kind of mistake the Gemini check and the live confusion matrix are meant to catch.

Each result shows the detections next to the top object's mask, which is the same mask that is sent to Gemini:

<p align="center">
  <img src="images/zebra_result.jpg" alt="Zebra detection and its mask" width="640">
</p>
<p align="center">
  <img src="images/food_bowls_result.jpg" alt="Broccoli and bowls detection and mask" width="640">
</p>
<p align="center">
  <img src="images/dog_result.jpg" alt="False positive: a hat detected as a dog" width="640">
</p>

### Validation on COCO8-seg

`seg_llm_result.py` also validates the model on the small COCO8-seg set:

| | Precision | Recall | Other |
|---|---|---|---|
| Boxes | 0.798 | 0.672 | F1 = 0.730 |
| Masks | 0.761 | 0.657 | mAP50 = 0.844 |

---

## Scripts

All scripts are in `code/` and take a `--source` option:

| `--source` | Example |
|---|---|
| webcam (default) | `--source 0` |
| one image | `--source test_images/zebra.jpg` |
| folder of images | `--source test_images` |
| video file | `--source clip.mp4` |

For images, each one stays on screen until you press a key.

| Script | What it does | Keys |
|---|---|---|
| `segment.py` | Shows the live segmentation and the raw mask tensor in a second (matplotlib) window, and prints mask / box shapes | `q` quit |
| `seg_llm_result.py` | Live segmentation; on quit, sends the last object's crop + mask to Gemini, then validates on COCO8-seg | `q` quit & analyse |
| `seg_final.py` | Full version: live segmentation, label checking for a confusion matrix, then Gemini analysis | `c` confirm / correct label, `q` quit & analyse |
| `test_images.py` | Runs on a folder of images and saves result images + a results table (no window, no Gemini) | — |
| `common.py` | Shared helpers: model path, `--source` handling, Gemini client | — |

---

## Getting started

### 1. Environment

```bash
conda env create -f robot.yml
conda activate robot_lab
```

### 2. Gemini API key

The key is read from the `GEMINI_API_KEY` environment variable and is never stored in the code. Get one from [Google AI Studio](https://aistudio.google.com/apikey), then:

```bash
export GEMINI_API_KEY="your-key"
```

Without a key, everything still runs; only the Gemini step is skipped.

### 3. Run

```bash
python code/seg_final.py                          # webcam
python code/seg_final.py --source test_images     # test images
python code/test_images.py --source test_images --output images
```

---

## Project structure

```
Robot_lab_2026/
├── code/
│   ├── seg_final.py          # YOLO + label checking + Gemini (main script)
│   ├── seg_llm_result.py     # YOLO + Gemini + COCO8-seg validation
│   ├── segment.py            # YOLO + live mask tensor view
│   ├── test_images.py        # Batch test on a folder, saves result images
│   ├── common.py             # Shared helpers
│   └── yolo26n-seg.pt        # YOLO26 nano segmentation weights
├── test_images/              # 9 test photos
├── images/                   # Result images used in this README
└── robot.yml                 # Conda environment
```

---

## Image credits

- `test_images/` (except `bus.jpg`): from the [COCO dataset](https://cocodataset.org) via Ultralytics' COCO8-seg sample set, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- `bus.jpg`: Ultralytics sample image.
