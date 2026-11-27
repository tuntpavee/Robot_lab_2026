# Robot_lab_2026: Object Segmentation with YOLO + Gemini

A Robotics Lab course project on robot perception with **YOLO instance segmentation + Gemini**. A camera feed (or images / video) runs through **YOLO26n-seg**, which finds objects and draws a pixel mask for each one. The most confident object's colour crop and mask are then sent to **Google Gemini**, which describes the object's condition and checks whether the mask covers it correctly. You can also label detections live and get a confusion matrix at the end of the session.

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
- Small, partly hidden or unusually posed objects get lower confidence: the elephant in the jungle (0.58), the second giraffe behind a tree (0.26), and the curly-haired dog curled up asleep on a shoe rack (0.48). All three are still correct.

Each result shows the detections next to the top object's mask, which is the same mask that is sent to Gemini:

<p align="center">
  <img src="images/zebra_result.jpg" alt="Zebra detection and its mask" width="640">
</p>
<p align="center">
  <img src="images/food_bowls_result.jpg" alt="Broccoli and bowls detection and mask" width="640">
</p>
<p align="center">
  <img src="images/dog_result.jpg" alt="A curled-up dog detected with low confidence" width="640">
</p>

### Gemini check

`code/gemini_test.py` sends the top object of each test image (colour crop + mask) to **Gemini (`gemini-3-flash-preview`)** and asks it to describe the object, check the mask, and say whether YOLO's class is correct. Full answers with the crops and masks are in [`gemini_results/gemini_results.md`](gemini_results/gemini_results.md).

| Image | YOLO class | Gemini: class | Gemini: mask problems found |
|---|---|---|---|
| bus | person (0.92) | ✅ correct | Top of the head and hair cut off; shoes slightly clipped |
| dog | dog (0.48) | ✅ correct ("likely a poodle") | None, "highly accurate" |
| elephant | elephant (0.58) | ✅ correct | Misses the load on its back and the tail; includes some leaves |
| food_bowls | broccoli (0.79) | ✅ correct | Misses a small separate floret |
| giraffes | giraffe (0.94) | ✅ correct | Includes a tree branch; blocky legs; blunt tail |
| horses | horse (0.69) | ✅ correct | Rider and saddle merged into the horse's mask |
| umbrella | person (0.95) | ✅ correct | Clips the edge of an arm (it also notes the umbrella isn't included) |
| vase | vase (0.89) | ✅ correct ("garden urn or planter") | Follows the flowers instead of the vase's rim |
| zebra | zebra (0.95) | ✅ correct ("Grevy's zebra") | Smooths over the mane |

**What this shows:**

- **Classes:** Gemini agreed with YOLO on all 9 images, including the low-confidence dog.
- **Masks:** Gemini found a problem in 8 of 9 masks. Most are about edges: thin parts (legs, tails, manes) are smoothed away, and nearby things that touch the object (a rider, a branch, leaves) get merged in.
- **Checked by hand:** the two clearest cases are real. The horse's mask does include the rider, and the giraffe's mask has a separate strip of tree branch:

<p align="center">
  <img src="images/gemini_mask_issues.jpg" alt="Colour crop and mask for the horse and giraffe" width="480">
</p>

So the Gemini step is most useful as a **mask quality check**, not as a class checker.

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
| `gemini_test.py` | Sends the top object of each image to Gemini and saves the answers in `gemini_results/`. Waits 13 s between requests for the free tier (5 per minute) and retries if rate limited; `--redo` asks again for all images | — |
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
python code/gemini_test.py                        # needs GEMINI_API_KEY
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
│   ├── gemini_test.py        # Batch Gemini check on a folder
│   ├── common.py             # Shared helpers
│   └── yolo26n-seg.pt        # YOLO26 nano segmentation weights
├── test_images/              # 9 test photos
├── images/                   # Result images used in this README
├── gemini_results/           # Gemini answers (.md / .json) + crops and masks
└── robot.yml                 # Conda environment
```

---

## Image credits

- `test_images/` (except `bus.jpg`): from the [COCO dataset](https://cocodataset.org) via Ultralytics' COCO8-seg sample set, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- `bus.jpg`: Ultralytics sample image.
