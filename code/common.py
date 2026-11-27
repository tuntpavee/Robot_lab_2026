import argparse
import glob
import os

import cv2

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(CODE_DIR, "yolo26n-seg.pt")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def get_source():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default="0",
        help="webcam index (default 0), an image, a folder of images, or a video file",
    )
    return parser.parse_args().source


def read_frames(source):
    """
    Yields (frame, is_still_image).
    Still images should be shown with cv2.waitKey(0) so each one stays on screen.
    """
    if os.path.isdir(source):
        paths = sorted(p for p in glob.glob(os.path.join(source, "*")) if p.lower().endswith(IMAGE_EXTS))
        for path in paths:
            frame = cv2.imread(path)
            if frame is not None:
                yield frame, True
        return

    if os.path.isfile(source) and source.lower().endswith(IMAGE_EXTS):
        frame = cv2.imread(source)
        if frame is not None:
            yield frame, True
        return

    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            yield frame, False
    finally:
        cap.release()


def get_gemini_client():
    """Returns a Gemini client using the GEMINI_API_KEY environment variable, or None if it isn't set."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("[SYSTEM] GEMINI_API_KEY is not set. Gemini analysis will be skipped.")
        print('         Set it with: export GEMINI_API_KEY="your-key"')
        return None
    from google import genai
    return genai.Client(api_key=api_key)
