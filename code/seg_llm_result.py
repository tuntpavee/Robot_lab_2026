import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
from common import MODEL_PATH, get_source, read_frames, get_gemini_client

# 1. Initialize Gemini Client (reads the GEMINI_API_KEY environment variable)
client = get_gemini_client()

# 2. Load YOLO
model = YOLO(MODEL_PATH)

# Variables to store the data we want to send to LLM
captured_rgb_crop = None
captured_mask_crop = None
captured_class = "Unknown"

print("--- ROBOT LAB: YOLO + GEMINI SEGMENTATION ---")
print("Press 'q' to capture the current object and analyze its array/shape.")

for frame, is_still in read_frames(get_source()):

    # Run YOLO
    results = model(frame, stream=False, verbose=False)
    annotated_frame = frame.copy()

    # ---------------------------------------------------------
    # SAFETY CHECK: Only proceed if detections exist
    # ---------------------------------------------------------
    # This prevents the "IndexError: index 0 is out of bounds"
    if results[0].boxes is not None and len(results[0].boxes) > 0 and results[0].masks is not None:
        
        r = results[0]
        
        # 1. Get the Box Coordinates (for cropping)
        box = r.boxes.xyxy[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = box

        # 2. Get the Class Name
        cls_id = int(r.boxes.cls[0])
        captured_class = model.names[cls_id]

        # 3. Get the Mask Array (The "Array" you wanted)
        # YOLO returns masks often in lower res (e.g., 160x160 or 640x640)
        # We process it to match the original frame
        raw_mask = r.masks.data[0].cpu().numpy()          # The raw float array
        
        # Resize mask to match the frame size using OpenCV
        # This ensures the array maps 1:1 to the image pixels
        mask_resized = cv2.resize(raw_mask, (frame.shape[1], frame.shape[0]))
        
        # Crop the Frame (Color) and the Mask with the exact same box coordinates
        if y2 > y1 and x2 > x1:
            captured_rgb_crop = frame[y1:y2, x1:x2]
            captured_mask_crop = mask_resized[y1:y2, x1:x2]

        # Visualization for the loop
        annotated_frame = r.plot()

    # Show the live feed
    cv2.imshow("YOLO + Gemini Link", annotated_frame)

    # Break loop on 'q'
    if cv2.waitKey(0 if is_still else 1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()

# ---------------------------------------------------------
# SECTION 2: SENDING ARRAY & IMAGE TO GEMINI
# ---------------------------------------------------------
if client is None:
    print("[SYSTEM] Skipping Gemini analysis (no API key).")

elif captured_rgb_crop is not None and captured_mask_crop is not None:
    print(f"\n[SYSTEM] Analyzing object: {captured_class}...")

    # 1. Convert Color Image for Gemini
    rgb_pil = Image.fromarray(cv2.cvtColor(captured_rgb_crop, cv2.COLOR_BGR2RGB))

    # 2. Convert Mask Array for Gemini
    # We convert the 0-1 float array to a 0-255 grayscale image so Gemini can "see" the array structure
    mask_uint8 = (captured_mask_crop * 255).astype('uint8')
    mask_pil = Image.fromarray(mask_uint8)

    # 3. Construct the Prompt with Class Context
    prompt = (
        f"I am analyzing a robotic perception task. "
        f"The object class is identified as '{captured_class}'.\n\n"
        "I have provided two images:\n"
        "1. The visual appearance (Color Crop).\n"
        "2. The segmentation mask array visualized (Black & White).\n\n"
        "Based on the exact shape of the mask array and the visual texture:\n"
        "- Describe the object's condition.\n"
        "- Verify if the segmentation mask accurately covers the object or if it missed parts."
    )

    # 4. Send to Gemini (Multimodal: Text + Image 1 + Image 2)
    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=[prompt, rgb_pil, mask_pil]
    )

    print("\n" + "="*40)
    print(f"GEMINI ANALYSIS OF {captured_class.upper()}")
    print("="*40)
    print(response.text)

    # Validate on the small COCO8-seg set (model.val() with no data would download all of COCO)
    results = model.val(data="coco8-seg.yaml", verbose=False)
    precision, recall = results.box.mp, results.box.mr
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1-Score: {f1:.3f}")

else:
    print("[SYSTEM] No object detected. Nothing sent to Gemini.")