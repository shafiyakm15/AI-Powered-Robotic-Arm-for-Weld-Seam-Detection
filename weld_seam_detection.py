"""
YOLOv8-Based Weld Seam Detection and Length Estimation
--------------------------------------------------------
Detects weld seams in images using a trained YOLOv8 model, isolates the
weld region, applies edge detection to extract the seam contour, and
estimates the weld length in millimeters.

Usage:
    1. Train the YOLOv8 model (run once, separately):
       !yolo task=detect mode=train model=yolov8n.pt data=data.yaml epochs=50 imgsz=640 batch=8

    2. Update the paths below (model weights, image_dir, output_dir,
       pixels_per_mm calibration factor) and run this script.
"""

import os
import cv2
import numpy as np
from ultralytics import YOLO

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
MODEL_PATH = "/content/drive/MyDrive/yolo_results/final_run/weights/best.pt"
IMAGE_DIR = "/content/drive/MyDrive/archive/valid/images"
OUTPUT_DIR = "/content/results"
PIXELS_PER_MM = 5.0  # Calibration factor: adjust based on camera setup
CONF_THRESHOLD = 0.4

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_model(model_path: str) -> YOLO:
    """Load the trained YOLOv8 weld-seam detection model."""
    return YOLO(model_path)


def detect_weld_seam(model: YOLO, img: np.ndarray, conf: float = CONF_THRESHOLD):
    """
    Run YOLOv8 inference on an image and return the bounding box of the
    highest-confidence detected weld seam, or None if nothing is detected.
    """
    results = model.predict(img, conf=conf, verbose=False)
    if len(results[0].boxes) == 0:
        return None
    box = results[0].boxes.xyxy[0].cpu().numpy().astype(int)
    return box  # (x1, y1, x2, y2)


def extract_seam_contour(roi: np.ndarray):
    """
    Apply grayscale conversion, Gaussian blur, Canny edge detection, and
    morphological closing to extract the weld seam contour from the ROI.
    Returns the largest contour by arc length, or None if no contour found.
    """
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return None

    largest_contour = max(contours, key=lambda c: cv2.arcLength(c, True))
    return largest_contour


def compute_length_mm(contour, pixels_per_mm: float = PIXELS_PER_MM) -> float:
    """Compute the real-world weld seam length (mm) from a contour."""
    length_pixels = cv2.arcLength(contour, True)
    return length_pixels / pixels_per_mm


def annotate_and_save(img, box, length_mm, save_path):
    """Draw the bounding box and length label, then save the image."""
    x1, y1, x2, y2 = box
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(
        img,
        f"Length: {length_mm:.2f} mm",
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 0, 0),
        2,
    )
    cv2.imwrite(save_path, img)


def process_images(model: YOLO, image_dir: str, output_dir: str):
    """Run the full weld-seam detection and length estimation pipeline
    over every image in image_dir, saving annotated results to output_dir."""
    for img_name in os.listdir(image_dir):
        img_path = os.path.join(image_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        box = detect_weld_seam(model, img)
        if box is None:
            continue

        x1, y1, x2, y2 = box
        roi = img[y1:y2, x1:x2]

        contour = extract_seam_contour(roi)
        if contour is None:
            continue

        length_mm = compute_length_mm(contour)

        save_path = os.path.join(output_dir, img_name)
        annotate_and_save(img, box, length_mm, save_path)
        print(f"Processed {img_name}: weld length = {length_mm:.2f} mm")


def main():
    model = load_model(MODEL_PATH)
    process_images(model, IMAGE_DIR, OUTPUT_DIR)


if __name__ == "__main__":
    main()
