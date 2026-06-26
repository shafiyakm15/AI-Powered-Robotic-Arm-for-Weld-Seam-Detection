# ---------------------------------------------------------------------
# Appendix A.1 - Code of AI model
# YOLOv8-Based Weld Seam Detection and Length Estimation
# ---------------------------------------------------------------------

# Train the YOLOv8 model (run this once, separately, e.g. in Colab)
# !yolo task=detect mode=train model=yolov8n.pt data=data.yaml epochs=50 imgsz=640 batch=8

import cv2
import numpy as np
from ultralytics import YOLO
import os

model = YOLO('/content/drive/MyDrive/yolo_results/final_run/weights/best.pt')

image_dir = '/content/drive/MyDrive/archive/valid/images'
output_dir = '/content/results'
os.makedirs(output_dir, exist_ok=True)

pixels_per_mm = 5.0

for img_name in os.listdir(image_dir):
    img_path = os.path.join(image_dir, img_name)
    img = cv2.imread(img_path)
    if img is None:
        continue

    results = model.predict(img, conf=0.4, verbose=False)
    if len(results[0].boxes) == 0:
        continue

    box = results[0].boxes.xyxy[0].cpu().numpy().astype(int)
    x1, y1, x2, y2 = box
    roi = img[y1:y2, x1:x2]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        continue

    cnt = max(contours, key=lambda c: cv2.arcLength(c, True))

    length_pixels = cv2.arcLength(cnt, True)
    length_mm = length_pixels / pixels_per_mm

    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(img, f"Length: {length_mm:.2f} mm",
                (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 0, 0), 2)

    save_path = os.path.join(output_dir, img_name)
    cv2.imwrite(save_path, img)
