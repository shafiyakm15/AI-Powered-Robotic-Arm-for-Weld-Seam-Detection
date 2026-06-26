# 🤖 AI-Powered Robotic Arm for Weld Seam Detection

A computer vision–based weld seam detection and measurement system developed during a **12-week Summer Internship** at the **Centre of Excellence in E-Mobility, RV College of Engineering, Bengaluru**, as part of the project **"3D CAD-Based System Integration of an Intelligent Welding Robot."**

This project utilizes **YOLOv8** and **OpenCV** to automatically detect weld seams, estimate their length, and support adaptive robotic welding for improved manufacturing quality.

---

## 📖 Overview

The system combines deep learning with classical image processing techniques to perform accurate weld seam localization and measurement.

The workflow includes:

* Detecting weld seam regions using a trained **YOLOv8** object detection model.
* Cropping the detected Region of Interest (ROI).
* Applying image preprocessing techniques including grayscale conversion and Gaussian blur.
* Performing **Canny Edge Detection** to extract weld boundaries.
* Using morphological operations for contour refinement.
* Computing weld seam length from extracted contours.
* Converting pixel measurements into real-world dimensions using camera calibration.
* Generating annotated output images with detected weld seams and measured lengths.

---

## 🔄 Processing Pipeline

```text
Input Image
      │
      ▼
YOLOv8 Weld Seam Detection
      │
      ▼
ROI Extraction
      │
      ▼
Grayscale Conversion
      │
      ▼
Gaussian Blur
      │
      ▼
Canny Edge Detection
      │
      ▼
Morphological Closing
      │
      ▼
Contour Extraction
      │
      ▼
Arc Length Calculation
      │
      ▼
Pixel-to-mm Conversion
      │
      ▼
Annotated Output Image
```

---

## 🚀 Features

* Automatic weld seam detection using **YOLOv8**
* Real-time weld region localization
* Classical image processing pipeline using OpenCV
* Edge detection and contour extraction
* Weld seam length estimation in millimeters
* Annotated visualization of detection results
* Camera calibration for real-world measurements
* Modular pipeline for robotic welding applications

---

## 🛠️ Tech Stack

* **Python**
* **Ultralytics YOLOv8**
* **OpenCV**
* **NumPy**

---

## 📂 Project Context

This repository represents the **computer vision module** of a larger intelligent robotic welding system consisting of:

* SCARA robotic arm forward and inverse kinematics
* 3D CAD modelling of the robotic arm
* MATLAB-based motion planning and simulation
* Vision-guided weld seam detection
* Adaptive robotic welding path estimation

The detected weld seam position and measured seam length can be integrated into robotic motion planning for closed-loop welding applications.

---

## ▶️ Usage

### 1. Train the YOLOv8 Model

```bash
yolo task=detect mode=train model=yolov8n.pt data=data.yaml epochs=50 imgsz=640 batch=8
```

### 2. Configure the Script

Update the following paths inside `weld_seam_detection.py`:

* Trained model (`best.pt`)
* Input image directory
* Output directory
* Pixel-to-mm calibration factor

### 3. Run the Detection Pipeline

```bash
python weld_seam_detection.py
```

The generated output images will contain:

* Detected weld seam
* Bounding box
* Estimated weld length (mm)

---

## 📊 Results

* Successfully localized weld seams using YOLOv8 object detection.
* Extracted weld contours using OpenCV edge detection and morphology operations.
* Estimated weld seam length with pixel-to-millimeter conversion.
* Generated annotated images for visualization and quality assessment.
* Demonstrated suitability for integration with intelligent robotic welding systems.

---

## 🔮 Future Enhancements

* Real-time camera-based weld seam detection
* Robot path correction using vision feedback
* 3D weld seam reconstruction
* Multi-class weld defect detection
* ROS integration for industrial robotic manipulators
* Edge deployment on NVIDIA Jetson devices

---

## 👨‍💻 Applications

* Intelligent Welding Robots
* Industrial Automation
* Smart Manufacturing
* Computer Vision
* Robotic Inspection
* Vision-Guided Robotics
* Industry 4.0

