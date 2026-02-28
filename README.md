# Thermal YOLO Object Detection

This project demonstrates how to train a custom YOLOv8 Object Detection model on a thermal imaging dataset that originally lacked bounding box annotations. 

## The Problem
The original dataset (`Thermal Dogs and People.v6`) only provided image-level classifications (e.g., "This image contains a dog") rather than YOLO `.txt` bounding box coordinates (e.g., "This dog is located at x,y"). 

Because drawing bounding boxes on 5,800+ thermal images by hand is extremely time-consuming, we utilized an automated **Pseudo-Labeling** technique.

## Methodology

1. **Deduplication (`prepare_dataset.py`)**
   - Hashed all 7,000+ images in the provided train/val/test splits using MD5.
   - Removed all duplicates to prevent data leakage and overfitting, resulting in 5,822 unique thermal images.

2. **Auto/Pseudo-Labeling (`auto_label.py`)**
   - Utilized the massive, pre-trained `yolov8x.pt` (Extra Large) model to run inference over all 5,822 thermal images.
   - Filtered detections to isolate `person` (class 0) and `dog/animal` (class 1) predictions.
   - Automatically generated normalized YOLO bounding box `.txt` files for the 1,948 valid detections.

3. **Dataset Re-Splitting (`setup_detection_dataset.py`)**
   - Re-organized the generated dataset into the standard YOLO format (`images/train`, `images/val`, `labels/train`, `labels/val`).
   - Automatically generated the required `data.yaml` config file.

4. **Custom Training (`train_detection.py`)**
   - Trained a lightweight `yolov8n.pt` (Nano) object detection model on the pseudo-labeled thermal dataset.
   - The resulting model (`best.pt`) is optimized for CPU inference and real-time detection on thermal video streams.

## Testing & Inference

To run inference on static thermal images and draw bounding boxes:
```bash
python test_custom_detection.py
```

To run a real-time visual prediction on a thermal MP4 video:
```bash
yolo predict model="runs/detect/thermal_yolo_detection/weights/best.pt" source="thermal_video.mp4" show=True
```

## Requirements
- Python 3.8+
- `ultralytics` (YOLOv8 framework)
- OpenCV (`cv2`)
