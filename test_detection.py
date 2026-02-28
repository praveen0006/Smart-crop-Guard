import os
import random
from pathlib import Path
from ultralytics import YOLO

def test_generic_detection():
    # Load the standard, pre-trained YOLOv8 nano object detection model
    print("Downloading/Loading pre-trained YOLOv8n (Object Detection)...")
    model = YOLO("yolov8n.pt") 
    
    # Path to our thermal dataset test images
    test_dir = r"c:\Users\Akula\Downloads\archive\yolo_thermal_dataset\test\thermal_target"
    
    # Get all jpg images from the test directory
    test_images = list(Path(test_dir).glob('*.jpg'))
    if not test_images:
        print(f"Error: No images found in {test_dir}")
        return
        
    # Pick a random image (or we can just run on a few)
    random_image = random.choice(test_images)
    print(f"Testing Generic YOLO Detection on: {random_image.name}")
    print("-" * 50)
    
    # Run inference (save=True will output the drawn bounding boxes to runs/detect/predict)
    results = model(str(random_image), save=True)
    
    print("-" * 50)
    # Check if any objects were actually detected
    boxes = results[0].boxes
    if len(boxes) == 0:
        print("Result: No objects detected by the generic model.")
    else:
        print(f"Result: {len(boxes)} objects detected!")
        # Print what it thought it saw
        for box in boxes:
            class_id = int(box.cls[0].item())
            class_name = model.names[class_id]
            conf = box.conf[0].item()
            print(f"  - Detected a '{class_name}' with {conf:.2f} confidence.")
            
    # Point the user to the saved image with bounding boxes
    print("\nThe image with bounding boxes has been saved to:")
    print(r"c:\Users\Akula\Downloads\archive\runs\detect\predict")

if __name__ == "__main__":
    test_generic_detection()
