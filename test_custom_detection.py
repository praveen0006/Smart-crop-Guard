import os
import random
from pathlib import Path
from ultralytics import YOLO

def test_custom_detection():
    # Load our NEWLY TRAINED custom thermal object detection model
    model_path = r"c:\Users\Akula\Downloads\archive\runs\detect\thermal_yolo_detection\weights\best.pt"
    
    if not os.path.exists(model_path):
        print(f"Error: Could not find the trained model at {model_path}")
        return
        
    print(f"Loading custom model from: {model_path}")
    model = YOLO(model_path) 
    
    # Path to our test/val images
    test_dir = r"c:\Users\Akula\Downloads\archive\yolo_detection_dataset\images\val"
    
    # Get all jpg images from the val directory
    test_images = list(Path(test_dir).glob('*.jpg'))
    if not test_images:
        print(f"Error: No images found in {test_dir}")
        return
        
    # Let's test it on a batch of 3 random images to see how it did
    print(f"Testing on 3 random images from the validation set...")
    print("-" * 50)
    
    for i in range(3):
        random_image = random.choice(test_images)
        print(f"\nImage {i+1}: {random_image.name}")
        
        # Run inference and save the output image with drawn boxes!
        results = model(str(random_image), save=True)
        
        # Check if it detected anything
        boxes = results[0].boxes
        if len(boxes) == 0:
            print("  -> Result: No objects detected.")
        else:
            print(f"  -> Result: {len(boxes)} objects detected!")
            for box in boxes:
                class_id = int(box.cls[0].item())
                class_name = model.names[class_id]
                conf = box.conf[0].item()
                print(f"     - {class_name} ({conf:.2f} confidence)")
                
    print("\n" + "-" * 50)
    print("The images with the bounding boxes visually drawn on them have been saved to:")
    print(r"c:\Users\Akula\Downloads\archive\runs\detect\predict")

if __name__ == "__main__":
    test_custom_detection()
