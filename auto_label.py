import os
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO

def generate_pseudo_labels():
    # Load the largest, most accurate pre-trained object detection model
    print("Loading YOLOv8x model (this might take a moment to download)...")
    model = YOLO("yolov8x.pt") 
    
    source_dir = Path(r"c:\Users\Akula\Downloads\archive\thermal_images_to_label")
    images = list(source_dir.glob("*.jpg"))
    
    if not images:
        print(f"Error: No images found in {source_dir}")
        return
        
    print(f"Found {len(images)} images to process.")
    print("Starting pseudo-labeling... (Press Ctrl+C to safely pause/stop)")
    
    # Track stats
    stats = {"images_processed": 0, "total_boxes": 0, "persons": 0, "dogs": 0, "empty": 0}
    
    # We use tqdm to show a progress bar
    for img_path in tqdm(images, desc="Auto-Labeling"):
        # We define a corresponding .txt file for each image
        label_path = img_path.with_suffix('.txt')
        
        # Skip if already labeled (allows for pausing/resuming)
        if label_path.exists():
            stats["images_processed"] += 1
            continue
            
        # Run inference (we lower confidence slightly to catch faint thermal shapes, default is 0.25)
        # Assuming thermal shapes might not look exactly like regular dogs/people to the model
        results = model(str(img_path), conf=0.15, verbose=False)
        result = results[0]
        
        boxes_to_write = []
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            
            # COCO classes: 0 = person, 16 = dog
            # Sometimes it might confuse a dog for a cat (class 15) or a bear (class 21) in thermal
            # We will map any animal-like detection back to our 'dog' class (1) for this dataset, 
            # and 'person' to class (0).
            
            target_id = None
            if class_id == 0:
                target_id = 0 # Map to our 'person' class
                stats["persons"] += 1
            elif class_id in [15, 16, 17, 18, 19, 20, 21, 22, 23]: 
                # Catch cats, dogs, horses, sheep, cows, elephants, bears, zebras, giraffes... just in case!
                target_id = 1 # Map all 4-legged thermal blobs to 'dog'
                stats["dogs"] += 1
                
            if target_id is not None:
                # Get xywh coordinates normalized between 0-1
                x_c, y_c, w, h = box.xywhn[0].tolist()
                boxes_to_write.append(f"{target_id} {x_c:.5f} {y_c:.5f} {w:.5f} {h:.5f}")
                
        # Write the .txt file
        if boxes_to_write:
            with open(label_path, 'w') as f:
                f.write('\n'.join(boxes_to_write))
            stats["total_boxes"] += len(boxes_to_write)
        else:
            # Create an empty txt file to indicate the image was processed but had no detections
            # This is standard practice in YOLO to classify an image as a background/negative sample
            with open(label_path, 'w') as f:
                pass 
            stats["empty"] += 1
            
        stats["images_processed"] += 1

    print("\n--- Pseudo-Labeling Complete! ---")
    print(f"Images Processed : {stats['images_processed']}")
    print(f"Total Bounding Boxes Generated: {stats['total_boxes']}")
    print(f"  - Persons Detected : {stats['persons']}")
    print(f"  - Dogs/Animals Detected: {stats['dogs']}")
    print(f"Images with NO Detections (Empty): {stats['empty']}")

if __name__ == "__main__":
    generate_pseudo_labels()
