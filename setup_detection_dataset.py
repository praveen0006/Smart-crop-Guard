import os
import shutil
import random
from pathlib import Path

def setup_detection_dataset():
    # Source directory containing images + their newly generated .txt labels
    source_dir = Path(r"c:\Users\Akula\Downloads\archive\thermal_images_to_label")
    
    # Destination directory for the final YOLOv8 Object Detection format
    dist_dir = Path(r"c:\Users\Akula\Downloads\archive\yolo_detection_dataset")
    
    # Create required directory structure
    for split in ['train', 'val']:
        (dist_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dist_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Get all images
    all_images = list(source_dir.glob("*.jpg"))
    
    # Shuffle for a random 80/20 train/val split
    random.shuffle(all_images)
    split_idx = int(len(all_images) * 0.8)
    
    train_imgs = all_images[:split_idx]
    val_imgs = all_images[split_idx:]
    
    print(f"Splitting dataset: {len(train_imgs)} Train | {len(val_imgs)} Val")
    
    def move_to_split(imgs, split_name):
        for img_path in imgs:
            txt_path = img_path.with_suffix('.txt')
            
            # Copy image
            shutil.copy2(img_path, dist_dir / "images" / split_name / img_path.name)
            
            # Copy label if it exists
            if txt_path.exists():
                shutil.copy2(txt_path, dist_dir / "labels" / split_name / txt_path.name)
                
    print("Copying Training files...")
    move_to_split(train_imgs, "train")
    
    print("Copying Validation files...")
    move_to_split(val_imgs, "val")
    
    # Create the required data.yaml config file for YOLO Object Detection
    yaml_content = f"""path: {dist_dir.absolute()}
train: images/train
val: images/val

# Classes
names:
  0: person
  1: dog
"""
    
    yaml_path = dist_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
        
    print(f"\nDone! Dataset organized and `data.yaml` generated at: {yaml_path}")
    print("We are now ready to begin training the Object Detection model!")

if __name__ == "__main__":
    setup_detection_dataset()
