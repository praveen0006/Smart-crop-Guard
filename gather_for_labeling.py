import os
import shutil
from pathlib import Path

def prepare_for_annotation():
    # The deduplicated images are currently split into train/val/test folders
    source_dir = Path(r"c:\Users\Akula\Downloads\archive\yolo_thermal_dataset")
    
    # We will put all 5,822 images into this single folder
    target_dir = Path(r"c:\Users\Akula\Downloads\archive\thermal_images_to_label")
    target_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Gathering all images to {target_dir}...")
    
    copied = 0
    # recursively find all .jpg files inside yolo_thermal_dataset (which contains only the deduplicated ones)
    for filepath in source_dir.rglob('*.jpg'):
        tgt_filepath = target_dir / filepath.name
        
        # Just in case of any rare name collisions across splits, handle them
        counter = 1
        while tgt_filepath.exists():
            tgt_filepath = target_dir / f"{filepath.stem}_{counter}{filepath.suffix}"
            counter += 1
            
        shutil.copy2(filepath, tgt_filepath)
        copied += 1
        if copied % 1000 == 0:
            print(f"Copied {copied} images...")
            
    print(f"\nDone! Successfully gathered {copied} unique images into:")
    print(target_dir)
    print("\nYou can now upload this folder to Roboflow.com or CVAT to begin drawing bounding boxes.")

if __name__ == "__main__":
    prepare_for_annotation()
