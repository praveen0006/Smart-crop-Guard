import os
import shutil
import hashlib
from pathlib import Path

def get_file_hash(file_path):
    """Calculate MD5 hash of a file."""
    hasher = hashlib.md5()
    with open(file_path, 'rb') as f:
        buf = f.read()
        hasher.update(buf)
    return hasher.hexdigest()

def prepare_and_deduplicate(base_dir, target_dir):
    base_path = Path(base_dir)
    target_path = Path(target_dir)
    
    # Source directories
    src_train_path = base_path / 'Thermal Image Dataset'
    src_val_path = base_path / 'valid'
    src_test_path = base_path / 'test'
    
    # Target directories
    tgt_train_path = target_path / 'train' / 'thermal_target'
    tgt_val_path = target_path / 'val' / 'thermal_target'
    tgt_test_path = target_path / 'test' / 'thermal_target'
    
    # Create target directories
    for p in [tgt_train_path, tgt_val_path, tgt_test_path]:
        p.mkdir(parents=True, exist_ok=True)
    
    # Global hash set to track all unique images across all splits
    # This ensures we don't have the same image in train and val/test
    global_hashes = set()
    
    stats = {
        'train': {'copied': 0, 'duplicates': 0},
        'val': {'copied': 0, 'duplicates': 0},
        'test': {'copied': 0, 'duplicates': 0}
    }
    
    def process_directory(src_dir, tgt_dir, split_name):
        print(f"Processing {split_name} from {src_dir} -> {tgt_dir}")
        if not src_dir.exists():
            print(f"Warning: Source directory {src_dir} does not exist.")
            return

        # Find all files recursively (to handle subfolders in train set)
        for filepath in src_dir.rglob('*'):
            if filepath.is_file():
                # Skip csv or non-image files just in case
                if filepath.suffix.lower() not in ['.jpg', '.jpeg', '.png', '.bmp']:
                    continue
                
                file_hash = get_file_hash(filepath)
                if file_hash in global_hashes:
                    stats[split_name]['duplicates'] += 1
                else:
                    global_hashes.add(file_hash)
                    # Use the hash as part of the filename to avoid name collisions when flattening
                    new_filename = f"{filepath.stem}_{file_hash[:8]}{filepath.suffix}"
                    tgt_filepath = tgt_dir / new_filename
                    shutil.copy2(filepath, tgt_filepath)
                    stats[split_name]['copied'] += 1

    # Order of processing matters for deduplication across splits.
    # Usually, we prioritize keeping validation/test intact, so we process them first.
    # If a duplicate exists in train, it gets removed from train.
    process_directory(src_test_path, tgt_test_path, 'test')
    process_directory(src_val_path, tgt_val_path, 'val')
    process_directory(src_train_path, tgt_train_path, 'train')
    
    print("\nProcessing Complete!")
    print("-" * 30)
    total_copied = 0
    total_duplicates = 0
    for split, data in stats.items():
        print(f"{split.upper()}: Copied {data['copied']} images, Skipped {data['duplicates']} duplicates.")
        total_copied += data['copied']
        total_duplicates += data['duplicates']
    print("-" * 30)
    print(f"Total Unique Images: {total_copied}")
    print(f"Total Duplicates Skipped: {total_duplicates}")

if __name__ == "__main__":
    SOURCE_DIR = r"c:\Users\Akula\Downloads\archive\Thermal Dogs and People.v6-raw-images_autoorient.multiclass"
    TARGET_DIR = r"c:\Users\Akula\Downloads\archive\yolo_thermal_dataset"
    
    print("Starting dataset reorganization and deduplication...")
    prepare_and_deduplicate(SOURCE_DIR, TARGET_DIR)
