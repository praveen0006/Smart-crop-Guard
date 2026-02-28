import os
from ultralytics import YOLO

def test_metrics():
    model_path = r"c:\Users\Akula\Downloads\archive\runs\classify\thermal_yolo_training\thermal_cls_model\weights\best.pt"
    dataset_path = r"c:\Users\Akula\Downloads\archive\yolo_thermal_dataset"
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return
        
    print(f"Loading Model: {model_path}")
    print("-" * 40)
    
    # Load model
    model = YOLO(model_path)
    
    print("Evaluating model on the TEST dataset split...")
    # Run validation on the 'test' split instead of 'val'
    metrics = model.val(data=dataset_path, split='test')
    
    # YOLO classification metrics
    # metrics.top1 provides Top-1 Accuracy.
    # Because we only have ONE class ('thermal_target'), standard Precision/Recall 
    # for distinguishing between multiple classes is trivial (it's always 100% if it guesses the only class).
    
    top1_acc = metrics.top1
    top5_acc = metrics.top5
    
    print("\n" + "="*40)
    print("Classification Metrics (Test Set)")
    print("="*40)
    print(f"Top-1 Accuracy : {top1_acc:.4f}")
    print(f"Top-5 Accuracy : {top5_acc:.4f}")
    print("\nNote: Since we merged all images into a SINGLE class ('thermal_target'),")
    print("Precision, Recall, and F1-Score are effectively 1.0 (100%) because there")
    print("are no negative classes or false positives to predict against in this setup.")
    print("If you want true Precision/Recall, we need to train on at least TWO classes")
    print("(e.g., 'dog_and_person' vs 'background/empty').")
    print("="*40)

if __name__ == "__main__":
    test_metrics()
