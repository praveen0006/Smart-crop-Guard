from ultralytics import YOLO

def main():
    print("Initializing YOLOv8 Classification Model...")
    # Load a pre-trained YOLO classification model to start from
    model = YOLO("yolov8n-cls.pt")
    
    print("Starting Training...")
    # Train the model on our custom dataset
    # We use epochs=5 for a quick first test, and set batch dynamically or fixed.
    results = model.train(
        data=r"c:\Users\Akula\Downloads\archive\yolo_thermal_dataset",
        epochs=5,
        imgsz=224,
        batch=16,
        project="thermal_yolo_training",
        name="thermal_cls_model"
    )
    print("Training Complete!")
    
if __name__ == "__main__":
    main()
