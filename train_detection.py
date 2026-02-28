from ultralytics import YOLO
import os

def train_detection_model():
    print("Initializing YOLOv8 Nano Object Detection Model...")
    
    # Load the lightweight nano model for detection (.pt without the -cls suffix)
    model = YOLO('yolov8n.pt') 
    
    data_yaml_path = r"c:\Users\Akula\Downloads\archive\yolo_detection_dataset\data.yaml"
    
    print("-" * 50)
    print(f"Starting Training on Dataset: {data_yaml_path}")
    print("This will take a few minutes depending on your CPU.")
    print("-" * 50)

    # Train the model
    # We use a small epoch count (5) and batch size (16) to keep training time reasonable on CPU
    results = model.train(
        data=data_yaml_path,
        epochs=5,
        imgsz=224,
        batch=16,
        project=r"c:\Users\Akula\Downloads\archive\runs\detect",
        name='thermal_yolo_detection'
    )
    
    print("\n--- Training Complete! ---")
    print("Your new Object Detection model has been saved to:")
    print(r"c:\Users\Akula\Downloads\archive\runs\detect\thermal_yolo_detection\weights\best.pt")

if __name__ == '__main__':
    train_detection_model()
