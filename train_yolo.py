"""
Train YOLOv8 from scratch on the Nut & Bolt dataset
This trains a fresh model without using any pretrained weights
"""

from ultralytics import YOLO
import os
import torch

def train_yolo_from_scratch():
    """Train YOLOv8 model from scratch on custom dataset"""
    
    print("=" * 60)
    print("TRAINING YOLOV8 FROM SCRATCH")
    print("=" * 60)
    
    # Check if dataset is prepared
    dataset_yaml = "yolo_dataset/data.yaml"
    if not os.path.exists(dataset_yaml):
        print("\n❌ Error: YOLO dataset not found!")
        print("   Please run 'prepare_yolo_dataset.py' first")
        return
    
    print(f"\n📂 Dataset config: {dataset_yaml}")
    
    # Check CUDA availability
    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f"🖥️  Using device: {'CUDA (GPU)' if device == 0 else 'CPU'}")
    
    # Initialize YOLOv8 model (nano version for speed, train from scratch)
    # Use 'yolov8n.yaml' to define architecture but DO NOT load pretrained weights
    print("\n🔧 Initializing YOLOv8 architecture (from scratch, no pretrained weights)...")
    
    # Create model from scratch using the architecture definition
    # Setting pretrained=False ensures we start with random weights
    model = YOLO('yolov8n.yaml')  # Build from scratch using architecture config
    
    print("✅ Model initialized with random weights (training from scratch)")
    
    # Training parameters
    print("\n⚙️  Training Configuration:")
    
    EPOCHS = 30           # Initial training run to check output
    IMG_SIZE = 640        # Standard YOLO size
    BATCH_SIZE = 16       # Adjust based on GPU memory
    PATIENCE = 20         # Early stopping patience
    
    print(f"   - Epochs: {EPOCHS}")
    print(f"   - Image Size: {IMG_SIZE}")
    print(f"   - Batch Size: {BATCH_SIZE}")
    print(f"   - Early Stopping Patience: {PATIENCE}")
    print(f"   - Pretrained: False (training from scratch)")
    
    # Start training
    print("\n🚀 Starting training...")
    print("   This will take some time as we're training from scratch...")
    
    try:
        results = model.train(
            data=dataset_yaml,          # Path to data.yaml
            epochs=EPOCHS,              # Number of epochs
            imgsz=IMG_SIZE,             # Image size
            batch=BATCH_SIZE,           # Batch size
            device=device,              # GPU/CPU
            pretrained=False,           # Train from scratch (no pretrained weights)
            patience=PATIENCE,          # Early stopping
            save=True,                  # Save checkpoints
            project='yolo_runs',        # Project directory
            name='nut_bolt_detect',     # Run name
            exist_ok=True,              # Overwrite existing
            
            # Optimization settings for scratch training
            lr0=0.01,                   # Initial learning rate
            lrf=0.01,                   # Final learning rate (lr0 * lrf)
            momentum=0.937,             # Momentum
            weight_decay=0.0005,        # Weight decay
            warmup_epochs=3.0,          # Warmup epochs
            warmup_momentum=0.8,        # Warmup momentum
            
            # Data augmentation (important for small datasets)
            hsv_h=0.015,                # HSV-Hue augmentation
            hsv_s=0.7,                  # HSV-Saturation
            hsv_v=0.4,                  # HSV-Value
            degrees=0.0,                # Rotation
            translate=0.1,              # Translation
            scale=0.5,                  # Scaling
            shear=0.0,                  # Shear
            perspective=0.0,            # Perspective
            flipud=0.0,                 # Flip up-down
            fliplr=0.5,                 # Flip left-right
            mosaic=1.0,                 # Mosaic augmentation
            mixup=0.0,                  # Mixup augmentation
            
            # Performance
            workers=4,                  # Number of workers
            verbose=True,               # Verbose output
            plots=True,                 # Save plots
        )
        
        print("\n" + "=" * 60)
        print("✅ TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        
        # Get the best model path
        best_model_path = os.path.join('yolo_runs', 'nut_bolt_detect', 'weights', 'best.pt')
        last_model_path = os.path.join('yolo_runs', 'nut_bolt_detect', 'weights', 'last.pt')
        
        print(f"\n📁 Model Locations:")
        print(f"   Best model:  {best_model_path}")
        print(f"   Last model:  {last_model_path}")
        
        # Validate the model
        print("\n📊 Running validation on best model...")
        best_model = YOLO(best_model_path)
        metrics = best_model.val()
        
        print("\n📈 Final Metrics:")
        print(f"   mAP50:     {metrics.box.map50:.4f}")
        print(f"   mAP50-95:  {metrics.box.map:.4f}")
        print(f"   Precision: {metrics.box.mp:.4f}")
        print(f"   Recall:    {metrics.box.mr:.4f}")
        
        print("\n💡 Next Steps:")
        print("   1. Check training plots in yolo_runs/nut_bolt_detect/")
        print("   2. Run infer_yolo.py to generate predictions")
        print("   3. Submit sample_submission.csv")
        
        return best_model_path, metrics
        
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        print("\nTroubleshooting:")
        print("  - Check if yolo_dataset/ exists and has images")
        print("  - Reduce batch size if GPU memory error")
        print("  - Ensure ultralytics package is installed: pip install ultralytics")
        raise

if __name__ == "__main__":
    train_yolo_from_scratch()
