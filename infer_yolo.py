"""
YOLOv8 Inference Script - Generate predictions for test images
Detects objects and counts them per class, maintaining exact output format
"""

from ultralytics import YOLO
import os
import pandas as pd
from tqdm import tqdm
from collections import Counter

def run_inference():
    """Run inference on test images and generate submission file"""
    
    print("=" * 60)
    print("YOLOV8 INFERENCE - OBJECT COUNTING")
    print("=" * 60)
    
    # Locate the best trained model
    best_model_path = os.path.join('yolo_runs', 'nut_bolt_detect', 'weights', 'best.pt')
    
    if not os.path.exists(best_model_path):
        print(f"\n❌ Error: Model not found at {best_model_path}")
        print("   Please run train_yolo.py first to train the model")
        return
    
    print(f"\n📂 Loading model from: {best_model_path}")
    
    # Load the trained model
    model = YOLO(best_model_path)
    print("✅ Model loaded successfully!")
    
    # Get test images
    test_dir = os.path.join("test_images", "test")
    
    if not os.path.exists(test_dir):
        print(f"\n❌ Error: Test directory not found: {test_dir}")
        return
    
    test_images = sorted([f for f in os.listdir(test_dir) if f.endswith('.png')])
    print(f"\n🖼️  Found {len(test_images)} test images")
    
    # Class name to column mapping
    class_map = {
        0: 'bolt',
        1: 'locatingpin',
        2: 'nut',
        3: 'washer'
    }
    
    print("\n🔍 Running inference...")
    
    # Store predictions
    predictions = []
    
    # Set confidence threshold for detection
    CONFIDENCE_THRESHOLD = 0.25  # Adjust if needed
    
    for img_name in tqdm(test_images, desc="Processing images"):
        img_path = os.path.join(test_dir, img_name)
        
        # Run prediction
        results = model(img_path, conf=CONFIDENCE_THRESHOLD, verbose=False)
        
        # Initialize counts
        counts = {
            'bolt': 0,
            'locatingpin': 0,
            'nut': 0,
            'washer': 0
        }
        
        # Count detected objects per class
        if len(results) > 0 and results[0].boxes is not None:
            detected_classes = results[0].boxes.cls.cpu().numpy()
            
            for class_id in detected_classes:
                class_name = class_map[int(class_id)]
                counts[class_name] += 1
        
        # Add to predictions
        predictions.append({
            'image_name': img_name,
            'bolt': counts['bolt'],
            'locatingpin': counts['locatingpin'],
            'nut': counts['nut'],
            'washer': counts['washer']
        })
    
    print("\n✅ Inference completed!")
    
    # Create submission dataframe
    print("\n📝 Creating submission file...")
    df = pd.DataFrame(predictions)
    
    # Load sample submission to ensure correct format and order
    sample_sub = pd.read_csv("sample_submission.csv")
    
    # Merge to ensure all images are included and in correct order
    df = sample_sub[['image_name']].merge(df, on='image_name', how='left')
    
    # Fill any missing values with 0
    df.fillna(0, inplace=True)
    
    # Ensure integer counts
    df[['bolt', 'locatingpin', 'nut', 'washer']] = df[['bolt', 'locatingpin', 'nut', 'washer']].astype(int)
    
    # Save submission file
    df.to_csv("sample_submission.csv", index=False)
    
    print("\n" + "=" * 60)
    print("✅ INFERENCE COMPLETED!")
    print("=" * 60)
    
    print(f"\n📁 Updated: sample_submission.csv")
    print(f"   Total predictions: {len(df)}")
    
    # Show statistics
    print("\n📊 Prediction Statistics:")
    for part in ['bolt', 'locatingpin', 'nut', 'washer']:
        total = df[part].sum()
        avg = df[part].mean()
        max_count = df[part].max()
        images_with_part = (df[part] > 0).sum()
        print(f"   {part:15s}: Total={total:5d}, Avg={avg:5.2f}, Max={max_count:3d}, Images={images_with_part:4d}")
    
    print("\n📋 First 10 predictions:")
    print(df.head(10).to_string(index=False))
    
    print("\n💡 Submission file is ready!")
    print("   File: sample_submission.csv")
    print("\n💡 Tips to improve accuracy:")
    print("   - Adjust CONFIDENCE_THRESHOLD in this script (currently 0.25)")
    print("   - Train for more epochs if needed")
    print("   - Check misclassifications using visualize_predictions()")
    
    return df

def visualize_predictions(num_images=5):
    """
    Visualize predictions on test images (optional)
    Shows bounding boxes and labels on images
    """
    print("\n🎨 Visualizing predictions...")
    
    best_model_path = os.path.join('yolo_runs', 'nut_bolt_detect', 'weights', 'best.pt')
    
    if not os.path.exists(best_model_path):
        print(f"❌ Model not found")
        return
    
    model = YOLO(best_model_path)
    test_dir = os.path.join("test_images", "test")
    test_images = sorted([f for f in os.listdir(test_dir) if f.endswith('.png')])[:num_images]
    
    # Create output directory
    vis_dir = "visualization_output"
    os.makedirs(vis_dir, exist_ok=True)
    
    for img_name in test_images:
        img_path = os.path.join(test_dir, img_name)
        results = model(img_path, conf=0.25)
        
        # Save annotated image
        if len(results) > 0:
            annotated = results[0].plot()
            import cv2
            output_path = os.path.join(vis_dir, f"pred_{img_name}")
            cv2.imwrite(output_path, annotated)
    
    print(f"✅ Saved visualizations to: {vis_dir}/")

if __name__ == "__main__":
    df = run_inference()
    
    # Uncomment to visualize predictions
    # visualize_predictions(num_images=10)
