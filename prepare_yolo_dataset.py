"""
Convert bounding box CSV data to YOLO format for YOLOv8 training
YOLO format: class_id center_x center_y width height (all normalized 0-1)
"""

import pandas as pd
import os
import shutil
from PIL import Image
from tqdm import tqdm

# Class mapping
CLASS_MAP = {
    'bolt': 0,
    'locatingpin': 1,
    'nut': 2,
    'washer': 3
}

def convert_bbox_to_yolo(x_min, y_min, x_max, y_max, img_width, img_height):
    """Convert bounding box to YOLO format (normalized)"""
    # Calculate center coordinates
    center_x = (x_min + x_max) / 2.0
    center_y = (y_min + y_max) / 2.0
    
    # Calculate width and height
    width = x_max - x_min
    height = y_max - y_min
    
    # Normalize by image dimensions
    center_x /= img_width
    center_y /= img_height
    width /= img_width
    height /= img_height
    
    return center_x, center_y, width, height

def prepare_yolo_dataset(use_cleaned=True):
    """Prepare dataset in YOLO format"""
    
    print("=" * 60)
    print("PREPARING YOLO DATASET")
    print("=" * 60)
    
    # Load bounding boxes (use cleaned version if available)
    bbox_file = "train_bboxes_cleaned.csv" if use_cleaned and os.path.exists("train_bboxes_cleaned.csv") else "train_bboxes.csv"
    print(f"\n📂 Loading bounding boxes from: {bbox_file}")
    bboxes_df = pd.read_csv(bbox_file)
    
    # Create YOLO directory structure
    yolo_dir = "yolo_dataset"
    
    dirs_to_create = [
        os.path.join(yolo_dir, "images", "train"),
        os.path.join(yolo_dir, "labels", "train"),
    ]
    
    print("\n📁 Creating YOLO directory structure...")
    for dir_path in dirs_to_create:
        os.makedirs(dir_path, exist_ok=True)
    print("  ✅ Directories created!")
    
    # Get unique images
    unique_images = bboxes_df['image_name'].unique()
    print(f"\n🖼️  Processing {len(unique_images)} images...")
    
    train_img_dir = os.path.join("train_images", "train")
    processed_count = 0
    skipped_count = 0
    
    for img_name in tqdm(unique_images, desc="Converting to YOLO format"):
        img_path = os.path.join(train_img_dir, img_name)
        
        # Check if image exists
        if not os.path.exists(img_path):
            skipped_count += 1
            continue
        
        # Get image dimensions
        try:
            img = Image.open(img_path)
            img_width, img_height = img.size
            img.close()
        except Exception as e:
            print(f"\n⚠️  Could not read {img_name}: {e}")
            skipped_count += 1
            continue
        
        # Copy image to YOLO directory
        dest_img_path = os.path.join(yolo_dir, "images", "train", img_name)
        shutil.copy2(img_path, dest_img_path)
        
        # Get all bounding boxes for this image
        img_bboxes = bboxes_df[bboxes_df['image_name'] == img_name]
        
        # Create YOLO label file
        label_file = img_name.replace('.png', '.txt')
        label_path = os.path.join(yolo_dir, "labels", "train", label_file)
        
        with open(label_path, 'w') as f:
            for _, bbox in img_bboxes.iterrows():
                class_id = CLASS_MAP[bbox['class']]
                
                # Convert to YOLO format
                center_x, center_y, width, height = convert_bbox_to_yolo(
                    bbox['x_min'], bbox['y_min'], 
                    bbox['x_max'], bbox['y_max'],
                    img_width, img_height
                )
                
                # Write to file: class_id center_x center_y width height
                f.write(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n")
        
        processed_count += 1
    
    print(f"\n✅ Processed: {processed_count} images")
    if skipped_count > 0:
        print(f"⚠️  Skipped: {skipped_count} images (not found)")
    
    # Create data.yaml file for YOLOv8
    print("\n📝 Creating data.yaml configuration file...")
    
    yaml_content = f"""# YOLOv8 Dataset Configuration
# Auto-generated for Nut & Bolt Detection

# Paths
path: {os.path.abspath(yolo_dir)}  # dataset root dir
train: images/train  # train images (relative to 'path')
val: images/train    # validation images (using train set - YOLO will split if needed)

# Classes
names:
  0: bolt
  1: locatingpin
  2: nut
  3: washer

# Number of classes
nc: 4

# Training will be done from scratch (no pretrained weights)
"""
    
    yaml_path = os.path.join(yolo_dir, "data.yaml")
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"  ✅ Saved to: {yaml_path}")
    
    # Create statistics file
    print("\n📊 Generating dataset statistics...")
    
    stats = []
    for part, class_id in CLASS_MAP.items():
        count = len(bboxes_df[bboxes_df['class'] == part])
        stats.append({'class': part, 'class_id': class_id, 'count': count})
    
    stats_df = pd.DataFrame(stats)
    stats_df.to_csv(os.path.join(yolo_dir, "dataset_stats.csv"), index=False)
    
    print("\nClass Distribution:")
    for _, row in stats_df.iterrows():
        print(f"  {row['class']:15s} (ID: {row['class_id']}): {row['count']:5d} objects")
    
    print("\n" + "=" * 60)
    print("YOLO DATASET PREPARATION COMPLETE!")
    print("=" * 60)
    print(f"\n📁 Dataset Location: {os.path.abspath(yolo_dir)}")
    print(f"📁 Configuration File: {yaml_path}")
    print("\n💡 Next Steps:")
    print("  1. Review the dataset in yolo_dataset/")
    print("  2. Run train_yolo.py to train YOLOv8 from scratch")
    print("  3. The model will be trained specifically on your data")

if __name__ == "__main__":
    prepare_yolo_dataset()
