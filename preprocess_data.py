"""
Data Preprocessing Script for Excel Data Validation and Cleaning
This script helps prepare the dataset for better counting accuracy
"""

import pandas as pd
import os
from collections import Counter

def analyze_and_clean_data():
    """Analyze bounding boxes and labels, identify issues, and create cleaned versions"""
    
    print("=" * 60)
    print("DATA PREPROCESSING AND VALIDATION")
    print("=" * 60)
    
    # Load data
    labels_df = pd.read_csv("train_labels.csv")
    bboxes_df = pd.read_csv("train_bboxes.csv")
    
    print(f"\n📊 Dataset Overview:")
    print(f"  - Total images: {len(labels_df)}")
    print(f"  - Total bounding boxes: {len(bboxes_df)}")
    
    # Check for missing images
    print("\n🔍 Checking data consistency...")
    
    # 1. Verify bounding box counts match labels
    bbox_counts = bboxes_df.groupby(['image_name', 'class']).size().unstack(fill_value=0)
    bbox_counts.columns = [col for col in bbox_counts.columns]
    
    # Merge with labels
    labels_indexed = labels_df.set_index('image_name')
    bbox_indexed = bbox_counts
    
    # Find mismatches
    mismatches = []
    for img_name in labels_df['image_name']:
        if img_name in bbox_indexed.index:
            for part in ['bolt', 'locatingpin', 'nut', 'washer']:
                label_count = labels_indexed.loc[img_name, part]
                bbox_count = bbox_indexed.loc[img_name, part] if part in bbox_indexed.columns and img_name in bbox_indexed.index else 0
                
                if label_count != bbox_count:
                    mismatches.append({
                        'image_name': img_name,
                        'part': part,
                        'label_count': label_count,
                        'bbox_count': bbox_count
                    })
    
    if mismatches:
        print(f"\n⚠️  Found {len(mismatches)} mismatches between labels and bounding boxes:")
        mismatch_df = pd.DataFrame(mismatches)
        print(mismatch_df.head(20))
        mismatch_df.to_csv("data_mismatches.csv", index=False)
        print("\n  Saved to 'data_mismatches.csv' for Excel review")
    else:
        print("\n✅ All labels match bounding box counts!")
    
    # 2. Check for invalid bounding boxes
    print("\n🔍 Checking bounding box validity...")
    
    invalid_bboxes = []
    for idx, row in bboxes_df.iterrows():
        if row['x_min'] >= row['x_max'] or row['y_min'] >= row['y_max']:
            invalid_bboxes.append(row)
        if row['x_min'] < 0 or row['y_min'] < 0:
            invalid_bboxes.append(row)
    
    if invalid_bboxes:
        print(f"\n⚠️  Found {len(invalid_bboxes)} invalid bounding boxes")
        invalid_df = pd.DataFrame(invalid_bboxes)
        invalid_df.to_csv("invalid_bboxes.csv", index=False)
        print("  Saved to 'invalid_bboxes.csv' for Excel review")
    else:
        print("✅ All bounding boxes are valid!")
    
    # 3. Check for duplicate bounding boxes
    print("\n🔍 Checking for duplicate bounding boxes...")
    duplicates = bboxes_df[bboxes_df.duplicated(subset=['image_name', 'class', 'x_min', 'y_min', 'x_max', 'y_max'], keep=False)]
    
    if len(duplicates) > 0:
        print(f"\n⚠️  Found {len(duplicates)} duplicate bounding boxes")
        duplicates.to_csv("duplicate_bboxes.csv", index=False)
        print("  Saved to 'duplicate_bboxes.csv' for Excel review")
    else:
        print("✅ No duplicate bounding boxes found!")
    
    # 4. Statistics per class
    print("\n📈 Class Distribution:")
    print("\nFrom Labels CSV:")
    for part in ['bolt', 'locatingpin', 'nut', 'washer']:
        total = labels_df[part].sum()
        avg = labels_df[part].mean()
        max_count = labels_df[part].max()
        print(f"  {part:15s}: Total={total:5d}, Avg={avg:.2f}, Max={max_count:2d}")
    
    print("\nFrom Bounding Boxes CSV:")
    class_counts = bboxes_df['class'].value_counts()
    for part in ['bolt', 'locatingpin', 'nut', 'washer']:
        count = class_counts.get(part, 0)
        print(f"  {part:15s}: {count:5d} boxes")
    
    # 5. Check for missing image files
    print("\n🔍 Checking for missing image files...")
    train_img_dir = os.path.join("train_images", "train")
    if os.path.exists(train_img_dir):
        existing_images = set(os.listdir(train_img_dir))
        labeled_images = set(labels_df['image_name'].unique())
        
        missing_images = labeled_images - existing_images
        extra_images = existing_images - labeled_images
        
        if missing_images:
            print(f"\n⚠️  {len(missing_images)} images in CSV but not in folder:")
            print(f"  {list(missing_images)[:5]}...")
            pd.DataFrame({'image_name': list(missing_images)}).to_csv("missing_images.csv", index=False)
        else:
            print("✅ All labeled images exist in folder!")
        
        if extra_images:
            print(f"\n⚠️  {len(extra_images)} images in folder but not in CSV")
    
    # 6. Create cleaned dataset (if needed)
    print("\n🔧 Creating cleaned dataset...")
    
    # Remove duplicates from bboxes
    bboxes_clean = bboxes_df.drop_duplicates(subset=['image_name', 'class', 'x_min', 'y_min', 'x_max', 'y_max'])
    
    # Remove invalid bboxes
    bboxes_clean = bboxes_clean[
        (bboxes_clean['x_min'] < bboxes_clean['x_max']) &
        (bboxes_clean['y_min'] < bboxes_clean['y_max']) &
        (bboxes_clean['x_min'] >= 0) &
        (bboxes_clean['y_min'] >= 0)
    ]
    
    if len(bboxes_clean) < len(bboxes_df):
        print(f"  Removed {len(bboxes_df) - len(bboxes_clean)} problematic bounding boxes")
        bboxes_clean.to_csv("train_bboxes_cleaned.csv", index=False)
        print("  ✅ Saved cleaned version to 'train_bboxes_cleaned.csv'")
    else:
        print("  ✅ No cleaning needed - dataset is already clean!")
    
    # 7. Create summary report for Excel
    print("\n📝 Creating summary report...")
    
    summary_rows = []
    for img_name in labels_df['image_name']:
        row_data = {'image_name': img_name}
        
        # Add label counts
        label_row = labels_df[labels_df['image_name'] == img_name].iloc[0]
        for part in ['bolt', 'locatingpin', 'nut', 'washer']:
            row_data[f'{part}_label'] = label_row[part]
        
        # Add bbox counts
        img_bboxes = bboxes_clean[bboxes_clean['image_name'] == img_name]
        for part in ['bolt', 'locatingpin', 'nut', 'washer']:
            row_data[f'{part}_bbox'] = len(img_bboxes[img_bboxes['class'] == part])
        
        # Add total and flag mismatches
        row_data['total_objects'] = sum([row_data[f'{p}_label'] for p in ['bolt', 'locatingpin', 'nut', 'washer']])
        row_data['has_mismatch'] = any([
            row_data[f'{p}_label'] != row_data[f'{p}_bbox'] 
            for p in ['bolt', 'locatingpin', 'nut', 'washer']
        ])
        
        summary_rows.append(row_data)
    
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv("data_summary_for_excel.csv", index=False)
    print("  ✅ Saved comprehensive summary to 'data_summary_for_excel.csv'")
    print("     (Open in Excel for easy review and filtering)")
    
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE!")
    print("=" * 60)
    print("\n📁 Generated Files:")
    print("  - data_summary_for_excel.csv (main review file)")
    if mismatches:
        print("  - data_mismatches.csv")
    if invalid_bboxes:
        print("  - invalid_bboxes.csv")
    if len(duplicates) > 0:
        print("  - duplicate_bboxes.csv")
    if len(bboxes_clean) < len(bboxes_df):
        print("  - train_bboxes_cleaned.csv (use this for training)")
    
    print("\n💡 Next Steps:")
    print("  1. Review the CSV files in Excel")
    print("  2. Fix any data issues if needed")
    print("  3. Use 'train_bboxes_cleaned.csv' if it was created")
    print("  4. Run prepare_yolo_dataset.py to create YOLO format")
    
    return bboxes_clean, labels_df, summary_df

if __name__ == "__main__":
    analyze_and_clean_data()
