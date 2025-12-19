# YOLOv8 Object Detection and Counting - Complete Guide

## 🎯 Overview

This project uses **YOLOv8 (You Only Look Once v8)** trained **from scratch** on your specific nut & bolt dataset for accurate object detection and counting. The model is fine-tuned exclusively on your data without using pre-trained weights.

## 📋 Features

- ✅ **Train from scratch** - No pre-trained weights, fully customized for your dataset
- ✅ **Data preprocessing** - Clean and validate CSV data in Excel
- ✅ **Fast training** - YOLOv8 is much faster than traditional CNNs
- ✅ **Accurate counting** - Uses bounding box detection for precise counts
- ✅ **Exact output format** - Maintains required submission format

## 🚀 Quick Start

### Step 1: Install Dependencies

```powershell
pip install -r requirements_yolo.txt
```

### Step 2: Preprocess Data (Excel Review)

```powershell
python preprocess_data.py
```

**This generates CSV files for Excel review:**
- `data_summary_for_excel.csv` - Comprehensive overview
- `data_mismatches.csv` - Label vs bbox count mismatches
- `invalid_bboxes.csv` - Invalid bounding boxes
- `duplicate_bboxes.csv` - Duplicate entries
- `train_bboxes_cleaned.csv` - Cleaned dataset (if issues found)

**📊 Open these files in Excel to:**
- Review data quality
- Fix mismatches
- Validate counts
- Filter and sort for analysis

### Step 3: Prepare YOLO Dataset

```powershell
python prepare_yolo_dataset.py
```

**Creates:**
- `yolo_dataset/` - YOLO format dataset
  - `images/train/` - Training images
  - `labels/train/` - YOLO format annotations (.txt)
  - `data.yaml` - Configuration file
  - `dataset_stats.csv` - Class distribution

### Step 4: Train YOLOv8 from Scratch

```powershell
python train_yolo.py
```

**Training details:**
- Trains completely from scratch (no pretrained weights)
- 100 epochs with early stopping
- Data augmentation for better generalization
- Saves best model based on validation performance
- Creates training plots and metrics

**Output:**
- `yolo_runs/nut_bolt_detect/weights/best.pt` - Best model
- `yolo_runs/nut_bolt_detect/weights/last.pt` - Last checkpoint
- Training plots in `yolo_runs/nut_bolt_detect/`

### Step 5: Generate Predictions

```powershell
python infer_yolo.py
```

**Generates:**
- `sample_submission.csv` - Updated with predictions (exact format maintained)
- Object counts per class for each test image

## 📊 Data Preprocessing in Excel

The preprocessing script creates Excel-friendly CSV files for manual review:

### 1. data_summary_for_excel.csv
Open in Excel and use:
- **Filters** to find images with specific counts
- **Conditional formatting** to highlight mismatches
- **Pivot tables** to analyze distribution
- **Sort** by total_objects or has_mismatch

### 2. Cleaning Recommendations
- Remove duplicate bounding boxes
- Fix invalid coordinates (x_min >= x_max, etc.)
- Resolve label vs bbox count mismatches
- Identify and fix missing images

## 🔧 Configuration

### Adjust Confidence Threshold

In `infer_yolo.py`, modify:
```python
CONFIDENCE_THRESHOLD = 0.25  # Lower = more detections, Higher = fewer but more confident
```

### Training Parameters

In `train_yolo.py`, adjust:
```python
EPOCHS = 100          # More epochs for better training
BATCH_SIZE = 16       # Reduce if GPU memory error
IMG_SIZE = 640        # Standard YOLO size
PATIENCE = 20         # Early stopping patience
```

## 📈 Why YOLOv8?

### Advantages over your previous CNN:
1. **Faster Training** - 5-10x faster than traditional CNNs
2. **Better Accuracy** - Uses object detection instead of regression
3. **Handles Overlapping Objects** - Can detect multiple objects precisely
4. **Visual Validation** - Can visualize bounding boxes
5. **Industry Standard** - Widely used and well-maintained

### Training from Scratch:
- No dependency on ImageNet or COCO weights
- Model learns only from your specific dataset
- Fully customized for nuts, bolts, washers, and locating pins
- Better for specialized domains

## 📁 File Structure

```
NUT BOLT/
├── preprocess_data.py              # Data cleaning and Excel exports
├── prepare_yolo_dataset.py         # Convert to YOLO format
├── train_yolo.py                   # Train YOLOv8 from scratch
├── infer_yolo.py                   # Generate predictions
├── requirements_yolo.txt           # Dependencies
│
├── train_images/train/             # Training images
├── test_images/test/               # Test images
├── train_labels.csv                # Original labels
├── train_bboxes.csv                # Original bounding boxes
├── train_bboxes_cleaned.csv        # Cleaned bounding boxes (generated)
│
├── data_summary_for_excel.csv      # For Excel review (generated)
├── data_mismatches.csv             # Mismatches (generated)
│
├── yolo_dataset/                   # YOLO format (generated)
│   ├── images/train/
│   ├── labels/train/
│   ├── data.yaml
│   └── dataset_stats.csv
│
├── yolo_runs/nut_bolt_detect/      # Training outputs (generated)
│   ├── weights/
│   │   ├── best.pt                 # Best model
│   │   └── last.pt                 # Last checkpoint
│   └── *.png                       # Training plots
│
└── sample_submission.csv           # Final predictions
```

## 🎨 Visualization (Optional)

To see bounding boxes on test images:

In `infer_yolo.py`, uncomment at the bottom:
```python
visualize_predictions(num_images=10)
```

This creates `visualization_output/` with annotated images.

## 🐛 Troubleshooting

### "Model not found"
- Run `train_yolo.py` first

### "YOLO dataset not found"
- Run `prepare_yolo_dataset.py` first

### GPU Memory Error
- Reduce BATCH_SIZE in `train_yolo.py` (try 8 or 4)
- Reduce IMG_SIZE to 416

### Low Accuracy
- Train for more epochs
- Check data quality with `preprocess_data.py`
- Adjust CONFIDENCE_THRESHOLD in `infer_yolo.py`
- Review mismatches in Excel

## 📝 Output Format

The output maintains the **exact format** required:

```csv
image_name,bolt,locatingpin,nut,washer
test_001.png,2,0,3,1
test_002.png,0,1,0,2
...
```

- Integer counts only
- No bounding boxes in output
- Same column order as sample_submission.csv

## 💡 Tips for Better Results

1. **Review data in Excel** - Fix mismatches before training
2. **Use cleaned dataset** - If `train_bboxes_cleaned.csv` is generated
3. **Monitor training** - Check plots in `yolo_runs/`
4. **Adjust confidence** - Fine-tune detection threshold
5. **Visualize predictions** - Spot systematic errors

## 🆚 Comparison: Old CNN vs YOLOv8

| Feature | Old CNN | YOLOv8 |
|---------|---------|---------|
| Training Speed | Slow | **5-10x Faster** |
| Detection Method | Regression | **Object Detection** |
| Overlapping Objects | Poor | **Excellent** |
| Bounding Boxes | Not used | **Fully utilized** |
| Pretrained Weights | Not used | **Not used (from scratch)** |
| Visualization | No | **Yes** |

## 📚 References

- [Ultralytics YOLOv8 Documentation](https://docs.ultralytics.com/)
- [YOLOv8 GitHub](https://github.com/ultralytics/ultralytics)

---

**Ready to train?** Run the steps in order and your model will be trained from scratch on your specific dataset! 🚀
