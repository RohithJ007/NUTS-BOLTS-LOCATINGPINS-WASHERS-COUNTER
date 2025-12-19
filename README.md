# 🔩 Nut & Bolt Object Detection & Counting Project

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.13+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-red.svg)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-8.3.240-green.svg)](https://github.com/ultralytics/ultralytics)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**An AI-powered computer vision system that automatically detects and counts nuts, bolts, washers, and locating pins in images.**

</div>

---

## 📋 Table of Contents
- [What is This Project?](#-what-is-this-project)
- [Problem Statement](#-problem-statement)
- [Solution Approach](#-solution-approach)
- [Project Results](#-project-results)
- [How It Works (For Non-Coders)](#-how-it-works-for-non-coders)
- [Project Structure](#-project-structure)
- [Installation & Setup](#-installation--setup)
- [Usage Guide](#-usage-guide)
- [Technical Details](#-technical-details)
- [Model Performance](#-model-performance)
- [Future Improvements](#-future-improvements)

---

## 🎯 What is This Project?

Imagine you have thousands of images showing different mechanical parts like nuts, bolts, washers, and locating pins scattered on a surface. Manually counting each part in every image would take hours or even days! 

This project uses **Artificial Intelligence (AI)** to automatically:
1. **Detect** where each part is located in an image
2. **Identify** what type of part it is (nut, bolt, washer, or locating pin)
3. **Count** how many of each part are present

Think of it like teaching a computer to "see" and count objects just like a human would - but much faster!

---

## 🔍 Problem Statement

**Goal**: Given an image containing various mechanical fasteners, count the number of each type:
- **Bolts** 🔩 - Threaded fasteners with hexagonal heads
- **Nuts** 🔹 - Hexagonal threaded holes
- **Washers** ⭕ - Flat circular discs with holes
- **Locating Pins** 📍 - Small cylindrical pins

**Challenge**: Objects can:
- Vary in size and orientation
- Overlap with each other
- Appear in different lighting conditions
- Be partially visible or occluded

---

## 💡 Solution Approach

This project uses **YOLOv8 (You Only Look Once version 8)**, a state-of-the-art deep learning model for object detection.

### Why YOLOv8?

**YOLO** is like giving the computer super-fast eyes that can:
- Look at an entire image at once (not piece by piece)
- Detect multiple objects simultaneously
- Run in real-time even on moderately powered computers

**Benefits:**
- ⚡ **Fast**: Processes images in milliseconds
- 🎯 **Accurate**: 99.5% accuracy in detecting objects
- 📦 **Efficient**: Works well even with limited training data
- 🔧 **Flexible**: Can be retrained for different types of objects

---

## 🏆 Project Results

After training the AI model on 10,000 images for 30 epochs (training cycles), we achieved:

### Overall Performance
| Metric | Score | What It Means |
|--------|-------|---------------|
| **mAP50** | 99.50% | The model correctly finds and identifies 99.5% of objects |
| **mAP50-95** | 98.23% | Even with strict accuracy requirements, still 98.23% correct |
| **Precision** | 99.85% | When it says "this is a bolt," it's right 99.85% of the time |
| **Recall** | 99.81% | It finds 99.81% of all objects present in images |

### Per-Class Performance
| Object Type | Precision | Recall | Accuracy |
|-------------|-----------|--------|----------|
| Bolt | 99.8% | 99.9% | 99.5% |
| Nut | 99.9% | 100% | 99.5% |
| Washer | 99.9% | 99.9% | 99.5% |
| Locating Pin | 99.8% | 99.5% | 99.5% |

### Processing Speed
- **6ms per image** on GPU (NVIDIA GeForce RTX 4060)
- Can process **166 images per second**
- Processed 2,000 test images in just **90 seconds**

---

## 🧠 How It Works (For Non-Coders)

### Step 1: Training (Teaching the AI)
```
📸 Input: 10,000 training images
         ↓
🔍 AI Learning: Model learns what nuts, bolts, washers look like
         ↓
💾 Output: Trained AI model (best.pt file)
```

The AI "learns" by:
1. Looking at thousands of example images
2. Being told what objects are in each image
3. Adjusting its internal "understanding" to recognize patterns
4. Practicing until it gets really good at identifying objects

### Step 2: Inference (Using the AI)
```
📸 Input: New test image
         ↓
🤖 AI Analysis: Model detects objects and locations
         ↓
🔢 Counting: Counts objects per category
         ↓
📊 Output: bolt=2, nut=1, washer=3, locatingpin=1
```

### Real-World Analogy
Think of training an AI like teaching a child to identify fruits:
1. **Training**: Show them 100 pictures of apples, oranges, bananas
2. **Learning**: They learn the shapes, colors, sizes of each fruit
3. **Testing**: Show them a new picture with mixed fruits
4. **Result**: They can now say "I see 3 apples, 2 oranges, 1 banana!"

---

## 📁 Project Structure

```
NUT BOLT/
│
├── 📂 train_images/          # 10,000 training images
│   └── train/
│
├── 📂 test_images/           # 2,000 test images for predictions
│   └── test/
│
├── 📂 yolo_dataset/          # Processed dataset in YOLO format
│   ├── data.yaml             # Dataset configuration
│   ├── images/train/         # Training images
│   └── labels/train/         # Annotation files (object locations)
│
├── 📂 yolo_runs/             # Training results
│   └── nut_bolt_detect/
│       └── weights/
│           ├── best.pt       # 🏆 Best trained model (99.5% accuracy)
│           └── last.pt       # Last checkpoint
│
├── 📄 train_labels.csv       # Training data: image → object counts
├── 📄 train_bboxes.csv       # Bounding box coordinates for each object
├── 📄 sample_submission.csv  # 🎯 Final predictions (2,000 images)
│
├── 🐍 Python Scripts:
│   ├── preprocess_data.py         # Analyzes and prepares data
│   ├── prepare_yolo_dataset.py    # Converts data to YOLO format
│   ├── train_yolo.py              # 🚀 Trains the AI model
│   ├── infer_yolo.py              # 🔍 Makes predictions
│   ├── train.py                   # Alternative: Custom CNN training
│   ├── infer.py                   # Alternative: Custom CNN inference
│   └── dataset.py, model.py       # Helper modules
│
└── 📚 Documentation:
    ├── README.md              # This file
    ├── YOLO_GUIDE.md          # Detailed YOLO usage guide
    ├── EXECUTION_GUIDE.md     # Step-by-step execution
    └── requirements_yolo.txt  # Required software packages
```

---

## 🛠️ Installation & Setup

### Prerequisites
- **Computer**: Windows, Mac, or Linux
- **Python**: Version 3.7 or higher
- **GPU (Optional)**: NVIDIA GPU for faster training (not required, CPU works too)

### Step-by-Step Installation

#### 1️⃣ Clone or Download the Project
```bash
git clone https://github.com/yourusername/nut-bolt-detection.git
cd nut-bolt-detection
```

#### 2️⃣ Create a Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac/Linux
python3 -m venv venv
source venv/bin/activate
```

#### 3️⃣ Install Required Packages
```bash
pip install -r requirements_yolo.txt
```

**What gets installed:**
- `ultralytics` - YOLOv8 framework
- `torch` - PyTorch deep learning library
- `opencv-python` - Image processing
- `pandas` - Data handling
- `numpy` - Numerical computations

---

## 📖 Usage Guide

### For First-Time Users

#### Option A: Use Pre-trained Model (Quick Start)
If you already have the trained model (`yolo_runs/nut_bolt_detect/weights/best.pt`):

```bash
python infer_yolo.py
```

This will:
- Load the trained AI model
- Process all 2,000 test images
- Generate predictions in `sample_submission.csv`
- Takes ~90 seconds on GPU

#### Option B: Train Your Own Model (Complete Pipeline)

**Step 1: Prepare the Dataset**
```bash
python prepare_yolo_dataset.py
```
What it does: Converts raw data into YOLO-compatible format

**Step 2: Train the Model**
```bash
python train_yolo.py
```
What it does:
- Trains AI model on 10,000 images
- Saves best model automatically
- Duration: ~30-45 minutes (30 epochs on GPU)
- You'll see progress like: `Epoch 1/30: 100%|██████| Loss: 0.234`

**Step 3: Generate Predictions**
```bash
python infer_yolo.py
```
What it does: Uses trained model to count objects in test images

---

## 🔧 Technical Details

### Model Architecture: YOLOv8 Nano

**YOLOv8n** is a lightweight yet powerful object detection model:

```
Input Image (640×640 pixels)
         ↓
[Convolutional Layers] - Extract visual features
         ↓
[Feature Pyramid Network] - Detect objects at multiple scales
         ↓
[Detection Head] - Predict bounding boxes & classes
         ↓
Output: Bounding boxes + Class labels + Confidence scores
```

**Model Specifications:**
- **Parameters**: 3,011,628 (3M parameters)
- **Architecture Layers**: 129 layers
- **Input Size**: 640×640 pixels (images are resized automatically)
- **Output**: Bounding boxes (x, y, width, height) + Class ID (0-3) + Confidence

**Training Configuration:**
```python
Epochs: 30
Batch Size: 16 images at once
Learning Rate: 0.01 (initial) → 0.0001 (final)
Optimizer: Adam with momentum
Device: CUDA GPU (automatic fallback to CPU)
Data Augmentation:
  - Horizontal flip (50% probability)
  - HSV color jittering
  - Scaling (±50%)
  - Translation (±10%)
  - Mosaic augmentation (combines 4 images)
```

### Loss Functions

**Box Loss**: Measures how accurately bounding boxes are predicted
**Class Loss**: Measures how well the model classifies objects
**DFL Loss**: Distribution Focal Loss for precise localization

### Data Preparation

**Dataset Statistics:**
- Training Images: 10,000
- Test Images: 2,000
- Total Object Instances: 24,982
  - Bolts: 6,229
  - Nuts: 6,134
  - Washers: 6,434
  - Locating Pins: 6,185

**Data Split:**
- 80% Training (8,000 images)
- 20% Validation (2,000 images)

---

## 📊 Model Performance

### Confusion Matrix Insights

The model rarely confuses different object types:
- Bolt vs Nut confusion: <0.1%
- Washer vs Locating Pin confusion: <0.2%

### Prediction Statistics (Test Set)

| Object | Total Detections | Average per Image | Max in Single Image |
|--------|-----------------|-------------------|---------------------|
| Bolt | 1,163 | 0.58 | 4 |
| Locating Pin | 1,267 | 0.63 | 3 |
| Nut | 1,248 | 0.62 | 4 |
| Washer | 1,228 | 0.61 | 3 |

### Error Analysis

**Strengths:**
- Excellent at detecting well-separated objects
- Robust to lighting variations
- Handles partial occlusions well

**Potential Improvements:**
- Very small objects (<10 pixels) may be missed
- Heavily overlapped objects occasionally undercounted
- Extreme angles may reduce accuracy slightly

---

## 🚀 Future Improvements

### Potential Enhancements

1. **Model Upgrades**
   - Try YOLOv8 Medium/Large for better accuracy (slower but more precise)
   - Ensemble multiple models for robust predictions
   - Add Test-Time Augmentation (TTA) for inference

2. **Data Improvements**
   - Collect more training data with edge cases
   - Add synthetic data generation
   - Include more varied backgrounds and lighting

3. **Feature Additions**
   - Web interface for easy image upload
   - Real-time video processing
   - Mobile app deployment
   - Export results to Excel/PDF reports

4. **Performance Optimization**
   - Model quantization for faster inference
   - Edge deployment (Raspberry Pi, mobile devices)
   - Batch processing for thousands of images

---

## 📞 Support & Contact

If you have questions or need help:
1. Check [YOLO_GUIDE.md](YOLO_GUIDE.md) for detailed YOLO instructions
2. Check [EXECUTION_GUIDE.md](EXECUTION_GUIDE.md) for step-by-step walkthrough
3. Open an issue on GitHub
4. Contact: [Your Email/Contact]

---

## 🙏 Acknowledgments

- **Ultralytics**: For the amazing YOLOv8 framework
- **PyTorch**: For the deep learning infrastructure
- **OpenCV**: For image processing capabilities

---

## 📝 License

This project is licensed under the MIT License - feel free to use it for learning, research, or commercial purposes.

---

<div align="center">

**Made with ❤️ using AI and Computer Vision**

⭐ Star this repo if you found it helpful!

</div>
