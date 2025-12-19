import os
import torch
import cv2
import pandas as pd
from model import CountingCNN
from tqdm import tqdm

IMG_SIZE = 224  # Must match training

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load the best model
model = CountingCNN(num_classes=4).to(device)
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.eval()

print("Model loaded successfully!")

# Get test images
test_dir = os.path.join("test_images", "test")
test_images = sorted([f for f in os.listdir(test_dir) if f.endswith('.png')])

print(f"Found {len(test_images)} test images")

rows = []

for img_name in tqdm(test_images, desc="Generating predictions"):
    img_path = os.path.join(test_dir, img_name)
    img = cv2.imread(img_path)
    
    if img is None:
        print(f"Warning: Could not read {img_path}")
        continue
    
    # Preprocess
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        pred = model(img)[0].cpu()
    
    # Round to nearest integer and clip negative values
    counts = torch.clamp(torch.round(pred), min=0).int().tolist()

    rows.append([
        img_name,
        int(counts[0]),  # bolt
        int(counts[1]),  # locatingpin
        int(counts[2]),  # nut
        int(counts[3])   # washer
    ])

# Create submission dataframe
df = pd.DataFrame(rows, columns=["image_name", "bolt", "locatingpin", "nut", "washer"])

# Load sample submission to ensure correct format and order
sample_sub = pd.read_csv("sample_submission.csv")
df = sample_sub[['image_name']].merge(df, on='image_name', how='left')
df.fillna(0, inplace=True)
df[['bolt', 'locatingpin', 'nut', 'washer']] = df[['bolt', 'locatingpin', 'nut', 'washer']].astype(int)

# Save submission
df.to_csv("sample_submission.csv", index=False)

print("\n✅ sample_submission.csv has been updated with predictions!")
print(f"Total predictions: {len(df)}")
print("\nFirst few predictions:")
print(df.head(10))
