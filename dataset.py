import torch
import cv2
import pandas as pd
from torch.utils.data import Dataset
import os

IMG_SIZE = 224  # Smaller = faster training

class PartsDataset(Dataset):
    def __init__(self, img_dir, labels_csv):
        self.img_dir = img_dir
        self.df = pd.read_csv(labels_csv)
        
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row['image_name']
        img_path = os.path.join(self.img_dir, 'train', img_name)

        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Could not read image: {img_path}")
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1)

        # Direct counting target
        counts = torch.tensor([
            row['bolt'],
            row['locatingpin'],
            row['nut'],
            row['washer']
        ], dtype=torch.float32)

        return img, counts
