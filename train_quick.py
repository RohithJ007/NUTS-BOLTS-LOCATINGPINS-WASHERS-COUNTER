import torch
from torch.utils.data import DataLoader
from dataset import PartsDataset
from model import CountingCNN
from tqdm import tqdm

# Quick training for testing - fewer epochs
BATCH_SIZE = 32  # Larger batch for faster training
EPOCHS = 10      # Reduced epochs for quick testing
LR = 1e-3

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Create dataset and dataloader
dataset = PartsDataset("train_images", "train_labels.csv")
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

print(f"Training on {len(dataset)} images")
print(f"Total batches: {len(loader)}")

# Initialize model
model = CountingCNN(num_classes=4).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# Use MSE loss for counting regression
criterion = torch.nn.MSELoss()

best_loss = float('inf')

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    
    progress_bar = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
    
    for imgs, counts in progress_bar:
        imgs, counts = imgs.to(device), counts.to(device)

        # Forward pass
        preds = model(imgs)
        loss = criterion(preds, counts)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss = total_loss / len(loader)
    
    print(f"Epoch {epoch+1}/{EPOCHS} | Avg Loss: {avg_loss:.4f}")
    
    # Save best model
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), "best_model.pth")
        print(f"✅ Best model saved with loss: {best_loss:.4f}")

# Save final model
torch.save(model.state_dict(), "final_model.pth")
print("\n✅ Quick training completed!")
print(f"Best loss: {best_loss:.4f}")
print("Models saved as 'best_model.pth' and 'final_model.pth'")
