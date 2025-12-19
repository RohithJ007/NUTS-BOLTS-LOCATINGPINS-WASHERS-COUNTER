import torch
from torch.utils.data import DataLoader
from dataset import PartsDataset
from model import CountingCNN
from tqdm import tqdm

BATCH_SIZE = 32
EPOCHS = 5
LR = 5e-4  # Lower learning rate for better convergence

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Create dataset and dataloader
dataset = PartsDataset("train_images", "train_labels.csv")
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

print(f"Training on {len(dataset)} images")

# Initialize model
model = CountingCNN(num_classes=4).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

# Use Smooth L1 Loss (Huber loss) - more robust than MSE
criterion = torch.nn.SmoothL1Loss()

best_loss = float('inf')

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    
    progress_bar = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
    
    for imgs, counts in progress_bar:
        imgs, counts = imgs.to(device), counts.to(device)

        # Forward pass
        preds = model(imgs)
        
        # Use Smooth L1 Loss
        loss = criterion(preds, counts)
        
        # Add per-class accuracy tracking
        with torch.no_grad():
            class_errors = torch.abs(preds - counts).mean(dim=0)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'bolt_err': f'{class_errors[0]:.2f}',
            'nut_err': f'{class_errors[2]:.2f}'
        })

    avg_loss = total_loss / len(loader)
    scheduler.step(avg_loss)
    
    print(f"Epoch {epoch+1}/{EPOCHS} | Avg Loss: {avg_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
    
    # Save best model
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), "best_model.pth")
        print(f"✅ Best model saved with loss: {best_loss:.4f}")

# Save final model
torch.save(model.state_dict(), "final_model.pth")
print("\n✅ Training completed!")
print(f"Best loss: {best_loss:.4f}")
print("Models saved as 'best_model.pth' and 'final_model.pth'")
