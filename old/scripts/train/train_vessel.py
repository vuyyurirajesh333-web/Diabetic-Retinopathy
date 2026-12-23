
from pathlib import Path
import sys

# scripts/<category>/<file>.py -> repo root is parents[2]
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root
PROJECT_ROOT = setup_project_root()

import os
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from sklearn.model_selection import train_test_split

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Paths
base_dir = Path("data/raw/drive/DRIVE")
train_img_dir = base_dir / "training" / "images"
train_mask_dir = base_dir / "training" / "mask"   # <-- adjust if needed
test_img_dir = base_dir / "test" / "images"
test_mask_dir = base_dir / "test" / "mask"

IMG_SIZE = (256, 256)
BATCH_SIZE = 8
EPOCHS = 20

# Dataset
class DriveDataset(Dataset):
    def __init__(self, img_paths, mask_paths):
        self.img_paths = img_paths
        self.mask_paths = mask_paths

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        # Load image (convert to RGB)
        img = cv2.imread(str(self.img_paths[idx]), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, IMG_SIZE)

        # Load mask (grayscale, binary)
        mask = cv2.imread(str(self.mask_paths[idx]), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, IMG_SIZE)
        mask = (mask > 0).astype(np.float32)  # binary 0/1

        # Convert to tensors
        img = torch.from_numpy(img.transpose(2,0,1)).float() / 255.0
        mask = torch.from_numpy(mask).unsqueeze(0).float()
        return img, mask

# Gather files
img_files = sorted(train_img_dir.glob("*.tif"))
mask_files = sorted(train_mask_dir.glob("*.gif"))   # or "*.png" if masks are png

# If mask files are not .gif, change the extension accordingly
if len(mask_files) == 0:
    mask_files = sorted(train_mask_dir.glob("*.png"))
if len(mask_files) == 0:
    mask_files = sorted(train_mask_dir.glob("*.tif"))

print(f"Found {len(img_files)} images and {len(mask_files)} masks")
assert len(img_files) == len(mask_files), "Mismatch between images and masks"

# Split train/val
train_imgs, val_imgs, train_masks, val_masks = train_test_split(
    img_files, mask_files, test_size=0.2, random_state=42
)

train_dataset = DriveDataset(train_imgs, train_masks)
val_dataset = DriveDataset(val_imgs, val_masks)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# Model
model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=1,
    activation=None
)
model = model.to(device)

# Loss
bce_loss = nn.BCEWithLogitsLoss()

def dice_loss(pred, target, smooth=1.0):
    pred = torch.sigmoid(pred)
    intersection = (pred * target).sum(dim=(2,3))
    union = pred.sum(dim=(2,3)) + target.sum(dim=(2,3))
    dice = (2. * intersection + smooth) / (union + smooth)
    return 1 - dice.mean()

def combined_loss(pred, target):
    return bce_loss(pred, target) + dice_loss(pred, target)

optimizer = optim.Adam(model.parameters(), lr=1e-4)

# Training
best_val_loss = float('inf')
os.makedirs("models", exist_ok=True)

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    for images, masks in train_loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = combined_loss(outputs, masks)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for images, masks in val_loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            loss = combined_loss(outputs, masks)
            val_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "models/vessel_unet.pth")
        print("Model saved.")

print("Training complete. Best model saved as models/vessel_unet.pth")