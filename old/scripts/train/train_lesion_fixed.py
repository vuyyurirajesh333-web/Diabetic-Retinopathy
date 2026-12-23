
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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

IMG_SIZE = (256, 256)
BATCH_SIZE = 8
EPOCHS = 20
LEARNING_RATE = 1e-4

class LesionDataset(Dataset):
    def __init__(self, img_paths, mask_paths):
        self.img_paths = img_paths
        self.mask_paths = mask_paths

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = cv2.imread(str(self.img_paths[idx]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, IMG_SIZE)

        mask = cv2.imread(str(self.mask_paths[idx]), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            mask = np.zeros((2848, 4288), dtype=np.uint8)  # fallback zero mask
        mask = cv2.resize(mask, IMG_SIZE)
        mask = (mask > 0).astype(np.float32)

        img = torch.from_numpy(img.transpose(2,0,1)).float() / 255.0
        mask = torch.from_numpy(mask).unsqueeze(0).float()
        return img, mask

def get_matched_pairs(img_dir, mask_dir, mask_suffix):
    """Match images and masks by base number (e.g., '01')."""
    img_files = sorted(img_dir.glob("*.jpg"))
    pairs = []
    for img_path in img_files:
        base = img_path.stem.split('_')[-1]  # e.g., '01'
        mask_path = mask_dir / f"IDRiD_{base}_{mask_suffix}.tif"
        if mask_path.exists():
            pairs.append((img_path, mask_path))
        else:
            # Create a zero mask path? We'll use a placeholder None
            pairs.append((img_path, None))
    return pairs

def train_lesion_model(lesion_name, img_dir, mask_dir, mask_suffix):
    print(f"\n--- Training {lesion_name} model ---")
    pairs = get_matched_pairs(img_dir, mask_dir, mask_suffix)
    img_files = [p[0] for p in pairs]
    mask_paths = [p[1] if p[1] is not None else None for p in pairs]
    print(f"Matched pairs: {len(pairs)}")

    train_imgs, val_imgs, train_masks, val_masks = train_test_split(
        img_files, mask_paths, test_size=0.2, random_state=42
    )

    train_dataset = LesionDataset(train_imgs, train_masks)
    val_dataset = LesionDataset(val_imgs, val_masks)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
        activation=None
    )
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    def dice_loss(pred, target, smooth=1.0):
        pred = torch.sigmoid(pred)
        intersection = (pred * target).sum(dim=(2,3))
        union = pred.sum(dim=(2,3)) + target.sum(dim=(2,3))
        dice = (2. * intersection + smooth) / (union + smooth)
        return 1 - dice.mean()
    def combined_loss(pred, target):
        return criterion(pred, target) + dice_loss(pred, target)

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_val_loss = float('inf')
    os.makedirs("models", exist_ok=True)

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)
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
                images = images.to(device)
                masks = masks.to(device)
                outputs = model(images)
                loss = combined_loss(outputs, masks)
                val_loss += loss.item()

        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f"models/{lesion_name}_unet.pth")
            print("Model saved.")

    print(f"Training for {lesion_name} complete. Best model saved as models/{lesion_name}_unet.pth")

if __name__ == "__main__":
    img_dir = Path("data/raw/idrid/images_seg")
    train_lesion_model("he", img_dir, Path("data/raw/idrid/lesion_masks/haemorrhages"), "HE")
    train_lesion_model("ex", img_dir, Path("data/raw/idrid/lesion_masks/exudates_merged"), "EX")