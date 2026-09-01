import os
import sys
from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).parent
sys.path.append(str(PROJECT_ROOT))

from src.quality.quality_assessment import assess_image   # for generating quality labels

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Create models directory if not exists
os.makedirs("models", exist_ok=True)

# ---------------------------
# 1. Generate quality labels (if not already done)
# ---------------------------
quality_csv_path = Path("data/processed/aptos/quality_labels.csv")
if not quality_csv_path.exists():
    print("Generating quality labels using heuristic...")
    raw_dir = Path("data/raw/aptos")
    labels_df = pd.read_csv(raw_dir / "train.csv")
    quality_records = []
    for idx, row in labels_df.iterrows():
        img_path = raw_dir / f"{row['id_code']}.png"
        if img_path.exists():
            try:
                result = assess_image(str(img_path))
                score = result.overall
                label = 1 if score >= 50 else 0
                quality_records.append({"id_code": row["id_code"], "quality_label": label})
            except Exception as e:
                print(f"Error processing {row['id_code']}: {e}")
        else:
            print(f"Image not found: {img_path}")
    quality_df = pd.DataFrame(quality_records)
    quality_df.to_csv(quality_csv_path, index=False)
    print(f"Saved {len(quality_df)} quality labels to {quality_csv_path}")
else:
    print(f"Quality labels already exist: {quality_csv_path}")
    quality_df = pd.read_csv(quality_csv_path)

print(f"Total images with labels: {len(quality_df)}")

# ---------------------------
# 2. Dataset and DataLoader
# ---------------------------
class QualityDataset(Dataset):
    def __init__(self, img_dir, labels_df, transform=None):
        self.img_dir = img_dir
        self.labels_df = labels_df
        self.transform = transform

    def __len__(self):
        return len(self.labels_df)

    def __getitem__(self, idx):
        row = self.labels_df.iloc[idx]
        img_path = self.img_dir / f"{row['id_code']}.png"
        image = Image.open(img_path).convert("RGB")
        label = torch.tensor(row["quality_label"], dtype=torch.float32)
        if self.transform:
            image = self.transform(image)
        return image, label

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

img_dir = Path("data/raw/aptos")
train_df, val_df = train_test_split(quality_df, test_size=0.2, random_state=42, stratify=quality_df["quality_label"])

train_dataset = QualityDataset(img_dir, train_df, transform=train_transform)
val_dataset = QualityDataset(img_dir, val_df, transform=val_transform)

batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

print(f"Train images: {len(train_dataset)}, Val images: {len(val_dataset)}")

# ---------------------------
# 3. Model, loss, optimizer
# ---------------------------
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)  # updated way
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 1)
model = model.to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# ---------------------------
# 4. Training loop
# ---------------------------
num_epochs = 5
best_val_loss = float('inf')

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device).unsqueeze(1)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    # Validation
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device).unsqueeze(1)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            probs = torch.sigmoid(outputs)
            predicted = (probs > 0.5).float()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    val_acc = 100 * correct / total
    print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {running_loss/len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f} | Val Acc: {val_acc:.2f}%")

    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "models/quality_model.pth")
        print("Model saved.")

print("Training complete. Best model saved as models/quality_model.pth")

