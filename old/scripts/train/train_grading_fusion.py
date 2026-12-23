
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
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Paths
img_dir = "data/raw/aptos"
clinical_csv = "data/processed/aptos/clinical_features.csv"

# Load clinical features and merge with image labels
clinical_df = pd.read_csv(clinical_csv)
# Drop 'diagnosis' column from clinical_df if it exists (we take it from labels_df)
if 'diagnosis' in clinical_df.columns:
    clinical_df = clinical_df.drop(columns=['diagnosis'])

labels_df = pd.read_csv(os.path.join(img_dir, "train.csv"))
merged = pd.merge(labels_df[["id_code", "diagnosis"]], clinical_df, on="id_code")
print(f"Total merged samples: {len(merged)}")

# Dataset class
class FusionDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df
        self.img_dir = img_dir
        self.transform = transform

        # Clinical feature columns
        self.clinical_cols = ["ma_count", "he_count", "ex_count", "nv_count",
                              "total_lesions", "lesion_density", "vessel_density", "disc_diameter"]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["id_code"] + ".png")
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        clinical = torch.tensor(row[self.clinical_cols].values.astype(np.float32), dtype=torch.float32)
        label = torch.tensor(row["diagnosis"], dtype=torch.long)
        return image, clinical, label

# Transforms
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

# Split
train_df, val_df = train_test_split(merged, test_size=0.2, random_state=42, stratify=merged["diagnosis"])

train_dataset = FusionDataset(train_df, img_dir, transform=train_transform)
val_dataset = FusionDataset(val_df, img_dir, transform=val_transform)

batch_size = 16
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

# Fusion model: ResNet18 backbone + MLP for clinical features
class EvidenceAwareFusion(nn.Module):
    def __init__(self, num_clinical_features, num_classes=5):
        super().__init__()
        # CNN backbone (pretrained)
        self.cnn = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        num_cnn_features = self.cnn.fc.in_features
        self.cnn.fc = nn.Identity()  # remove final layer

        # Clinical MLP
        self.clinical_mlp = nn.Sequential(
            nn.Linear(num_clinical_features, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU()
        )

        # Fusion head
        self.fusion_head = nn.Sequential(
            nn.Linear(num_cnn_features + 32, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, image, clinical):
        cnn_features = self.cnn(image)  # shape (batch, num_cnn_features)
        clinical_features = self.clinical_mlp(clinical)  # shape (batch, 32)
        combined = torch.cat([cnn_features, clinical_features], dim=1)
        output = self.fusion_head(combined)
        return output

num_clinical = len(train_dataset.clinical_cols)
model = EvidenceAwareFusion(num_clinical).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

best_val_loss = float('inf')
epochs = 10
os.makedirs("models", exist_ok=True)

for epoch in range(epochs):
    model.train()
    train_loss = 0.0
    for images, clinical, labels in train_loader:
        images, clinical, labels = images.to(device), clinical.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images, clinical)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    model.eval()
    val_loss = 0.0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, clinical, labels in val_loader:
            images, clinical, labels = images.to(device), clinical.to(device), labels.to(device)
            outputs = model(images, clinical)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_acc = accuracy_score(all_labels, all_preds)
    print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f} | Val Acc: {val_acc:.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "models/grading_fusion.pth")
        print("Model saved.")

print("Training complete. Best model saved as models/grading_fusion.pth")