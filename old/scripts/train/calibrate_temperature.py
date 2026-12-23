
from pathlib import Path
import sys

# scripts/<category>/<file>.py -> repo root is parents[2]
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root
PROJECT_ROOT = setup_project_root()

import torch
import cv2
import torch.nn as nn
import numpy as np
import pandas as pd
from torchvision import transforms
from PIL import Image

from src.grading.evidence_aware import EvidenceAwareFusion, extract_clinical_features
from src.quality.utils import load_image, resize_image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
clinical_cols = ["ma_count", "he_count", "ex_count", "nv_count",
                 "total_lesions", "lesion_density", "vessel_density", "disc_diameter"]
model = EvidenceAwareFusion(len(clinical_cols)).to(device)
model.load_state_dict(torch.load('models/grading_fusion.pth', map_location=device))
model.eval()

# Load validation set
val_df = pd.read_csv('data/processed/aptos/validation.csv')
img_dir = 'data/raw/aptos'

# Transform for images
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

logits_list = []
labels_list = []

with torch.no_grad():
    for idx, row in val_df.iterrows():
        img_path = f"{img_dir}/{row['id_code']}.png"
        img_bgr = load_image(img_path)
        img_bgr = resize_image(img_bgr, max_width=512)
        # Preprocess image
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        img_tensor = transform(pil_img).unsqueeze(0).to(device)
        # Clinical features
        clinical_feats = extract_clinical_features(img_bgr)
        clinical_tensor = torch.from_numpy(clinical_feats).unsqueeze(0).to(device)
        logits = model(img_tensor, clinical_tensor)
        logits_list.append(logits.cpu().numpy().squeeze())
        labels_list.append(row['diagnosis'])

logits = np.array(logits_list)
labels = np.array(labels_list)

# Optimize temperature
import torch.optim as optim
logits_tensor = torch.tensor(logits, dtype=torch.float32).to(device)
labels_tensor = torch.tensor(labels, dtype=torch.long).to(device)

temperature = torch.tensor(1.0, requires_grad=True, device=device)
optimizer = optim.LBFGS([temperature], lr=0.01, max_iter=50)

def eval_loss():
    optimizer.zero_grad()
    scaled_logits = logits_tensor / temperature
    loss = nn.CrossEntropyLoss()(scaled_logits, labels_tensor)
    loss.backward()
    return loss

optimizer.step(eval_loss)
optimal_temp = temperature.item()
print(f"Optimal temperature: {optimal_temp:.4f}")

# Save temperature
with open('models/temperature.txt', 'w') as f:
    f.write(str(optimal_temp))