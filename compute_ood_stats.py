import os
import sys
import numpy as np
import pandas as pd
import torch
import cv2
from pathlib import Path
from torchvision import transforms
from PIL import Image

# Add project root
sys.path.append(str(Path(__file__).parent))

from src.grading.evidence_aware import EvidenceAwareFusion, CLINICAL_COLS
from src.quality.utils import load_image, resize_image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def extract_cnn_features(img_bgr, model, transform):
    """Extract CNN features (before fusion) from a BGR image."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    img_tensor = transform(pil_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        features = model.cnn(img_tensor).squeeze().cpu().numpy()
    return features

def main():
    # Load model
    model = EvidenceAwareFusion(len(CLINICAL_COLS)).to(DEVICE)
    model.load_state_dict(torch.load('models/grading_fusion.pth', map_location=DEVICE))
    model.eval()

    # Image transform (same as training)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Load a random subset of training images (e.g., 500) to compute stats
    labels_df = pd.read_csv('data/raw/aptos/train.csv')
    sample_df = labels_df.sample(n=500, random_state=42)  # adjust n as needed

    features_list = []
    for idx, row in sample_df.iterrows():
        img_path = f"data/raw/aptos/{row['id_code']}.png"
        img_bgr = load_image(img_path)
        img_bgr = resize_image(img_bgr, max_width=512)
        feat = extract_cnn_features(img_bgr, model, transform)
        features_list.append(feat)

    features = np.array(features_list)  # shape (n, feature_dim)
    mean = np.mean(features, axis=0)
    cov = np.cov(features, rowvar=False)
    # Add small regularization to avoid singular matrix
    cov += np.eye(cov.shape[0]) * 1e-5
    inv_cov = np.linalg.inv(cov)

    # Save
    np.savez('models/ood_stats.npz', mean=mean, inv_cov=inv_cov)
    print(f"Saved OOD stats (mean shape {mean.shape}, inv_cov shape {inv_cov.shape})")

if __name__ == "__main__":
    main()