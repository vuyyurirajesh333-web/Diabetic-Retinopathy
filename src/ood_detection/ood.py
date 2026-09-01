import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent))
from src.grading.evidence_aware import EvidenceAwareFusion, CLINICAL_COLS

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load OOD stats if available
OOD_STATS_PATH = 'models/ood_stats.npz'
try:
    stats = np.load(OOD_STATS_PATH)
    MEAN = stats['mean']
    INV_COV = stats['inv_cov']
    OOD_AVAILABLE = True
    print("OOD stats loaded.")
except Exception as e:
    OOD_AVAILABLE = False
    MEAN = None
    INV_COV = None
    print(f"OOD stats not loaded: {e}")

# Load grading model for feature extraction
try:
    MODEL = EvidenceAwareFusion(len(CLINICAL_COLS)).to(DEVICE)
    MODEL.load_state_dict(torch.load('models/grading_fusion.pth', map_location=DEVICE))
    MODEL.eval()
    MODEL_AVAILABLE = True
except Exception as e:
    MODEL_AVAILABLE = False
    print(f"Grading model not loaded for OOD: {e}")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def compute_ood_score(img_bgr):
    """
    Compute OOD score using Mahalanobis distance on CNN features.
    Returns a score in [0,1], higher means more OOD.
    """
    if not (OOD_AVAILABLE and MODEL_AVAILABLE):
        # Fallback: use simple intensity heuristic (old placeholder)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        return min(1.0, np.abs(np.mean(gray) - 100) / 100.0)

    # Preprocess image
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    img_tensor = transform(pil_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        features = MODEL.cnn(img_tensor).squeeze().cpu().numpy()

    # Mahalanobis distance
    diff = features - MEAN
    mahal = np.sqrt(np.dot(np.dot(diff.T, INV_COV), diff))
    # Convert to score: use a logistic function to map to [0,1]
    score = 1.0 / (1.0 + np.exp(-mahal))
    return float(score)

def ood_level(score):
    if score < 0.3:
        return "LOW"
    elif score < 0.7:
        return "MEDIUM"
    else:
        return "HIGH"