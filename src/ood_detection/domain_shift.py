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

# Load OOD stats (reuse same mean)
OOD_STATS_PATH = 'models/ood_stats.npz'
try:
    stats = np.load(OOD_STATS_PATH)
    MEAN = stats['mean']
    STATS_AVAILABLE = True
except Exception as e:
    STATS_AVAILABLE = False
    MEAN = None
    print(f"OOD stats not loaded for domain shift: {e}")

# Load model
try:
    MODEL = EvidenceAwareFusion(len(CLINICAL_COLS)).to(DEVICE)
    MODEL.load_state_dict(torch.load('models/grading_fusion.pth', map_location=DEVICE))
    MODEL.eval()
    MODEL_AVAILABLE = True
except Exception as e:
    MODEL_AVAILABLE = False
    print(f"Model not loaded for domain shift: {e}")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def compute_domain_shift_score(img_bgr):
    """
    Compute domain shift score using Euclidean distance to in-distribution feature mean.
    Returns score in [0,1].
    """
    if not (STATS_AVAILABLE and MODEL_AVAILABLE):
        # Fallback: simple image statistics difference
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        return min(1.0, np.abs(np.mean(gray) - 100) / 100.0)

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    img_tensor = transform(pil_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        features = MODEL.cnn(img_tensor).squeeze().cpu().numpy()

    distance = np.linalg.norm(features - MEAN)
    # Normalize by average norm of training features? We can use a fixed scaling.
    # For simplicity, map to [0,1] using exponential
    score = 1.0 - np.exp(-distance)
    return float(score)

def domain_shift_level(score):
    if score < 0.3:
        return "LOW"
    elif score < 0.6:
        return "MEDIUM"
    else:
        return "HIGH"