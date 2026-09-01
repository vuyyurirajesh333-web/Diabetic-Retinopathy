import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import sys
from pathlib import Path

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.lesions.lesion_analysis import analyze_lesions
from src.segmentation.vessel_segmentation import segment_vessels
from src.segmentation.optic_disc import locate_optic_disc
from src.segmentation.fovea import locate_fovea

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Clinical feature order (must match training)
CLINICAL_COLS = ["ma_count", "he_count", "ex_count", "nv_count",
                 "total_lesions", "lesion_density", "vessel_density", "disc_diameter"]

# Define model architecture (must match training)
class EvidenceAwareFusion(nn.Module):
    def __init__(self, num_clinical_features, num_classes=5):
        super().__init__()
        self.cnn = models.resnet18(weights=None)  # we load weights separately
        num_cnn_features = self.cnn.fc.in_features
        self.cnn.fc = nn.Identity()
        self.clinical_mlp = nn.Sequential(
            nn.Linear(num_clinical_features, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        self.fusion_head = nn.Sequential(
            nn.Linear(num_cnn_features + 32, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, image, clinical):
        cnn_features = self.cnn(image)
        clinical_features = self.clinical_mlp(clinical)
        combined = torch.cat([cnn_features, clinical_features], dim=1)
        return self.fusion_head(combined)

# Load model
try:
    MODEL = EvidenceAwareFusion(len(CLINICAL_COLS))
    MODEL.load_state_dict(torch.load('models/grading_fusion.pth', map_location=DEVICE))
    MODEL.to(DEVICE)
    MODEL.eval()
    MODEL_AVAILABLE = True
    print("Evidence-aware grading model loaded.")
except Exception as e:
    MODEL = None
    MODEL_AVAILABLE = False
    print(f"Grading model not loaded: {e}")

# Image preprocessing
def _preprocess_image(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transform(pil_img).unsqueeze(0).to(DEVICE)

def extract_clinical_features(img_bgr):
    """Compute clinical features from a BGR image."""
    img_small = cv2.resize(img_bgr, (512, 512))
    lesions = analyze_lesions(img_small)
    ma_total = lesions.microaneurysms.total
    he_total = lesions.hemorrhages.total
    ex_total = lesions.exudates.total
    nv_total = lesions.neovascularization.total
    total_lesions = lesions.total_lesions
    density = lesions.density_per_million

    vessel_mask = segment_vessels(img_small)
    vessel_density = np.sum(vessel_mask > 0) / vessel_mask.size

    disc = locate_optic_disc(img_small)
    disc_diameter = 2 * disc[2] / max(img_small.shape[:2]) if disc else 0.0

    feats = np.array([ma_total, he_total, ex_total, nv_total,
                      total_lesions, density, vessel_density, disc_diameter], dtype=np.float32)
    return feats

# Core inference (returns raw logits and clinical features)
def grade_with_evidence_raw(img_bgr):
    """Return grade, probs, logits, clinical_features."""
    if not MODEL_AVAILABLE:
        return None

    img_tensor = _preprocess_image(img_bgr)
    clinical_feats = extract_clinical_features(img_bgr)
    clinical_tensor = torch.from_numpy(clinical_feats).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = MODEL(img_tensor, clinical_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        grade = int(np.argmax(probs))
    return grade, probs, logits.cpu().numpy().squeeze(), clinical_feats

# Backward compatible function
def grade_with_evidence(img_bgr):
    result = grade_with_evidence_raw(img_bgr)
    if result is None:
        return None
    grade, probs, _, _ = result
    return grade, probs

# MC Dropout: enable dropout during inference
def enable_dropout(model):
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()

def grade_with_evidence_mc(img_bgr, num_samples=10):
    """Monte Carlo dropout inference returning array of probabilities."""
    if not MODEL_AVAILABLE:
        return None
    MODEL.eval()  # ensure base is eval, but we'll toggle dropout modules later
    # Enable dropout in specific modules
    def enable_dropout_recursive(module):
        if isinstance(module, nn.Dropout):
            module.train()
    MODEL.apply(enable_dropout_recursive)

    img_tensor = _preprocess_image(img_bgr)
    clinical_feats = extract_clinical_features(img_bgr)
    clinical_tensor = torch.from_numpy(clinical_feats).unsqueeze(0).to(DEVICE)

    probs_list = []
    with torch.no_grad():
        for _ in range(num_samples):
            logits = MODEL(img_tensor, clinical_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            probs_list.append(probs)
    # Restore model to eval for normal inference
    MODEL.eval()
    return np.array(probs_list)