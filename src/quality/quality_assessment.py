import cv2
import numpy as np
from dataclasses import dataclass
from .utils import load_image, to_gray, resize_image
from . import focus, illumination, fov, contrast, artifact_detection

# ---------- Model imports ----------
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image

# ---------- Device setup ----------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- Load trained quality model (ResNet18) ----------
try:
    QUALITY_MODEL = models.resnet18(pretrained=False)
    num_ftrs = QUALITY_MODEL.fc.in_features
    QUALITY_MODEL.fc = nn.Linear(num_ftrs, 1)
    QUALITY_MODEL.load_state_dict(torch.load('models/quality_model.pth', map_location=DEVICE))
    QUALITY_MODEL.to(DEVICE)
    QUALITY_MODEL.eval()
    MODEL_AVAILABLE = True
    print("Quality model loaded successfully.")
except Exception as e:
    QUALITY_MODEL = None
    MODEL_AVAILABLE = False
    print(f"Quality model not loaded: {e}")

def compute_quality_score_from_model(img_bgr):
    """
    Use the trained ResNet18 to predict the quality score (0-100).
    """
    if not MODEL_AVAILABLE:
        return 50.0   # fallback if model not loaded

    # Convert BGR to RGB and prepare for model
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    input_tensor = transform(pil_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = QUALITY_MODEL(input_tensor)
        prob = torch.sigmoid(output).item()

    score = prob * 100.0
    return score

@dataclass
class QualityResult:
    focus: float
    illumination: float
    fov: float
    contrast: float
    artifact_level: float
    overall: float
    status: str

def assess_image(image_path: str) -> QualityResult:
    """
    Run full quality assessment on a single image.
    Individual metrics are still computed heuristically for reporting.
    The overall score and status come from the trained CNN.
    """
    img = load_image(image_path)
    img = resize_image(img)          # optional speedup
    gray = to_gray(img)

    # Compute individual heuristic scores (0-100)
    focus_score = focus.compute_focus_score(gray)
    illumination_score = illumination.compute_illumination_score(gray)
    fov_score = fov.compute_fov_score(gray)
    contrast_score = contrast.compute_contrast_score(gray)
    artifact_level = artifact_detection.compute_artifact_level(gray)

    # Use trained model for overall quality
    model_score = compute_quality_score_from_model(img)
    overall = model_score

    # Decision threshold
    ACCEPT_THRESHOLD = 50.0   # adjust if needed
    status = "ACCEPT" if overall >= ACCEPT_THRESHOLD else "REJECT"

    # Round for display
    focus_score = round(focus_score, 1)
    illumination_score = round(illumination_score, 1)
    fov_score = round(fov_score, 1)
    contrast_score = round(contrast_score, 1)
    artifact_level = round(artifact_level, 1)
    overall = round(overall, 1)

    return QualityResult(
        focus=focus_score,
        illumination=illumination_score,
        fov=fov_score,
        contrast=contrast_score,
        artifact_level=artifact_level,
        overall=overall,
        status=status
    )