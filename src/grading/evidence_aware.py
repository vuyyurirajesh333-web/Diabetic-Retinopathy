import numpy as np
import cv2

# Try to import torch for CNN features; if not available, use random features
try:
    import torch
    import torch.nn as nn
    import torchvision.models as models
    import torchvision.transforms as transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from src.lesions.lesion_analysis import analyze_lesions
from src.segmentation.vessel_segmentation import segment_vessels
from src.segmentation.optic_disc import locate_optic_disc


def extract_cnn_features(img_bgr, target_size=(224, 224)):
    """
    Extract deep features from a pretrained ResNet18 (or random if torch not available).
    Returns a numpy array of shape (512,).
    """
    if TORCH_AVAILABLE:
        # Load pretrained ResNet18 (without final classification layer)
        resnet = models.resnet18(pretrained=True)
        modules = list(resnet.children())[:-1]  # remove last fc layer
        model = nn.Sequential(*modules)
        model.eval()

        # Preprocess image
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, target_size)
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        img_tensor = transform(img_resized).unsqueeze(0)

        with torch.no_grad():
            features = model(img_tensor).squeeze().numpy()
        return features.flatten()
    else:
        # Fallback: random feature vector (for testing only)
        return np.random.rand(512).astype(np.float32)


def extract_clinical_features(img_bgr):
    """
    Extract structured clinical features from lesion detection and vessel analysis.
    Returns a numpy array of clinical features.
    """
    # Lesion analysis
    lesion_result = analyze_lesions(img_bgr)
    ma_count = lesion_result.microaneurysms.total
    he_count = lesion_result.hemorrhages.total
    ex_count = lesion_result.exudates.total
    nv_count = lesion_result.neovascularization.total
    density = lesion_result.density_per_million
    total_lesions = lesion_result.total_lesions

    # Vessel density (percentage of retinal area covered by vessels)
    vessel_mask = segment_vessels(img_bgr)
    vessel_density = np.sum(vessel_mask > 0) / vessel_mask.size

    # Optional: lesion distribution per region (using anatomical regions)
    # We'll compute simple histogram of lesion locations later; for now just counts.

    # Compose feature vector
    clinical_features = np.array([
        ma_count,
        he_count,
        ex_count,
        nv_count,
        density,
        total_lesions,
        vessel_density
    ], dtype=np.float32)

    return clinical_features


class EvidenceAwareGradingModel:
    """
    Simple fusion model: concatenate CNN features and clinical features,
    then pass through a small MLP to output grade probabilities.
    This is a placeholder; weights are randomly initialised.
    """
    def __init__(self):
        self.cnn_dim = 512
        self.clinical_dim = 7
        input_dim = self.cnn_dim + self.clinical_dim
        # For now, use a simple logistic regression (random weights)
        # In real training, these would be learned.
        self.weights = np.random.randn(input_dim, 5) * 0.01
        self.bias = np.zeros(5)

    def predict(self, cnn_features, clinical_features):
        combined = np.concatenate([cnn_features, clinical_features])
        logits = np.dot(combined, self.weights) + self.bias
        probs = self._softmax(logits)
        grade = int(np.argmax(probs))
        return grade, probs

    @staticmethod
    def _softmax(x):
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum()


def grade_with_evidence(img_bgr):
    """
    Full evidence-aware grading:
    1. Extract CNN features
    2. Extract clinical features
    3. Fusion and grading
    Returns a dictionary with grade and probabilities.
    """
    # 1. CNN features
    cnn_feat = extract_cnn_features(img_bgr)

    # 2. Clinical features
    clinical_feat = extract_clinical_features(img_bgr)

    # 3. Fusion model
    model = EvidenceAwareGradingModel()
    grade, probs = model.predict(cnn_feat, clinical_feat)

    grade_names = {
        0: "No DR",
        1: "Mild NPDR",
        2: "Moderate NPDR",
        3: "Severe NPDR",
        4: "Proliferative DR"
    }

    return {
        "grade": grade,
        "grade_name": grade_names[grade],
        "probabilities": probs,
        "cnn_features_shape": cnn_feat.shape,
        "clinical_features": {
            "microaneurysms": int(clinical_feat[0]),
            "hemorrhages": int(clinical_feat[1]),
            "exudates": int(clinical_feat[2]),
            "neovascularization": int(clinical_feat[3]),
            "density_per_million": float(clinical_feat[4]),
            "total_lesions": int(clinical_feat[5]),
            "vessel_density": float(clinical_feat[6])
        }
    }