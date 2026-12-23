
from pathlib import Path
import sys

# scripts/<category>/<file>.py -> repo root is parents[2]
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root
PROJECT_ROOT = setup_project_root()

import torch

from src.grading.evidence_aware import EvidenceAwareFusion, CLINICAL_COLS

device = torch.device("cpu")  # export to CPU for compatibility

# Load grading fusion model
model = EvidenceAwareFusion(len(CLINICAL_COLS))
model.load_state_dict(torch.load('models/grading_fusion.pth', map_location=device))
model.eval()

# Create dummy inputs matching model inputs
batch_size = 1
dummy_image = torch.randn(batch_size, 3, 224, 224)          # image tensor
dummy_clinical = torch.randn(batch_size, len(CLINICAL_COLS)) # clinical features

# Export to ONNX
torch.onnx.export(
    model,
    (dummy_image, dummy_clinical),
    "models/grading_fusion.onnx",
    export_params=True,
    opset_version=12,
    input_names=['image', 'clinical'],
    output_names=['logits'],
    dynamic_axes={'image': {0: 'batch_size'}, 'clinical': {0: 'batch_size'}}
)
print("Grading fusion exported to ONNX.")