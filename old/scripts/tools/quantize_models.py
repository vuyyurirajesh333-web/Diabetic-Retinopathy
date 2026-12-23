
from pathlib import Path
import sys

# scripts/<category>/<file>.py -> repo root is parents[2]
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root
PROJECT_ROOT = setup_project_root()

import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

model_path = "models/grading_fusion.onnx"
quantized_path = "models/grading_fusion_int8.onnx"

quantize_dynamic(
    model_input=model_path,
    model_output=quantized_path,
    weight_type=QuantType.QInt8
)
print("Quantized model saved to", quantized_path)