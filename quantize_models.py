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