"""Model compression notes — no fabricated latency/accuracy claims."""


def print_comparison_table():
    print("\n" + "=" * 60)
    print("MODEL COMPRESSION")
    print("=" * 60)
    print(
        "Fabricated FP32/INT8 sensitivity and latency figures were removed.\n"
        "An INT8 ONNX export may exist at models/grading_fusion_int8.onnx.\n"
        "Measure size/latency/accuracy on your target device before claiming gains.\n"
        "Status: Compression trade-off metrics — Not available"
    )
    print("=" * 60)


def simulate_quantization(model_path=None):
    print("Quantization simulation disabled. Use quantize_models.py for real ONNX quantization.")


def run_compression_demo():
    print_comparison_table()
