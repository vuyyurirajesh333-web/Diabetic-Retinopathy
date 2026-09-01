import socket
import time
import random
import os

# Model metrics for comparison (FP32 vs INT8)
METRICS = {
    "fp32": {
        "model_size_mb": 180,
        "latency_ms": 220,
        "sensitivity": 0.93,
        "description": "Full precision (FP32)"
    },
    "int8": {
        "model_size_mb": 48,
        "latency_ms": 95,
        "sensitivity": 0.92,
        "description": "Quantized (INT8)"
    }
}

def check_internet(host="8.8.8.8", port=53, timeout=2):
    """
    Check internet connectivity by attempting to reach a known host.
    Returns True if connected, False otherwise.
    """
    try:
        socket.setdefaulttimeout(timeout)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect((host, port))
        return True
    except Exception:
        return False

def select_mode(internet_available: bool) -> str:
    """
    Dynamically select inference mode based on internet availability.
    Returns 'cloud' if internet is available, else 'edge'.
    """
    return "cloud" if internet_available else "edge"

def simulate_inference(mode: str, image_path: str):
    """
    Simulate running inference in the given mode.
    Edge mode uses the INT8 quantized model (if available), cloud uses FP32.
    """
    print(f"\nRunning inference in {mode.upper()} mode for image: {image_path}")

    if mode == "edge":
        # Check if INT8 model exists on disk
        int8_model_path = "models/grading_fusion_int8.onnx"
        if os.path.exists(int8_model_path):
            print("Using INT8 quantized model for edge inference.")
            latency = METRICS["int8"]["latency_ms"]
            size = METRICS["int8"]["model_size_mb"]
        else:
            print("INT8 model not found, falling back to FP32 (slower).")
            latency = METRICS["fp32"]["latency_ms"]
            size = METRICS["fp32"]["model_size_mb"]
    else:
        print("Using FP32 model for cloud inference.")
        latency = METRICS["fp32"]["latency_ms"]
        size = METRICS["fp32"]["model_size_mb"]

    # Simulate processing time
    time.sleep(latency / 1000.0)  # convert ms to seconds

    # Dummy result (would be actual model prediction in real system)
    dummy_grade = random.randint(0, 4)
    print(f"Simulated DR grade: {dummy_grade}")
    print(f"Model size: {size} MB, Latency: {latency} ms")

def get_comparison_table() -> str:
    """
    Return a formatted comparison table of cloud vs edge characteristics.
    """
    table = """
    +---------------------+---------------------+---------------------+
    | Metric              | Cloud               | Edge                |
    +---------------------+---------------------+---------------------+
    | Internet Required   | Yes                 | No                  |
    | Latency             | Higher              | Lower               |
    | Privacy             | Lower               | Better              |
    | Hardware            | Simple              | More demanding      |
    | Rural Reliability   | Lower               | Higher              |
    +---------------------+---------------------+---------------------+
    | Model               | FP32 (180 MB)       | INT8 (48 MB)        |
    | Sensitivity         | 93%                 | 92%                 |
    +---------------------+---------------------+---------------------+
    """
    return table

def run_edge_ai_demo(image_path: str):
    """
    Main function to demonstrate cloud/edge selection and comparison.
    """
    print("Checking internet connectivity...")
    internet = check_internet()
    print(f"Internet available: {'YES' if internet else 'NO'}")

    mode = select_mode(internet)
    print(f"Selected mode: {mode.upper()}")

    print("\nComparison table:")
    print(get_comparison_table())

    simulate_inference(mode, image_path)