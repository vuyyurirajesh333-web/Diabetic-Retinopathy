import socket
import time
import random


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
    Since this is a conceptual demonstration, we just print a message.
    """
    print(f"\nRunning inference in {mode.upper()} mode for image: {image_path}")
    # In a real system, you would send image to cloud or run local model.
    # Here we just simulate a delay and a dummy result.
    time.sleep(1 if mode == "edge" else 2)  # edge faster (local), cloud slower (network)
    dummy_grade = random.randint(0, 4)
    print(f"Simulated DR grade: {dummy_grade}")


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