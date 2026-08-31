import sys
from src.edge.cloud_edge import run_edge_ai_demo

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python run_edge_ai.py <path_to_image>")
        sys.exit(1)

    run_edge_ai_demo(sys.argv[1])