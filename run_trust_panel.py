import sys
from src.explainability.trust_panel import generate_trust_panel

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python run_trust_panel.py <path_to_image>")
        sys.exit(1)
    panel = generate_trust_panel(sys.argv[1])
    print(panel)