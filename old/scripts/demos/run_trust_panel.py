
from pathlib import Path
import sys

# scripts/<category>/<file>.py -> repo root is parents[2]
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root
PROJECT_ROOT = setup_project_root()

from src.explainability.trust_panel import generate_trust_panel

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/demos/run_trust_panel.py <path_to_image>")
        sys.exit(1)
    panel = generate_trust_panel(sys.argv[1])
    print(panel)