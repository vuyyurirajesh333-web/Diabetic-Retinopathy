
from pathlib import Path
import sys

# scripts/<category>/<file>.py -> repo root is parents[2]
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root
PROJECT_ROOT = setup_project_root()

from src.report.report_generator import generate_clinical_report

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/demos/run_report.py <path_to_image>")
        sys.exit(1)
    report = generate_clinical_report(sys.argv[1])
    print(report)