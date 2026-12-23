"""
WARNING: This script creates RANDOM grades for demo wiring only.
Do NOT use the resulting grades.csv for clinical accuracy claims.
Prefer adjudicated Messidor / Messidor-2 labels from official sources.
"""

from pathlib import Path
import sys

# scripts/<category>/<file>.py -> repo root is parents[2]
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root
PROJECT_ROOT = setup_project_root()

import pandas as pd
import random

img_dir = Path("data/raw/messidor")
img_files = sorted(img_dir.glob("*.png"))[:20]
random.seed(42)
data = [{"image": f.name, "grade": random.randint(0, 4)} for f in img_files]
df = pd.DataFrame(data)
out = img_dir / "grades.csv"
df.to_csv(out, index=False)
print("Created", out, "with", len(df), "RANDOM demo labels — not for clinical evaluation.")
