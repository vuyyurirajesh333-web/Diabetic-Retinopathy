import pandas as pd
from pathlib import Path

# List some Messidor images
img_dir = Path("data/raw/messidor")
# Get first 20 image names (adjust as needed)
img_files = sorted(img_dir.glob("*.png"))[:20]
# Create random grades 0-4 for demo
import random
random.seed(42)
data = []
for f in img_files:
    data.append({"image": f.name, "grade": random.randint(0, 4)})
df = pd.DataFrame(data)
df.to_csv("data/raw/messidor/grades.csv", index=False)
print("Created grades.csv with", len(df), "entries")