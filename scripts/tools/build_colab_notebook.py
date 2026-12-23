"""Make notebooks/Train_bigger_grader_in_Colab.ipynb from the current project code.

The notebook carries the same training and photo-cropping code as this project, so
a model trained in Colab fits the website without changes. Run this again after changing that code.
"""
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = ["src/__init__.py", "src/core/__init__.py", "src/core/constants.py", "src/core/fundus_preprocess.py", "src/core/grading_ops.py",
         "src/core/image_utils.py", "src/core/model_registry.py", "src/core/runtime_config.py", "src/models/__init__.py", "src/models/packages.py",
         "scripts/train/common.py", "scripts/train/train_grader.py", "scripts/evaluate/calibrate.py", "scripts/evaluate/metrics.py",
         "scripts/data/crop_photos.py", "data/processed/aptos_splits.csv"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip()}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip()}


buffer = io.BytesIO()
with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
    for f in FILES:
        z.write(ROOT / f, f)
packed = base64.b64encode(buffer.getvalue()).decode()

cells = [
    md("""
# Train a bigger grading model in Google Colab

This makes a stronger version of the grading model by adding about 35,000 photos from the EyePACS 2015 set.
At the end you get 3 files. Copy them into the project's `models` folder. No code changes are needed.

**Before you start (you must do these yourself)**

1. Make a free Kaggle account.
2. Open https://www.kaggle.com/competitions/aptos2019-blindness-detection/rules and accept the rules.
3. Open https://www.kaggle.com/c/diabetic-retinopathy-detection/rules, read the rules, and accept them if you agree.
4. On Kaggle, open Settings, then API, and create a token.
5. In Colab, choose **Runtime > Change runtime type > T4 GPU**.

Then run the cells from top to bottom, one at a time. Keep the browser tab open.
It is a long run: expect several hours. The time was not measured, because the full run has not been done yet.
Free Colab can stop early. If that happens, start again from the top.
"""),
    code("""
# 1. Check the GPU and install the model library
import torch, shutil
assert torch.cuda.is_available(), "No GPU. Choose Runtime > Change runtime type > T4 GPU, then run this again."
print(torch.cuda.get_device_name(0), "| free disk GB:", shutil.disk_usage("/").free // 10**9)
!pip -q install timm==1.0.29 kagglehub
"""),
    code(f"""
# 2. Unpack the project's own training code (packed as text so that this notebook is one file)
import base64, io, os, zipfile
PROJECT = os.environ.get("DR_PROJECT", "/content/dr")
os.makedirs(PROJECT + "/models", exist_ok=True)
os.makedirs(PROJECT + "/outputs", exist_ok=True)
CODE = "{packed}"
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall(PROJECT)
print("Files:", sum(len(f) for _, _, f in os.walk(PROJECT)))
"""),
    code("""
# 3. Sign in to Kaggle. Paste your token in the box. Never share the token.
import kagglehub
kagglehub.login()
"""),
    code("""
# 4. Download the photos (about 10 GB and 8 GB)
APTOS = kagglehub.competition_download("aptos2019-blindness-detection")
EYEPACS = kagglehub.dataset_download("tanlikesmath/diabetic-retinopathy-resized")
print(APTOS, EYEPACS)
"""),
    code("""
# 5. Crop every photo the same way the website does
import glob
eyepacs_labels = [f for f in glob.glob(EYEPACS + "/**/trainLabels.csv", recursive=True)][0]
eyepacs_photos = [d for d in glob.glob(EYEPACS + "/resized_train*") if os.path.isdir(d) and "cropped" not in d][0]
!cd {PROJECT} && python scripts/data/crop_photos.py --photos {APTOS}/train_images --labels {APTOS}/train.csv --out data/processed/aptos_640
!cd {PROJECT} && python scripts/data/crop_photos.py --photos {eyepacs_photos} --labels {eyepacs_labels} --id-column image --grade-column level --out /content/eyepacs_640 --list /content/eyepacs.csv
"""),
    code("""
# 6. First training: EyePACS and APTOS together (the long step)
!cd {PROJECT} && python scripts/train/train_grader.py --arch tf_efficientnetv2_s --size 512 --batch 16 --epochs 8 --lr 2e-4 --extra /content/eyepacs.csv --download-weights --name stage1
"""),
    code("""
# 7. Second training: APTOS only, starting from the first result
!cd {PROJECT} && python scripts/train/train_grader.py --arch tf_efficientnetv2_s --size 512 --batch 16 --epochs 12 --lr 1e-4 --start-from stage1 --name dr_grader
"""),
    code("""
# 8. Set the probabilities and the referral limit, using validation photos only
!cd {PROJECT} && python scripts/evaluate/calibrate.py
"""),
    code("""
# 9. Pack and download the 3 files
import zipfile
with zipfile.ZipFile(PROJECT + "/dr_grader_files.zip", "w") as z:
    for f in ("dr_grader.pth", "dr_grader.json", "dr_grader_reference.npz"):
        z.write(PROJECT + "/models/" + f, f)
try:
    from google.colab import files
    files.download(PROJECT + "/dr_grader_files.zip")
except ImportError:
    print("Saved", PROJECT + "/dr_grader_files.zip")
"""),
    md("""
## Put the new model into the project

1. In `dr-screening/models/`, make a folder called `previous` and move `dr_grader.pth`, `dr_grader.json` and `dr_grader_reference.npz` into it. This lets you go back.
2. Unzip `dr_grader_files.zip` and put the 3 new files in `dr-screening/models/`.
3. In PowerShell, inside `dr-screening`, run `.venv\\\\Scripts\\\\python.exe scripts\\\\evaluate\\\\run_all.py`. This tests the new model on photos it has never seen and updates the Accuracy page.
4. Restart the website.

Keep the new model only if its test scores are really better. Compare the weighted kappa, sensitivity and specificity with the numbers in the report.
"""),
]
book = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                     "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(cells):
    c["id"] = f"cell-{i}"
target = ROOT / "notebooks/Train_bigger_grader_in_Colab.ipynb"
target.parent.mkdir(exist_ok=True)
target.write_text(json.dumps(book, indent=1), encoding="utf-8")
print(target.name, target.stat().st_size // 1024, "KB")
