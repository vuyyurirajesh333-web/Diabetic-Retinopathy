import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import cv2
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, cohen_kappa_score, roc_auc_score
from torchvision import transforms
from PIL import Image

# Add project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.grading.evidence_aware import grade_with_evidence_raw, CLINICAL_COLS, MODEL_AVAILABLE
from src.quality.utils import load_image, resize_image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate_external(image_dir, grades_csv):
    """
    Run the grading model on external images and compute metrics.
    Returns a dict with metrics.
    """
    if not MODEL_AVAILABLE:
        print("Grading model not available. Cannot evaluate.")
        return None

    df = pd.read_csv(grades_csv)
    preds = []
    targets = []
    probs_list = []  # for AUROC later

    for idx, row in df.iterrows():
        img_path = os.path.join(image_dir, row["image"])
        img_bgr = load_image(img_path)
        img_bgr = resize_image(img_bgr, max_width=512)
        result = grade_with_evidence_raw(img_bgr)
        if result is not None:
            grade, probs, _, _ = result
            preds.append(grade)
            targets.append(row["grade"])
            probs_list.append(probs)
        else:
            print(f"Failed to process {row['image']}")

    preds = np.array(preds)
    targets = np.array(targets)
    probs_arr = np.array(probs_list)

    # Metrics
    accuracy = accuracy_score(targets, preds)
    kappa = cohen_kappa_score(targets, preds)
    conf_matrix = confusion_matrix(targets, preds)
    report = classification_report(targets, preds, output_dict=True)

    # Sensitivity (macro or referable?) We'll compute macro sensitivity/specificity for each class.
    # For simplicity, overall accuracy + Kappa + per-class F1.
    metrics = {
        "accuracy": accuracy,
        "cohen_kappa": kappa,
        "confusion_matrix": conf_matrix.tolist(),
        "classification_report": report,
        "num_samples": len(targets)
    }
    return metrics

if __name__ == "__main__":
    image_dir = "data/raw/messidor"
    grades_csv = "data/raw/messidor/grades.csv"
    metrics = evaluate_external(image_dir, grades_csv)
    print("External Validation Metrics:")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Cohen's Kappa: {metrics['cohen_kappa']:.4f}")
    print("Confusion Matrix:")
    print(np.array(metrics['confusion_matrix']))
    print("\nClassification Report:")
    for cls, vals in metrics['classification_report'].items():
        if isinstance(vals, dict):
            print(f"Class {cls}: Precision {vals['precision']:.2f}, Recall {vals['recall']:.2f}, F1 {vals['f1-score']:.2f}")