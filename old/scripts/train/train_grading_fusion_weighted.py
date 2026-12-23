"""
Class-weighted grading fusion training with ordinal-aware loss options.

Split protocol (aligned with locked evaluation):
  1. Stratified 15% hold-out (seed 42) — IDs in outputs/locked_holdout.csv are excluded from training.
  2. From the remaining train pool, stratified 15% validation (seed 42).

Best checkpoint is selected by validation quadratic Cohen's kappa and saved to
models/grading_fusion_weighted.pth (does not touch grading_fusion.pth unless --overwrite-main).

Ordinal note: full CORAL-style ordinal regression is not implemented here; use
--ordinal-penalty > 0 to blend weighted CE with a soft Gaussian target over adjacent grades.

Full training (GPU recommended, ~10 epochs on full APTOS):
  python scripts/train/train_grading_fusion_weighted.py --class-weights auto

Smoke / CPU check:
  python scripts/train/train_grading_fusion_weighted.py --max-epochs 1 --max-samples 64 --class-weights auto
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root

PROJECT_ROOT = setup_project_root()

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.models as models
from PIL import Image
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.core.constants import CLINICAL_COLS

HOLDOUT_CSV = PROJECT_ROOT / "outputs/locked_holdout.csv"
DEFAULT_OUT = PROJECT_ROOT / "models/grading_fusion_weighted.pth"
MAIN_CKPT = PROJECT_ROOT / "models/grading_fusion.pth"
IMG_DIR = PROJECT_ROOT / "data/raw/aptos"
CLINICAL_CSV = PROJECT_ROOT / "data/processed/aptos/clinical_features.csv"
LABELS_CSV = PROJECT_ROOT / "data/raw/aptos/train.csv"

HOLDOUT_TEST_SIZE = 0.15
HOLDOUT_SEED = 42
VAL_TEST_SIZE = 0.15
VAL_SEED = 42
NUM_CLASSES = 5


class FusionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: Path, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        self.clinical_cols = list(CLINICAL_COLS)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.img_dir / f"{row['id_code']}.png"
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        clinical = torch.tensor(row[self.clinical_cols].values.astype(np.float32), dtype=torch.float32)
        label = torch.tensor(int(row["diagnosis"]), dtype=torch.long)
        return image, clinical, label


class EvidenceAwareFusion(nn.Module):
    def __init__(self, num_clinical_features: int, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.cnn = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        num_cnn_features = self.cnn.fc.in_features
        self.cnn.fc = nn.Identity()
        self.clinical_mlp = nn.Sequential(
            nn.Linear(num_clinical_features, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.fusion_head = nn.Sequential(
            nn.Linear(num_cnn_features + 32, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, image: torch.Tensor, clinical: torch.Tensor) -> torch.Tensor:
        cnn_features = self.cnn(image)
        clinical_features = self.clinical_mlp(clinical)
        combined = torch.cat([cnn_features, clinical_features], dim=1)
        return self.fusion_head(combined)


def load_merged_frame() -> pd.DataFrame:
    clinical_df = pd.read_csv(CLINICAL_CSV)
    if "diagnosis" in clinical_df.columns:
        clinical_df = clinical_df.drop(columns=["diagnosis"])
    labels_df = pd.read_csv(LABELS_CSV)
    merged = pd.merge(labels_df[["id_code", "diagnosis"]], clinical_df, on="id_code")
    return merged


def resolve_holdout_ids(labels_df: pd.DataFrame) -> set[str]:
    if HOLDOUT_CSV.exists():
        holdout = pd.read_csv(HOLDOUT_CSV)
        return set(holdout["id_code"].astype(str))
    _, holdout = train_test_split(
        labels_df,
        test_size=HOLDOUT_TEST_SIZE,
        random_state=HOLDOUT_SEED,
        stratify=labels_df["diagnosis"],
    )
    return set(holdout["id_code"].astype(str))


def compute_class_weights(train_df: pd.DataFrame, mode: str) -> torch.Tensor | None:
    if mode == "none":
        return None
    if mode != "auto":
        raise ValueError(f"Unsupported --class-weights: {mode}")
    counts = np.bincount(train_df["diagnosis"].astype(int), minlength=NUM_CLASSES)
    counts = np.maximum(counts, 1)
    inv_freq = len(train_df) / (NUM_CLASSES * counts.astype(np.float64))
    weights = inv_freq / inv_freq.sum() * NUM_CLASSES
    return torch.tensor(weights, dtype=torch.float32)


def ordinal_soft_targets(labels: torch.Tensor, num_classes: int, bandwidth: float = 1.0) -> torch.Tensor:
    classes = torch.arange(num_classes, device=labels.device, dtype=torch.float32)
    diff = classes.unsqueeze(0) - labels.unsqueeze(1).float()
    logits = -0.5 * (diff / bandwidth) ** 2
    return torch.softmax(logits, dim=1)


def blended_loss(
    outputs: torch.Tensor,
    labels: torch.Tensor,
    ce: nn.Module,
    ordinal_alpha: float,
    bandwidth: float,
) -> torch.Tensor:
    loss_ce = ce(outputs, labels)
    if ordinal_alpha <= 0.0:
        return loss_ce
    soft = ordinal_soft_targets(labels, NUM_CLASSES, bandwidth=bandwidth)
    log_probs = F.log_softmax(outputs, dim=1)
    loss_soft = -(soft * log_probs).sum(dim=1).mean()
    return (1.0 - ordinal_alpha) * loss_ce + ordinal_alpha * loss_soft


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    ce: nn.Module,
    ordinal_alpha: float,
    bandwidth: float,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []
    with torch.no_grad():
        for images, clinical, labels in loader:
            images = images.to(device)
            clinical = clinical.to(device)
            labels = labels.to(device)
            outputs = model(images, clinical)
            loss = blended_loss(outputs, labels, ce, ordinal_alpha, bandwidth)
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
    avg_loss = total_loss / max(len(loader), 1)
    acc = accuracy_score(all_labels, all_preds)
    kappa = cohen_kappa_score(all_labels, all_preds, weights="quadratic")
    return avg_loss, acc, float(kappa)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train class-weighted grading fusion model")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--class-weights",
        choices=["none", "auto"],
        default="auto",
        help="Inverse-frequency class weights from the training split (default: auto)",
    )
    parser.add_argument(
        "--ordinal-penalty",
        type=float,
        default=0.0,
        metavar="ALPHA",
        help="Blend [0..1] of soft adjacent (Gaussian) CE with standard CE",
    )
    parser.add_argument("--ordinal-bandwidth", type=float, default=1.0)
    parser.add_argument("--max-epochs", type=int, default=None, help="Cap epochs (smoke tests)")
    parser.add_argument("--max-samples", type=int, default=None, help="Cap train+val rows after split")
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Optional checkpoint path to warm-start (e.g. models/grading_fusion_weighted.pth)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Build data loaders and exit before training")
    parser.add_argument(
        "--overwrite-main",
        action="store_true",
        help="Also write best checkpoint to models/grading_fusion.pth",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not CLINICAL_CSV.exists() or not LABELS_CSV.exists():
        raise FileNotFoundError("Missing clinical_features.csv or train.csv under data/")

    merged = load_merged_frame()
    labels_df = pd.read_csv(LABELS_CSV)
    holdout_ids = resolve_holdout_ids(labels_df)
    pool = merged[~merged["id_code"].astype(str).isin(holdout_ids)].copy()
    print(f"Total merged: {len(merged)} | hold-out excluded: {len(holdout_ids)} | train pool: {len(pool)}")

    train_df, val_df = train_test_split(
        pool,
        test_size=VAL_TEST_SIZE,
        random_state=VAL_SEED,
        stratify=pool["diagnosis"],
    )

    if args.max_samples is not None:

        def _cap_stratified(df: pd.DataFrame, n: int) -> pd.DataFrame:
            if len(df) <= n:
                return df
            part, _ = train_test_split(
                df,
                train_size=n,
                random_state=VAL_SEED,
                stratify=df["diagnosis"],
            )
            return part.reset_index(drop=True)

        n_val = max(1, min(len(val_df), args.max_samples // 5))
        n_train = max(1, args.max_samples - n_val)
        train_df = _cap_stratified(train_df, n_train)
        val_df = _cap_stratified(val_df, n_val)
        print(f"Subsampled for smoke: train={len(train_df)} val={len(val_df)}")

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(
        FusionDataset(train_df, IMG_DIR, train_transform),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        FusionDataset(val_df, IMG_DIR, val_transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    weights = compute_class_weights(train_df, args.class_weights)
    if weights is not None:
        print(f"Class weights (auto): {weights.numpy().round(4).tolist()}")
        ce = nn.CrossEntropyLoss(weight=weights.to(device))
    else:
        ce = nn.CrossEntropyLoss()

    if args.dry_run:
        print("Dry run: splits and loaders OK.")
        return

    model = EvidenceAwareFusion(len(CLINICAL_COLS)).to(device)
    if args.resume_from:
        resume_path = Path(args.resume_from)
        if not resume_path.is_file():
            raise FileNotFoundError(f"--resume-from not found: {resume_path}")
        state = torch.load(resume_path, map_location=device, weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
        print(f"Resumed weights from {resume_path}")
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    epochs = args.max_epochs if args.max_epochs is not None else args.epochs
    args.output.parent.mkdir(parents=True, exist_ok=True)

    best_kappa = float("-inf")
    best_loss_at_best = float("inf")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for images, clinical, labels in train_loader:
            images = images.to(device)
            clinical = clinical.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images, clinical)
            loss = blended_loss(outputs, labels, ce, args.ordinal_penalty, args.ordinal_bandwidth)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        val_loss, val_acc, val_kappa = evaluate_epoch(
            model, val_loader, device, ce, args.ordinal_penalty, args.ordinal_bandwidth
        )
        train_avg = train_loss / max(len(train_loader), 1)
        print(
            f"Epoch {epoch + 1}/{epochs} | train_loss={train_avg:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | val_qkappa={val_kappa:.4f}"
        )

        if val_kappa > best_kappa:
            best_kappa = val_kappa
            best_loss_at_best = val_loss
            torch.save(model.state_dict(), args.output)
            print(f"Saved best checkpoint (q-kappa={best_kappa:.4f}) -> {args.output}")
            if args.overwrite_main:
                torch.save(model.state_dict(), MAIN_CKPT)
                print(f"Also updated {MAIN_CKPT} (--overwrite-main)")

    print(
        f"Training complete. Best val quadratic kappa={best_kappa:.4f} "
        f"(val_loss={best_loss_at_best:.4f}). Checkpoint: {args.output}"
    )


if __name__ == "__main__":
    main()