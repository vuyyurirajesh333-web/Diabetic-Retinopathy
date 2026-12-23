"""
Train a neovascularization (NV) U-Net — data layout scaffold only.

IDRiD in this repository provides MA / HE / EX / optic-disc masks under
data/raw/idrid/lesion_masks/ but does **not** ship NV segmentation masks.
Do not synthesize NV labels from heuristics for training.

Expected user-provided layout:
  data/raw/nv/images/   — fundus images (PNG/JPG)
  data/raw/nv/masks/    — binary NV masks (same basename, .png or .tif)

Outputs: models/nv_unet.pth (when data is present and training completes).
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root

PROJECT_ROOT = setup_project_root()

IDRID_MASK_ROOT = PROJECT_ROOT / "data/raw/idrid/lesion_masks"
NV_IMG_DIR = PROJECT_ROOT / "data/raw/nv/images"
NV_MASK_DIR = PROJECT_ROOT / "data/raw/nv/masks"
OUTPUT_CKPT = PROJECT_ROOT / "models/nv_unet.pth"

IMG_SIZE = (256, 256)
BATCH_SIZE = 4
EPOCHS = 25


def _idrid_has_nv_masks() -> bool:
    if not IDRID_MASK_ROOT.is_dir():
        return False
    for name in ("neovascularization", "nv", "NV"):
        if (IDRID_MASK_ROOT / name).is_dir():
            return True
    return False


def _collect_pairs(img_dir: Path, mask_dir: Path) -> list[tuple[Path, Path]]:
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    pairs: list[tuple[Path, Path]] = []
    for img_path in sorted(img_dir.iterdir()):
        if img_path.suffix.lower() not in exts:
            continue
        stem = img_path.stem
        mask_path = None
        for ext in (".png", ".tif", ".tiff", ".jpg"):
            candidate = mask_dir / f"{stem}{ext}"
            if candidate.exists():
                mask_path = candidate
                break
        if mask_path is not None:
            pairs.append((img_path, mask_path))
    return pairs


def main() -> None:
    print("=" * 70)
    print("Neovascularization U-Net training scaffold")
    print("=" * 70)
    if _idrid_has_nv_masks():
        print("Note: unexpected NV folder under IDRiD — verify license before use.")
    else:
        print(
            "IDRiD (data/raw/idrid/lesion_masks/) has MA, HE, EX, optic_disc only — "
            "no official NV masks in this repo."
        )

    if not NV_IMG_DIR.is_dir() or not NV_MASK_DIR.is_dir():
        print("\nTRAINING ABORTED — missing NV dataset layout:")
        print(f"  Expected images: {NV_IMG_DIR.relative_to(PROJECT_ROOT)}/")
        print(f"  Expected masks:  {NV_MASK_DIR.relative_to(PROJECT_ROOT)}/")
        print("\nObtain adjudicated NV masks from a licensed source (not heuristics).")
        sys.exit(1)

    pairs = _collect_pairs(NV_IMG_DIR, NV_MASK_DIR)
    if len(pairs) < 4:
        print(
            f"\nTRAINING ABORTED — found {len(pairs)} image/mask pair(s); "
            "need at least 4 paired samples under data/raw/nv/."
        )
        sys.exit(1)

    import cv2
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader, Dataset

    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        print(f"Missing dependency segmentation_models_pytorch: {exc}")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | pairs: {len(pairs)}")

    class NVDataset(Dataset):
        def __init__(self, items: list[tuple[Path, Path]]):
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int):
            img_path, mask_path = self.items[idx]
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, IMG_SIZE)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, IMG_SIZE)
            mask = (mask > 0).astype(np.float32)
            img_t = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
            mask_t = torch.from_numpy(mask).unsqueeze(0)
            return img_t, mask_t

    train_items, val_items = train_test_split(pairs, test_size=0.2, random_state=42)
    train_loader = DataLoader(NVDataset(train_items), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(NVDataset(val_items), batch_size=BATCH_SIZE, shuffle=False)

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
        activation=None,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    def _dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        smooth = 1.0
        inter = (probs * targets).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice = (2 * inter + smooth) / (union + smooth)
        return 1 - dice.mean()

    OUTPUT_CKPT.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks) + _dice_loss(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item())

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                logits = model(images)
                val_loss += float((criterion(logits, masks) + _dice_loss(logits, masks)).item())

        train_loss /= max(len(train_loader), 1)
        val_loss /= max(len(val_loader), 1)
        print(f"Epoch {epoch}/{EPOCHS}  train={train_loss:.4f}  val={val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), OUTPUT_CKPT)
            print(f"  saved {OUTPUT_CKPT.relative_to(PROJECT_ROOT)}")

    print("Training complete.")


if __name__ == "__main__":
    main()