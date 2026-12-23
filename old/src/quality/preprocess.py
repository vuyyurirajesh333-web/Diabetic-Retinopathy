import cv2
import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Define paths
RAW_APTOS_DIR = Path("data/raw/aptos")
PROCESSED_DIR = Path("data/processed/aptos")
IMAGE_SIZE = (224, 224)   # or (512, 512) depending on model input

# Create processed directories
for split in ["train", "val", "test"]:
    (PROCESSED_DIR / split).mkdir(parents=True, exist_ok=True)

def resize_and_save(img, dst_path, size=IMAGE_SIZE):
    """Resize image and save to destination."""
    img_resized = cv2.resize(img, size)
    cv2.imwrite(str(dst_path), img_resized)

def augment_image(img):
    """Apply random augmentation: horizontal flip and slight rotation."""
    if np.random.rand() > 0.5:
        img = cv2.flip(img, 1)
    angle = np.random.uniform(-20, 20)
    M = cv2.getRotationMatrix2D((img.shape[1]//2, img.shape[0]//2), angle, 1.0)
    img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))
    return img

def preprocess_aptos():
    """Load APTOS images, split, resize, augment, and save."""
    # Read labels
    labels_df = pd.read_csv(RAW_APTOS_DIR / "train.csv")
    # Create column with full path
    labels_df["path"] = labels_df["id_code"].apply(lambda x: RAW_APTOS_DIR / f"{x}.png")

    # Drop rows where image not found (optional)
    labels_df = labels_df[labels_df["path"].apply(lambda p: p.exists())]

    # Split into train (70%), val (15%), test (15%)
    train_df, temp_df = train_test_split(labels_df, test_size=0.3, random_state=42, stratify=labels_df["diagnosis"])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df["diagnosis"])

    # Process each split
    for split, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        print(f"Processing {split} split: {len(df)} images")
        split_meta = []
        for _, row in df.iterrows():
            img = cv2.imread(str(row["path"]))
            if img is None:
                continue
            # Resize
            img_resized = cv2.resize(img, IMAGE_SIZE)

            # Augment only training images (optional: create multiple augmented copies)
            if split == "train":
                # Save original
                out_name = row["id_code"] + ".png"
                cv2.imwrite(str(PROCESSED_DIR / split / out_name), img_resized)
                split_meta.append({"filename": out_name, "diagnosis": row["diagnosis"]})

                # Create 2 augmented versions (or more)
                for aug_idx in range(2):
                    img_aug = augment_image(img_resized)
                    aug_name = f"{row['id_code']}_aug{aug_idx}.png"
                    cv2.imwrite(str(PROCESSED_DIR / split / aug_name), img_aug)
                    split_meta.append({"filename": aug_name, "diagnosis": row["diagnosis"]})
            else:
                # For val/test, only save original
                out_name = row["id_code"] + ".png"
                cv2.imwrite(str(PROCESSED_DIR / split / out_name), img_resized)
                split_meta.append({"filename": out_name, "diagnosis": row["diagnosis"]})

        # Save metadata CSV for this split
        meta_df = pd.DataFrame(split_meta)
        meta_df.to_csv(PROCESSED_DIR / split / "labels.csv", index=False)
        print(f"Saved {len(meta_df)} images and labels to {split} folder.")

if __name__ == "__main__":
    preprocess_aptos()
    print("Preprocessing complete.")