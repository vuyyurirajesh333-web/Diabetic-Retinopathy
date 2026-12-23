import cv2
import numpy as np

def load_image(path: str) -> np.ndarray:
    """Load image in BGR format (OpenCV default)."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    return img

def to_gray(img: np.ndarray) -> np.ndarray:
    """Convert BGR image to grayscale."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def resize_image(img: np.ndarray, max_width=1000) -> np.ndarray:
    """Resize image to a reasonable width while preserving aspect ratio."""
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / w
        new_w = max_width
        new_h = int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return img