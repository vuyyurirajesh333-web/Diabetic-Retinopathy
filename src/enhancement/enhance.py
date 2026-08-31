import cv2
import numpy as np


def apply_clahe(img_bgr: np.ndarray, clip_limit=3.0, tile_grid_size=(8,8)) -> np.ndarray:
    """
    Apply CLAHE to the L channel of the LAB color space.
    Stronger contrast enhancement.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge((l_clahe, a, b))
    return cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)


def gamma_correction(img_bgr: np.ndarray, target_mean=130) -> np.ndarray:
    """
    Adjust overall brightness so that mean gray level is close to target_mean.
    Uses gamma transformation.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    current_mean = np.mean(gray)
    if current_mean == 0:
        return img_bgr
    # Compute gamma so that mean becomes target_mean (rough approximation)
    gamma = np.log(target_mean / 255.0) / np.log(current_mean / 255.0)
    gamma = np.clip(gamma, 0.5, 2.0)  # limit to avoid extreme changes
    # Apply gamma to each channel
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(img_bgr, table)


def unsharp_mask(img_bgr: np.ndarray, strength=1.5) -> np.ndarray:
    """
    Sharpen image using unsharp masking.
    """
    blurred = cv2.GaussianBlur(img_bgr, (0, 0), 3)
    sharpened = cv2.addWeighted(img_bgr, 1.0 + strength, blurred, -strength, 0)
    return sharpened


def denoise(img_bgr: np.ndarray, strength=5) -> np.ndarray:
    """
    Mild denoising (reduced to preserve sharpness).
    """
    return cv2.fastNlMeansDenoisingColored(img_bgr, None, strength, strength, 7, 21)


def enhance_image(img_bgr: np.ndarray) -> np.ndarray:
    """
    Full enhancement pipeline:
    1. Gamma correction (illumination normalization)
    2. CLAHE (contrast enhancement)
    3. Unsharp masking (sharpening)
    4. Mild denoising
    """
    img_gamma = gamma_correction(img_bgr)
    img_clahe = apply_clahe(img_gamma, clip_limit=3.0)
    img_sharp = unsharp_mask(img_clahe, strength=1.5)
    img_denoised = denoise(img_sharp, strength=5)
    return img_denoised
