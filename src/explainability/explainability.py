import cv2
import numpy as np
from src.segmentation.vessel_segmentation import segment_vessels
from src.lesions.detectors import detect_microaneurysms, detect_exudates, detect_hemorrhages
from src.lesions.lesion_analysis import analyze_lesions


def generate_gradcam_approximation(img_bgr: np.ndarray) -> np.ndarray:
    """
    Placeholder for Grad-CAM.
    Since we don't have a trained model, we create a simple saliency map
    using the gradient magnitude of the green channel (or a random attention map).
    Returns a float heatmap in [0,1] same size as input.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Compute gradient magnitude (edge map) as attention proxy
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(sobelx**2 + sobely**2)
    # Normalize to [0,1]
    grad_mag = cv2.normalize(grad_mag, None, 0, 1, cv2.NORM_MINMAX)
    return grad_mag


def get_combined_lesion_mask(img_bgr: np.ndarray) -> np.ndarray:
    """
    Generate a combined binary mask of all lesion types (MA, hemorrhages, exudates).
    Uses the simple detectors from Phase 5 (placeholders).
    """
    # Get vessel mask to exclude vessels (as in lesion_analysis)
    vessel_mask = segment_vessels(img_bgr)
    # Create disc mask? We'll skip disc for simplicity, but could add.
    # Detect lesions (we need the masks, not just counts)
    # For now, we'll approximate by using the detection masks from detectors.
    # But our detectors return counts, not masks. We'll quickly create masks by
    # re-thresholding inside the detectors or create new simple masks here.
    # For speed, we'll create masks directly from HSV thresholds similar to detectors.
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # Microaneurysms + hemorrhages (dark red)
    dark_mask = cv2.inRange(hsv, (0, 50, 10), (10, 255, 100))
    # Exudates (bright yellow)
    bright_mask = cv2.inRange(hsv, (10, 30, 150), (40, 200, 255))
    # Combine
    lesion_mask = cv2.bitwise_or(dark_mask, bright_mask)
    # Exclude vessels
    kernel = np.ones((3,3), np.uint8)
    vessel_dilated = cv2.dilate(vessel_mask, kernel, iterations=1)
    lesion_mask = cv2.bitwise_and(lesion_mask, cv2.bitwise_not(vessel_dilated))
    # Clean up
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_OPEN, kernel)
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_CLOSE, kernel)
    return lesion_mask


def create_evidence_map(gradcam: np.ndarray, lesion_mask: np.ndarray, vessel_mask: np.ndarray) -> np.ndarray:
    """
    Combine Grad-CAM heatmap with lesion and vessel masks to produce an evidence map.
    Returns a color map (uint8 BGR) for visualization.
    """
    # Normalize gradcam to 0-255
    gradcam_u8 = (gradcam * 255).astype(np.uint8)
    # Apply color map to gradcam
    gradcam_color = cv2.applyColorMap(gradcam_u8, cv2.COLORMAP_JET)
    # Make binary masks colored
    lesion_color = np.zeros_like(gradcam_color)
    lesion_color[lesion_mask > 0] = (0, 0, 255)  # red
    vessel_color = np.zeros_like(gradcam_color)
    vessel_color[vessel_mask > 0] = (0, 255, 0)  # green
    # Blend
    evidence_map = cv2.addWeighted(gradcam_color, 0.6, lesion_color, 0.4, 0)
    evidence_map = cv2.addWeighted(evidence_map, 0.7, vessel_color, 0.3, 0)
    return evidence_map


def compute_explanation_consistency(gradcam: np.ndarray, lesion_mask: np.ndarray, threshold=0.5) -> dict:
    """
    Compute consistency metrics between Grad-CAM attention and lesion regions.
    Binarize gradcam (threshold) and compute IoU and overlap percentage.
    Returns dict with IoU, overlap (Dice), and coverage.
    """
    # Binarize gradcam
    gradcam_bin = (gradcam > threshold).astype(np.uint8)
    lesion_bin = (lesion_mask > 0).astype(np.uint8)

    intersection = np.logical_and(gradcam_bin, lesion_bin).sum()
    union = np.logical_or(gradcam_bin, lesion_bin).sum()
    gradcam_area = gradcam_bin.sum()
    lesion_area = lesion_bin.sum()

    iou = intersection / (union + 1e-6)
    dice = 2 * intersection / (gradcam_area + lesion_area + 1e-6)
    coverage = intersection / (lesion_area + 1e-6)  # how much of lesion is covered by attention

    return {
        "iou": float(iou),
        "dice": float(dice),
        "coverage": float(coverage)
    }


def run_explainability_analysis(img_bgr: np.ndarray) -> dict:
    """
    Full explainability pipeline:
    1. Generate Grad-CAM approximation
    2. Get lesion and vessel masks
    3. Create evidence map
    4. Compute consistency metrics
    """
    # 1. Grad-CAM placeholder
    gradcam = generate_gradcam_approximation(img_bgr)

    # 2. Lesion and vessel masks
    lesion_mask = get_combined_lesion_mask(img_bgr)
    vessel_mask = segment_vessels(img_bgr)

    # 3. Evidence map (for visualization)
    evidence_map = create_evidence_map(gradcam, lesion_mask, vessel_mask)

    # 4. Consistency metrics
    consistency = compute_explanation_consistency(gradcam, lesion_mask)

    return {
        "gradcam": gradcam,
        "lesion_mask": lesion_mask,
        "vessel_mask": vessel_mask,
        "evidence_map": evidence_map,
        "consistency": consistency
    }