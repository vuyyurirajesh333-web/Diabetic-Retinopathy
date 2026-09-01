import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Try to load the trained optic disc segmentation model
try:
    MODEL = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,          # we will load our trained weights
        in_channels=3,
        classes=1,
        activation=None
    )
    MODEL.load_state_dict(torch.load('models/optic_disc_unet.pth', map_location=DEVICE))
    MODEL.to(DEVICE)
    MODEL.eval()
    MODEL_AVAILABLE = True
    print("Optic disc segmentation model loaded.")
except Exception as e:
    MODEL = None
    MODEL_AVAILABLE = False
    print(f"Optic disc model not loaded: {e}")


def locate_optic_disc(img_bgr: np.ndarray) -> tuple:
    """
    Locate the optic disc using the trained U-Net.
    Returns (center_x, center_y, radius) or None if not found.
    """
    if not MODEL_AVAILABLE:
        # Fallback to simple brightness threshold (original placeholder)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        _, bright_mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        largest = max(contours, key=cv2.contourArea)
        (x, y), radius = cv2.minEnclosingCircle(largest)
        return (int(x), int(y), int(radius))

    # Preprocess image
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (256, 256))
    img_tensor = torch.from_numpy(img_resized.transpose(2, 0, 1)).float().unsqueeze(0).to(DEVICE) / 255.0

    with torch.no_grad():
        pred = MODEL(img_tensor)
        pred = torch.sigmoid(pred).squeeze().cpu().numpy()

    # Resize back to original image size
    pred_resized = cv2.resize(pred, (img_bgr.shape[1], img_bgr.shape[0]))
    mask = (pred_resized > 0.5).astype(np.uint8) * 255

    # Find largest contour (assumed to be optic disc)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    (x, y), radius = cv2.minEnclosingCircle(largest)
    return (int(x), int(y), int(radius))