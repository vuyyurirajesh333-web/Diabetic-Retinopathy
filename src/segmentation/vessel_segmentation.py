import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load trained U-Net
try:
    MODEL = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,      # we'll load our trained weights
        in_channels=3,
        classes=1,
        activation=None
    )
    MODEL.load_state_dict(torch.load('models/vessel_unet.pth', map_location=DEVICE))
    MODEL.to(DEVICE)
    MODEL.eval()
    MODEL_AVAILABLE = True
    print("Vessel segmentation model loaded.")
except Exception as e:
    MODEL = None
    MODEL_AVAILABLE = False
    print(f"Vessel model not loaded: {e}")

def segment_vessels(img_bgr: np.ndarray) -> np.ndarray:
    """
    Segment blood vessels using the trained U-Net.
    Returns binary mask (255 for vessels, 0 otherwise).
    """
    if not MODEL_AVAILABLE:
        # Fallback to simple thresholding (original placeholder) if model not available
        green = img_bgr[:, :, 1]
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(green)
        _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return thresh

    # Preprocess image
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (256, 256))
    img_tensor = torch.from_numpy(img_resized.transpose(2,0,1)).float().unsqueeze(0).to(DEVICE) / 255.0

    with torch.no_grad():
        pred = MODEL(img_tensor)
        pred = torch.sigmoid(pred).squeeze().cpu().numpy()

    # Resize back to original size
    pred_resized = cv2.resize(pred, (img_bgr.shape[1], img_bgr.shape[0]))
    vessel_mask = (pred_resized > 0.5).astype(np.uint8) * 255

    return vessel_mask