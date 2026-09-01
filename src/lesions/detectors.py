import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load models (once)
MODELS = {}
for lesion_name in ["ma", "he", "ex"]:
    try:
        model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=1,
            activation=None
        )
        model.load_state_dict(torch.load(f'models/{lesion_name}_unet.pth', map_location=DEVICE))
        model.to(DEVICE)
        model.eval()
        MODELS[lesion_name] = model
        print(f"{lesion_name} model loaded.")
    except Exception as e:
        MODELS[lesion_name] = None
        print(f"{lesion_name} model not loaded: {e}")

def _preprocess(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (256, 256))
    img_tensor = torch.from_numpy(img_resized.transpose(2,0,1)).float().unsqueeze(0).to(DEVICE) / 255.0
    return img_tensor, img_bgr.shape[:2]

def _postprocess(pred, original_shape, threshold=0.5):
    pred_resized = cv2.resize(pred, (original_shape[1], original_shape[0]))
    mask = (pred_resized > threshold).astype(np.uint8) * 255
    return mask

def _apply_exclusions(mask, vessel_mask=None, disc_mask=None):
    if vessel_mask is not None:
        kernel = np.ones((3,3), np.uint8)
        vessel_dilated = cv2.dilate(vessel_mask, kernel, iterations=1)
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(vessel_dilated))
    if disc_mask is not None:
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(disc_mask))
    return mask

def _compute_counts_and_confidences(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total = len(contours)
    high = medium = low = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Compute average probability? We don't have prob map here. For simplicity, assign confidence based on area.
        if area > 100:
            high += 1
        elif area > 30:
            medium += 1
        else:
            low += 1
    return total, high, medium, low

def detect_microaneurysms(img_bgr, vessel_mask=None, disc_mask=None):
    if MODELS.get("ma") is not None:
        img_tensor, orig_shape = _preprocess(img_bgr)
        with torch.no_grad():
            pred = MODELS["ma"](img_tensor)
            pred = torch.sigmoid(pred).squeeze().cpu().numpy()
        mask = _postprocess(pred, orig_shape)
        mask = _apply_exclusions(mask, vessel_mask, disc_mask)
        total, high, medium, low = _compute_counts_and_confidences(mask)
        return total, high, medium, low
    else:
        # Fallback to original thresholding
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 50, 20), (10, 255, 100))
        mask = _apply_exclusions(mask, vessel_mask, disc_mask)
        kernel = np.ones((3,3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        total = 0; high=medium=low=0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 5 < area < 100:
                total += 1
                perimeter = cv2.arcLength(cnt, True)
                circularity = 4 * np.pi * area / (perimeter**2 + 1e-6)
                x,y,w,h = cv2.boundingRect(cnt)
                roi = img_bgr[y:y+h, x:x+w]
                mean_intensity = np.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
                if circularity > 0.8 and mean_intensity < 50:
                    high += 1
                elif circularity > 0.6 or mean_intensity < 70:
                    medium += 1
                else:
                    low += 1
        return total, high, medium, low

# Similar functions for exudates and hemorrhages
def detect_exudates(img_bgr, vessel_mask=None, disc_mask=None):
    if MODELS.get("ex") is not None:
        img_tensor, orig_shape = _preprocess(img_bgr)
        with torch.no_grad():
            pred = MODELS["ex"](img_tensor)
            pred = torch.sigmoid(pred).squeeze().cpu().numpy()
        mask = _postprocess(pred, orig_shape)
        mask = _apply_exclusions(mask, vessel_mask, disc_mask)
        total, high, medium, low = _compute_counts_and_confidences(mask)
        return total, high, medium, low
    else:
        # Fallback
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (10, 30, 150), (40, 200, 255))
        if disc_mask is not None:
            mask = cv2.bitwise_and(mask, cv2.bitwise_not(disc_mask))
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        total=0; high=medium=low=0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 200:
                total += 1
                x,y,w,h = cv2.boundingRect(cnt)
                roi = img_bgr[y:y+h, x:x+w]
                mean_brightness = np.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
                if area > 500 and mean_brightness > 180:
                    high += 1
                elif area > 300 and mean_brightness > 150:
                    medium += 1
                else:
                    low += 1
        return total, high, medium, low

def detect_hemorrhages(img_bgr, vessel_mask=None, disc_mask=None):
    if MODELS.get("he") is not None:
        img_tensor, orig_shape = _preprocess(img_bgr)
        with torch.no_grad():
            pred = MODELS["he"](img_tensor)
            pred = torch.sigmoid(pred).squeeze().cpu().numpy()
        mask = _postprocess(pred, orig_shape)
        mask = _apply_exclusions(mask, vessel_mask, disc_mask)
        total, high, medium, low = _compute_counts_and_confidences(mask)
        return total, high, medium, low
    else:
        # Fallback
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 50, 10), (10, 255, 80))
        mask = _apply_exclusions(mask, vessel_mask, disc_mask)
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        total=0; high=medium=low=0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 100 < area < 1000:
                total += 1
                x,y,w,h = cv2.boundingRect(cnt)
                roi = img_bgr[y:y+h, x:x+w]
                mean_intensity = np.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
                if area > 300 and mean_intensity < 40:
                    high += 1
                elif area > 150 and mean_intensity < 60:
                    medium += 1
                else:
                    low += 1
        return total, high, medium, low

def detect_neovascularization(img_bgr, vessel_mask=None, disc_mask=None):
    # Placeholder: return zeros
    return 0, 0, 0, 0