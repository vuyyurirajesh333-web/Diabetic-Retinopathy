import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

try:
    import torchvision.models as models
    MODEL = models.resnet18(pretrained=False)
    num_ftrs = MODEL.fc.in_features
    MODEL.fc = torch.nn.Linear(num_ftrs, 2)
    MODEL.load_state_dict(torch.load('models/fovea_regression.pth', map_location=DEVICE))
    MODEL.to(DEVICE)
    MODEL.eval()
    MODEL_AVAILABLE = True
    print("Fovea localization model loaded.")
except Exception as e:
    MODEL = None
    MODEL_AVAILABLE = False
    print(f"Fovea model not loaded: {e}")


def locate_fovea(img_bgr: np.ndarray, disc_center: tuple, disc_radius: int) -> tuple:
    """
    Predict fovea center using the trained regression model.
    Returns (x, y) pixel coordinates.
    """
    if not MODEL_AVAILABLE:
        # Fallback to original heuristic: temporal to disc
        if disc_center is None:
            return None
        cx, cy = disc_center
        fovea_x = cx - int(2.5 * disc_radius)
        fovea_y = cy
        return (fovea_x, fovea_y)

    # Preprocess image
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_tensor = transform(pil_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = MODEL(input_tensor).squeeze().cpu().numpy()

    # Denormalize coordinates (model trained on normalized coords [0,1])
    h, w = img_bgr.shape[:2]
    x = int(output[0] * w)
    y = int(output[1] * h)
    return (x, y)