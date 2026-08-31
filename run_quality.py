import sys
from src.quality.quality_assessment import assess_image
from src.quality.utils import load_image, to_gray, resize_image
from src.quality import focus, illumination, fov, contrast, artifact_detection

if __name__ == "__main__":
    image_path = sys.argv[1]
    img = resize_image(load_image(image_path))
    gray = to_gray(img)

    f = focus.compute_focus_score(gray)
    i = illumination.compute_illumination_score(gray)
    fv = fov.compute_fov_score(gray)
    c = contrast.compute_contrast_score(gray)
    a = artifact_detection.compute_artifact_level(gray)

    print(f"Focus: {f:.1f}")
    print(f"Illumination: {i:.1f}")
    print(f"FOV: {fv:.1f}")
    print(f"Contrast: {c:.1f}")
    print(f"Artifact: {a:.1f}")

    weights = {'focus': 0.25, 'illumination': 0.2, 'fov': 0.2, 'contrast': 0.15, 'artifact': 0.2}
    overall = f*weights['focus'] + i*weights['illumination'] + fv*weights['fov'] + c*weights['contrast'] + a*weights['artifact']
    print(f"Overall: {overall:.1f}")