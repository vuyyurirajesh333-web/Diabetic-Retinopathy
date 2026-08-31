import sys
from src.quality.quality_assessment import assess_image
from src.quality.recapture_instructions import generate_recapture_instructions

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python run_recapture_feedback.py <path_to_image>")
        sys.exit(1)

    image_path = sys.argv[1]
    quality = assess_image(image_path)

    print("IMAGE QUALITY ASSESSMENT")
    print(f"Focus: {quality.focus}%")
    print(f"Illumination: {quality.illumination}%")
    print(f"FOV: {quality.fov}%")
    print(f"Contrast: {quality.contrast}%")
    print(f"Artifact level: {quality.artifact_level}%")
    print(f"Overall: {quality.overall}%")
    print(f"STATUS: {quality.status}")

    if quality.status == "REJECT":
        print("\n" + "="*50)
        print("IMAGE REJECTED")
        feedback = generate_recapture_instructions(quality)
        print("Reasons:")
        for reason in feedback["reasons"]:
            print(f"  - {reason}")
        print("\nInstructions:")
        for instruction in feedback["instructions"]:
            print(f"  - {instruction}")
        print("="*50)
    else:
        print("\nImage quality acceptable.")