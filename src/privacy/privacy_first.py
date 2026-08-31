import time
import random


def anonymize_image(image_path: str) -> str:
    """
    Simulate image anonymization (e.g., removing metadata, blurring patient info).
    Returns a fake anonymized image path.
    """
    print(f"Anonymizing image: {image_path}")
    time.sleep(0.5)  # simulate processing
    anonymized_path = "outputs/anonymized_" + image_path.split("/")[-1]
    print(f"Anonymized image saved as: {anonymized_path}")
    return anonymized_path


def encrypt_data(data: str) -> str:
    """
    Simulate encryption of data.
    Returns encrypted string (placeholder).
    """
    print("Encrypting data...")
    time.sleep(0.3)
    return f"ENCRYPTED({data})"


def process_locally(image_path: str) -> None:
    """
    Simulate local AI processing. Only results/metadata are sent to cloud.
    """
    print("\n--- Privacy‑First Mode: Local Processing ---")
    print("Step 1: Image captured on device")
    print("Step 2: AI model runs locally")
    time.sleep(1)
    # Simulate extracting metadata only
    metadata = {
        "patient_id": "12345",
        "dr_grade": random.randint(0, 4),
        "quality_score": random.randint(60, 100),
        "lesion_count": random.randint(0, 50),
    }
    print("Step 3: Only results/metadata transmitted to cloud:")
    print(f"  Metadata: {metadata}")
    # Simulate encryption before transmission
    encrypted = encrypt_data(str(metadata))
    print(f"Step 4: Encrypted metadata sent: {encrypted}")
    print("No patient image leaves the device.\n")


def process_cloud(image_path: str) -> None:
    """
    Simulate cloud processing: full image is sent after anonymization and encryption.
    """
    print("\n--- Cloud Processing Mode (for comparison) ---")
    print("Step 1: Image captured")
    print("Step 2: Anonymization")
    anonymized = anonymize_image(image_path)
    print("Step 3: Encryption")
    encrypted_image = encrypt_data(f"image:{anonymized}")
    print(f"Step 4: Transmit encrypted image: {encrypted_image}")
    print("Step 5: Cloud AI processes and returns result.\n")


def run_privacy_demo(image_path: str = "data/raw/10_left.jpeg"):
    """
    Demonstrate both modes and show data minimization benefits.
    """
    print("="*60)
    print("PRIVACY‑FIRST ARCHITECTURE DEMONSTRATION")
    print("="*60)

    # Show local processing
    process_locally(image_path)

    # Show cloud processing (for comparison)
    process_cloud(image_path)

    print("\nComparison:")
    print("  Local mode: Only metadata transmitted; image never leaves device.")
    print("  Cloud mode: Full image transmitted (anonymized + encrypted).")
    print("Data minimization in local mode reduces privacy risks.")
    print("="*60)