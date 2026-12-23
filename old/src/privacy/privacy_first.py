"""
Privacy demonstration helpers.

These functions illustrate intended privacy-preserving workflow patterns.
They do NOT provide real cryptographic anonymization or encryption.
"""


def anonymize_image(image_path: str) -> str:
    print(f"[DEMO ONLY] Would anonymize image metadata for: {image_path}")
    return f"outputs/anonymized_placeholder_{image_path.split('/')[-1]}"


def encrypt_data(data: str) -> str:
    print("[DEMO ONLY] Encryption is not implemented. Returning placeholder token.")
    return f"PLACEHOLDER_ENCRYPTED({data[:32]}...)" if len(data) > 32 else f"PLACEHOLDER_ENCRYPTED({data})"


def process_locally(image_path: str) -> None:
    from src.core.pipeline import run_screening

    print("\n--- Privacy-aware local processing (real local inference) ---")
    result = run_screening(image_path=image_path, include_gradcam=False)
    metadata = {
        "screening_id": result["screening_id"],
        "dr_grade": result["grading"].get("grade"),
        "quality_score": result["quality"].get("overall"),
        "decision": result.get("decision"),
    }
    print("Local AI result metadata only (image stays on device in this demo):")
    print(metadata)
    print("Note: No real secure transport layer is configured.")


def process_cloud(image_path: str) -> None:
    print("\n--- Cloud processing ---")
    print("No cloud endpoint is configured. Status: Not available.")


def run_privacy_demo(image_path: str = "data/raw/10_left.jpeg"):
    print("=" * 60)
    print("PRIVACY WORKFLOW DEMONSTRATION")
    print("=" * 60)
    process_locally(image_path)
    process_cloud(image_path)
    print("=" * 60)
