def print_external_validation():
    print("\n" + "=" * 70)
    print("EXTERNAL VALIDATION")
    print("=" * 70)
    print(
        "Hardcoded performance claims have been removed.\n"
        "Messidor grades.csv in this repository was generated with random labels\n"
        "for demonstration and must NOT be used to report clinical accuracy.\n\n"
        "To run a real external evaluation:\n"
        "  1. Provide adjudicated labels in CSV form (image, grade).\n"
        "  2. Execute: python -m src.evaluation.evaluate_external\n"
        "  3. Report only metrics computed from that run.\n"
    )
    print("Status: External clinical validation metrics — Not available")
    print("=" * 70)
