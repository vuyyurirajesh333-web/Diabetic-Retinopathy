import sys
from src.enhancement.enhancement_validation import run_enhancement_validation

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python run_enhancement.py <path_to_image>")
        sys.exit(1)
    run_enhancement_validation(sys.argv[1])