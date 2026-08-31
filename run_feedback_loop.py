import sys
from src.feedback.feedback_loop import run_feedback_loop

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python run_feedback_loop.py <path_to_image>")
        sys.exit(1)
    run_feedback_loop(sys.argv[1])