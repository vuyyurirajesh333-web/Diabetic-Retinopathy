import sys
from src.triage.triage import run_triage, print_triage_summary

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python run_triage.py <path_to_image>")
        sys.exit(1)
    result = run_triage(sys.argv[1])
    print_triage_summary(result)