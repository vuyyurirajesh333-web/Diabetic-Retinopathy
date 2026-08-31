import sys
from src.report.report_generator import generate_clinical_report

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python run_report.py <path_to_image>")
        sys.exit(1)
    report = generate_clinical_report(sys.argv[1])
    print(report)