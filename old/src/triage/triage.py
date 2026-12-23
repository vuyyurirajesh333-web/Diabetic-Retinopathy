"""Triage engine — delegates to unified screening pipeline."""
from src.core.pipeline import run_screening, run_triage


def assess_lesion_evidence(lesion_result) -> str:
    total = lesion_result.total_lesions
    density = lesion_result.density_per_million
    if total > 50 or density > 300:
        return "STRONG"
    if total > 10 or density > 100:
        return "MODERATE"
    return "WEAK"


def print_triage_summary(result: dict):
    print("\n" + "=" * 50)
    print("TRIAGE ENGINE")
    print("=" * 50)
    print(
        f"Image quality       {result['quality']['label']} "
        f"(overall: {result['quality']['overall']:.0f}%)"
    )
    print(f"DR severity         LEVEL {result['grade']} ({result['grade_name']})")
    print(f"Confidence          {result['confidence']*100:.0f}%")
    print(f"Uncertainty         {result['uncertainty']}")
    print(f"OOD                 {result['ood']}")
    print(f"Domain shift        {result['domain_shift']}")
    print(f"Lesion evidence     {result['lesion_evidence']}")
    print("-" * 50)
    print(f"DECISION: {result['decision']}")
    print(f"Reason: {result['reason']}")
    print("=" * 50)
