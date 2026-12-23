# Project report folder

| File | What it is |
|---|---|
| `1_RetinaScan_Report.docx` | The full report. Start here |
| `2_Feature_Audit.md` | Every feature: before, what was done, now |
| `3_Simulated_Clinical_Review.md` | Review written by an AI acting as an eye doctor. Not a real doctor |
| `4_Research_Notes.md` | 63 sources, with how each one was checked |
| `figures/`, `screenshots/` | Pictures used in the report |

The numbers come from `outputs/evaluation/`. To rebuild the report after a new test, run
`scripts/tools/build_figures.py` (project Python) and `scripts/tools/build_report.py` (a Python with `python-docx`).
