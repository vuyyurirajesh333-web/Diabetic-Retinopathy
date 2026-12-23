# Preparing verified Messidor / Messidor-2 labels

The images under `data/raw/messidor/` may ship with a **demo** `grades.csv` produced by `scripts/data/create_messidor_grades.py` (fixed `random.seed(42)`, 20 files). That file has **random grades** and must **not** be used for accuracy, kappa, or regulatory claims.

`scripts/tools/run_messidor_evaluation.py` refuses to run until labels are explicitly marked as official.

## Official label sources

| Dataset | Typical access | Grade scale |
|---------|----------------|-------------|
| **Messidor** | [Messidor program](https://www.adcis.net/en/third-party/messidor/) (ADCIS / ENS Paris) | 0–3 (sometimes mapped to 5-class DR) |
| **Messidor-2** | Often bundled with publications; also via [EyePACS-related releases](https://www.kaggle.com/datasets) and ADCIS | 0–3 or 5-class mappings |

Obtain adjudicated clinician labels under the dataset license. Do not scrape or guess grades from filenames.

## Required CSV format

Place adjudicated labels at:

`data/raw/messidor/grades.csv`

Required columns:

| Column | Description |
|--------|-------------|
| `image` | Filename matching a file in `data/raw/messidor/` (e.g. `20051020_43808_0100_PP.png`) |
| `grade` | Integer DR grade **after** you document your mapping into the model’s 0–4 scale |
| `label_source` | Must be the literal string `official` on **every** row |

Example header:

```csv
image,grade,label_source
20051020_43808_0100_PP.png,0,official
```

### Grade mapping (document in your study protocol)

Messidor native labels are often 0–3 (R0–R3). The RetinaScan fusion grader was trained on APTOS-style **0–4** classes. Before evaluation, map Messidor grades consistently, e.g.:

- Identity map if you already use a 0–4 Messidor-2 release
- Or a documented table from R0–R3 → {0,1,2,3,4}

Record the mapping in `outputs/messidor_metrics.json` metadata when you run evaluation.

## Alternative: sidecar verification marker

Instead of per-row `label_source`, you may create an empty marker file:

`data/raw/messidor/messidor_labels.verified`

Contents (plain text) should state **provenance**, for example:

```text
source=Messidor-2 official adjudication
obtained=2026-01-15
license=ADCIS Messidor-2 terms
mapping=see prepare_messidor_labels.md
```

The evaluation script treats the marker as human attestation that `grades.csv` is not the random demo file.

## Workflow

1. Remove or archive any demo `grades.csv` from `create_messidor_grades.py`.
2. Add real `grades.csv` (with `label_source=official`) **or** add `messidor_labels.verified` after manual review.
3. Run:
   ```bash
   .venv/Scripts/python.exe scripts/tools/run_messidor_evaluation.py
   ```
4. Inspect `outputs/messidor_metrics.json` — cite only metrics from that artifact.

## Optional internal check (APTOS processed test)

Real APTOS competition labels live at `data/processed/aptos/test/labels.csv` (not Messidor). To run an **internal** sanity check (not external validation):

```bash
.venv/Scripts/python.exe scripts/tools/run_messidor_evaluation.py --aptos-processed-test
```

This writes `outputs/aptos_processed_test_metrics.json`.