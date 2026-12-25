# Operation Paris — Ghost Taxi Pipeline

End-to-end, reproducible pipeline implementing the full Operation Paris workflow from raw CSVs to `outputs/submission.csv`, plots, cleaning log, network analysis, bonus predictions, and a 5-page report draft.

## Structure

```text
data/raw/          train.csv, test.csv, sample_submission.csv (never edit)
src/config.py      paths, seeds, constants, schema normalization
src/first_look.py  Step 1: raw text-mode audit & schema checks
src/clean.py       Step 2 (Mission 1): 15 cleaning checks, shift & target rebuild, log
src/eda.py         Step 3 (Mission 2): 7 plots, unusual day, lying-column test
src/network.py     Step 4 (Mission 3): meeting detection, Monte Carlo test, look-alikes, timeline
src/model.py       Step 5 (Mission 4): leak-free features, split, models, diagnostics, submission
src/bonus.py       Step 6 (Bonus): test-period meetings & impacted row_ids
src/report.py      Step 7: compiles outputs/report_draft.md (5-page outline)
run_all.py         runs everything in order from raw files
outputs/           plots/, cleaning_log.csv, submission.csv, bonus.md, summaries
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place the unmodified raw files inside `data/raw/`:
- `data/raw/train.csv`
- `data/raw/test.csv`
- `data/raw/sample_submission.csv`

## Run

```bash
python3 run_all.py
```

Optional flags:
- `--raw-dir PATH` — override raw CSV location (defaults to `data/raw`)
- `--output-dir PATH` — override output location (defaults to `outputs`)
- `--n-shuffles N` — Monte Carlo shuffles for network detection (default `1000`, minimum `1000`)
- `--stop-after STEP` — stop after one of: `first_look`, `clean`, `eda`, `network`, `model`, `bonus`, `report`
- `--dry-check` — verify directory structure and config without reading CSVs

## Guarantees

- Every threshold, median, imputation statistic, and model is fit on **train only**.
- No test row with `to_predict = 1` is ever dropped.
- No taxi ID is hard-coded anywhere; the network is discovered purely by code.
- Features use only the current and earlier rows of the same taxi, verified automatically by a shift-truncation leakage test.
- `outputs/submission.csv` is validated against `sample_submission.csv` (row count, ID order, column names, zero NaNs).
