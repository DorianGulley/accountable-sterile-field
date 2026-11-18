# Accountable Sterile Field

A configurable Jupyter notebook for running the Qwen3-VL sterile-field benchmark on Google Cloud. It defaults to a small sample and supports configurable window counts or the full dataset, with cost estimates and VM lifecycle controls.

Before making edits, copy the template to an ignored working notebook:

```bash
mkdir -p notebooks
cp templates/qwen_benchmark_template.ipynb notebooks/qwen_benchmark.ipynb
```

Open `notebooks/qwen_benchmark.ipynb` in Jupyter, populate the required configuration fields, and follow its instructions. Working notebooks in `notebooks/` are ignored by Git; keep researcher-specific settings and outputs in your copy.

The full v2 working copy is `notebooks/qwen_full_baseline_v2.ipynb`. It uses
`scripts/qwen_full_supervisor.py` for five-minute snapshots and Spot recovery, and
`scripts/qwen_full_upload.py` for full-output validation, checksum-verified
submission and an upload receipt required before normal VM deletion. The notebook
starts in preview mode; review its current price and remaining-credit fields before
live execution. Keep the local supervisor running on an awake laptop or in tmux/screen.

## Essential baseline analysis

[`scripts/analyze_baseline.py`](scripts/analyze_baseline.py) prints readable Markdown
tables and saves `report.md`, CSV tables, `failure_cases.csv`,
and input checksums in `provenance.json`. It reads local results and ground truth
from the trusted course kit; it does not change results or execute kit scripts.
The kit contains a pickle, so use only the course-provided archive.

From this repository, install the ground-truth loading dependencies and run:

```bash
.venv/bin/python -m pip install pandas numpy
.venv/bin/python scripts/analyze_baseline.py \
  --results notebooks/qwen_benchmark_runs/full-v2-001/results/out_qwen_bf16.jsonl \
  --kit notebooks/qwen_benchmark_runs/full-v2-001/student_kit_v2.tgz \
  --out results/baseline-analysis
```

If needed, create the environment first with `python3 -m venv .venv`. Change input
paths for another run. Open `results/baseline-analysis/report.md` for the report;
CSV files preserve unrounded values and can be opened in a spreadsheet. Rerunning
replaces the generated files in the selected output directory.

Tables cover response validity and retries, binary violation detection, class
accuracy and macro-F1, per-class precision/recall/F1, A–E confusion matrices with
an explicit INVALID column, temporal localization, duration breakdowns, and
failure counts. `by_condition.csv` contains the complete summary. Rates are
fractions from 0 to 1. The report explains denominators and scoring conventions.

Every kit window is expected in each selected condition. Missing units count as
invalid and incorrect; duplicates and unknown units stop the script. For a run
that intentionally contains only selected conditions, pass e.g.
`--conditions C0 C4`. Other known conditions in the input are then ignored.
A subset of windows will still be evaluated against the full kit scope.

Valid class labels are scored even if timestamps are malformed. Missing/invalid
class labels never become “no violation.” Failure cases identify observable
errors for review; causal explanations require inspecting the source frames.
Results are descriptive, without confidence intervals or significance tests.
