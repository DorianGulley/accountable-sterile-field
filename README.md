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

## Improvement arms (ideas 1 and 4)

The template can run improvement arms instead of the baseline. Set `ARMS` in the
configuration cell; the notebook's "Improvement-arm settings" section explains each option.
Model, weights, decoding, frames and server flags stay as in the baseline, and the kit is not
modified: the arm scripts transform the kit builder's `requests_qwen.jsonl`.

| Arm | Change | Script |
|---|---|---|
| `4` | grounded context: the condition's zone/phase lines framed as position information, plus fixed usage rules | `make_arms.py`, then the kit's `vm/run_units.py` |
| `1` | evidence first: one context-free extraction per window, then a text-only decision with the original context | `make_arms.py`, `run_two_stage.py` |
| `1+4` | the same shared extraction, then a decision with the grounded context | `make_arms.py`, `run_two_stage.py` |

All prompt text lives in [`scripts/arms_lib.py`](scripts/arms_lib.py); its `PROMPT_VERSION`
hash is saved with the outputs. Change prompts only on the development split, then use a new
`RUN_ID` for the test split.

Score each arm and the existing baseline on the same windows, then compare:

```bash
R=notebooks/qwen_benchmark_runs/<arms RUN_ID>/results
K=notebooks/qwen_benchmark_runs/<arms RUN_ID>/student_kit_v2.tgz
for arm in 4 1 1+4; do
  .venv/bin/python scripts/analyze_baseline.py --results $R/out_arm-$arm.jsonl --kit $K \
    --conditions C3 --qids-file $R/selection.json --out results/arms/arm-$arm
done
.venv/bin/python scripts/analyze_baseline.py --results <baseline>/out_qwen_bf16.jsonl --kit $K \
  --conditions C3 --qids-file $R/selection.json --out results/arms/baseline
.venv/bin/python scripts/compare_arms.py baseline=results/arms/baseline arm-4=results/arms/arm-4 \
  arm-1=results/arms/arm-1 arm-1+4=results/arms/arm-1+4 --out results/arms/comparison.md
```

Offline tests: `python3 -I tests/test_arms.py` (no network, GPU or course data).

### C4 evidence-first arm (`evidence-c4`)

Implements [`docs/c4_evidence_first_handoff.md`](docs/c4_evidence_first_handoff.md) in
[`scripts/evidence_c4.py`](scripts/evidence_c4.py) with the companion structural schema
[`scripts/c4_evidence.schema.json`](scripts/c4_evidence.schema.json). Set `ARMS = ["evidence-c4"]`
(it always runs on C4). The prompts are the handoff's text verbatim (checked by a test). On the VM it
installs `jsonschema`, builds immutable per-window manifests, reports estimated over-limit extraction
parts in `arms/evidence_c4_make.json`, and runs a structured-output smoke test before any long work.
Failed and over-limit units carry an `error` and are scored as invalid, never as E.

Score against the original C4 on identical windows, and look at 32 s windows separately:

```bash
.venv/bin/python scripts/analyze_baseline.py --results $R/out_arm-evidence-c4.jsonl --kit $K \
  --conditions C4 --qids-file $R/selection.json --out results/arms/evidence-c4
```

Offline tests: `python3 -I tests/test_evidence_c4.py` (needs `jsonschema`).
