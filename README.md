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

## Idea 1: C4 evidence first (`evidence-c4`)

This branch isolates idea 1. The template's only improvement option is `ARMS = ["evidence-c4"]`;
an empty list keeps the normal baseline run. Model, weights, BF16, frames, 5 fps, resolution,
server flags and scoring stay as in the baseline, and the kit is not modified.

Implements [`docs/c4_evidence_first_handoff.md`](docs/c4_evidence_first_handoff.md) in
[`scripts/evidence_c4.py`](scripts/evidence_c4.py) with the companion structural schema
[`scripts/c4_evidence.schema.json`](scripts/c4_evidence.schema.json). Set `ARMS = ["evidence-c4"]`
(it always runs on C4). The prompts are the handoff's text verbatim (checked by a test). On the VM it
installs `jsonschema`, builds immutable per-window manifests, reports estimated over-limit extraction
parts in `arms/evidence_c4_make.json`, and runs a structured-output smoke test before any long work.
Failed and over-limit units carry an `error` and are scored as invalid, never as E.

The local working notebook is `notebooks/qwen_evidence_c4.ipynb`: it selects C4 and
development sessions, has a new run ID, and remains in preview mode. Researcher
working notebooks are ignored by Git. The reusable template keeps its baseline default.

### Changes after the first pilot (pilot-evidence-c4-004)

The first 16-window dev pilot ran end to end but recorded zero facts: the model pretty-printed its JSON
(about 40% whitespace), listed every frame ID for every person in `coverage`, ran out of output room,
and on retry returned an empty `facts` list, which passed validation. Changes:

- **Compact JSON on the server.** Idea-1 runs start vLLM with
  [`scripts/start_server_evidence_c4.sh`](scripts/start_server_evidence_c4.sh): the kit's exact
  `start_server.sh qwen` flags plus `--structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}'`
  (vLLM accepts `disable_any_whitespace` only with an explicit xgrammar or guidance backend). The smoke
  test now fails the run if JSON is not compact.
- **Fewer frame citations.** `coverage` cites at most 3 representative frames per person; a fact at most 4.
- **No empty-evidence escape.** A person with no facts must list at least one unresolved domain.
  A cut-off answer is told to be shorter, not emptier.
- **Slimmer classifier input.** The frame catalog is `{frame_id: t}`; validated evidence omits the
  always-complete `checked` lists, empty citation lists and empty notes. Fact IDs are unchanged.
- **Provenance.** These rules are hashed (`extract_rules`, `classify_view`), so caches made under the
  first pilot's rules are never reused. Use a new `RUN_ID`.
- **VM login.** `VM_USER` (for example `"miles"`) when the laptop username is refused by the VM.

Still open: a 32 s window with 8 people fits the 15,000-token classification limit only up to about two
facts per person per part. More evidence than that needs a design choice (cap facts, shorten the
commentary in classification, or raise `--max-model-len`).

### Recovery and cached evidence

Successful matching units are skipped on resume. Failed units remain in the scoring
file as invalid until explicitly retried. The notebook's evidence-c4 invocation
passes `--retry-failed`, so relaunching an interrupted run retries failures and
unfinished units while retaining successes. To do this directly with an already
running server:

```bash
MODEL_ID=Qwen/Qwen3-VL-8B-Instruct python scripts/evidence_c4.py run \
  --arms-dir /data/runs/<RUN_ID>/arms --out-dir /data/runs/<RUN_ID> --retry-failed
```

If classification failed after extraction succeeded, only classification is repeated.
A retry atomically replaces the prior scoring row; there is always one current row
per window. Attempts and classifier audits retain their history. Before writing,
the runner quarantines an interrupted final JSONL write under `recovery/` and saves
the original bytes. Interior corruption and duplicate scoring/cache rows stop recovery.

Caches record input, extraction prompt/schema, model/server identity, decoding settings,
and an evidence checksum. Cached evidence is validated again before reuse. Changed
inputs or extraction settings require a new output directory; older caches without
provenance are rejected. Nothing is silently relabeled as E or credited to new prompts.

To change only the classifier prompt or output cap, use `--reclassify` in the same
directory. Compatible extraction evidence is reused, while predictions and classifier
provenance are updated. Extraction provenance remains unchanged. Do not use this flag
to bypass a changed extraction configuration. Evidence is cached after a full window's
extraction succeeds; saving individual completed parts is not implemented yet.

The estimated context-size warning remains unresolved for longer clips. These recovery
changes do not establish that the default token caps fit the server or that accuracy
improves; check actual token capacity before a paid pilot.

Score against the original C4 on identical windows, and look at 32 s windows separately:

```bash
.venv/bin/python scripts/analyze_baseline.py --results $R/out_arm-evidence-c4.jsonl --kit $K \
  --conditions C4 --qids-file $R/selection.json --out results/arms/evidence-c4
```

Offline tests: `python3 -I tests/test_evidence_c4.py` (needs `jsonschema`).
