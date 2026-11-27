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

For the human physical-evidence benchmark, open the local [labeling studio](http://127.0.0.1:8768/).
Start it with `.venv/bin/python scripts/physical_labeler.py` if needed.
The [labeling guide](docs/physical_evidence_labeler.md) explains the five-clip pilot,
20-clip A–E sample, observation controls, autosave and JSON/CSV export.

The A–E evidence-first subset experiment stopped without a validated improvement;
confirmation was not run. See [the experiment record](docs/multiclass_subset_experiment.md)
for the flat-versus-graph comparison and failure analysis. Local all-class tables,
charts and a read-only review notebook are preserved with the numbered subset runs.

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

For the agreed Strategy 2 experiment, use **`ARMS = ["evidence-c4"]`**, not `['1']`.
The local working notebook is `notebooks/qwen_evidence_c4.ipynb`: it selects C4 and
development sessions, has a new run ID, and remains in preview mode. Researcher
working notebooks are ignored by Git. The reusable template keeps its baseline default.

#### Recovery and cached evidence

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
to bypass a changed extraction configuration. By default evidence is cached after a full window's
extraction succeeds. The supervised cloud worker can enable `--cache-parts` to
durably preserve and validate individual completed parts across Spot interruptions.

The estimated context-size warning remains unresolved for longer clips. These recovery
changes do not establish that the default token caps fit the server or that accuracy
improves; check actual token capacity before a paid pilot.

Score against the original C4 on identical windows, and look at 32 s windows separately:

```bash
.venv/bin/python scripts/analyze_baseline.py --results $R/out_arm-evidence-c4.jsonl --kit $K \
  --conditions C4 --qids-file $R/selection.json --out results/arms/evidence-c4
```

Offline tests: `python3 -I tests/test_evidence_c4.py` (needs `jsonschema`).

### Idea 5: temporal graph pilot

The actor-bound follow-up completed 40,264/40,264 queries over 2,840 windows and
20,023 people, with zero query failures and two recovered Spot interruptions.
The C-only supplement recovered 28 correct C detections but added 59 false alarms
and one wrong violation class. Class accuracy fell from 84.73% to 84.58%; macro-F1
rose from 20.24% to 26.24%, and C recall rose from 0% to 46.67%. Held-out test
accuracy also fell (84.70% to 84.48%). The earlier clean 135-person confirmation
had five recoveries and no new false alarms, so its precision did not generalize.
This is a mixed result, not an overall accuracy win. Baseline and hybrid outputs
remain separate under `notebooks/qwen_benchmark_runs/temporal-actor-contact-full-001`.
See `analysis_merged_fields/final_summary.json`, `split_report.json`, and
`corrections.csv` there, and `docs/focused_graph_trial.md` for method and limits.

The all-class reanalysis is in that run's `all_class_comparison/report.html`,
with full/test precision, recall and F1 for A–E, metric deltas, confusion matrices,
and PNG/SVG figures. `scripts/analyze_baseline.py --baseline-results REFERENCE`
adds paired comparison tables while preserving the existing scoring rules.
`scripts/render_class_comparison.py RUN_DIR/all_class_comparison` regenerates the
visual report (requires matplotlib). Each report records source/input checksums;
the rerun reproduces the frozen aggregate scores exactly.

The working review notebook is `notebooks/qwen_temporal_rules_c4.ipynb`. It reads
saved local results and makes no cloud calls. The completed development pilot is
`notebooks/qwen_benchmark_runs/temporal-c4-smoke-005`: two 3-second and two 8-second
windows, 29 people, three labeled violations. All four extraction records passed
validation; the graph resolved zero people and recovered none of the labeled
violations. The full dataset was not launched. Temporary cloud resources were
removed after verifying local evidence, checkpoints, provenance and checksums.

The pipeline's current visual contract is in `scripts/graph_evidence_contract.py`.
Qwen returns at most 20 compact visual facts; code assigns IDs/types/source labels
and computes conservative uncertainty metadata. Literal C4 zone annotations are
read locally; no event is inferred merely from zone membership or a zone change.
Unmentioned people and unknown relationships never become E. The compact contract
avoids repeating per-person metadata on the GPU, including clips with 40 expected IDs.

`scripts/temporal_cloud_worker.py` runs the extraction-only job against the cached
baseline package. `scripts/temporal_cloud_control.py` installs an isolated run on
an existing VM and starts the local recovery supervisor, with an optional Spot
capacity wait. `scripts/qwen_full_supervisor.py` snapshots evidence/attempts/parts,
resumes after interruptions and stops terminal compute. No classifier GPU stage
is used. `--cache-parts` durably preserves completed extraction parts; `--serial-long`
keeps long requests from competing for the KV cache while short windows share workers.

To reproduce the local analysis from saved outputs:

```bash
.venv/bin/python scripts/assess_temporal_pilot.py \
  notebooks/qwen_benchmark_runs/temporal-c4-smoke-005 \
  --kit notebooks/qwen_benchmark_runs/full-v2-001/student_kit_v2.tgz \
  --baseline notebooks/qwen_benchmark_runs/full-v2-001/results/out_qwen_bf16.jsonl
```

This validates evidence again, constructs temporal graphs, reports person coverage
and scores the same C4 windows for the graph and baseline. All abstentions remain
in denominators. `pilot_decision.json` records the go/no-go decision, bound to the frozen
`pilot_assessment_at_decision.json`. Rerunning analysis regenerates computed
diagnostics without changing those saved decision artifacts.

See `docs/temporal_rules_smoke.md` for semantics, provenance and pilot limitations.
The failed early interfaces and their logs remain under separate local run IDs.
Offline verification: `.venv/bin/python -I -m unittest discover -s tests`.
