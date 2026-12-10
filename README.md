# Accountable Sterile Field

Code for a leak-free benchmark of sterile-field breach detection (classes A–D, E = no breach) on the course kit's
operating-room videos. It compares three approaches against zero-shot Qwen3-VL-8B:

| approach | what decides each person's class |
|---|---|
| **Zero-shot Qwen** (reference) | Qwen3-VL-8B answering the kit's C4 prompt |
| **Qwen-only layer** | a trained model on 9 Qwen numbers per person: the C4 class probabilities (A–E) and P("yes") for four per-breach probe questions |
| **Track-feature classifier** | gradient boosting on features from our own person tracks (zones, motion, proximity); no Qwen |
| **Hybrid** | the classifier's track features plus the 9 Qwen numbers |

Full method, checks and results: [`docs/leakfree_benchmark.md`](docs/leakfree_benchmark.md).

## Why a new benchmark
The kit's person boxes give away the labels: breach people carry ground-truth boxes, which appear only during the
breach. Every method input here is therefore built from raw frames: RT-DETR person detection, our own tracker and
a per-session floor-zone map. The kit is used only to score.

## Headline (18 held-out test sessions)
Run `scripts/leakfree_report.py` for every number with 95% ranges, paired differences and the agreed success gate
(`notebooks/qwen_benchmark_runs/leakfree-benchmark-001/report/tables.md`).

| system | macro A–D F1 | false alarms | beats zero-shot (gate) |
|---|---|---|---|
| Zero-shot Qwen | 2.0 | 17.2% | — |
| Qwen-only layer | 1.8 | 5.1% | no |
| Track-feature classifier | 12.2 | 4.8% | yes |
| Hybrid | 10.0 | 9.7% | yes (does not beat the classifier) |

The test sessions were used twice: once for the classifier, then once for the two Qwen layers.

## Layout
| path | role |
|---|---|
| `scripts/leakfree_common.py` | paths, session split (`DEV`, `CONF`, `NEW_TRAIN`, `NEW_TEST`), shared helpers |
| `scripts/leakfree_frames.py`, `leakfree_stream_detect.py`, `leakfree_detect.py` | frames and RT-DETR person detection |
| `scripts/leakfree_track.py` (+ `heuristic_calibration.py`) | tracking, zone map, kit-format zone lines |
| `scripts/leakfree_build_c4.py`, `leakfree_cloud.sh`, `leakfree_watch.sh` | kit-identical C4 requests and the zero-shot Qwen run |
| `scripts/leakfree_run_lp.py`, `leakfree_run_lp_all.sh`, `leakfree_cloud_lp.sh`, `leakfree_watch_lp.sh`, `leakfree_stream_frames.py` | the Qwen run with token probabilities and probes |
| `scripts/leakfree_learned.py`, `leakfree_confirm.py`, `leakfree_bcd.py` | track-feature classifier (step 3) and B/C/D development |
| `scripts/leakfree_qwen_layer.py` | Qwen features, Qwen-only and hybrid designs, freezing |
| `scripts/leakfree_score.py` (+ `analyze_baseline.py`), `leakfree_bootstrap.py` | scoring and paired cluster bootstrap |
| `scripts/leakfree_report.py` | write-up tables from saved predictions |
| `scripts/leakfree_audit_csupp.py` | audit of an earlier result that used the leaky kit boxes |

Code for the paper's later sections (the zero-shot six-condition run, the evidence-first pilots, the fact-extractor
comparison and the physical-evidence benchmark):

| path | paper section | role |
|---|---|---|
| `templates/qwen_benchmark_template.ipynb`, `scripts/qwen_full_supervisor.py`, `qwen_full_upload.py`, `qwen_output_recovery.py` | §5.1 | the six-condition zero-shot run on a Spot L4 (scored with `analyze_baseline.py`) |
| `scripts/evidence_c4.py`, `c4_evidence.schema.json`, `start_server_evidence_c4.sh`, `compare_arms.py`; `docs/c4_evidence_first_handoff.md` | §4.3, §5.3 | evidence-first prompting (extract T/F/U facts, then classify from text); both pilots |
| `scripts/prepare_neutral_workspaces.py`, `neutral_workspace_probe.py`, `assess_neutral_workspaces.py` | §4.4 | Qwen proposals of candidate field regions |
| `scripts/prepare_physical_actors.py`, `physical_multiclass_probe.py`, `physical_probe_client.py`, `physical_multiclass_rules.py`, `assess_physical_subset.py` (+ `prepare_grounded_subset.py`, `grounded_multiclass_probe.py`, `multiclass_client.py`, `multiclass_probe.py`, `multiclass_rules.py`, `graph_evidence_contract.py`, `actor_contact_probe.py`, `deploy_grounded_subset.py`, `temporal_cloud_control.py`) | §4.4, §5.4 | Qwen3-VL-8B per-person physical facts and the fixed rules; `docs/multiclass_subset_experiment.md` |
| `scripts/gold_guided_prepare.py`, `gold_guided_diagnostics.py`, `gold_guided_gate.py`, `pose_keypoint_extract.py`, `pose_facts.py`, `metric_facts.py`, `vlm_resolution_probe.py`, `vlm_facts.py`, `stage2_pipeline.py` | §4.4, §5.4 | swapping fact sources (pose, track motion, geometric and metric proximity, Qwen3-VL-4B at two resolutions) under fixed rules; `docs/gold_guided_extraction_stage1.md` |
| `scripts/prepare_physical_labeling.py`, `physical_labeler.py`, `tools/physical_labeler/` | §4.5, §5.5 | the physical-evidence benchmark: clip selection and the local labeling tool; `docs/physical_evidence_labeler.md` |

Run data (frames, tracks, predictions, receipts) lives under the git-ignored
`notebooks/qwen_benchmark_runs/leakfree-benchmark-001/`; the course kit is not redistributed.

## Setup and tests
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests
LEAKFREE_VERSION=v2 .venv/bin/python scripts/leakfree_report.py   # needs the run directory
```

Other earlier experiments not used in the paper (improvement arms 1, 4 and 1+4, temporal-graph
pilots, workspace-verification probes) are preserved at the tag `archive/pre-cleanup-2026-11-30`.
