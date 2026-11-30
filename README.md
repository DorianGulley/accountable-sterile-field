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

Run data (frames, tracks, predictions, receipts) lives under the git-ignored
`notebooks/qwen_benchmark_runs/leakfree-benchmark-001/`; the course kit is not redistributed.

## Setup and tests
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests
LEAKFREE_VERSION=v2 .venv/bin/python scripts/leakfree_report.py   # needs the run directory
```

Earlier experiments (improvement arms, evidence-first and temporal-graph pilots, the physical-evidence labeler,
the full-run notebook) are preserved at the tag `archive/pre-cleanup-2026-11-30`.
