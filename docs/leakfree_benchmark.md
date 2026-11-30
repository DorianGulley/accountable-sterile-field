# Leak-free benchmark (v1 + v2)

Run directory: `notebooks/qwen_benchmark_runs/leakfree-benchmark-001/`

## Why it exists
The course kit's person tracks give away the labels:
- **Box provenance.** Breach people carry `src='gt'` boxes. In the development sessions, 163 of 168 people with any `gt` box are breaches, and 0 of 2,071 tracker-only people are.
- **Timing.** All 4,379 `gt` boxes on breach people lie inside the annotated interval ±0.2 s. The tracker covers only about 5% of breach-interval frames.
- **Zone lines.** The per-frame zone membership on `gt` frames, and the C3/C4 zone lines built from it, describe the event. For example, back_table appears on 3.9% of `gt` frames vs 0.1% of tracker frames.

The kit draws every box with an ID tag, so even the zero-shot VLM sees a tag appear exactly during a breach. A model trained on these inputs can learn the leak: three crude box statistics reach AUC 0.79.

## What changed: method inputs come only from raw frames
| Input | Kit | Leak-free v1 |
|---|---|---|
| Person boxes | skeleton tracker + `gt` boxes on breach intervals | RT-DETR R50 (COCO person, score ≥ 0.5) on every frame, the same for everyone |
| Tracks and IDs | kit P-ids | Hungarian IoU tracking with a centre-distance fallback (gap ≤ 8 frames, gaps ≤ 3 interpolated, length ≥ max(5, 10% of frames)); IDs P1…Pk by first appearance |
| Zone membership and lines | kit per-frame zones | Per-session kNN floor-zone map fitted on tracker-frame zones only (held-out accuracy 95.6–99.7%). Applied to our foot point, estimated from the head via the people-as-rulers fit when legs are occluded. Lines use the kit's exact run-length format, which reproduces 4,456 of 4,456 kit lines from kit zones. |
| Frames | 4K → 512×288 | 4K → 1280×720 store → 512×288 (LANCZOS both times) |
| Prompt, colors, font, chunking, phase, commentary | kit | unchanged (kit `build_requests.py` and `prompts_v6.py` imported as-is) |

Scope:
- **Development:** all 304 windows of S017, S035, S037, S041, S060.
- **Confirmation:** all 341 windows of S034, S040, S056, S061, S066.

That's 645 windows, 16,875 frames and 3,107 tracked people.

## Scoring (gold read only in `scripts/leakfree_score.py`)
- **Association.** Each track goes to the gold person whose supplied boxes it overlaps best. The overlap score is horizontal IoU × the fraction of our box inside the gold box padded by 15%, because kit boxes are amodal while ours cover the visible body. The score is averaged over ≥ 3 shared frames and must be ≥ 0.3.
- **Fragments.** A gold person may own several track fragments, and is flagged if any fragment predicts a breach.
- **Unmatched gold people** count as predicted E, because a real pipeline would not see them.
- **Breach predictions on unmatched tracks** are reported separately.
- **Denominators** are unchanged from the kit, and the per-class metrics come from the frozen `analyze_baseline.py`.
- **Ambiguity** (on a partial check): about 5% of matched tracks have a runner-up gold person within 80% of the best score; under 1% of those runner-ups have a different gold class.

## Leak audit and coverage (`coverage_audit.json`)
- **Box-statistic probe** (count, mean height, height jitter; leave-one-session-out): AUC 0.787 on kit tracks vs **0.636** on ours. The residue plausibly reflects physical differences such as occlusion and motion, not provenance.

| Class | People | Matched to a track | Interval frames tracked |
|---|---:|---:|---:|
| A | 127 | 88 (69%) | 51% |
| B | 19 | 17 | 90% |
| C | 37 | 36 | 94% |
| D | 23 | 12 | 33% |
| E | 4,250 | 2,619 (62%) | — |

Main limitation: many A and D people are heavily occluded. Of 39 unmatched A people, 9 have fewer than 5 kit frames, and only 5 are detected at score ≥ 0.5 on half their frames (14 at ≥ 0.3). A detector threshold of 0.3 would recover more people, but v1 is frozen at 0.5.

## Results: zero-shot C4 baseline (`scores/`, `receipt.json`)
Run details:
- Kit C4 prompt with Qwen3-VL-8B in bf16 on vLLM 0.31.0, the same stack as the original full run.
- All 645 windows completed: all finished with `stop`, 0 invalid, 5 needed a retry.
- The windows are identical for all three rows, and the denominators are the same for all three.
- Cells show recall/F1 in %.

| Inputs | Cohort | Acc | Violation P / R / F1 | False alarm | A | B | C | D | A–D macro F1 |
|---|---|---:|---|---:|---|---|---|---|---:|
| Kit (leaky), original C4 | dev | 82.9 | 9.5 / 15.3 / 11.8 | 11.4 | 13.0/11.0 | 18.8/6.1 | 0/0 | 6.2/3.7 | 5.2 |
| Kit (leaky), C4+C supplement | dev | 83.4 | 15.0 / 26.4 / 19.1 | 11.8 | 13.0/11.0 | 18.8/6.1 | 58.1/59.0 | 6.2/3.7 | 20.0 |
| **Leak-free, zero-shot C4** | dev | 78.6 | 10.2 / 23.3 / 14.2 | 16.0 | 16.0/9.9 | 6.2/2.5 | 0/0 | 0/0 | **3.1** |
| Kit (leaky), original C4 | conf | 82.5 | 3.1 / 25.6 / 5.5 | 16.1 | 14.8/3.3 | 33.3/2.2 | 0/0 | 0/0 | 1.4 |
| Kit (leaky), C4+C supplement | conf | 82.4 | 3.0 / 25.6 / 5.4 | 16.2 | 14.8/3.3 | 33.3/2.2 | 0/0 | 0/0 | 1.4 |
| **Leak-free, zero-shot C4** | conf | 81.7 | 3.9 / 34.9 / 7.1 | 16.9 | 11.1/2.6 | 33.3/2.6 | 0/0 | 14.3/1.9 | **1.8** |

Reading:
- Zero-shot C4 is near floor on both input sets. Removing the leak does not cause a collapse: binary violation F1 is slightly higher on leak-free inputs, and A–D macro F1 moves 5.2 → 3.1 on development and 1.4 → 1.8 on confirmation. With only 3–31 people per class, these per-class changes are within noise.
- The leak-free side gives more false alarms (16% vs 11% on development). The likely reason: our detector boxes and tags appear on everyone continuously, while kit tags sometimes appear only at event time.
- The C supplement was built on kit tracks, so it was not re-run on our tracks. Its development C gain (59 F1) does not carry over to confirmation even on leaky inputs.
- **Use the leak-free row as the reference** for any future learned or rule-based method. The A–D macro F1 targets to beat are 3.1 on development and 1.8 on confirmation. Numbers from kit tracks remain valid only for zero-shot comparisons, never for anything trained or tuned on them.

Cost: one temporary Spot L4 for about 2.3 hours, with one preemption and a resume. The VM and source snapshot were deleted after archiving. `qwen-full-v2` was not started or modified.

## Confidence intervals (`scores/bootstrap.json`, `scripts/leakfree_bootstrap.py`)
Method:
- Windows in the same session whose time spans overlap form one cluster: 187 clusters in development, 214 in confirmation.
- Clusters are resampled 2,000 times within each cohort.
- Every system is scored on the same resamples, so differences between systems are paired.
- Point estimates reproduce the frozen scorer exactly.

| System | Cohort | A–D macro F1 [95% CI] | Violation F1 [95% CI] |
|---|---|---|---|
| Leak-free zero-shot C4 | dev | 3.1 [1.6, 4.9] | 14.2 [9.7, 18.8] |
| Leak-free zero-shot C4 | conf | 1.8 [0.4, 3.7] | 7.1 [3.4, 11.3] |
| Kit C4 − leak-free (paired) | dev | +2.1 [−0.6, +5.3] | −2.5 [−7.7, +3.1] |
| Kit C4 − leak-free (paired) | conf | −0.4 [−1.9, +1.0] | −1.6 [−5.5, +2.2] |

Leaky and leak-free zero-shot C4 are statistically indistinguishable.

**Detectable effect.** Simulated gains were added to the leak-free predictions with no new false alarms. A paired gain becomes clear (95% CI above 0 in at least 4 of 5 draws) after this many extra correct person-windows:

| Cohort | A | B | C | D |
|---|---|---|---|---|
| Development | 4 | 6 | 5 | 4 |
| Confirmation | 4 of 24 misses | not achievable (only 2 misses) | 5 of 6 misses | 5 of 6 misses |

So a confirmation gain must come mostly from A. Any new false alarms raise these numbers.

## Audit of earlier results that used kit boxes (`audit_c_supplement.json`, `scripts/leakfree_audit_csupp.py`)
Every earlier pipeline chose which person-frames to query from the kit's boxes, so breach people were queried disproportionately on leaked (`gt`) frames:

| Earlier run | Queried frames on leaked boxes: breach people | Non-breach (E) people |
|---|---|---|
| C supplement (full run) | C 76% (449/594), B 40%, A 50%, D 55% | 0% (0/39,334) |
| Run-006 physical subset | 47% (60/128) | 0% (0/348) |

**C supplement.**
- Every one of its 28 correct C recoveries involved leaked-box queries, and 12 used only leaked boxes. None of its 59 false alarms did.
- Re-applying its own frozen rule without the leaked-box observations keeps only **6 of 28** recoveries and the same false alarms:
  - full dataset: C F1 30.1 → **7.3**;
  - development: 59.0 → 13.0.
- These 6 still rely on kit zone lines, so this is an upper bound for a leak-free version.
- **Conclusion:** most of its gain was leakage. It is not a valid improvement.

**Stage-1 M1+X1 recoveries** (development only, never confirmed):
- q0501 P5's only A-supporting frame was a leaked box.
- Two of q0042 P4's three supporting frames were leaked boxes.
- Treat both as leak-dependent.

**Run-006 readouts.**
- The graph readout's one B recovery (q0295 P6) had 8 of 10 queried frames on leaked boxes.
- One other recovery in the same selection, q0623 P4 (A), was queried mostly on tracker boxes (8 of 10). It still used kit zones and came alongside several false alarms.

No earlier positive result survives as clean evidence. Zero-shot C4 is the only validated reference, and its leaky and leak-free versions agree within noise.

## Step 3: small trained classifier on leak-free inputs (`scripts/leakfree_learned.py`, `scripts/leakfree_confirm.py`)
**Features**, per tracked person:
- zone time fractions, sterile fraction, sterile/unsterile switches;
- foot speed and box height;
- closest-neighbour distance (in body heights), time spent close to someone, relative speed while close;
- coverage and window length;
- optionally, the zero-shot C4 call for that person.

**Labels:** the gold class of the associated gold person. These are used for training only.

**Protocol:**
- Leave one development session out at a time.
- The decision threshold is picked by an inner leave-one-session-out on the training sessions.

Development variants (all tried before confirmation; the best value is therefore optimistic):

| Variant | Dev A–D macro F1 | Violation F1 | False alarm |
|---|---:|---:|---:|
| Zero-shot C4 (reference) | 3.1 | 14.2 | 16.0 |
| Logistic regression, with C4 feature | 6.0 | 14.0 | 31.1 |
| GBM, with C4 feature | 7.8 | 15.5 | 12.8 |
| GBM, without the zone features | 6.0 | 18.0 | 17.5 |
| GBM, without the neighbour features | 8.6 | 19.5 | 16.2 |
| **GBM, without the C4 feature (frozen)** | **9.5** | 19.3 | 11.1 |
| Logistic regression, without the C4 feature | 7.2 | 14.5 | 21.2 |
| GBM, no C4 feature, detector 0.3 tracks (step 4) | 5.1 | 14.0 | 19.0 |

- The signal is in zone and geometry features. The zero-shot C4 call adds nothing; the model is better without it.
- **Step 4 (detector threshold 0.3)** raises development A coverage from 68 to 78 of 100. However, the extra tracks are noisier and add false alarms faster than they add catches, so 0.3 was rejected.

**Frozen design:**
- GBM without the C4 feature, on v1 tracks, trained on all five development sessions.
- Threshold 0.2.
- Recorded in `learned/frozen_receipt.json` before any confirmation label was read.
- Applied to confirmation exactly once.

| Cohort | A–D macro F1 | Paired gain vs zero-shot [95% CI] | Violation F1 | False alarm | A | B | C | D |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Development (leave-one-session-out) | 9.5 | +6.5 [+2.1, +11.3] | 19.3 | 11.1% | 21.6 | 10.5 | 0 | 6.1 |
| **Confirmation (frozen, one shot)** | **7.6** | **+5.8 [−1.1, +13.4]** | 7.1 | 20.6% | 8.0 | 0 | 0 | 22.2 |

**Verdict: promising, not validated.**
- The confirmation gain points the same way, but its 95% range includes zero.
- Confirmation D F1 rests on one correct D person (1 of 2 D predictions).
- B fell from 2.6 to 0 (3 people). False alarms rose from 16.9% to 20.6%, and accuracy fell from 81.7% to 78.7%.
- Breaches are rarer in confirmation (43 of 2,217 people vs 163 of 2,239), so a threshold tuned on development over-fires there.
- Under the project's gate (no A/B/D F1 decline), the B drop alone fails it.
- The confirmation set has now been used once. Further variants scored on it lose the claim of an untouched check.

**Step 5 (re-running Qwen evidence extraction on our tracks) was not run.** The zero-shot C4 call added no value as a feature, and earlier physical-evidence arms failed on depth and distance, not on track identity. Expected value did not justify the GPU cost.

## Success criteria (agreed 2026-11-26, fixed before any v2 result)
Every comparison is paired against leak-free zero-shot C4 on the same windows. Ranges come from the cluster bootstrap (`leakfree_bootstrap.py`, 2,000 resamples, 95% percentile). A method **passes** only if all four checks pass on the held-out test cohort:

1. **Main test.** The gain in A–D macro F1 (the average of the A, B, C and D F1 scores) has a 95% range entirely above 0.
2. **Per-class guardrail.** No class shows clear harm:
   - classes with 10 or more test people: the range for that class's F1 change must reach above −5 points;
   - classes with fewer than 10: net loss of at most one correctly classified person.
3. **False-alarm guardrail.** The range for the change in false-alarm rate on true-E people must reach below +2 points.
4. **Reported, not gating:**
   - whether every class improved;
   - McNemar's exact test on people whose correctness changed (fixed vs broken);
   - violation F1, accuracy and per-class precision and recall.

The method and its threshold are frozen, with a hashed receipt, before test labels are read. The test cohort is scored once per frozen method, and every method scored on it is reported.

## v2: more sessions (pre-registered split)
**Sessions.** The other 35 sessions were sorted by number of breach people and paired. One of each pair went to test by `random.Random(2026)`, with the odd one out also going to test. The lists are in `leakfree_common.py` (`NEW_TRAIN`, `NEW_TEST`).
- **Training:** 27 sessions = v1 development + v1 confirmation (already used once) + 17 new sessions.
- **Test:** 18 new sessions: A 177, B 17, C 7, D 24 breach people (v1 confirmation had A 27, B 3, C 6, D 7).

**Pipeline.** Inputs are built exactly as in v1:
- the same frame resizing and RT-DETR detector, streamed with frames deleted after detection;
- the same tracker and detector threshold 0.5;
- per-session zone maps from tracker-frame zones only.

Select v2 with `LEAKFREE_VERSION=v2`.

**Checks.**
- All 45,543 new frames were detected (59,689 detection rows in total, no gaps).
- All 645 v1 windows are byte-identical in `tracks_v2.json`.
- Zone-map held-out accuracy is 90.5–99.7% per session (`zone_map_receipt_v2.json`).
- Breach-person coverage over all 45 sessions: A 329/428, B 53/61, C 59/60, D 31/55 (`coverage_audit_v2.json`).

**One deviation.** The clean test-session frames for the zero-shot reference were saved as 512×288 JPEG q95 from the 1280×720 q92 intermediate. v1 drew boxes on 512×288 frames made from the stored 1280 PNGs. This was done to fit the laptop disk.

**Zero-shot reference.**
- 1,127 test windows on a temporary Spot L4 (us-central1-a), booted from a read-only snapshot of the qwen-full-v2 disk: vLLM 0.31.0, Qwen3-VL-8B-Instruct.
- The run took 9,389 s, and all 1,127 outputs are unique and parseable.
- The upload was streamed and verified file by file (`pkg_v2_upload.sha256`).
- The VM and snapshot were deleted afterwards. qwen-full-v2 was not modified.

## v2 result: step 3 passes on the held-out test (`scores/bootstrap_v2_test.json`, `receipt_v2.json`)
**What was tested.** The step-3 design was unchanged: gradient boosting on track features, with no zero-shot features.
- Retrained on the 27 training sessions; leave-one-session-out macro A–D on training is 12.1.
- The threshold rule picked 0.8 (v1 picked 0.2).
- Frozen 2026-11-27 03:07:36 (`learned/frozen_receipt_v2.json`) before test labels were read, and scored once.

Test cohort: 18 sessions, 1,127 windows, 679 clusters. Support: A 177, B 17, C 7, D 24, E 7,219.

| | zero-shot C4 (leak-free) | step 3 (frozen) | change [95% range] |
|---|---|---|---|
| A–D macro F1 | 2.0 | 12.2 | **+10.3 [+4.9, +15.6]** |
| A F1 | 7.3 | 25.7 | +18.3 [+12.5, +23.8] |
| B F1 | 0.6 | 6.4 | +5.8 [−0.6, +14.7] |
| C F1 | 0.0 | 5.1 | +5.1 (1 person gained, 0 lost) |
| D F1 | 0.0 | 11.8 | +11.8 [0.0, +29.0] |
| violation F1 | 7.2 | 21.4 | +14.2 [+9.7, +18.9] |
| false alarms on E | 17.2% | 4.8% | −12.4 [−13.5, −11.2] |

**Gate.** All checks pass. Every class improved. McNemar: 1,162 people fixed vs 237 broken (p ≈ 1e−146).

**Where the gain comes from.** Mostly from far fewer false alarms: E people flagged fell from 1,242 to 350. A correct rose from 32 to 59. The small classes are still weak: B 3 correct of 17 (was 1), C 1 of 7 (was 0), D 3 of 24 (was 0). Their per-class ranges touch 0. Most breach people are still missed (A: 116 of 177 predicted E).

**Caveats.**
- The training set includes the v1 confirmation sessions, which had already been used once. No design choice was changed after that use; only the threshold was re-derived by the fixed rule.
- The kit's leaky C4 rows on these sessions (macro 1.9) are shown for reference only.

## Reproduce
```bash
.venv/bin/python scripts/leakfree_frames.py          # stream frames from the private bucket, keep 1280x720
.venv-pose/bin/python scripts/leakfree_detect.py     # RT-DETR person detections
.venv/bin/python scripts/leakfree_track.py           # tracks, zone map, C3 lines -> tracks.json
.venv/bin/python scripts/leakfree_build_c4.py        # kit-identical C4 requests on our tracks
scripts/leakfree_cloud.sh create ZONE|upload|start|status|fetch|delete   # temporary Spot L4 from a qwen-full-v2 snapshot
.venv/bin/python scripts/leakfree_score.py coverage | score-original | score out_qwen_bf16.jsonl --name zero_shot_C4_leakfree
```
```bash
# v2 (45 sessions; test = 18 new sessions)
.venv/bin/python scripts/leakfree_stream_detect.py --list && LEAKFREE_VERSION=v2 .venv-pose/bin/python scripts/leakfree_stream_detect.py
LEAKFREE_VERSION=v2 .venv/bin/python scripts/leakfree_track.py
LEAKFREE_VERSION=v2 .venv/bin/python scripts/leakfree_confirm.py      # freeze + test predictions (refuses to rerun)
LEAKFREE_VERSION=v2 .venv/bin/python scripts/leakfree_build_c4.py
LEAKFREE_VERSION=v2 scripts/leakfree_cloud.sh snapshot|create ZONE|upload|start|fetch|delete|delete-snapshot
LEAKFREE_VERSION=v2 .venv/bin/python scripts/leakfree_bootstrap.py --extra step3_gbm=RUN/learned/gbm_no_c4__confirmation_predictions_v2.jsonl --gate step3_gbm --out bootstrap_v2_test.json
# Qwen trained layer
scripts/leakfree_cloud_lp.sh snapshot|create ZONE|upload|start|fetch|delete|delete-snapshot; .venv/bin/python scripts/leakfree_stream_frames.py --upload; scripts/leakfree_cloud_lp.sh ready
LEAKFREE_VERSION=v2 .venv/bin/python scripts/leakfree_qwen_layer.py features|dev|freeze NAME
# Write-up metrics: all systems re-scored from saved predictions -> RUN/report/{tables.md,metrics.json,per_class.csv,inputs.json}
LEAKFREE_VERSION=v2 .venv/bin/python scripts/leakfree_report.py
```

## B/C/D development, training sessions only (`scripts/leakfree_bcd.py`, `bcd/`)
Leave-one-session-out over the 27 v2 training sessions; the threshold rule uses inner 5-fold grouping by session. The test sessions are not scored. Paired cluster-bootstrap ranges are against the frozen step-3 design (`base`) under the same protocol. Training support (person-windows): A 251, B 44, C 53, D 31.

| variant | macro A–D | B correct | C correct | D correct | false alarms | macro vs base |
|---|---|---|---|---|---|---|
| base (frozen step 3) | 12.4 | 5 | 18 | 2 | 6.0% | — |
| + phase | 13.8 | 8 | 19 | 2 | 5.8% | +1.4 [0.0, +3.0] |
| + B/C geometry features | 7.3 | 12 | 1 | 1 | 10.7% | −4.9 [−9.1, −1.1] |
| + D motion features | 11.0 | 6 | 17 | 1 | 8.3% | −1.3 [−3.7, +0.9] |
| + phase, plus B/C/D one-vs-rest detectors that may only relabel E | 14.0 | 14 | 19 | 2 | 6.7% | +1.6 [+0.1, +3.2] |

Regularised GBM and logistic regression on the full feature set were worse (macro 6.7–8.4).

**Findings.**
- The new geometry features do carry signal one at a time. Distance from an unsterile person's feet to the sterile floor region has AUC 0.82 for C vs E. Distance to the nearest sterile-zone person has AUC 0.73–0.80 for B, C and D.
- But adding them to the multiclass model collapses C: 44 of the 53 training C person-windows (about 26 distinct people) come from S016 and S017. There, C people are small, far-away figures in 32 s windows in the outside zone, and the base model's C detection depends on that look.
- B, C and D people are mostly missed (predicted E), not confused with each other.
- D does not move with any track feature. Our tracks reach only 31 of 55 D person-windows overall, so tracking through close passes caps it.
- The one-vs-rest variant is a small, development-level gain (B +4.2 [+0.2, +8.7]). It is not frozen or tested: the v2 test cohort has already been used once, and a gain this size (about 1–2 B people on test) is below what the test can detect.

## Qwen kept in the pipeline: a trained layer on Qwen's outputs (`scripts/leakfree_qwen_layer.py`, `qwen_layer/`)
**Inputs from Qwen (9 numbers per person).**
- Qwen3-VL-8B was rerun on all 2,840 v2 windows with the same C4 prompt and greedy decoding, recording token probabilities (`scripts/leakfree_run_lp.py`).
- From the C4 answer: the probability of each class letter A–E at the class position. For 32 s windows this is read from the part-4 answer.
- Four yes/no probes per person, one per breach definition, asked after the same frames and context. The feature is P("yes"). For 32 s windows each part is probed and the maximum is taken.

**Run checks.**
- All 14,760 people have class probabilities, and 18,624 of 18,624 probe answers are valid.
- The C4 text is identical to the earlier zero-shot runs on 1,648 of 1,772 windows (1,667 parse identically). The rest is GPU batching nondeterminism.
- Run: Spot L4 `leakfree-lp`, 12.4 h with one restart at the 12 h cap, about $5.60. VM and snapshot deleted after hash-verified fetch (`remote_outputs.txt`).

**Designs, training sessions only** (leave one session out; zero-shot is this run's own greedy text). The table gives macro A–D and correct/predicted per class.

| design | macro | A | B | C | D | false alarms |
|---|---|---|---|---|---|---|
| zero-shot Qwen | 2.5 | 53/1294 | 6/393 | 0/31 | 1/461 | 17.0% |
| step 3 (track features, no Qwen) | 12.4 | 68/495 | 5/169 | 18/108 | 2/66 | 6.0% |
| Qwen-only, GBM | 5.3 | 41/970 | 5/182 | 15/244 | 0/73 | 11.3% |
| Qwen-only, logistic regression | 6.4 | 5/119 | 10/366 | 22/230 | 3/203 | 6.9% |
| hybrid: step-3 features + Qwen, GBM | 13.5 | 94/902 | 8/173 | 22/106 | 1/43 | 8.9% |

- On training, both Qwen-only designs passed the gate against zero-shot (logistic regression: macro +1.4 to +6.3).
- The hybrid passed against zero-shot (+6.7 to +14.6) but not against step 3 (macro −1.2 to +3.4, false alarms +2.3 to +3.5).
- Frozen: `qwen_only_logreg` (threshold 0.7) and `hybrid_gbm` (threshold 0.6), with receipts written before test predictions. `qwen_only_gbm` was not frozen or tested.

**Test result. This is the SECOND use of the v2 test sessions; both frozen designs are reported** (`scores/bootstrap_v2_qwen_only.json`, `bootstrap_v2_hybrid.json`, `bootstrap_v2_hybrid_vs_step3.json`). Support: A 177, B 17, C 7, D 24.

| system | macro | A F1 | B | C | D | false alarms |
|---|---|---|---|---|---|---|
| zero-shot Qwen | 2.0 | 7.3 | 1/17 | 0/7 | 0/24 | 17.2% |
| step 3 | 12.2 | 25.7 | 3/17 | 1/7 | 3/24 | 4.8% |
| Qwen-only, logistic regression | 1.8 | 0.0 | 3/17 | 1/7 | 1/24 | 5.1% |
| hybrid | 10.0 | 20.7 | 5/17 | 2/7 | 1/24 | 9.7% |

- **Qwen-only vs zero-shot: fails.** Macro −0.2 [−1.7, +1.7]. False alarms fall by 12 points and B, C and D each gain 1–2 people, but A is abandoned (0 F1; one A prediction in total).
- **Hybrid vs zero-shot: passes**, with every class improved. Macro +8.0 [+4.1, +12.5]; A +13.4; B +7.1 [+0.9, +14.5]; C 2/7 vs 0; D 1/24 vs 0; false alarms −7.5.
- **Hybrid vs step 3: fails.** Macro −2.2 [−5.7, +1.2]; false alarms +4.8 [+4.1, +5.6]. It gains B (+2 people) and C (+1), but loses A precision and D.
- **Reading.** Qwen's probabilities alone carry B/C signal but not enough to build a classifier on. Combined with track features, Qwen keeps the pipeline well above zero-shot, but on this test it adds nothing over track features alone.
