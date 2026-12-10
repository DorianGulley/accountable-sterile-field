# Stage 1: gold-guided extraction diagnostics. Gate 1 failed

Run: `notebooks/qwen_benchmark_runs/gold-guided-extraction-001/` (`protocol.json`, `gate1_receipt.json`, `arm_diagnostics*/report.{json,md}`, `pose/`).
Result: **Gate 1 FAIL**. No arm increased gold-compatible A/B/D evidence. Stage 2 was not started, the confirmation clips were not extracted or scored, and no cloud compute was used.

## Benchmark (frozen before candidate outcomes)

- **Scope.** The seven development clips of the 20-clip selection that have cached run-006 Qwen evidence: q0623, q0295, q0411, q0332, q1433, q0334, q1767. They contain 43 people: A=2, B=1, C=1, D=2 and 37 E. The clips q0619, q0137 and q1066 are excluded because they have no baseline evidence; q0619 holds one A positive.
- **Fact table.** Every arm becomes the same per-(person, target, frame) facts. The interpreter is the frozen run-006 rule set: `zone_classes` for A/B/C, and near ∧ front ∧ passing for D.
- **Gold alignment.** Gold is read only offline, by `scripts/gold_guided_diagnostics.py`. A positive counts as covered when a complete chain of its gold class, bound to that person, falls inside the annotated interval ±0.2 s. An E person with any complete A–D chain counts as an unsupported chain. Atomic predicates on E people are not called false positives. Oracle single-component substitutions are reported separately and never enter an arm.
- **Extractor inputs.** `tracks.json` has the labels stripped and its frame SHA256 values verified.
- **Gate 1 (my operationalization).** All of these must hold:
  - G1: A/B/D coverage above the baseline's 2/5, with no covered positive lost.
  - G2: E people with an unsupported chain ≤ 16/37, and E-only-clip count ≤ 5.
  - G3: C coverage not reduced.
  - G4: each substituted predicate is at least 50% known, and T and F are each at least 10% of known values.
  - G5: provenance checks pass.

## Results (paired development scope, proximity threshold 0.15)

| Arm (actual extraction, one change at a time) | A/B/D covered | E people with unsupported chain | E-only clips | Failed checks |
|---|---:|---:|---:|---|
| Baseline: run-006 Qwen, flat | 2/5 (q0623 A, q0295 B) | 16/37 (A 7, B 10) | 5 | — |
| X1: ViTPose 2D body orientation → zone.back, pair.front | 2/5 | 24/37 (A 18) | 9 | G1, G2, G4 |
| X2: track relative passing → pair.passing | 2/5 | 16/37 | 5 | G1 |
| X1+X2 | 2/5 | 24/37 | 9 | G1, G2, G4 |
| X3: table-plane proximity (amendment, declared before scoring) → zone.near | 1/5 (loses q0295 B) | **9/37** (A 5, B 5) | 2 | G1 |
| X3+X1 | 1/5 | 12/37 | 5 | G1, G4 |
| X3+X1+X2 | 1/5 | 13/37 | 5 | G1, G4 |

C coverage is 0/1 in every arm. The C gain lives in the separate C supplement, which these arms leave untouched.

## What went wrong: bottleneck evidence

1. **D was never measured by the baseline.** pair.front and pair.passing are U on all 150 baseline pair facts. X2 supplies passing: on 96 of 150 pair facts it gives a known value, T on 72 of them. X1 supplies front (T 12, F 115, U 23). Neither D positive got a complete chain:
   - q0332 P3: front=T appears on a frame where passing is U.
   - q0334 P2: front stays U or F.

   Two people overlapping in depth defeat 2D orientation from one wall camera.
2. **Proximity is the dominant false-chain source.** The baseline marks zone.near=T on 293 of 364 facts. X3 cuts this to 142 and halves E false chains. But its fixed physical constants (≈1 ft at tabletop height, depth foreshortening ×2) mark the B positive q0295 P6 as F or U (gap 0.28–0.38 person heights). The only route to recovering it is to tune constants on that one person, which would be fitting to gold.
3. **"Back toward a sterile surface" doesn't match the labels geometrically.** On q0623, surgeons who face the patient (away from the camera) have instrument trays behind them in the image. X1 then says back=T, the chain completes, and gold says E. The saved human labels for q0623 also call these people chest-facing toward the operative site. The human labels describe the gold-A person (P4) as *side*-facing. Without metric depth, the workspace boxes cannot tell "tray two feet behind" from "within one foot".
4. **The target's identity is a hypothesis.** Workspace boxes come from run 005. Which surfaces annotators treated as the sterile zone is not observable from class labels.
5. **Power.** There are only five A/B/D positives, so gaining or losing one person decides the gate. The class-only gold cannot separate the orientation, distance and target explanations. Oracle substitutions show more than one sufficient fix for several misses (`oracle_single_substitutions`).

## Implications and options (not executed)

- Breaking this ceiling needs metric information that neither the class labels nor 2D boxes provide. Options:
  - A floor-plane calibration or homography per room (the supplied zone membership shows floor zones exist, but their polygons are not provided).
  - Independently checked physical labels for proximity, orientation and target on a few clips. This is the hand-labeling fallback, applied selectively. Five saved q0623 observations already disagree with gold-guided expectations.
- A higher-resolution Qwen arm on GPU was not run. Earlier interface pilots found the VLM judged all 18 sampled relations "close", and the bottleneck above is depth, not resolution, so I judged it unlikely to pass without metric evidence.
- X3 is the one real precision improvement: E false chains fell from 16 to 9 and E-only false chains from 5 to 2. It may be worth carrying into a future design, alongside a recall source for B.

## Reproduce

```bash
R=notebooks/qwen_benchmark_runs/gold-guided-extraction-001
.venv/bin/python scripts/gold_guided_prepare.py $R                 # labels-stripped tracks.json
.venv-pose/bin/python scripts/pose_keypoint_extract.py $R          # ViTPose-plus-large, local MPS (~2 min)
.venv/bin/python scripts/pose_facts.py $R                          # X1/X2/X3 facts
.venv/bin/python scripts/gold_guided_diagnostics.py $R --out arm_diagnostics_x3 \
  --arm X3_table_plane_proximity=pose/facts.jsonl:zone.near        # etc.; see gate1_receipt.json
```

`.venv-pose` (torch 2.15, transformers 5.24, scipy) is git-ignored. Model: `usyd-community/vitpose-plus-large`, COCO head.

---

# Round 2 (2026-11-26): heuristic calibration, resolution, zone maps

Request: no room access, so try heuristic pixel→metre mappings (sweeping values), test higher resolution, and explore new ideas the failures justify. Every arm was written into `protocol.json` (amendments 1–5) before it was scored. The full table is in `gate_table.json`; the receipt is `gate1_receipt_round2.json`. Compute was local only.

## Result

- **Frozen Gate 1 (7-clip paired scope): still FAIL.** No arm increases A/B/D gold-compatible coverage there.
- **Secondary pooled reading** (paired plus the run-006 development clips q0501 and q0042, 10 A/B/D positives): **M1+X1 meets G1–G4.**
  - A/B/D coverage: 2/10 → 4/10. The gains are A cases q0042 P4 and q0501 P5; none lost.
  - E people with an unsupported chain: 18/41 → 14/41.
  - E-only clips: 5 → 5.

  Both gains come from the two extension clips. I chose the M1+X1 combination after seeing component results on both scopes, so this is a development-level signal that still needs confirmation, not a validated pass.

## What was tried

| Idea | Arm | Paired: A/B/D, E chains | Pooled: A/B/D, E chains | Finding |
|---|---|---|---|---|
| Baseline | — | 2/5, 16/37 | 2/10, 18/41 | — |
| People-as-rulers calibration → metric table proximity | M1 | 2/5, **7/37** | 2/10, **7/41** | Robust precision gain. False chains stay at 6–9/37 across the focal-length {1600, 2200, VP} × height {1.6, 1.7, 1.8 m} sweep, and coverage holds in 8 of 9 settings. |
| Metric pair distance, passing and facing | M2 | 2/5, 16/37 | 3/10, 18/41 | Recovers q0501 D, but metric passing is 82% unknown (fails G4). |
| Temporally smoothed pose orientation | M3 | 3/5, 23/37 | 3/10, 24/41 | Recovers q0411 A, but false chains surge. Needs 15 frames, so it can't run on the extension clips. |
| Metric proximity + raw pose orientation | M1+X1 | 2/5, 12/37 | **4/10, 14/41** | Passes on the pooled reading only. |
| All of the above | I | 2/5, 12/37 | 5/10, 14/41 | Fails G4 (degenerate passing). |
| Zone map from supplied zone context | Z+M1 | 2/5, 7/37 | 2/10, 7/41 | Zones are 97–99.7% predictable from foot position, but unsterile people are rarely within 0.5 m of a mapped sterile zone. No effect. |
| Local VLM (Qwen3-VL-4B, 4-bit) at 512×288 | V_low | 0/5, 1/37 | 0/10, 1/41 | Loses both baseline positives. |
| Same model at 1536×864 | V_high | 0/5, 0/37 | 0/10, 0/41 | Higher resolution makes the model say "no" far more often (T counts: near 68→17, back 43→7, contact 46→14). |
| Pose model at 512 / 1920 / 3840 px | R-pose | identical | — | Facing agrees 98–100% with native resolution. Resolution is not the orientation bottleneck. |

## Calibration heuristic

Fit per session from about 6–13k tracked boxes, no labels:
- **Horizon and scale.** Box height ≈ a·(foot_y − y0), fitted on central-band binned medians. This gives the horizon y0 at about 130–430 px, and camera height 2.3–3.2 m if people are 1.7 m tall.
- **Focal length.** Taken from the vertical vanishing point of upright torso axes: f ≈ 2,700–3,200 px, implying a tilt of 14–16°.
- **Sanity check.** Mapped table-top widths come out at 0.5–1.8 m (plausible). Depths are stretched (2–3.5 m) because the surface boxes include trays and drapes above the table plane.
- **Limitations.** Lens distortion is ignored; occluded feet bias depth.

## Why progress stalls

1. **Distance cuts both ways.** Coarse distance (box overlap) floods E people with false chains. Metric distance removes most of them, but it also removes the only geometric support for several true events: q0411 P6's back-toward-table frames are frames where that table is more than 0.6 m away.
2. **2D orientation is noisy where it matters.** Single-frame pose orientation finds the extension A cases but adds false A chains. Smoothing fixes q0411 but needs all 15 frames. Neither the pose model nor the VLM benefits from resolution.
3. **D needs relative motion and depth together.** Track-based passing is either noisy (tracking jumps of 2.7 m) or mostly unknown under metric thresholds.
4. **Support is tiny.** Ten A/B/D positives in total. Every pass or fail turns on one or two people, and the combinations that work were found by looking at both scopes.

## Recommendation

Use M1+X1 as the Stage 2 candidate only if you accept the pooled development reading. Its real test would be the confirmation clips. Those need workspace grounding (a GPU Qwen run, as in run 005) because no table boxes exist for them locally. Otherwise, the next lever is the selective hand-label fallback: proximity and orientation on a few clips, to calibrate thresholds independently of the class labels.

---

# Stage 2, development half (2026-11-26): M1+X1 in the real pipeline. Fails the precision guard

Run with `scripts/stage2_pipeline.py`; outputs are in `gold-guided-extraction-001/stage2/` (`report_{development,extension}.{json,md}`, `stage2_dev_receipt.json`).

**Pipeline.** Starting predictions → run-006 graph from Qwen observations → (M1+X1: near, back, front substituted) → flat candidates → `resolve` → frozen `analyze_baseline`. The regenerated M1+X1 facts match the Stage 1 facts exactly (648 of 648).

**Gate 2 rule.** Fixed in code before scoring:
- some A/B/D F1 improves, and none declines;
- C F1 does not decline;
- incorrect corrections ≤ recoveries.

| Primary dev (6 clips, 35 people) | Acc | A F1 | B F1 | C F1 | D F1 | E F1 | Right/wrong changes |
|---|---:|---:|---:|---:|---:|---:|---|
| Zero-shot C4 | 77.1 | 0 | 0 | 0 | 0 | 87.1 | — |
| C4 + C supplement | 80.0 | 0 | 0 | 100 | 0 | 88.5 | — |
| Qwen run-006 flat | 51.4 | 25.0 | 16.7 | 100 | 0 | 63.8 | 2/12 |
| **M1+X1 flat** | 57.1 | 20.0 | 0 | 100 | 0 | 72.0 | **1/10** |

On the motion-diagnostic clips (q0501, q0334, q0042), M1+X1 makes 2 right and 5 wrong changes; accuracy is 47.1, against 58.8 for zero-shot.

**Why it fails.** X1's "back toward table" turns E people into A in seven of nine clips. Fewer E people get a complete chain than with Qwen (Stage 1), but the remaining chains still flip people in the actual resolver. Confirmation was not run; the six reserved clips are untouched.

---

# Steps 1–4 follow-up (2026-11-26): gating fails, and the supplied tracks leak labels

## Step 1: per-person, real-pipeline development benchmark
`scripts/stage2_pipeline.py` on the 9 development clips (6 primary and 3 motion). The score is correct versus incorrect person changes against C4 + C supplement, plus per-class F1. This replaces the Stage 1 chain count, which did not predict pipeline outcomes.

## Step 2: precision gating (`scripts/stage2_variants.py`, `stage2/variants_dev.json`)
The grid is facing margin {−0.5, −0.7, −0.9} × {substitute, require Qwen and geometry to agree} × persistence {1, 2, 3 frames}, 18 variants in all. **None reaches correct ≥ incorrect.**
- Best substitute variant: 3 correct / 7 incorrect.
- Best agreement variant: 2 / 5.
- Strict variants: 0 correct.
- C4 + C accuracy: 73.1%. The best variant: 69.2%, and only because it changes almost no one.

The false A flips are persistent and strong. q1767 P4, q1433 P2 and q0334 P3 have back-toward-surface facing of −0.8 to −1.0 on every frame, as strong as the true A cases. The hand-written physical rule does not match how annotators assigned A.

## Label leak in the supplied tracks (affects every condition)
Development sessions S017, S035, S037, S041, S060 (304 windows, 2,239 people):
- **Box provenance encodes the label.** 163 of 168 people with any `src='gt'` box are breaches; 0 of 2,071 tracker-only people are breaches. In the 20-clip set, every breach person has `gt` boxes and no E person does.
- **`gt` boxes encode the timing.** 4,379 of 4,379 `gt` boxes on breach people lie inside the annotated interval ±0.2 s, and no frame has both a `gt` and a `skel` box. Tracker boxes cover only 237 of 4,817 (≈5%) breach-interval frames.
- **Supplied zone membership leaks through the same frames.** On `gt` frames the zone is back_table 3.9% vs 0.1% on tracker frames, and outside 50% vs 29%.
- **Probe (`scripts/stage2_learned_probe.py`, leave-one-session-out):**
  - Three box statistics (count, mean height, height jitter) reach AUC 0.79–0.85.
  - Zone features over all frames: 9 of the top 10 scored people are breaches.
  - The same zone features on tracker frames only: 3 of 10, and 0 of 20 for A.

**Implications:**
1. A learned decision over the supplied tracks or zones cannot be trusted, and its leak-free version shows almost no signal. Steps 3 and 4 were therefore not run.
2. Every pipeline queries a person only on frames with a box. Breach people get boxes mostly during their annotated interval, so their evidence is concentrated where gold expects it. This may inflate gold-compatible coverage for every arm, including Qwen and the C supplement. It was not quantified per arm.
3. A real end-to-end tracker would mostly *miss* these people during the breach (≈5% coverage).
