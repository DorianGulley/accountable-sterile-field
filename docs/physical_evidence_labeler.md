# Physical observations: minimal local labeler

Open **http://127.0.0.1:8768/**. The interface follows the supplied student kit: footage on the left, a compact observation table on the right, and **Save & next person**. No login, surface-review step, drawing, bounding-box approval, or separate person/clip confirmation is required.

Start from the repository root if needed:

```bash
.venv/bin/python scripts/physical_labeler.py
```

The initial labeling session was discarded at the user's request: saved clip annotations and their backups were deleted. The new format rejects old session payloads. A new storage generation prevents stale drafts from returning; old browser recovery keys are removed when the revised page loads. Original `student_kit` results and benchmark footage were not changed.

## Workflow

1. Choose a clip and person. The first five clips are the A–E pilot. Gold classes and clickable breach intervals are shown for reference.
2. Choose the descriptive **Field** reference and **Other person**, where relevant. Person boxes are supplied automatically and only identify people. There are no surface boxes to confirm or edit.
3. Set the frame/range with **Set start / Set end**, then select the observations you can judge. **?** means visually uncertain. Leave unjudged items blank; blank never means No. Click an already-selected answer again to clear it.
4. Click **Save & next person**. It advances through all people, including E people, then to the next clip. **Save** stays on the same person. At least one explicit answer is needed; no requirement forces answers to every question.
5. For another event/time, use **New time range**. Saved observations can be reopened through the saved-observation dropdown. Drafts are retained separately for each person when switching people.

All field questions in one observation refer to the same descriptive field reference. Changing the field clears field answers; changing the other person clears pair answers, preventing answers from silently moving to a different target. Use a short range over which the answers hold. Equal start/end denotes a single frame; definite passing observations require a range.

The field reference is descriptive (nearest visible field, left/center/right table, operative site, other, unclear). It is **not a human-verified box, exact distance, or globally tracked object ID**. Add a short note if the field identity is ambiguous. This benchmark can assess the labeled physical predicates; it does not establish surface-boundary accuracy or exact object association from descriptive references alone.

## Footage, scope and saving

- Twenty three-second clips; eight entirely E. The five-clip pilot has 28 person tracks; all 20 contain 137. Sampling strata include three A, three B, three C and three D candidates; clips may contain more than one violation class.
- Ten development and ten confirmation clips have disjoint sessions, with four entirely E clips in each. Keep confirmation annotations separate from development tuning. Previously benchmarked footage is being reused, so this is not a pristine new test.
- Play/pause, source-frame stepping, speed, fullscreen and **All frames** follow the student-kit controls. Playback is 15 real consecutive source frames at 5 fps, without synthetic interpolation. Paused inspection uses 4K source frames, and supplied person boxes match the source frame.
- Answers and per-person drafts autosave locally to `notebooks/physical_evidence_benchmark/annotations/`. Explicit **Save** commits observations for export; drafts stay separate. Saves are atomic and revision-checked, with recent backups. Changed project data cannot silently reuse existing labels.
- A clip counts as saved when every person has an explicit saved observation and no pending draft. This measures review coverage, not exhaustive labeling of all predicates or frames. Missing predicates are excluded from future predicate-accuracy denominators.
- **Export** downloads a ZIP containing JSON, long-form CSV and annotation policy/provenance. Format version 2 contains no human surface boxes or surface confirmation state. Gold reference visibility is recorded as a potential annotation bias. No physical answers come from the gold classes or model proposals.
- The app runs only on loopback, makes no model calls, starts no cloud VM and uploads no labels.

Local assets and frozen selection remain in `notebooks/physical_evidence_benchmark/`. Preparation is unchanged: `.venv/bin/python scripts/prepare_physical_labeling.py` (uses `imageio-ffmpeg`, existing trusted local kit and cached/private source frames).

Tests cover direct observation saves without boxes, partial labels versus uncertainty, legacy-payload rejection, per-person draft isolation, E-person coverage, time validation, export, persistence, concurrent revision protection and video serving. Browser interaction checks use a separate project so test answers cannot enter the benchmark.
