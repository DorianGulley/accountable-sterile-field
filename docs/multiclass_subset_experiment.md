# Multi-class evidence-first subset experiment

The subset experiment is complete and stopped **without a validated improvement**. No readout passed the predeclared development gate. Confirmation remains reserved; no new full-dataset run was performed. The outcome, complete all-class comparison and read-only review notebook are saved locally under `notebooks/qwen_benchmark_runs/multiclass_subset_outcome.md` and `notebooks/multiclass_subset_review.ipynb`.

The preceding code and results are preserved without clearing the working tree: `notebooks/qwen_benchmark_runs/checkpoints/pre_multiclass_20261125T175525Z.tgz`, SHA256 `b102f59f47c6d7e264567bd686c15d4c3598a0fbf68de636a673ccddfdbe22d5`. Earlier experiment directories remain intact. Notebook billing cells have not been changed.

## Question and evaluation scope

Can a shared physical-evidence stage, interpreted with explicit A/B/C/D conditions, improve the existing pipeline across failure classes? Does temporal and relational interpretation improve on a flat readout of the **same observations**?

The original primary development cohort remains six three-second windows and 35 person-window labels: A=2, B=1, C=1, D=1, E=30. Six session-disjoint confirmation windows remain reserved, with A–E and negative controls represented. The footage has previously been benchmarked; this is exploratory subset confirmation, not a pristine new test. Statistical significance is not claimed.

Three additional development diagnostics are separate from the primary comparison. They cover weak versus visible motion and an existing correct D prediction. All diagnostics receive the same applicable A–D evidence and joint resolver; a D-only sensor hit cannot count as end-to-end improvement. The original six development clips alone select readout parameters. Adding diagnostic positives cannot mask a regression there.

Gold labels are used for clip stratification and offline evaluation, never for selecting a queried person or a queried event time. Every visible actor is eligible for the applicable sensors; samples come from uniform timestamps and geometric closest approach. The full scope is fifteen windows, including the six reserved confirmation windows.

## What is preserved and what is new

The existing C supplement is retained as a frozen component. New results must beat both the original C4 baseline and this existing pipeline. On the original development clips, the original baseline has 27/35 correct (77.14%, macro-F1 17.42%); the existing C supplement has 28/35 correct (80.00%, macro-F1 37.70%). The latter includes one previously recovered C case. Preserving it is not a new transfer gain.

The new strategy is class-independent physical extraction followed by explicit interpretation. Class-specific conditions necessarily differ, but uncertainty handling, identity binding, target binding, evidence quality, and class resolution are shared. A does not inherit C's ordinary-scrubs or outside-zone filter. D uses person-pair motion and front/back orientation, not object handoff.

The kit's D definition describes a front-to-back relation during a pass. The revised readout treats passing as a relative pair event: either actor can initiate the movement, while the subject-front/other-back relation remains directed. The graph corroboration uses relative centroid displacement, so two people translating together do not count as relative passing. Static front-to-back proximity alone does not qualify.

## Development iterations and observed failures

| Run | Stage | Outcome before confirmation |
|---|---|---|
| `multiclass-subset-001` | Shared actor/workspace extraction, 180 development queries | Flat recovered A and B but added six false alarms; accuracy fell to 65.71%. Best graph readout recovered no cases and added one false alarm; accuracy 74.29%. Rejected. |
| `multiclass-grounded-subset-002` | Dedicated workspace localization, 28 requests | Produced 95 proposals, including machinery, vertical drapes and floor. Proposals could not be treated as established field identities. |
| `multiclass-workspace-verify-003` | Batched crop verification, 24 requests | Rejected many incorrect proposals but retained an obvious person-as-table region. Refinement often returned the whole crop. Rejected as a trusted field map. |
| `multiclass-workspace-atomic-004` | One proposal per close-crop request, 95 requests | Reduced cross-image binding, but also rejected obvious instrument crops. Free-caption and canonical-grounding controls correctly described trays and floor, showing the image path itself was working. |
| `multiclass-neutral-workspaces-005` | Neutral physical grounding, 83 requests including two controls | Both controls passed. Found working-surface candidates in all nine development/diagnostic scenes. Candidates remain fallible hypotheses, not manual annotations or ground truth. |
| `multiclass-physical-subset-006` | Atomic actor/region facts and person-pair motion, 483 requests | Complete, provenance validated. Best graph readout: 23/35 correct (65.71%), macro-F1 39.56%; one B recovery, six added false alarms. Existing pipeline: 28/35 correct. Development gate failed; confirmation remains reserved. |
| `multiclass-free-physical-007` | Extraction-interface diagnostic, 27 requests | Complete, provenance validated. All 18 sampled zone relations marked visually close; none of nine sampled pairs supported passing. The format change did not resolve the observed bottlenecks. Not expanded or scored as a new benchmark. No confirmation use. |

One first-iteration format failure was recovered by removing only a zero-width secondary target whose physical relations were all unknown. The valid target and raw response were preserved. The raw and derived evidence have separate checksums and an auditable normalization receipt. No coordinates or known positive/negative relation were invented.

The successive stages are not a claim that graph storage fixes perception. Their purpose is to identify whether errors arise from visual extraction, binding, geometry, condition interpretation, or temporal aggregation. All failed attempts and raw logs are retained.

The completed actor stage revealed extraction inconsistencies beyond field localization: some structured predicate values disagreed with the accompanying explanation, visible ordinary scrubs were sometimes called a covering gown, and static near-field states produced repeated B false positives. Repeated support removed some false positives but also removed short A evidence. The interface diagnostic tests whether free JSON generation improves physical evidence consistency; it does not assume this will improve benchmark scores or establish a graph benefit.

On primary development, the existing C-supplement pipeline scored 80.00% accuracy and 37.70% macro-F1. Flat interpretation scored 54.29% and 41.97%, recovering A and B but adding eleven false alarms. Graph interpretation scored 65.71% and 39.56%, recovering B but adding six false alarms. Neither recovered D; retaining the existing C gain is not new transfer. On the 17-person diagnostics, flat recovered one A with two false alarms; graph recovered none with two false alarms. Macro-F1 alone would obscure the accuracy/precision regression, so no improvement claim is made.

The conclusion concerns this extractor and measurement strategy, not every possible graph implementation. Shared evidence remains useful for caching and auditing, but further readout tuning cannot substitute for reliable depth/proximity, target binding, body orientation and passing evidence. A new measurement study would be a separate experiment. The current work stops here within the authorized subset scope.

## Current physical extraction and interpretation

Neutral visual requests ask for object type, `bbox_2d`, visible instruments, horizontal support, cloth cover, and a visible operative site. They do not ask the image model to decide contamination or compliance. Unmarked room tiles and overlapping actor-neighborhood views improve coverage independently of violation labels. Two physical controls check an instrument crop and a floor crop before scene extraction continues.

Workspace designation is an explicit benchmark interpretation: an identified instrument working surface with visible instruments and horizontal support, or a visible operative patient site, supports a designated-field hypothesis. This is not a measurement of microbial sterility. Unknown physical attributes remain unknown. The [official Qwen grounding cookbook](https://github.com/QwenLM/Qwen3-VL/blob/main/cookbooks/2d_grounding.ipynb) supplies the relative-coordinate convention and canonical grounding format; coordinate scaling is distinct from physical distance calibration.

Candidates are fused in camera coordinates, retaining source observations. Some candidate regions still contain incorrect objects or overly broad bounds. No regions are manually corrected or removed to improve scores. The actor stage therefore addresses **one actor and one candidate region per request**, with a wider context view and a same-instant torso view. Every positive zone event must have explicit `target_supported=T`; a shared designation cannot fill an unknown target binding. Clear contradictory target evidence makes the graph's shared designation unknown.

A consumes supported back-to-field orientation and proximity. B consumes supplied unsterile-zone membership, supported proximity, and explicitly supported noncontact/nonhandling; unknown hands are not noncontact. C retains its prior conservative contact/field-instrument and ordinary-scrubs guard. D consumes an actual relative passing event, directed front/back orientation and proximity. Existing positive predictions of every class are retained and audited equally.

For D, the three main images use a fixed crop at the first sample, geometric closest interior sample, and last sample. Two additional same-instant upper-body details clarify the two identities and orientations. Detail images are not counted as motion frames.

Proximity remains an exploratory 2D box-gap/person-height proxy, **not measured feet**. The development grid uses thresholds 0.10, 0.15 and 0.25, plus relaxed versus visual-corroboration policies. A contradiction between geometric and definite visual proximity becomes unknown. Coarse proposal ROIs require explicit visual confirmation for positive proximity. Perspective, occlusion and inaccurate boxes remain material limitations.

## Readouts and gates

Both arms use the same extracted observations, workspace candidates and class conditions. The flat arm applies conditions to individual observations. The graph arm additionally uses shared designation consistency, repeated adjacent same-actor/target support, and relative-motion/citation corroboration. This comparison measures those operations; it does not establish a benefit intrinsic to a graph data format. The shared structured extraction is present in both arms.

The kit requests one class but provides no class priority. If multiple classes are supported, the resolver retains the existing prediction. Missing or uncertain evidence never changes a positive claim to E. New supported corrections can supplement existing E predictions. This is a conservative extension, not a replacement classifier.

Primary development eligibility requires improved correct count and macro-F1 over both references, a gain outside C, no A/B/C/D F1 regression, and no more incorrect new corrections than correct recoveries. Among eligible readouts, choose accuracy, then macro-F1, fewer new false alarms, and the simpler flat arm on a tie. The full development grid remains available.

The choice, readout code, extractor code, helper code, starting predictions, nonconfirmation manifests and evidence are bound before confirmation scoring. Confirmation must independently pass the same improvement and precision requirements. Broad transfer also records which of A/B/D have actual new recoveries; existing correct controls do not count as gains. Pair-only diagnostics are excluded from end-to-end claims.

Macro-F1 is the equal-weight mean of A–E one-vs-rest F1 scores. F1 balances precision and recall; each class has the same weight despite E being common. The scorer uses zero for an undefined class F1 in a cohort with no support/predictions. Accuracy, false alarms, wrong-class corrections and per-class precision/recall are reported alongside it. Timing remains separate: correct class with low temporal IoU is not a fully recovered event.

## Reproduction, preservation and cost

For the current actor run, use the frozen `assess_physical_subset.py` in `multiclass-physical-subset-006`: `select RUN_DIRECTORY`, then `diagnose RUN_DIRECTORY`. The latter does not score confirmation. `confirm` requires a successful development gate and a confirmation preparation receipt. The selector refuses to overwrite an existing choice.

Source receipts, image checksums, request signatures, raw attempts and observation checksums support provenance. The benchmark pickle is read only by local preparation/evaluation. The saved baseline and prior C predictions are read only.

Assets were prepared locally before allocation. A single temporary Spot L4 VM was used, under a bounded supervisor and a 45-minute stop policy. The supervisor snapshots terminal outputs and stops compute. Spot stockouts waited with the VM stopped. The requested $0.510832/hour is a planning rate, not an actual regional invoice. The original `qwen-full-v2` VM/disk and its six-hour scheduling remain preserved. Archive verification and temporary-resource deletion receipts are saved with the experiment checkpoint.
