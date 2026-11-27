# Focused temporal-graph development trial

This follow-up separates reasoning defects from visual evidence defects. It uses
only the existing development sessions; the test sessions remain untouched.
The development split contains A/B/C/E but no D labels, so this experiment cannot
validate D recall. The original completed pilot and stop decision remain frozen.

## Offline rule audit

`temporal_rules.py` v2 permits an explicit visual entry to follow an unsterile
membership annotation by at most 0.4 seconds (two source samples). It does not
infer entry from context. This transition bridge does not apply to contact or B.
Same-class candidates against several targets can resolve when their intervals
form a connected span in one part. Different classes, disjoint spans and part
boundaries remain ambiguous. Every original candidate stays in the audit graph.
Unknowns and omitted observations do not become E.

An unblinded assistant visual audit of original-resolution development frames
checks object handling and preserves uncertain distance/identity examples.
This is a small diagnostic audit, not independent expert clinical validation.
The initial direct-table-contact annotation was corrected to unknown after a
closer review; visible instrument handling motivates the later contact sensor.
Relaxing rules on the old model facts alone still recovers no correct violations.
Files are in the ignored run directory under
`notebooks/qwen_benchmark_runs/temporal-focused-dev-001/`.

## Paired visual experiment

`prepare_focused_trial.py` prepares eight fixed development windows from the
trusted kit and original 4K frames. Crop selection uses the supplied person boxes,
not gold identities or violation times. Each arm receives one room overview
anchor and six identical sampled times, with seven 512×288 images per request.
Overview uses full-room images; focused uses a 1536×864 original-pixel context
crop centered on the person, resized to the same image size. The same overlays,
prompts, decoding, model and pixel budgets apply to both arms.

`focused_graph_trial.py` asks separate closed zone-interaction and passing
questions for each annotated person. It explicitly requests T/F/U for each
predicate, two cited frames when possible, and one coherent relation/interval.
Passing candidates are the two nearest people by minimum 2D box gap; that gap is
not interpreted as physical distance. Missing boxes are flagged. Literal zone
context is supplied equally to both arms, without the old free-form commentary.
Consequently the original C4 baseline is a reference; the paired arms isolate
the crop change under the new query interface.

All raw responses, failures, timings, token usage and validated observations are
saved. A checksum binds cached observations to the manifest, image bytes, worker
source, model and server settings. A partially written cache tail is repaired
before appending. Each validated query is independently checkpointed. The
supervisor snapshots evidence and stops terminal compute; Spot restarts reuse
validated queries. The configured whole-VM planning rate remains $0.510832/hour.

## Decision and follow-up policy

Evaluate all 62 people, including abstentions, against the same course labels.
Report class and binary recall, positive precision, timing and coverage. Compare
diagnostic and confirmation sessions separately. A correct newly recovered
violation without degraded positive precision and corroborated visual facts is
a reason to expand validation, not statistical proof by itself.

Six temporal samples can miss brief events. A single strongest relation can miss
secondary targets, and a centered crop can omit a passing partner. Inspect these
causes and run a targeted denser/multiple-target/pair-union follow-up when the
results indicate them. Do not equate schema success or increased answer coverage
with accuracy improvement. Do not launch the full dataset if the subset shows
that missing calibration, occlusion or persistent false predicates prevent a
credible gain; document the specific evidence and unresolved limitations.

## Follow-up evidence and interface revisions

The first paired worker (`temporal-focused-dev-001`) sent `uniqueItems` directly
to xgrammar and every request was rejected before generation. The repaired worker
uses the existing `evidence_c4.inline` decoder adapter while retaining strict local
validation, gates fan-out with live requests, and records full HTTP error bodies.
It also checkpoints completed futures immediately rather than waiting for input
order, and repairs interrupted cache tails before appending.

`temporal-focused-dev-002` produced 243 directly validated responses out of 248.
The five remaining IDs all recover syntactically by deduplicating an identical
citation reference; each still has only one unique source frame. That metadata
repair cannot add an event under the two-frame rule. Neither arm recovered a
labeled violation; baseline fallback therefore made no corrections. Rejected
requests remain in the evaluation denominators. Two selected windows, q0417 and
q0016, carry unresolved kit flags; clean-window sensitivity and a separately
prepared clean confirmation set avoid treating these alone as method failures.

Native-resolution review corrected the initial assistant contact audit: q0006/P6
visibly manipulates an object over a draped workspace, but direct tabletop touch
is uncertain. The original unblinded audit is retained, with a separate correction.
Course commentary distinguishes hovering/scanning over a field (a B reference)
from directly handling/tidying instruments (a C reference). Hovering alone is
therefore not accepted as C.

A compact per-frame string probe repeated nearly identical `TUFTUU` patterns
across different subjects/views and contradicted its notes. These strings are
quarantined rather than counted as meaningful visual facts. Explicit per-frame
arrays (`temporal-field-state-dev-001`) validated all 24 requests but still missed
the inspected C case and sometimes denied a clearly present subject box.

A separate unconstrained image control recognized the blue scrubs, gloves and
object manipulation in the tight crop, and correctly said no person was visible
in a blank image. The wider crop's caption selected a neighboring gowned person.
This supports testing actor binding and task semantics before rejecting visual
perception or symbolic reasoning generally; it does not prove a serving-cache bug.

`actor_contact_probe.py` tests one instant with two equal-budget views. The target
has red corner markers and explicit tracker coordinates, without requiring tiny
label OCR. The sensor sees no person-zone context. It distinguishes manipulation
of field instruments/components from tabletop/drape touch, and from hovering or
holding personal equipment. A local graph then joins repeated contact with the
literal unsterile actor context and a designated field type. It supplements only
saved baseline E answers with C and preserves all other baseline predictions.
Three view variants share the same model, prompts, decoding and pixel budgets.
Short requests permit an eight-sequence, 4,096-token serving configuration on the
same BF16 L4; live preflight still gates bulk execution.

No full dataset run is justified by the preceding results. The actor-bound
refinement requires actual subset improvement and clean confirmation before
scaling. The requested Spot planning rate remains $0.510832/hour. Temporary
on-demand attempts have separate provisioning metadata and short stop limits;
that planning rate must not be presented as their actual billed rate.

The actor-bound diagnostic completed 126 of 126 requests for q0006. Both context
and torso variants recovered P6 as C with temporal IoU 0.60, raising class accuracy
from 6/8 to 7/8 without a new false positive; overview did not recover it. This
single inspected case justified broader validation, not a full run. The torso
variant was frozen for an 11-window, 85-person validation with 403 eligible
person-frame requests at 5 fps. Eligibility uses only saved baseline E, a visible
tracker box and literal unsterile membership. Every person remains in scoring.
Six evenly spaced samples and a nonrecursive immediate-neighbor follow-up policy
were recorded before assessment for an offline cost comparison. Additional clean
development clips q0619, q0419 and q0725 are reported separately from the legacy
subset. The validation is supervised on a Spot L4 with a 30-minute stop cap.

That validation completed all 403 requests without failures. Dense sampling
changed three predictions: one correct C and two false C alarms, reducing class
accuracy from 68/85 to 67/85. Fixed six-frame replay changed only the inspected
correct C, reaching 69/85; the three additional clean clips had no gain. Adding
immediate neighbors reintroduced a false alarm. Denser sampling is therefore not
a reliable fix for this sensor.

Visual review found that q0417/P7 wears a covering gown and visibly handles the
instrument table: plausible contact plus floor-zone membership is insufficient
to conclude contamination. The other false alarm, q0417/P9, has uncertain object
ownership behind foreground equipment. A separate 28-query verification pass
rechecked every positive designated-field contact, adding explicit garment and
field-object attribution. The conservative supplement accepts only visibly
ordinary scrub uniforms and either field-owned instrument handling or direct
surface contact. Unknown clothing and covering gowns abstain; this is a precision
guard, not a definition of all possible C violations. It retained q0006/P6 and
rejected both false alarms, but some clothing attributions remain visually
uncertain. Their rejection is not independent proof of a corrected sensor.

Mayo/back-table/operative-field subtype jitter also fragments repeated positive
contact. A separate class-level union analysis permits changes among these
designated categories while retaining every unknown, negative or missing-frame
break. It improved the inspected case's temporal IoU from 0.33 to 0.73 after
verification. The original same-field analyses remain separate. This amendment
was recorded before assessing the next confirmation cohort.

`temporal-actor-contact-confirm-002` tests nine remaining clean C-positive short
development windows and nine clean all-E windows sampled with seed 2026. It has
135 people, 12 labeled C opportunities missed by the baseline, and 316 eligible
queries at six fixed times. Clip-level class stratification is explicit; neither
query eligibility nor crop selection uses gold identities or times. The frozen
verification sensor is applied directly to every eligible frame. Scaling requires
a new correct C outside the inspected case, a net class gain and non-degraded
positive precision with corroborated physical facts. This C-enriched cohort is
not an estimate of population performance.

The clean confirmation completed 316/316 requests with no failures. The original
same-field rule recovered four correct C cases with no added false alarms. The
previously recorded class-level union recovered five, raising class accuracy
from 104/135 to 109/135 (77.04% to 80.74%). Three of those five reached timing
IoU ≥ 0.5; the same-field rule reached that threshold for one. All 66 people in
the randomly selected all-E clips retained their baseline predictions. The
remaining baseline false alarms are unchanged. These results passed the recorded
gate and justify evaluating the frozen formulation on the full dataset.

The full run uses 40,264 eligible person-frame queries over 2,840 windows and
20,023 people. Three- and eight-second windows use six evenly spaced source
frames; 32-second windows use six per eight-second part. The sensor, conservative
garment/object guard, and designated-field union are frozen before full scoring.
No new thresholds will be selected from full/test labels. The exact cached model
revision is pinned. The image-processor cache is disabled to bound host memory
on the smaller g2-standard-4/L4 host; visual budgets and BF16 weights are unchanged.

A capped CPU-only helper downloads sources and renders crops while the GPU is
off. Short-lived source access is restricted to read-only frame objects. No
refresh credential is copied. A private bucket stores the checked asset archive
and frozen sources. The GPU checks the archive checksum and checkpoint write
access before model execution. Each observation is durably saved. The local
supervisor resumes Spot interruptions and snapshots results; a thread follow-up
monitor advances recovery and final assessment. At successful completion the
worker uploads a checksum-bound final archive and completion marker, then stops
the VM from the guest OS. The supervisor can recover the cloud archive without
buying another GPU start. The full runtime cap is eight hours, with checkpoint
recovery if interrupted. The requested $0.510832/hour remains a planning value,
not a measured regional bill. Original baseline compute and its disk are preserved.

## Completed full evaluation

The full run finished at approximately 00:42 PST on November 25, 2026. All
40,264 expected observations passed frozen schema, observation checksum,
source/input/model/server provenance, exact ID coverage and source-grid timing
checks. Two Spot preemptions were recovered from durable checkpoints. The first
exposed an unrecognized missing-object message from `gcloud storage cat`; the
supervisor was fixed and regression tested. The frozen sensor and graph rules
were unchanged. The final cloud archive was uploaded before guest self-shutdown,
then restored and checksum verified locally without another GPU allocation.

| Metric | Baseline C4 | Hybrid C supplement |
| --- | ---: | ---: |
| Correct people / 20,023 | 16,966 | 16,935 |
| Class accuracy | 84.73% | 84.58% |
| Macro-F1 | 20.24% | 26.24% |
| Binary violation precision | 4.14% | 5.07% |
| Binary violation recall | 18.05% | 22.85% |
| C recall | 0/60 | 28/60 |
| C precision | 0.00% | 22.22% |
| Correct class with timing IoU ≥ 0.5 / 604 violators | 22 | 30 |

Of 88 changed predictions, 28 became correct C, 59 became new false alarms on
gold E, and one changed a missed B to incorrect C. Eight newly correct C cases
met timing IoU ≥ 0.5. The nine pre-existing baseline formatting-invalid units
remain in both arms; zero query failures refers to the new physical sensor.

The original whole-session split (five development sessions, seed 2026) shows
the precision problem more clearly. Development accuracy rose from 1762/2073
(85.00%) to 1771/2073 (85.43%), with 18 C recoveries and nine added false alarms.
Held-out test accuracy fell from 15204/17950 (84.70%) to 15164/17950 (84.48%),
with ten C recoveries, 50 new false alarms and one wrong violation class. Test
C recall reached 40%, but C precision was only 10.53%. No rules or thresholds
were adjusted using these full/test outcomes.

The formulation improves rare-class recall and macro-F1 but does not produce a
net class-accuracy improvement. The C-enriched subset's zero added false alarms
did not establish population precision. Preserve the original baseline as a
separate reference; the hybrid is an experimental recall-oriented output.
Further precision work requires new development evaluation, especially naturally
sampled hard negatives, before another full run. Full artifacts include the
paired and split reports, per-person correction table, final summary, source
and archive validation receipts, and frozen code. Temporary compute is removed
after verified archival; the original baseline VM/disk and six-hour scheduling
are preserved.

## All-class paired reanalysis

`scripts/analyze_baseline.py` now accepts `--baseline-results` for paired comparisons on identical scopes. It was rerun for the full dataset and held-out test sessions. Scoring functions and all previously reported aggregate values are unchanged.

| Class | Gold support | Precision (baseline → latest) | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| A | 428 | 3.81% → 3.81% | 13.55% → 13.55% | 5.95% → 5.95% |
| B | 61 | 1.58% → 1.58% | 19.67% → 19.67% | 2.92% → 2.92% |
| C | 60 | 0.00% → 22.22% | 0.00% → 46.67% | 0.00% → 30.11% |
| D | 55 | 0.32% → 0.32% | 1.82% → 1.82% | 0.54% → 0.54% |
| E | 19,419 | 97.15% → 97.31% | 87.00% → 86.70% | 91.80% → 91.70% |

Macro-F1 is the unweighted mean of the five class F1 scores. Each class contributes 20%, despite the 19,419 E examples and only 60 C examples. F1 balances precision and recall: `2TP / (2TP + FP + FN)`. The C F1 gain contributes +6.02 percentage points to macro-F1; E reduces it by 0.02, leaving +6.00 overall. This metric is classification-only; temporal IoU is reported separately.

The run folder contains `all_class_comparison/report.html`, full/test plots in PNG and SVG, per-class and aggregate comparison CSVs, confusion matrices and deltas, command lists, and checksummed validation receipts. All computation was local on saved outputs.
