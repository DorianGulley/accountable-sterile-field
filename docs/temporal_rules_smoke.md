# Idea 5 temporal graph pilot

The completed development smoke test is `temporal-c4-smoke-005`: two 3-second
windows and two 8-second windows, 29 expected people and three labeled violations.
All four extraction records validated. The graph resolved zero people, recovered
none of the labeled violations, and produced D candidates inconsistent with the
A/E labels on one positive clip. The full dataset was not launched. This is a
small development sample; the stop decision applies to this configuration.

The review notebook is `notebooks/qwen_temporal_rules_c4.ipynb`. It reads saved
results without cloud calls. `results/temporal_rules/pilot_decision.json` records
the assessment; `pilot_assessment_at_decision.json` freezes its metrics and input
hashes. Earlier interface failures remain under separate local run IDs.

## Visual facts and literal context

`graph_evidence_contract.py` defines the compact visual contract. A model call
returns 1–20 facts with person, target, predicate, T/F/U value, start/end seconds,
one or two frame citations and optional context citations. A typed alternative
separates zone predicates/targets from person predicates/targets. No full
person-by-predicate matrix is requested. Supplied IDs include people absent from
an individual part; these people remain unknown unless evidence addresses them.

Code assigns fact IDs, infers target type and source from the citations, and
computes conservative coverage metadata. It never edits a returned observation,
time, target or citation. Domains lacking known facts remain unresolved; unknowns
and omitted people never become E. Raw responses and a normalization audit remain
available. This avoids spending GPU output tokens on redundant metadata, including
clips with 40 expected person IDs.

Literal C4 per-person zone annotations supply contextual membership/type edges
locally. They remain labeled `source=context` with original context IDs and text.
No contact, crossing, passing or orientation event is inferred merely from a zone
change. The model receives the original C4 context; commentary examples are not
observations from the current clip. Gold labels are used only in selection and
local development evaluation, never in inference inputs.

## Rules

Predicates must concern the same person/target and overlapping times in one part.
Origin membership is separate from the sterile target and names a different zone.

| Class | Required evidence |
|---|---|
| A | sterile target, within one foot, back faces target |
| B | sterile target, within one foot, explicit no contact, unsterile origin |
| C | sterile target, contact or entry, unsterile origin |
| D | passing, within one foot, subject front faces the other person's back |

Conflicting simultaneous T/F values become unknown. Missing predicates cannot
establish absence of contact for B. D applies to the directional subject rather
than automatically to both people. Rule decisions cannot repair incorrect or
omitted observations.

Adjacent supported intervals merge only within the same class, target and part.
Gaps and part boundaries are not bridged. A single supported event can produce a
provisional A–D answer only with two distinct cited frame timestamps inside its
interval. Its times are observation-span estimates. Multiple supported events,
insufficient timing support, or absent evidence cause abstention. E is not inferred
from a checklist or missing positive facts. These conservative policies can produce
low coverage; they do not establish an accuracy improvement.

## Scoring and saved evidence

- `evidence_c4_evidence.jsonl`: validated normalized evidence and extraction provenance.
- `evidence_c4_parts.jsonl`: independently durable completed-part checkpoints.
- `evidence_c4_attempts.jsonl`: raw attempts, errors, token usage and normalization audits.
- `temporal_graphs.jsonl`: contextual/visual edges, candidates, decisions and abstention reasons.
- `temporal_rules_summary.json`: every expected person, coverage and source hashes.
- `out_arm-temporal-rules-c4.jsonl`: provisional benchmark-shaped predictions. Missing people stay absent rather than becoming E.

Rows with abstentions use an `abstained_people` count, allowing the analyzer to
retain supported predictions for other people. Missing people still count as
invalid/incorrect; incomplete windows remain invalid. Report full-denominator
metrics together with person coverage. The paired pilot uses original baseline
C4 predictions on identical windows and the same trusted course kit.

The final evidence, input manifests, per-part caches and model/server/prompt/schema
provenance were validated locally before deletion. Frozen source files and a local
checksum receipt are retained in the run directory. The original baseline VM/disk
were preserved. Temporary trial VM, disk and snapshot resources were deleted.

## Cloud operation and limitations

The worker reads cached baseline requests/frames in an isolated run directory.
No Qwen classification calls, image crops, fine-tuning or SMT are used. Final
server settings were BF16, 18,000 context tokens, two sequences, 4,096 batched
prefill tokens, GPU utilization 0.95, image `max_pixels=147456`, and global xgrammar
compact-output configuration. Original and bounded processors produced identical
image tensors/grid on a benchmark frame. Short windows share workers; long
windows serialize to limit memory pressure. The output cap remained 4,096 tokens.

Preflight counts actual checkpoint-tokenizer IDs and expands each image to 144
visual tokens, with retry headroom. The local supervisor snapshots results, resumes
stopped Spot VMs, checks restart progress quickly, and stops terminal compute.
Per-part caches avoid repeating completed 8-second parts after interruption.
Spot capacity and host availability still govern recovery; supervision does not
guarantee uninterrupted compute. The supplied hourly planning rate was 0.510832.

Early attempts exposed context capacity, image profiling, prefill memory, verbose
output and coverage-formatting problems. Those interfaces were corrected before
the final pilot assessment; the stop decision is based on the working pipeline's
fact content and graph outcomes, rather than treating interface failures as an
accuracy result. Further perception/interface development should precede another
full run under this approach.
