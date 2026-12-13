# Rewrite Fidelity: plan-side implementation

Implementation of [HANDOFF.md](HANDOFF.md): loaders, fixed samples,
gold labels, a 20-query catalogue, manual LOTUS plans, repeated-run measurement,
noise-adjusted analysis and reports. The original agent demo
in `lotus_demo.py` is independent of these experiments.

## Current medical-label policy: protocol v3

BioDEX report-coded reactions are preserved as source metadata, **not** accepted
as abstract-level gold. Biomedical F1 is withheld until a separate, human-approved
reference matches the exact model-visible text and query definitions. This also
applies when reanalysing old logs: there is no fallback to report tags, keyword
hits, old visibility checkboxes or AI drafts. Movie sentiment accuracy is unchanged.
Previously published biomedical F1 tables were superseded; the old derived files
are retained under each output's `audit-history/unreviewed-report-reference/`.

Biomedical questions now explicitly ask what the supplied title/abstract reports
for the described patients or treatment group. A background side-effect list,
disease symptom or absent report tag does not automatically settle that target.
Original source labels and all existing model decisions/raw responses remain intact.

The prepared review pack is `reviews/medical-abstracts-v3/`: **1,600 pairs**, covering
200 papers and eight conditions, including both report-positive and report-negative
cases. `review.csv` is blinded: it contains neither report labels nor model results.
`report-label-audit.csv` keeps original tags separately. Annotators should read
`rubric.md` and use the blinded worksheet. `FINDINGS.md` and the report-label audit
are for the study organiser after independent annotation; they are draft
observations and must not be used to prefill approved labels. A blinded ZIP
contains only the worksheet, rubric and input/definition manifest.

```powershell
.\.venv\Scripts\python.exe -m rewrite_fidelity label-review --data data/study-v2 --out reviews/medical-abstracts-v3
# After actual human annotation of every item in review.csv:
.\.venv\Scripts\python.exe -m rewrite_fidelity approve-labels --data data/study-v2 --review reviews/medical-abstracts-v3 --out data/study-v2
.\.venv\Scripts\python.exe -m rewrite_fidelity preflight --data data/study-v2 --out data/study-v2
```

Approval requires a human reviewer ID, rationale, allowed reason, and exact
supporting quote where applicable. Unknown is explicit and never becomes false.
The importer checks completeness, duplicate identities, source text, question
scope and rubric, then writes immutable `biodex.abstract-gold.csv`,
`biodex.annotations.csv` and `biodex.reference.json` without editing report gold.
Changing any approved evidence/labels invalidates its hashes. Repeat preparation
never overwrites annotations. Conjunction gold is derived from independent
condition annotations; unresolved annotations prevent whole-query F1.

AI assistance is available separately at `reviews/medical-ai-drafts-v3/`:

```powershell
# First-time model setup, if not already installed:
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" pull qwen3.5:9b
.\.venv\Scripts\python.exe -m rewrite_fidelity draft-labels --data data/study-v2 --out reviews/medical-ai-drafts-v3
```

This resumable command uses local `qwen3.5:9b`, a different checkpoint from the
experiment models. It sees no report tags or experiment predictions. Its medical
accuracy and superiority are unvalidated, and it shares the Qwen family with one
experiment model; these drafts do not meet a stronger independent gold-labeler
claim. Non-thinking sampling follows the model card (temperature 0.7, top-p 0.8,
top-k 20, presence penalty 1.5); this is separate from the temperature-zero
experiment protocol. See the [official model card](https://huggingface.co/Qwen/Qwen3.5-9B).
The manifest records the model digest and settings, and article shards retain
raw responses and token usage. Evidence must match an exact source substring.
Failed articles are explicitly unknown; the summary lists validation failures.
Independently valid condition items are retained when another item in the same
complete response fails validation. Failed items remain unknown without repairing
quotations or guessing labels. Exact quotes do not establish clinical correctness.

`ai-drafts-for-audit.csv` has separate `draft_*` and blank `human_*` columns,
with uncertain, positive and contextual cases prioritised for review. It is an
AI-assisted worksheet, not a blinded independent annotation. A human must check
the text and record their own decisions in the original review pack before
`approve-labels`. Neither generation nor audit priority approves any label.
Use the original blinded pack for independent agreement measurement; agreement
with an AI-assisted reviewer would be biased. No Cohen kappa is available until
actual independent human annotations exist.
After the complete pass, `human-review/review.csv` provides an approval-compatible
worksheet with AI suggestions beside empty human fields; `independent-audit-100.csv`
provides the separate fixed blinded sample. Repeat exports preserve human work.
The earlier Qwen3-8B screening pass was rejected after AI-assisted inspection
found disease symptoms incorrectly marked drug-associated. It is retained under
`reviews/medical-ai-drafts-v3-qwen3-screening-rejected/` for traceability and is
not an accepted labeling source.
The newer checkpoint also makes clinical mistakes, including a known side-effect
list mistaken for a patient reaction in screening. Positive drafts and lexical
background cues require human checking. Missing draft rationales stay visibly
blank and flagged; human approval still requires a rationale for every item.

The full accuracy run now stops **before model calls** if abstract review is
missing/unknown or approved class support is insufficient. Report-tag prevalence
is recorded separately as `report_gold_positives/negatives`; it cannot satisfy
this accuracy gate. `--fidelity-only` explicitly omits all accuracy and permits
label-independent disagreement/cost runs while still running controls.

No full 20-query run or real human approval has been performed. The previous
positive-only visibility sheet is just a screening aid and cannot approve labels.
The protocol-v2 instructions below describe execution/format validation; this v3
accuracy policy supersedes their earlier medical accuracy-readiness statements.

## Environment

Python 3.11 is the tested runtime. From PowerShell in this directory:

```powershell
.\scripts\setup.ps1
```

This creates or reuses `.venv`, installs `requirements.txt`, creates `.env` if
absent, and runs offline tests. Activation is optional; commands below use the
environment's Python directly. Add `OPENAI_API_KEY` and/or `GEMINI_API_KEY` to
`.env` for live runs. Setup, preparation and tests make no paid model calls.
`requirements-lock.txt` records the installed environment; the direct dependencies
in `requirements.txt` explain the NumPy/Arrow compatibility constraint.

## Prepare real data

```powershell
.\.venv\Scripts\python.exe -m rewrite_fidelity prepare movie --size 200
.\.venv\Scripts\python.exe -m rewrite_fidelity prepare biodex --size 200 --candidate-limit 2000
```

The movie command downloads SemBench's public 2,000-review snapshot and creates
`movie` and `movie_join` subsets. The snapshot contains exact repeated rows;
these are deduplicated before sampling. Conflicting duplicate IDs fail validation.
The join is reviews joined to movie genres, one review per matching genre.
Each join output has a stable ID and a `base_id` pointing to the review.

BioDEX streams a pinned Hugging Face revision. Only title and abstract become
model input. Preferred reaction terms are unioned across reports and retained
separately as labels. By default, sampling uses the first 2,000 source records
as a candidate pool. **This is a pilot convenience sample, not a uniform sample
of all BioDEX.** Use `--candidate-limit 0` for full-population hash sampling;
this scans all records and can download substantial source data. Local source
files are supported through `--reviews ... --movies ...` and `--biodex-jsonl ...`.

Files under `data/pilot/`:

- `<dataset>.rows.json`: model-facing rows with a unique `row_id` index.
- `<dataset>.gold.csv`: per-condition and `__query__` gold; blank means unknown.
- `<dataset>.manifest.json`: fixed row IDs, source revision, seed and content hashes.

Hash sampling is independent of input order. Rerunning with the same source and
parameters preserves the sample; a changed sample requires a new `--out`
directory. Subset loading verifies row and gold-file hashes and the mapping version. Subjective conjunctions
have no query-level gold, even when one condition has a label. Movie gold only
covers positive/negative sentiment. BioDEX gold comes from reports that may
describe details absent from abstracts; account for that limitation in analysis.

## Queries and controls

```powershell
.\.venv\Scripts\python.exe -m rewrite_fidelity catalog
.\.venv\Scripts\python.exe -m rewrite_fidelity estimate --pilot --rows 200
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The catalogue contains eight biomedical conjunctions, six movie conjunctions,
two movie batching queries, two filter/map queries and two movie pushdown
controls. `config/experiment.json` proposes two models, k=5, temperature 0 and a
four-query pilot spanning all rules. `config/meddra.json` defines exact,
case-insensitive preferred-term sets in British spelling. Both configs are
**proposals for team review**, not a claim that day-0 agreement has happened.
The LLM receives natural-language conditions and never receives these term sets.

Run controls first: `bio_01` split versus reorder, and
`movie_push_positive` pushdown_orig versus pushdown. Person A must measure the
noise-adjusted effects before allowing the full experiment. Offline tests prove
prompt identity for controls, alignment and expected call counts; they cannot
establish that real-model control effects are negligible.

Original versus split tests splitting; split versus fuse tests fusion;
split versus reorder is the reorder control. `original` and `fuse` use the same
combined predicate but are independent executions. `Query.comparisons` contains
the explicit baseline for every comparison, so the harness need not infer it.

## Interface for Person A

```python
from lotus.models import LM
from rewrite_fidelity.catalog import queries
from rewrite_fidelity.data import load_subset
from rewrite_fidelity.plans import plans_for

query = queries()["bio_01"]
rows = load_subset("data/pilot", query.dataset)
model = LM(model="gpt-4o-mini", temperature=0, max_tokens=2048)
result = plans_for(query)["split"](rows, model)
decisions, n_llm_calls = result
# result.raw_response: per-row JSON trace including rejected rows
# result.mapped: extracted values for filter/map variants
# result.input_tokens, output_tokens, wall_time_s: per-plan deltas
# result.requests: exact prompts and responses for inspection
```

Every plan returns exactly one Boolean for each input row in the same order.
Only `text` is serialized to semantic predicates, preventing label or metadata
leakage. The batch variant packs at most ten identified rows into one LOTUS
`sem_map` input, validates IDs and JSON boolean types, then expands decisions.
This differs from LOTUS's concurrency batch size: ten concurrent prompts still
count as ten calls. Malformed responses raise errors; they never silently count
as rejected rows. Filter/map outputs are retained, but the agreed study metrics
compare inclusion decisions, not map-value correctness.

Pushdown filters unique review text before rejoining the frozen genre outputs.
Its original evaluates each joined output. Both send identical predicate prompts;
join metadata and row IDs are excluded from those prompts. Duplicate reviews in
the join share one decision after pushdown, as the intended rewrite requires.

Call counts are individual prompt requests submitted through LOTUS, **not**
Python bulk invocations, tokens or per-row copies of batched calls. Expected
counts are N for combined/fused predicates, N + first-filter survivors for
split/reorder and filter/map, ceil(N/10) for batching, and distinct base IDs
for pushdown. Local transport retries are counted as additional submitted calls.
Remote provider-internal attempts are not observable here. Token counts use
deltas of LOTUS physical usage stats, so a reused model does not inflate counts.

Each call temporarily disables LOTUS response/operator caching, helper models,
retrieval and cascades. LiteLLM completion caching is also disabled. Settings are
restored on success or failure. No cross-run cache is supplied. Any cache Person A
adds must include `run_idx`, dataset manifest, model, query and plan identity.

An explicit one-run integration check is available once credentials are set:

```powershell
.\.venv\Scripts\python.exe -m rewrite_fidelity smoke bio_01 split --model gpt-4o-mini --run-idx 0 --out outputs/bio01-split-r0
```

This makes paid requests over the prepared subset. It writes the exact
`decisions.csv` and `runs.csv` schemas plus `mapped.csv` and `requests.json` to a
new output directory. It refuses to overwrite an existing directory. It is an
integration helper. For repeated-run experiments, use the commands below.

## Measurement and analysis

Local Ollama needs no provider key. Install a model with `ollama pull qwen2.5:7b`.
The local transport submits LOTUS-generated messages to Ollama's native chat API
and records its actual `prompt_eval_count` and `eval_count`. Each completion is
generated again on each repeat; there is no response cache. Local transport
errors receive at most one uniform retry by default; malformed/invalid decisions
receive no retries. Both attempts are logged and counted.
Ollama's prefix/KV cache can accelerate computation without reusing answers.
The exact model digest, quantization, Ollama version, code hashes, query text,
temperature, context settings and selected row IDs are recorded in the experiment.

```powershell
.\.venv\Scripts\python.exe -m rewrite_fidelity run --data data/pilot --out outputs/local-pilot --models ollama_chat/qwen2.5:7b ollama_chat/llama3.2:3b --queries bio_01 movie_01 movie_batch_positive movie_map_positive movie_push_positive --repeats 5 --row-limit 20
.\.venv\Scripts\python.exe -m rewrite_fidelity analyse outputs/local-pilot --bootstrap 1000
```

The second model must also be installed (`ollama pull llama3.2:3b`). These are
local pilot choices, not a claim that model selection or mappings have received
team approval. Omitting `--queries` runs the complete catalogue. Omitting
`--row-limit` uses every prepared row. `--pilot` selects the four configured
pilot queries. For movie joins, `--row-limit N` selects the first N distinct
base reviews and retains **all their prepared join outputs**; actual joined
row counts can therefore exceed N. Selection is frozen before model execution.

Controls run before all experimental rewrites. A control fails the gate when
its 95% row-bootstrap interval excludes zero and its absolute effect exceeds
`--control-tolerance` (default 0.01, one percentage point). A failed gate stops
the experiment with exit code 2 and preserves the logs. No detected effect on
a small sample is not proof of equivalence. A run with no applicable controls
is explicitly marked `not_tested`.

Completed plan runs are atomic JSON shards under `artifacts/`. Repeating the
same command resumes completed run identities without making model requests for
them. A new `run_idx` always makes fresh requests. Changes in code, data, query
wording, model digest or settings require a new output directory. Failed runs
have separate `errors/` artifacts, including local raw requests/responses;
malformed responses are not silently converted into negative decisions.

For a robustness study, add `--continue-on-error` to preserve failures and finish
the other experimental runs. Controls still fail fast. Comparisons missing any
of their configured repeats are excluded from effect/F1 aggregates and listed
explicitly as incomplete. `failures.csv` reports failed attempts and their known
request/token overhead separately; successful-run costs do not include that
overhead. This prevents omitted batch rows from silently becoming false labels.

`--seed-from <previous-output>` imports completed runs only when source data,
model digests, context/generation settings, query definitions, repeat protocol,
and the plan/loader/model/metric source hashes match exactly. The new manifest
records the source manifest and artifact hashes. It supports changes to logging
or reporting without pretending that changed prompts are comparable old runs.

The harness writes `decisions.csv`, `runs.csv`, `controls.json`, selected input
and gold snapshots, and `completion.json` only after every planned run completes.
Analysis produces:

- `comparisons.csv`: per-query/model/rule noise, cross disagreement, effect,
  direction, precision/recall/F1, gold support, calls saved and intervals.
- `summary.csv`: macro results by rule, condition type, dataset and model.
- `effect_vs_calls.png/.svg`, `effect_by_model.png/.svg`: scientific figures.
- `borderline.csv`: all majority-disagreement rows, source text, gold where
  available and the raw responses from both plans across all repeats.
- `report.md`: readable results with scope and uncertainty limitations.
- `failures.csv`: failed attempts, known request/token overhead and errors.
- `coverage.csv`: planned/completed runs per query, plan and model.
- `costs.csv`: combined successful-run and failed-attempt costs, including retries
  and explicit counts of requests whose token usage is unknown.

Use an odd repeat count of at least three; the default is five. Majority ties
are rejected rather than assigned a class. Bootstrap sampling resamples row IDs
within each query and preserves their full repeat vectors. The same resamples
are shared across comparisons/models on the same query. Rule aggregates give
equal weight to query/model comparisons; intervals condition on these queries
and repeats and do not resample the query population. Joined outputs can share
review text, so the specified output-row bootstrap may understate uncertainty
from that dependence.

Effects can be negative after noise subtraction and are retained. F1 is omitted
unless every query row has gold. Undefined precision/recall/F1 uses zero, with
positive-label support reported separately. Calls saved are run-level means;
they never sum duplicated batched costs from decisions. Changed rows per call
saved uses summed majority-disagreement counts divided by summed mean savings;
zero or negative savings gives N/A. Ratio intervals condition on observed call
savings; row resampling cannot estimate uncertainty in run-level call totals.

Offline tests include exact synthetic noise/effect examples, negative effects,
F1/direction calculations, input validation, resume behavior, control failure,
and an end-to-end synthetic report. They do not substitute for live controls.

## Protocol v2 fixes and full-study preparation

`config/protocol-v2.json` records the implemented parsing, schema, budget,
sampling and retry policies. It is embedded and hashed in every new experiment
alongside the actual CLI settings. Use a new output directory: protocol v1 and
v2 results cannot be imported into each other after changing plan/model code.

Batching now returns an object whose required keys are every input row ID and
whose values are Boolean decisions. LOTUS forwards the JSON schema to the model;
the native adapter sends it as Ollama's `format` field. Missing/duplicate IDs,
extra IDs and non-Boolean decisions still fail validation. Schema-constrained
filter/map fusion bounds retained strings at 512 characters. Rejected-row map
values are discarded, so an irrelevant value does not invalidate a filter result.

The parser accepts one complete, unambiguous JSON payload with surrounding
explanation, including a fenced block. It rejects duplicate keys, competing
payloads and incomplete syntax, and never repairs a missing decision. Structured
outputs are parsed from raw responses so literal `Answer:` inside a retained
string cannot be damaged by LOTUS's free-text postprocessor.

Transient HTTP 429/500/502/503/504 and connection failures receive at most
`--transport-retries 1`. Validation/output-limit failures receive zero retries.
All submitted attempts count toward successful run costs; failed run attempts
are added separately in `costs.csv`. Unknown token usage stays explicitly unknown.
See [Ollama's structured output documentation](https://docs.ollama.com/capabilities/structured-outputs).

```powershell
.\.venv\Scripts\python.exe -m rewrite_fidelity prepare biodex --size 6000 --candidate-limit 6000 --out data/candidates-6000-v2
.\.venv\Scripts\python.exe -m rewrite_fidelity sample --biodex data/candidates-6000-v2 --out data/study-v2 --size 200
.\.venv\Scripts\python.exe -m rewrite_fidelity preflight --data data/study-v2 --out data/study-v2
.\.venv\Scripts\python.exe -m rewrite_fidelity estimate --rows 200
```

The shared BioDEX sample is chosen deterministically using gold only, before
model execution. Selection covers at least ten positives and ten negatives for
each fully labeled query when the candidate pool permits, then fills by hash
order. It never duplicates papers or changes labels. Insufficient coverage is
reported, rather than fabricated. All plans/models use the same frozen row IDs.
The prepared 6,000-paper pool supports those quotas in the 200-row sample.

**This is a gold-enriched diagnostic sample.** Its F1 and call rates describe
this sample, not BioDEX population prevalence. Retain a separate uniform sample
if population estimates are needed. `sampling-support.csv` records candidate and
selected class counts; `preflight.csv` reports every query's actual support.

`visibility-review.csv` contains positive condition labels, source title/abstract,
matched evidence strings and blank human-review fields. Missing lexical evidence
is a review flag, never an automatic negative label or proof that the gold is
wrong. Even a lexical hit can be negated or unrelated to drug causality. BioDEX
accuracy remains provisional until that evidence mismatch is reviewed; inclusion
disagreement metrics do not require gold and remain usable.
Set `review_status` to `reviewed`, fill `human_visible` with True/False, and keep
notes in `review_notes`. Re-running preflight preserves annotations when row ID,
condition and source text still match. These fields never overwrite gold labels.

Add `--require-ready` to reject insufficient class support before any model
request. It checks support, **not** human visibility approval. For example, the
full study command (after evidence review and budget estimation) is:

```powershell
.\.venv\Scripts\python.exe -m rewrite_fidelity run --data data/study-v2 --out outputs/study-v2 --models ollama_chat/qwen2.5:7b ollama_chat/llama3.2:3b --repeats 5 --require-ready
```

The functional smoke pilot uses a separate ten-row enriched sample, three
repeats and support thresholds of one. Those reduced thresholds are recorded
in its manifest and are not the full-study accuracy thresholds.

## Sources

The loaders follow the [SemBench movie schema](https://github.com/yimingshi-cs/SemBench/blob/main/src/scenario/movie/README.md)
and its [LOTUS queries](https://github.com/yimingshi-cs/SemBench/blob/main/src/scenario/movie/runner/lotus_runner/lotus_runner.py).
BioDEX input and labels follow the [official raw-resource examples](https://github.com/KarelDO/BioDEX#load-the-raw-resource).
The small movie snapshot is [published by SemBench](https://github.com/yimingshi-cs/SemBench/tree/main/docs/static/data/paper-2025-10-01/movie/data).

## Remaining team decisions

Review and freeze the preferred-term sets, model IDs and query wording together;
inspect pilot label prevalence before choosing the final row count and budget.
At 200 rows, all pilot variants across two models and five repetitions require
16,410–24,400 prompt calls before retries. Begin with a much smaller live smoke
subset if needed (`--size 10 --out data/smoke`). Do not change frozen samples or
condition mappings after inspecting rewrite outcomes.
