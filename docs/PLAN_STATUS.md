# Implementation status

**Medical accuracy correction (protocol v3):** prior BioDEX F1 used report-coded
tags for abstract-only input and is withdrawn. Current reports withhold it until
a separate matching human-approved abstract reference exists. Row disagreement,
cost and movie accuracy remain usable. See the review workflow at the top of DEVELOPER_NOTES.md.

The correction and AI draft validation are covered by 61 passing tests. Both published
pilot reports were regenerated; their raw decisions and source report labels
were preserved. The full accuracy gate was verified to reject the current
unapproved medical reference before model access. A blinded review ZIP is at
`reviews/medical-abstracts-v3/blinded-review-pack.zip`, covering 1,600 pairs
(144 report-positive and 1,456 report-negative). All real annotation fields are
still pending; no human approval or replacement gold was invented. Draft text
observations and source-scope problems are recorded separately in FINDINGS.md.

User-authorised AI drafts are generated separately under
`reviews/medical-ai-drafts-v3/`, with a checkpoint/settings manifest, raw article
responses, exact-quote validation and separate blank human audit fields. This
does not change the human approval gate or create an accuracy reference.

The draft pass is complete: 200 articles, 1,600 items (36 positive, 1,544 negative,
20 unknown), with 61 tests passing. A complete assisted worksheet and a separate
blinded 100-item audit ZIP are ready. Actual unapproved freezing was rejected;
original report labels and the original blinded worksheet were verified unchanged.
Draft support is below 10 positives for every crisp medical query, so additional
abstract-positive cases may be needed after human review. No full run was started.
See `reviews/medical-ai-drafts-v3/FINDINGS.md` and
`outputs/medical-ai-draft-assessment/verification.json`.

Plan side implemented November 18, 2026; measurement added November 19, 2026.
See [DEVELOPER_NOTES.md](DEVELOPER_NOTES.md) for commands and the
callable interface; [HANDOFF.md](HANDOFF.md) remains the research specification.

Completed:

- Windows Python 3.11 environment, dependency compatibility check, lock snapshot,
  credential template and repeatable `scripts/setup.ps1`.
- Verified SemBench schema and labels against upstream code and real data.
- Movie and BioDEX loaders with model-input/gold separation, stable identifiers,
  exact-term labels and fixed hash samples with integrity manifests.
- Real local pilot data: 200 movie rows, 200 joined movie/genre rows, 200 BioDEX
  rows under `data/pilot/` (ignored by source control).
- Twenty queries and an exported catalogue at `config/queries.json`; explicit
  baseline/rewrite pairs in `Query.comparisons`.
- All six rules, including prompt-preserving reorder and pushdown controls,
  ten-row prompts and retained filter/map output values.
- Four-query pilot configuration, call-budget estimator and one-run log export
  matching the two agreed table schemas.
- Offline tests using actual LOTUS operators with scripted model completions,
  exact synthetic metrics, transport checks and end-to-end reports.
- Resumable repeated-run harness with model/data/code identities,
  controls-first gating, atomic artifacts and raw failure traces.
- Noise correction, looser/stricter counts, precision/recall/F1, call savings,
  changed rows per call saved, and paired row-bootstrap confidence intervals.
- Macro tables by rule, condition type, dataset and model; PNG/SVG figures,
  disagreement-row exports and readable analysis reports.
- Native Ollama transport with exact token usage; local runs need no API key.
  IPv4 loopback avoids observed Windows localhost connection delays.

Measurement interface:

Use `plans_for(query)[plan_id](rows, model)`; unpack `(decisions, n_llm_calls)` or
read the richer `PlanResult`. Reruns must use identical prepared rows. Read
`Query.comparisons` rather than assuming `original` is every rule's baseline.
The measurement implementation is available through `python -m rewrite_fidelity
run` and `python -m rewrite_fidelity analyse`. Local pilot outputs are stored
under `outputs/`; each completed-run marker and report identifies its scope.

Before the experimental freeze:

- Team review is still required for the proposed exact MedDRA sets, two model
  IDs, k=5, sample size and subjective query wording. These have not been marked
  as agreed. Change mappings using a new versioned preparation directory.
- Fill in `.env` only for remote provider models. Local Ollama needs no key.
- Run and evaluate controls before the other rules; offline operator tests do
  not validate live-model noise-adjusted effects.
- Review the pilot convenience sampling: BioDEX uses a hash sample from a pinned
  2,000-record prefix. The 200-row sample has eight positive nausea/vomiting
  conjunctions but zero positive liver/kidney conjunctions. Other labeled
  conjunctions have only one to three positives. Avoid drawing F1 conclusions
  for rare conditions from this pilot alone.
- The joined pilot has 200 outputs from 193 distinct reviews: the pushdown
  control should submit 200 versus 193 prompts per run. Full joins or other
  fixed subsets may yield larger savings.
- The complete four-query pilot costs 16,410–24,400 prompt calls across two
  models and five repetitions before retries. Use a separate ten-row smoke
  preparation for initial live integration checks if needed.

Response caching, helper-model cascades and approximate filters are disabled in
each plan call. Call counts measure submitted individual prompts; invisible
provider retries require separate transport instrumentation if included in cost.

## Local measurement pilot, November 19, 2026

Results: [analysis report](outputs/local-analysis-2026-11-19/report.md).

- Five queries, Qwen2.5 7B and Llama 3.2 3B, five repeats, temperature 0,
  20 rows for each primary dataset and 21 joined outputs for 20 base reviews.
- All 160 planned run identities were processed: 125 complete runs, 35 without
  valid outputs. The archive includes 37 failed execution attempts, including
  two earlier attempts carried into the provenance chain.
- All six control comparisons passed with zero measured effects. There are
  15 complete comparisons and seven unavailable comparisons (six batching and
  one Llama filter/map comparison).
- Split and fuse have a macro effect of 11.25 percentage points, with a 95%
  row-bootstrap interval of [5.00, 17.50]. Splitting is stricter and costs 5.75
  additional calls/run on average; fusion compares the inverse plan shapes.
  These are conditional pilot results, not independent evidence from two rules
  or a conclusion about new queries or models.
- The valid Qwen filter/map comparison saves 12 calls/run, changes one of 20
  inclusion decisions and raises F1 from 0.8462 to 0.8889. Its effect interval
  includes zero. Llama's corresponding output-contract failures are not imputed.
- Batching has no complete valid comparisons under the specified strict JSON
  contract and 2,048-token output budget. Failures include omitted IDs, extra
  prose and output truncation; no semantic effect is inferred from those failures.
- All 35 automated tests pass. Known synthetic zero/noise/injected/negative
  effects are recorded in validation-synthetic.csv alongside the report.
- A request audit matches every successful run's counters to 2,755 raw request
  traces, each with a distinct response timestamp. Successful runs record
  573,490 input tokens and 78,270 output tokens. Failed-attempt costs are
  separate in failures.csv; unknown transport-failure usage is not fabricated.

The larger approximately 20-query study and final team freeze remain outstanding.

## Protocol v2 fixes and validation

See [the fixed-pipeline validation report](outputs/fixes-v2-validation/report.md).

- JSON parsing accepts one unambiguous payload with explanation and rejects
  duplicate keys, competing payloads and incomplete syntax.
- Batch decoding requires a Boolean for every exact input ID. Fused decoding
  validates retained strings and discards values for rejected rows.
- Local transient transport errors receive one bounded retry; all submitted
  attempts are counted. Invalid model outputs receive no retries. costs.csv
  combines complete-run and failed-attempt costs and flags unknown usage.
- The documented protocol is frozen in config/protocol-v2.json and embedded in
  each new experiment. Changed plan/model implementations cannot import v1 runs.
- All 48 automated tests pass. The repeated functional smoke pilot completed
  all 66 planned runs on both models, with zero failures, all four controls
  passing, and all 14 comparisons available. Its 600 request counters match
  raw traces; all 72 schema-constrained requests validate.
- The smoke run uses four queries, ten primary rows (eleven joined outputs),
  three repeats and a one-positive/one-negative support threshold. It is a
  functional check, not a replacement for the full-study accuracy sample.
- data/study-v2 contains a fixed 200-row diagnostic sample selected from 6,000
  BioDEX candidates, plus frozen movie samples. Every labeled query has at least
  ten positives and ten negatives. Selection is gold-enriched and results must
  not be interpreted as population estimates.
- Full-catalog CLI runs default to this new sample and both local models, and
  enforce minimum class support before model requests. Query subsets can use
  explicit smoke thresholds, which are recorded in their manifest.
- data/study-v2/visibility-review.csv flags 144 positive condition/row pairs for
  human review. Lexical screening does not certify causal/visible reactions and
  never changes gold. Matching human notes survive repeat audits. BioDEX F1
  remains provisional until the title/abstract versus report-label mismatch is
  reviewed; rewrite disagreement metrics do not depend on that review.
