# Rewrite fidelity analysis

Status: completed pilot. Control gate: **passed**.

4 queries; 2 model(s); 3 repeats; 10, 11 rows per dataset; temperature 0; 1,000 paired row-bootstrap resamples.

Models: ollama_chat/qwen2.5:7b, ollama_chat/llama3.2:3b.

**BioDEX accuracy is withheld: no complete, matching approved abstract-level reference is available.** Report-coded reaction tags are not used as abstract gold. Movie sentiment accuracy remains available.

| Rule | Valid comparisons | Calls saved/run | Rewrite effect (95% CI), pp | Looser / stricter rows | Delta F1 | Changed rows/call saved |
|---|---:|---:|---:|---:|---:|---:|
| batching | 4/4 | 9.00 | 12.50 [2.50, 25.00] | 0.75 / 0.50 | 0.1333 | 0.1389 |
| filtermap | 2/2 | 5.00 | 15.00 [0.00, 30.00] | 1.50 / 0.00 | 0.1333 | 0.3000 |
| fuse | 2/2 | 1.00 | 0.00 [0.00, 0.00] | 0.00 / 0.00 | N/A | 0.0000 |
| pushdown | 2/2 | 1.00 | 0.00 [0.00, 0.00] | 0.00 / 0.00 | 0.0000 | 0.0000 |
| reorder | 2/2 | 0.00 | 0.00 [0.00, 0.00] | 0.00 / 0.00 | N/A | N/A |
| split | 2/2 | -1.00 | 0.00 [0.00, 0.00] | 0.00 / 0.00 | N/A | N/A |

## Observed findings

- The maximum absolute control effect was 0.00 percentage points across 4 comparisons.
- No within-plan inclusion-decision noise was observed in these repeats. Therefore the measured effects equal cross-plan disagreement here; raw rationale text can still vary.
- Splitting changed an average 0.00 percentage points of decisions after noise correction. It used 1.00 additional calls per run on average. Looser/stricter counts and F1 are in the table; fusion compares the inverse plan shapes and is not independent evidence.
- Valid filter/map fusion comparisons saved 5.00 calls per run on average, with a 15.00-point effect. Coverage is 2 comparison(s); unavailable model results are not treated as zero effects.

## Interpretation and limits

Biomedical F1 is disabled unless a separate, human-approved abstract-level reference is frozen for these exact texts and query definitions. Original BioDEX report labels and lexical visibility flags never serve as a fallback. Missing/unknown annotations are not negative labels. See accuracy_reference in comparisons.csv; row disagreement and cost remain label-independent.

Effects are fractions of disagreements after subtracting within-plan noise; negative estimates are retained. Direction counts use majority decisions and count looser and stricter changes separately.

Table values are macro means over query/model comparisons. Delta F1 averages only fully labeled queries with a trusted reference; unlabeled conjunctions are excluded. Zero-division precision/recall/F1 is 0, and gold support is recorded in comparisons.csv. Changed rows per saved call uses summed changed-row counts divided by summed mean savings, and is N/A for zero or negative savings.

Confidence intervals resample row IDs within each query while keeping all repeats paired. They condition on the selected queries, models and repeats; they do not estimate generalisation to new queries, models or additional runs. Joined review/genre rows can share a review; the specified row bootstrap treats those output rows as units and may understate uncertainty from that dependence.

Passing controls means no effect detected beyond the configured tolerance; it does not establish equivalence. Zero measured noise is possible for deterministic local inference and is not by itself evidence of caching.

The output protocol uses schema-constrained batched/fused outputs, accepts one unambiguous JSON payload with surrounding prose, and discards map values for rejected rows. Retained map values remain validated. Malformed or incomplete decisions receive no validation retries. Submitted local transport retries are bounded at 1 and included in run-level call costs. costs.csv additionally includes failed-attempt overhead and flags unknown usage.

BioDEX sampling is gold-enriched for diagnostic class coverage. Its F1, call rates and effects are conditional on this selected sample and are not population estimates. preflight.csv reports class support; visibility-review.csv flags positive labels without lexical evidence. Lexical hits do not certify visibility, negation or drug causality; that review remains explicit.

**This is an exploratory pilot, not the full handoff study.** The full study requires approximately 20 queries, at least two models and larger frozen samples. Rare BioDEX labels and a small sample sharply limit accuracy conclusions.

Complete comparisons: 14. Comparisons without query-level gold: 8. Labeled comparisons with no positive gold rows: 0.

## Disagreement examples

- **bio_01 / batching / ollama_chat/llama3.2:3b / biodex:28588322** (stricter): A phase Ib study of pembrolizumab plus chemotherapy in patients with advanced cancer (PembroPlus).  BACKGROUND Pembrolizumab (P) is an anti-PD-1 antibody that blocks the interaction between programmed cell death protein 1 (PD-1) on T-cells and PD-L1 and PD-L2 on tumour cells. A phase Ib trial of P plus chemotherapy was undertaken to evaluate the safety and efficacy.   METHODS Patients with advanced, metastatic solid tumours were enrolled onto one of six treatment arms. Pembrolizumab was given: with gemcitabine (G), G+docetaxel (D), G+nab-paclitaxel (NP), G+vinorelbine (V) or irinotecan (I) until progression or toxicity, or with liposomal doxo
- **bio_01 / batching / ollama_chat/qwen2.5:7b / biodex:28588322** (stricter): A phase Ib study of pembrolizumab plus chemotherapy in patients with advanced cancer (PembroPlus).  BACKGROUND Pembrolizumab (P) is an anti-PD-1 antibody that blocks the interaction between programmed cell death protein 1 (PD-1) on T-cells and PD-L1 and PD-L2 on tumour cells. A phase Ib trial of P plus chemotherapy was undertaken to evaluate the safety and efficacy.   METHODS Patients with advanced, metastatic solid tumours were enrolled onto one of six treatment arms. Pembrolizumab was given: with gemcitabine (G), G+docetaxel (D), G+nab-paclitaxel (NP), G+vinorelbine (V) or irinotecan (I) until progression or toxicity, or with liposomal doxo
- **movie_batch_positive / batching / ollama_chat/llama3.2:3b / movie:1170018** (looser): Funnier and smarter than the average movie in which flesh-eating ghouls chow on each other.
- **movie_batch_positive / batching / ollama_chat/llama3.2:3b / movie:2638808** (looser): The entire cast is prepared to make the family unlikable at some level, but this should be a starmaking turn for Park So-dam. Her performance as Ki-jeong and her alter ego, Jessica the art student from Chicago, is raw, caustic genius.
- **movie_batch_positive / batching / ollama_chat/qwen2.5:7b / movie:2481111** (looser): Ron Howard has ensured that Solo is no embarrassment to the franchise, but the chases and hair's breadth escapes become a little tiresome in a less coherent second half.
- **movie_map_positive / filtermap / ollama_chat/llama3.2:3b / movie:1170018** (looser): Funnier and smarter than the average movie in which flesh-eating ghouls chow on each other.
- **movie_map_positive / filtermap / ollama_chat/llama3.2:3b / movie:2638808** (looser): The entire cast is prepared to make the family unlikable at some level, but this should be a starmaking turn for Park So-dam. Her performance as Ki-jeong and her alter ego, Jessica the art student from Chicago, is raw, caustic genius.
- **movie_map_positive / filtermap / ollama_chat/qwen2.5:7b / movie:2481111** (looser): Ron Howard has ensured that Solo is no embarrassment to the franchise, but the chases and hair's breadth escapes become a little tiresome in a less coherent second half.

Full raw responses and all disagreement rows are in borderline.csv and artifacts/. See summary.csv for condition-type, dataset and model breakdowns; comparisons.csv for individual precision, recall, F1, noise floors and confidence intervals.

Failed execution attempts: 0. Costs in the main table cover successful complete runs only; failed-attempt request counts and observed tokens are reported separately in failures.csv. A transport failure may consume unobserved tokens. Raw failed outputs are retained in errors/.

coverage.csv lists expected and completed runs for every plan/model, separately from failed-attempt counts.

BioDEX gold is a union of expert-coded report reactions, which may include details absent from the title/abstract input.

Filter/map accuracy here scores row inclusion only. Extracted map values are retained but not quality-scored.
