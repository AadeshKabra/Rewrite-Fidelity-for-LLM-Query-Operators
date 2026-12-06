## 3. Method

### 3.1 Execution setting

Every plan runs on LOTUS 1.2.4 [1], which we use only as the execution engine for the semantic operators `sem_filter` and `sem_map`. We write each rewritten plan by hand, so no optimizer chooses plans. We also disable response caching, model cascades and approximate strategies, so every row decision comes from a fresh LLM request.

Two open-weight models serve as the LLM: Qwen2.5-7B and Llama-3.2-3B. Both are served locally through Ollama with temperature 0, a 16,384-token context window and a 2,048-token output limit. For each model we record the exact weight digest.

The harness counts every prompt submitted to the model, including transport retries. It records input and output tokens and wall-clock time, and it stores the raw response for every row. A response that is truncated, empty, ambiguous or fails to parse is recorded as a failure. It is never silently counted as `false`.

### 3.2 Data and queries

We use two datasets:

- **BioDEX:** titles and abstracts of biomedical papers. Queries ask whether a paper reports specific adverse drug reactions.
- **SemBench movie reviews:** queries ask about sentiment and content.

For join queries, we use a one-to-many equijoin of reviews with each movie's genres (`movie_join`).

Each dataset has a frozen 200-row sample with fixed row IDs and integrity hashes, drawn with seed 724. For BioDEX, the 200 papers come from a 6,000-paper candidate pool. The sample was enriched using report tags so that each query has at least 10 likely positive rows. **It is therefore not representative of how often these conditions occur in the full population.** Only the text field is shown to the model; metadata never reaches the prompt.

Table 1 lists the 20 queries, grouped into four families by the rewrites that apply to them.

| Family | Queries | Plans executed | Comparisons |
|---|---|---|---|
| Conjunction (2 conditions) | 8 BioDEX, 6 movie | original, split, fuse, batch10, reorder | split, fuse, batching, reorder |
| Batching | 2 movie | original, batch10 | batching |
| Filter+map | 1 BioDEX, 1 movie | original, filtermap_fused | filter/map fusion |
| Join pushdown | 2 movie_join | pushdown_orig, pushdown | pushdown |

This gives 82 query–plan combinations. With 2 models and 5 repeats, that is 820 logical plan runs.

### 3.3 Rewrite rules

Let a query be a conjunction of conditions $c_1 \wedge c_2$.

**Prompt-changing rules** change the question the model is asked:

- **Split.** The original asks one prompt per row with the combined predicate "$(c_1)$ AND $(c_2)$". The rewrite applies one filter per condition in sequence. The second filter sees only rows that passed the first.
- **Fuse.** This is the inverse of split. The sequential split plan is the baseline, and the fused plan asks one combined prompt.
- **Batching (batch10).** Ten rows, each with its ID, are sent in a single prompt. The model must return a JSON object with a Boolean decision for every ID. The output is schema-constrained, and a batch with a missing or extra ID counts as a failure. Rows keep the frozen order, and the last batch may be shorter than ten.
- **Filter+map fusion.** The original filters the rows and then runs a separate map prompt on the rows it kept. The fused plan asks one prompt that returns a decision and, for kept rows, the mapped value (at most 512 characters).

**Prompt-preserving rules** act as controls:

- **Reorder.** The split plan's conditions are applied in the reverse order. Each row that reaches a filter gets the same question.
- **Pushdown.** The original filters the joined rows. The rewrite filters each distinct review once, before the join, then joins the surviving review IDs back to the same output rows.

### 3.4 Repeated execution

Each plan runs $k=5$ times per model on the identical set of rows. The number of repeats must be odd so that majority votes cannot tie. Because of compute time, the run reported here uses $k=3$ on the first 100 rows of each sample (see Experimental Setup).

**Controls come first.** All reorder and pushdown runs for both models finish before any experimental rewrite runs. A control *fails* if its 95% bootstrap interval for the noise-adjusted effect (§3.5) excludes zero **and** the magnitude of that effect exceeds a tolerance of 0.01. If any control fails, execution stops, and no experimental rewrite is interpreted. Passing the control gate means only that no effect was detected; it is not a proof of equivalence.

Every run is written as an artifact named by a hash of its query, plan, model and repeat index. The experiment manifest stores hashes of the code, data and protocol, and an interrupted experiment resumes only if none of these have changed.

### 3.5 Metrics

For a query, model and pair of plans $(O, R)$, let $o_{i,t}, r_{i,t} \in \{0,1\}$ be the decisions on row $i$ in repeat $t=1..k$.

**Self-disagreement (noise floor).** For each plan, this is the fraction of rerun pairs that disagree on row $i$:

$$s^O_i = \binom{k}{2}^{-1} \sum_{t<u} \mathbb{1}[o_{i,t} \neq o_{i,u}],$$

and $s^R_i$ is defined the same way for $R$.

**Cross-disagreement.** This is the fraction of original × rewrite run pairs that disagree on row $i$:

$$x_i = \frac{1}{k^2} \sum_{t,u} \mathbb{1}[o_{i,t} \neq r_{i,u}].$$

**Noise-adjusted rewrite effect.** This is the cross-disagreement minus the average of the two noise floors, averaged over rows:

$$\Delta = \frac{1}{n} \sum_i \Big( x_i - \tfrac{1}{2}(s^O_i + s^R_i) \Big).$$

If a rewrite changes nothing beyond noise, $\Delta \approx 0$. A deterministic model and a rewrite that flips a fraction $p$ of rows give $\Delta = p$.

**Direction.** For each row we take the majority decision over the $k$ repeats of each plan.

- A row is **looser** if the rewrite keeps it and the original rejects it.
- A row is **stricter** in the opposite case.
- **Rows changed** is the number of looser rows plus stricter rows.

**Cost.**

- **Calls saved** is the mean number of LLM calls per run of $O$ minus the same mean for $R$.
- **Changed rows per call saved** is rows changed divided by calls saved. This ratio is reported only when calls saved is greater than zero.
- Token counts are reported separately.

**Uncertainty.** Each statistic gets a 95% paired row-bootstrap interval: 1,000 resamples of rows, with each row's original and rewrite decisions kept together, seed 724. Costs are run-level totals and receive no bootstrap interval.

### 3.6 Scope

The experiment runs in fidelity-only mode. We measure whether, how often and in which direction a rewrite changes a query's answer, and what it saves. We do **not** measure whether the changed answers are more or less correct: no precision, recall or F1 is reported. Changed-row examples are inspected qualitatively but are not a labeled accuracy evaluation.
