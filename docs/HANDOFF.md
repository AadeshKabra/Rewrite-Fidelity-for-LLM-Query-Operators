# Project handoff from Jayden to Aadesh

Updated November 19, 2026. **Run all 20 queries for fidelity and cost only.
Accuracy is deferred.** The full experiment has not been started.

## What I completed

I implemented both the plan side and measurement side of the LOTUS rewrite
fidelity project. You do not need to rebuild the harness or metric code.

- Twenty queries across BioDEX and SemBench movies, with manually implemented
  split, fuse, batching and filter/map fusion plans, plus reorder/pushdown
  controls. LOTUS is the execution engine, not the optimizer under evaluation.
- Loaders, frozen inputs/IDs, mappings, integrity manifests and setup scripts.
- Controls-first repeated runs, raw response retention, resumable per-run
  artifacts, real request/token accounting, retries and explicit output failures.
  Response caching, cascades and approximate optimizations are disabled.
- Noise-adjusted disagreement, separate looser/stricter direction counts, call
  savings, rows changed per call saved, row-bootstrap intervals, tables, figures
  and borderline-row exports. Accuracy code exists but is disabled for this run.
- Fixes requiring complete batch IDs and valid structured filter/map outputs;
  malformed or missing decisions never silently become false labels.
- The latest recorded offline suite passed **61 tests**. Small live integration
  validation completed **66/66 plan runs**, **600 physical requests**, and **72
  structured outputs**, with passed controls. This used four queries, 10 primary
  rows/11 join rows, three repeats and earlier v2 BioDEX wording. It demonstrates
  small-sample execution, not full-study control equivalence or current accuracy.

I also reviewed all 1,600 AI medical-label drafts and reported that they were
correct. That audit is complete and preserved; do not repeat it for this run.
The labeling/reference work is deferred because fidelity/cost comparisons do not
need reference labels. We are keeping the original 200 BioDEX papers, including
papers with unknown reference annotations. No labels or papers were removed.

## Your remaining work

1. Recreate the environment, install the two experiment models and rerun tests.
2. Check the frozen inputs and use the command below to run the full catalogue
   with five repeats and `--fidelity-only`.
3. Let the runner execute controls first. If the control gate fails, investigate
   before trusting experimental effects. Do not loosen its tolerance after seeing
   results just to continue. A pilot passing does not guarantee full-data controls.
4. Run analysis, inspect completion/coverage/failures and borderline examples,
   then prepare the fidelity/cost results. No new labeling, positive-class
   enrichment, reference freezing or removal of unknown annotations is required.

## Setup and full-run commands

Use Python 3.11. Install/start Ollama as a separate local application, outside the
Python venv, then install the two experiment models. From the project root on
Windows:

```powershell
.\scripts\setup.ps1
ollama pull qwen2.5:7b
ollama pull llama3.2:3b
```

The setup script runs dependency checks and the offline tests. If `ollama` is not
on PATH, invoke its installed executable; on Jayden's machine the usual location
was `$env:LOCALAPPDATA\Programs\Ollama\ollama.exe`. The local API endpoint is
`http://127.0.0.1:11434`. No paid-provider API key is required. The annotation model
Qwen3.5-9B is not needed. Recreate the venv; do not copy Jayden's installed venv,
model weights or GPU drivers.

For macOS/Linux, create an equivalent Python 3.11 venv, install
`requirements.txt`, run `python -m pip check` and
`python -m unittest discover -s tests`, then substitute your Python path below.
The supplied setup script is Windows-only.

Run the full study and its analysis:

```powershell
.\.venv\Scripts\python.exe -m rewrite_fidelity run --data data/study-v2 --out outputs/full20-fidelity-v3 --models ollama_chat/qwen2.5:7b ollama_chat/llama3.2:3b --repeats 5 --num-ctx 16384 --max-tokens 2048 --bootstrap 1000 --fidelity-only
.\.venv\Scripts\python.exe -m rewrite_fidelity analyse outputs/full20-fidelity-v3 --bootstrap 1000
```

This runs **all 20 queries**, both models and all prepared rows, at temperature
zero. `data/study-v2` has 200 BioDEX rows, 200 movie rows and 200 prepared joined
rows. Omit `--queries`, `--pilot` and `--row-limit` so the run is not restricted.
Keep `--fidelity-only`: it intentionally omits all accuracy, including movie F1,
and bypasses the reference/class-support gate while retaining live control gates.
Do not run `approve-labels` or try to make `accuracy_ready` true for this study.
An optional preflight report may still show accuracy unavailable; that is expected
and does not block this explicit fidelity-only route.

The active protocol is `config/protocol-v3.json` plus the explicit arguments
above. Historical cloud-model/1,000-row proposals in `config/experiment.json`
are not the current command. Keep code, prompts, mappings, data and settings
fixed once this run starts. The unchanged `.gold.csv` files are still needed by
loader/integrity code, but must not be used to report accuracy in this run.

## Scale, resume and failures

There are **820 planned logical plan runs**: 82 query/plan combinations times
two models times five repeats. The current estimator for 200 rows suggests about
**131,220 to 195,200 submitted prompt calls**, excluding retries. This is an
estimate, not a measured runtime or the number of logical runs. The full study
is substantially larger than the pilot.

Resume by rerunning the identical command with the same output path and unchanged
code, data, model digests and settings. Completed run shards are reused; new
repeat identities make fresh inference requests. Do not import the old v2 pilot
with `--seed-from`, because its sample, biomedical wording and protocol differ.

The default stops on errors. If you deliberately add `--continue-on-error`, it
can preserve experimental failures and continue other runs; controls still fail
fast. Incomplete comparisons must be excluded/reported. A `completion.json`
file can say `partial`, so inspect status and coverage rather than its existence.

## Results to return

Return the complete new experiment output folder, including environment/config
and data snapshots, `artifacts/`, any `errors/`, `decisions.csv`, `runs.csv`,
`controls.json`, `completion.json`, `coverage.csv`, `failures.csv`, `costs.csv`,
`comparisons.csv`, `summary.csv`, `report.md`, plots and `borderline.csv`.

Check coverage against 820 planned logical runs, verify passed controls, and
explain missing comparisons and failed-attempt costs. Report noise floors,
noise-adjusted rewrite effects with uncertainty, looser/stricter counts, request
and token costs, call savings, and rows changed per call saved. Accuracy fields
are intentionally unavailable, not zero; report no precision, recall, F1 or
delta-F1 for either dataset. This run cannot establish whether changed decisions
are more correct or less correct. Discuss interesting changed-row examples
without presenting them as a labeled accuracy evaluation.

The sample was originally enriched using report tags and is not representative
of population prevalence. Preserve that sampling description in the writeup.

## Deferred accuracy work

Keep the existing medical audit and source labels intact for later. If accuracy
is resumed, document the AI-assisted review provenance, formalize the reference,
address unknown annotations, and obtain adequate confirmed positive-class support
before using the accuracy-inclusive route. The 20 unknown labels, 14 affected
papers and sparse positives are not blockers for the current fidelity-only run.
Medical audit files and the 6,000-paper candidate pool are optional deferred
supplements rather than necessary contents of this execution package.
