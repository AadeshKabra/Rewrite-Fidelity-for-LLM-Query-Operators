# Measuring Rewrite Fidelity for Semantic Query Operators

CMSC 724 course project, University of Maryland. Jayden John and Aadesh Kabra.

**Report:** [`report/report.pdf`](report/report.pdf)

Optimizers for LLM-powered semantic operators reuse relational rewrite rules (filter reordering,
pushdown, condition splitting and fusion, row batching), but these rewrites need not return the same
rows. This repository contains the harness, frozen data, run logs and analysis behind the report.
It measures **rewrite fidelity**: how closely a rewritten plan reproduces the original plan's answers
once run-to-run model noise is subtracted, together with the direction of each change and the LLM
calls and tokens the rewrite saves. LOTUS 1.2.4 executes every plan; plans are written by hand, so
no optimizer chooses them.

Main results (final run, 20 queries, 100 rows per dataset, 3 repeats, Qwen2.5-7B and Llama-3.2-3B):

| Rule | Calls saved / run | Tokens saved | Answers changed |
|---|---|---|---|
| Batching (10 rows per prompt) | 90.0 | 34.6% | 16.1 pp |
| Filter–map fusion | 26.0 | 2.6% | 8.5 pp |
| Fuse / split (same pair of prompts) | ±16.0 | −3.6% / 3.5% | 7.1 pp |
| Reorder, pushdown (controls) | 9.6, 4.0 | 1.6%, 4.0% | 0.0 pp |

## Repository layout

| Path | Contents |
|---|---|
| `rewrite_fidelity/` | The harness: query catalogue, hand-written plans, Ollama transport, repeated runs, metrics and analysis (`python -m rewrite_fidelity --help`) |
| `config/queries.json` | The 20 queries and their conditions |
| `data/study-v2/` | Frozen 200-row samples (BioDEX, SemBench movies, movie–genre join) with row IDs and integrity hashes |
| `outputs/rows100-rep3-fidelity-v3/` | **Final run (S5)** used for every result in the report |
| `outputs/prelim-20q-40r/` | Preliminary run (S4, 40 rows), compared in Section 5.6 |
| `outputs/fixes-v2-validation/`, `outputs/timing-test/` | Pilot stages S2 and S3 (Table 2) |
| `outputs/laptop-*` | Concurrency check in the Limitations (Section 5.8) |
| `report/` | Report PDF, figure script, and `report_numbers.py` for the numbers not produced by the harness |
| `cluster/` | Slurm scripts, setup record (`SETUP_CLUSTER.md`) and job logs of the final run on UMIACS Nexus |
| `tests/` | 61 offline tests (no model needed) |
| `docs/` | Historical working notes; not needed to reproduce the report |

Each run directory contains `decisions.csv` (every row decision of every run, with the raw model
response), `runs.csv` (calls, tokens and time per plan run), `experiment.json` (settings, model
digests, code and data hashes), `controls.json`, and the analysis outputs `comparisons.csv`,
`summary.csv`, `borderline.csv` and `report.md`. The raw per-run JSON shards (`artifacts/`, 190 MB)
are not tracked; everything the analysis needs is in the CSV files.

## Reproducing the results

There are three levels. Levels 1 and 2 need no GPU and no model.

### Setup (Python 3.11)

Windows PowerShell, from the repository root (creates `.venv`, installs dependencies, runs the tests):

```powershell
.\scripts\setup.ps1
```

Linux or macOS:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`requirements-lock.txt` records the exact versions used. No API keys are needed; `.env` can stay empty.
The commands below use `python`; on Windows without activating the environment, use
`.\.venv\Scripts\python.exe` instead.

### Level 1: offline tests (seconds)

```bash
python -m unittest discover -s tests -v
```

The tests check plan construction, response parsing, failure handling and the metrics on synthetic
logs with known effects.

### Level 2: every table, figure and number in the report from the saved logs (about 1 minute)

```bash
python -m rewrite_fidelity analyse outputs/rows100-rep3-fidelity-v3 --bootstrap 1000
python report/make_extra_figures.py
python report/report_numbers.py
```

1. `analyse` recomputes Table 4 (effects, row-bootstrap intervals, looser/stricter counts, calls saved,
   changed rows per call saved), Tables 6–7 (by dataset, model and condition type) and the
   noise figures of Section 5.1. It rewrites the CSV files in place; the result is identical to the
   committed files.
2. `make_extra_figures.py` redraws Figures 1–4 into `report/figures/`.
3. `report_numbers.py` recomputes the numbers that `analyse` does not: token savings and query-level
   intervals (Table 4), the result-set table (Table 5), BioDEX kept rows (Section 5.4), batch position
   and answer style (Section 5.2), the sentiment-label check (Section 5.5) and the concurrency check
   (Section 5.8). Its output is saved in `report/report_numbers_output.txt`.

| Report item | Source |
|---|---|
| Table 4, effect / CIs / L–S / calls / rate | `outputs/rows100-rep3-fidelity-v3/summary.csv` |
| Table 4, tokens and query CI; Table 5 | `report/report_numbers.py` |
| Tables 6 and 7 | `summary.csv` (`breakdown` = dataset, model, condition_type) |
| Per-query and per-model values | `comparisons.csv` |
| Changed rows with both raw responses (Section 5.7) | `borderline.csv` |
| Run cost and coverage (Section 4.5) | `runs.csv`, `costs.csv`, `coverage.csv` |
| Figures 1–4 | `report/make_extra_figures.py` |

### Level 3: rerunning the experiment (needs Ollama and a GPU)

Install [Ollama](https://ollama.com) (the final run used version 0.40.16) and the two models. The run
records each model's weight digest and refuses to resume if it changes.

```bash
ollama pull qwen2.5:7b    # digest 845dbda0ea48...
ollama pull llama3.2:3b   # digest a80c4f17acd5...
```

Quick check, one model and two queries on 20 rows (a few minutes):

```bash
python -m rewrite_fidelity run --models ollama_chat/llama3.2:3b --queries movie_push_negative movie_batch_negative --repeats 3 --row-limit 20 --fidelity-only --out outputs/quick-check
python -m rewrite_fidelity analyse outputs/quick-check
```

The final run (S5). It took 13.6 GPU-hours on one RTX A5000 (24 GB); on a 6 GB laptop GPU expect
several times longer. The cluster version with its Slurm settings is `cluster/run_rows100.sbatch`.

```bash
python -m rewrite_fidelity run --data data/study-v2 --out outputs/rerun-rows100 --models ollama_chat/qwen2.5:7b ollama_chat/llama3.2:3b --repeats 3 --row-limit 100 --num-ctx 16384 --max-tokens 2048 --bootstrap 1000 --fidelity-only
python -m rewrite_fidelity analyse outputs/rerun-rows100 --bootstrap 1000
```

The runner executes the reorder and pushdown controls first and stops if any control fails. Each
completed plan run is saved immediately, so rerunning the same command resumes an interrupted run.
Use a new `--out` directory for every new experiment; the runner refuses to mix runs with different
code, data, models or settings. Ollama listens on `http://127.0.0.1:11434` by default; pass
`--api-base` for another address.

Concurrency check (Section 5.8), Llama only, about 45 minutes. Start the server with
`OLLAMA_NUM_PARALLEL=1 ollama serve` and run:

```bash
python -m rewrite_fidelity run --models ollama_chat/llama3.2:3b --queries movie_push_negative movie_batch_negative --repeats 3 --row-limit 100 --fidelity-only --out outputs/laptop-serial
```

Then restart it with `OLLAMA_NUM_PARALLEL=2 ollama serve` and run the same command twice **at the same
time**, with `--out outputs/laptop-concurrent-A` and `--out outputs/laptop-concurrent-B`.

Because model outputs are nearly but not exactly deterministic, and differ across GPUs and Ollama
versions, a rerun should reproduce the effects closely but not bit for bit.

## Data

The frozen samples in `data/study-v2/` were drawn once with seed 724 and are what every run uses;
there is no need to download anything. BioDEX papers come from a 6,000-paper candidate pool and were
enriched with papers whose reports are tagged with each query's reactions, so the sample is not
representative of BioDEX as a whole. Movie reviews come from the public SemBench snapshot. Only the
text field reaches the model. The commands that built the samples are in
`docs/DEVELOPER_NOTES.md` (sections "Prepare real data" and "Protocol v2 fixes").

## Sources

- LOTUS: Patel et al., *Semantic Operators and Their Optimization*, PVLDB 18(11), 2025.
- BioDEX: D'Oosterlinck et al., 2023 ([GitHub](https://github.com/KarelDO/BioDEX)).
- SemBench movie scenario: Lao et al., 2026 ([GitHub](https://github.com/yimingshi-cs/SemBench)).
