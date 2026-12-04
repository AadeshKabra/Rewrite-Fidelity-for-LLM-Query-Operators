# Running on the UMIACS Nexus cluster

How the package was set up and run on the UMIACS Nexus Slurm cluster (RTX A5000 GPUs, Ollama inside each job).
Full details, checks and timings: `SETUP_CLUSTER.md`.

On the cluster everything lives under `/fs/nexus-scratch/jjohn111/lotus_fidelity/`:
- the package is in `LotusStuff-partner-fidelity-2026-11-19/`, identical to this repository's top level apart from line
  endings;
- `SETUP_CLUSTER.md`, `env.sh` and the other notes are at the top level there;
- the scripts are in `cluster/` there;
- smoke-test outputs are in `smoke/` and job logs in `logs/`.

The scripts use those absolute paths.

| File | What |
|---|---|
| `SETUP_CLUSTER.md` | Setup record: versions, model digests, checks, timing tests, the 100-row run and its approved deviation |
| `env.sh` | Puts the venv, caches, Ollama and model weights on scratch; Ollama on `127.0.0.1:21434` |
| `smoke_gpu.sbatch` | GPU smoke and timing test: one query, one or more plans, both models |
| `run_rows100.sbatch` | The 100-row run: `REPEATS=3` (done, job 8695379) or `REPEATS=5` after the extension helper |
| `extend_to_5_repeats.sh`, `test_extend.py` | Adds repeats 3–4 to the 3-repeat run without re-running 0–2, and its CPU test |
| `full_run.sbatch` | The full HANDOFF.md run (all rows, 5 repeats); not run |
| `smoke/`, `logs/` | Smoke and timing test outputs; job logs (Ollama server logs omitted for size) |
| `constraints-from-lock.txt`, `pip_install.log` | `requirements-lock.txt` with its BOM and CRLF stripped, used as pip constraints; the install log |

Results of the 100-row, 3-repeat run: `../outputs/rows100-rep3-fidelity-v3/` (`report.md` first). Following this
repository's `.gitignore`, its 492 raw per-run artifacts (190 MB) are not tracked; they remain on cluster scratch.
