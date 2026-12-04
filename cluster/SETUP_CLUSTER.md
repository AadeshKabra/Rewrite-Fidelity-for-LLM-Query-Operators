# LOTUS rewrite-fidelity project on the UMIACS cluster

Set up 2026-12-01 from `/nfshomes/jjohn111/LotusStuff-partner-fidelity-2026-11-19.zip`
(sha256 `95a93835aef95ddeb28eb04973fc9e7d3c7f8db8c842914ae87b523fc89cadae`; the zip in home is the backup, because
scratch is not backed up). The package's HANDOFF.md asks for: recreate the environment, install the two models,
rerun the tests, check the frozen inputs, then run the full study. Everything up to the full run is done. **The full run
has not been started.**

## Where things are (all on scratch)

| What | Path | Size |
|---|---|---|
| Project (unzipped, unchanged except a blank `.env` copied from `.env.example`) | `/fs/nexus-scratch/jjohn111/lotus_fidelity/LotusStuff-partner-fidelity-2026-11-19` | 1.8 MB |
| Python 3.11.11 venv | `/fs/nexus-scratch/jjohn111/venvs/lotus_fidelity` | 6.3 GB |
| Ollama 0.40.16 (binary and libraries) | `/fs/nexus-scratch/jjohn111/lotus_fidelity/ollama` | 2.4 GB |
| Model weights (`OLLAMA_MODELS`) | `/fs/nexus-scratch/jjohn111/lotus_fidelity/ollama_models` | 6.3 GB |
| pip cache, downloaded Ollama archive (both deletable) | `cache/pip`, `downloads/` | 3.1 GB, 1.5 GB |
| Environment settings | `env.sh` | |
| Cluster scripts | `cluster/smoke_gpu.sbatch`, `cluster/full_run.sbatch` | |
| Logs | `logs/` | |

`source /fs/nexus-scratch/jjohn111/lotus_fidelity/env.sh` before anything. It activates the venv and points pip, Hugging
Face, XDG caches, temp files and Ollama models at scratch. Ollama itself still writes a 136 KB identity key and cache to
`~/.ollama` in home; that is expected.

## What was checked

- **Python packages:** `requirements.txt`, constrained to the exact versions in `requirements-lock.txt` (BOM and Windows
  line endings stripped into `constraints-from-lock.txt`). `pip check`: no broken requirements. The 8 versions recorded
  in the validation run's `environment.json` all match: lotus-ai 1.2.4, pandas 2.3.3, numpy 1.26.4, torch 2.14.1
  (CUDA 13.0 build on Linux), matplotlib 3.11.2, datasets 4.8.5, litellm 1.105.0, pyarrow 21.0.0. Linux adds the NVIDIA
  CUDA packages that Windows torch does not list.
- **Offline tests:** `python -m unittest discover -s tests`: 61 tests, OK (the count in HANDOFF.md).
- **Frozen inputs:** all 59 files in `PACKAGE_MANIFEST.json` match their SHA-256.
- **Ollama:** v0.40.16, the version the validation run recorded (not the newest, 0.40.19), from the GitHub release;
  archive SHA-256 `87bfafb2…788d` matches the published value.
- **Models:** `qwen2.5:7b` digest `845dbda0…697e` and `llama3.2:3b` digest `a80c4f17…8b72`, both Q4_K_M. Both match
  the digests in the validation run's `experiment.json`.
- **Code scan before running it:** network calls go only to the Ollama address (`--api-base`) and, in the unused
  `prepare` command, to GitHub. No file deletion or shell calls.

## Cluster differences from HANDOFF.md

- **Port:** Ollama runs inside each Slurm job on `127.0.0.1:21434`, not the default 11434, so a job can never talk to
  another user's Ollama on a shared node. Every `rewrite_fidelity` command therefore gets `--api-base
  http://127.0.0.1:21434`. The runner records `api_base` as a run invariant, so keep it the same for the whole study.
- **Where Ollama runs:** only inside GPU jobs (RTX A5000, 24 GB). The login node ran it once, only to download models.
- **Time limit:** the `high` queue allows 1 day per job. The runner resumes from completed shards, so a longer run
  continues by resubmitting the identical script with a dependency on the previous job.

## Commands

```bash
# smoke test (one plan, both models; done once, see below)
QUERY=movie_batch_positive PLAN=original sbatch /fs/nexus-scratch/jjohn111/lotus_fidelity/cluster/smoke_gpu.sbatch

# full study (NOT yet submitted); resubmit the same script to continue after the 1-day limit
sbatch /fs/nexus-scratch/jjohn111/lotus_fidelity/cluster/full_run.sbatch
sbatch --dependency=afterany:<previous job id> /fs/nexus-scratch/jjohn111/lotus_fidelity/cluster/full_run.sbatch

# analysis afterwards (CPU; no Ollama needed)
source /fs/nexus-scratch/jjohn111/lotus_fidelity/env.sh; cd $LF_PROJECT
python -m rewrite_fidelity analyse outputs/full20-fidelity-v3 --bootstrap 1000
```

Per HANDOFF.md: keep `--fidelity-only`; do not pass `--queries`, `--pilot`, `--row-limit` or `--seed-from`; do not
change code, prompts, data, models or settings once the run starts; accuracy fields are intentionally unavailable.

## Smoke test result (job 8684635, 2026-12-01, gammagpu01, RTX A5000; 7 min 22 s)

`movie_batch_positive`, plan `original`, all 200 movie rows, one run per model. Outputs: `smoke/8684635_*`.

| Model | Calls | Input / output tokens | Wall | Per call | True decisions | Empty |
|---|---|---|---|---|---|---|
| qwen2.5:7b | 200 | 24,121 / 4,135 | 190 s | 0.95 s | 123 | 0 |
| llama3.2:3b | 200 | 26,272 / 6,644 | 199 s | 1.00 s | 84 | 0 |

Both digests matched inside the job. With both models loaded the GPU used 9.8 GB of 24 GB. The two models agreed on
159 of 200 rows (descriptive only; this is not an accuracy or fidelity result).

**Full-run time (calculation, not a measurement):** the estimator gives 131,220–195,200 calls. At the measured ~1 s per
call that is 36–54 GPU-hours. These movie prompts are short (about 120–130 input tokens per call); BioDEX prompts and
10-row batches are longer, so the real figure is likely higher. Expect roughly 2–4 consecutive 1-day jobs. Check the
first job's progress before relying on this.

## BioDEX timing test (job 8694934, 2026-12-02, gammagpu04, RTX A5000; 12 min 22 s)

`bio_01`, all 200 BioDEX rows, plans `original` (one row per call) and `batch10` (ten rows per call), both models.
Outputs: `smoke/8694934_*`. Digests matched inside the job; GPU memory 9.8 GB with both models loaded.

| Plan | Model | Calls | Input / output tokens | Plan wall | Per call |
|---|---|---|---|---|---|
| original | qwen2.5:7b | 200 | 87,748 / 8,002 | 268 s | 1.34 s |
| original | llama3.2:3b | 200 | 88,053 / 6,636 | 196 s | 0.98 s |
| batch10 | qwen2.5:7b | 20 | 70,704 / 3,456 | 110 s | 5.5 s |
| batch10 | llama3.2:3b | 20 | 68,043 / 2,232 | 63 s | 3.1 s |

**Estimate for 100 rows and 3 repeats (calculation from these measurements):** 39,372–58,560 calls. Single-row calls
cost 1.16 s for BioDEX and 0.97 s for movies (two-model averages), and the 160 batched calls per model-repeat cost 4.33 s
each. Plan execution comes to 12.6–18.3 GPU-hours, or about 14–20 hours with 10% harness overhead. That fits one 1-day
job. This setting departs from HANDOFF.md (all rows, 5 repeats) and must be recorded as a deviation.

## 100-row run with 3 repeats, extendable to 5 (scripts written 2026-12-02; NOT submitted)

**Deviation from HANDOFF.md** (all rows, 5 repeats, no `--row-limit`): `--row-limit 100` keeps the first 100 rows of
each prepared dataset (hash order, seed 724; for the join, the first 100 base reviews with all their join rows).
Record it as a deviation and agree it with the protocol owner.

- **Stage 1:** `sbatch /fs/nexus-scratch/jjohn111/lotus_fidelity/cluster/run_rows100.sbatch` writes
  `outputs/rows100-rep3-fidelity-v3`. One job (`default` queue, 2-day limit; estimate 14–20 h). It runs the analysis
  when the runner finishes.
- **Stage 2, any time later:** `bash cluster/extend_to_5_repeats.sh`, then
  `REPEATS=5 sbatch cluster/run_rows100.sbatch`. This writes `outputs/rows100-rep5-fidelity-v3` and runs only repeats
  3 and 4 (estimate about 9–13 h). Stage 1's folder is never modified.
- **How the extension works:** the runner saves one artifact per (query, plan, model, run_idx) and skips existing ones,
  but refuses a folder whose `experiment.json` differs, `repeats` included. The helper copies stage 1's artifacts and
  error records into a new folder, together with its `experiment.json` with only `repeats` changed from 3 to 5. It
  records everything in `EXTENSION_PROVENANCE.json`: source, hashes, the one edited key. The runner still checks
  every other setting, the code, data and model identities before resuming. The new repeats run in a later job, on
  possibly another GPU node.
- **Tested on CPU** (`cluster/test_extend.py`, the package's own fake model and fixture): stage 2 made model calls only
  for run_idx 3–4 (18 of 18 logged calls); 0–2 were reused; the run completed; controls passed; `analyse` accepted 5
  repeats; any other changed setting was refused; the stage 1 folder was byte-identical afterwards. All passed. Package
  manifest files unchanged.
- **Email:** each job has `--mail-type=END,FAIL --mail-user=jjohn111@umd.edu`, so the cluster (Slurm, `/bin/mail`)
  emails when the job ends. The subject gives the state:
  - `COMPLETED`: run complete, controls passed, analysis written;
  - `FAILED`: control gate failed, a plan failed, the run is incomplete or analysis failed;
  - `TIMEOUT`: resubmit the same command to resume.
  Delivery has not been tested; no test email was sent.
- **Deviation approved (2026-12-02):** the user, who owns the protocol, approved the 100-row, 3-repeat run (extendable
  to 5) as a recorded deviation from HANDOFF.md.
- **Running on tron instead of gamma (checked 2026-12-02):** the `nexus` account may use tron with the `default`
  (3-day), `medium` and `high` queues. No script change is needed; command-line options override the script's:
  `sbatch --partition=tron --account=nexus --qos=default --gres=gpu:rtxa5000:1 cluster/run_rows100.sbatch`.
  - RTX A5000 (24 GB) is the GPU the timing tests used.
  - RTX A4000 (16 GB) fits the models (9.8 GB with both loaded). It has about 58% of the A5000's memory bandwidth, so
    expect it to be slower (estimate, not measured).
- **Stage 1 submitted 2026-12-02 16:27:** job 8695379 on gammagpu03 (gamma, `default` queue, 2-day limit), script
  `run_rows100.sbatch` sha256 16af2ed52e2305e2 (helper `extend_to_5_repeats.sh` b4f71b16e7a01070). Output:
  `outputs/rows100-rep3-fidelity-v3`; log `logs/lf_rows100_8695379.out`. First plan run: `bio_01` split, repeat 0,
  qwen, 102 calls in 54.8 s.
- **Stage 1 finished 2026-12-03 06:02:** job 8695379 COMPLETED, 13 h 36 min. 492 of 492 runs, 49,296 decisions,
  0 failed attempts, control gate passed, analysis written (124 comparisons). 42,810 model calls; 13.2 M input and
  1.56 M output tokens. Repeat-to-repeat noise was almost zero: self-disagreement was nonzero in 2 of 124 comparisons
  for the original plans and 9 of 124 for the rewrites, at most 4.7 points.
