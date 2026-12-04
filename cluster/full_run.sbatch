#!/bin/bash
#SBATCH --job-name=lf_full
#SBATCH --output=/fs/nexus-scratch/%u/lotus_fidelity/logs/%x_%j.out
#SBATCH --error=/fs/nexus-scratch/%u/lotus_fidelity/logs/%x_%j.err
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
# NOT SUBMITTED. The HANDOFF.md full run (all 20 queries, both models, 5 repeats, --fidelity-only) on one RTX A5000,
# with Ollama 0.40.16 started inside the job on 127.0.0.1:21434. The runner resumes from completed shards, so a run
# longer than the 1-day limit continues by resubmitting this same script (identical command, output path, code, data,
# models and --api-base):  sbatch --dependency=afterany:<previous job> full_run.sbatch
# Analysis is a separate CPU step afterwards (see SETUP_CLUSTER.md).
set -euo pipefail
source /fs/nexus-scratch/$USER/lotus_fidelity/env.sh
cd "$LF_PROJECT"
if curl -s --max-time 2 "$LF_API_BASE/api/version" >/dev/null; then echo "port 21434 already in use on $(hostname); stopping"; exit 3; fi
ollama serve > "$LF/logs/ollama_serve_${SLURM_JOB_ID}.log" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null || true' EXIT
for i in $(seq 1 60); do curl -s --max-time 2 "$LF_API_BASE/api/version" >/dev/null && break; sleep 1; done
echo "[full] node $(hostname) ollama $(curl -s $LF_API_BASE/api/version) start $(date -Is)"
python -m rewrite_fidelity run --data data/study-v2 --out outputs/full20-fidelity-v3 \
  --models ollama_chat/qwen2.5:7b ollama_chat/llama3.2:3b --repeats 5 --num-ctx 16384 --max-tokens 2048 \
  --bootstrap 1000 --fidelity-only --api-base "$LF_API_BASE"
echo "[full] finished $(date -Is)"
