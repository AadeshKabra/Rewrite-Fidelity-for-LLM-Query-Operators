#!/bin/bash
#SBATCH --job-name=lf_smoke
#SBATCH --output=/fs/nexus-scratch/%u/lotus_fidelity/logs/%x_%j.out
#SBATCH --error=/fs/nexus-scratch/%u/lotus_fidelity/logs/%x_%j.err
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0:45:00
# GPU smoke test: start Ollama 0.40.16 inside the job on 127.0.0.1:21434, check both model digests, run ONE plan of ONE
# query on the study-v2 rows with each model (rewrite_fidelity smoke), and time it. Writes only under $LF/smoke.
#   QUERY=<query_id> PLAN=<plan_id> sbatch smoke_gpu.sbatch
set -euo pipefail
source /fs/nexus-scratch/$USER/lotus_fidelity/env.sh
cd "$LF_PROJECT"
: "${QUERY:?set QUERY}" "${PLAN:?set PLAN}"
if curl -s --max-time 2 "$LF_API_BASE/api/version" >/dev/null; then echo "port 21434 already in use on $(hostname); stopping"; exit 3; fi
ollama serve > "$LF/logs/ollama_serve_${SLURM_JOB_ID}.log" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null || true' EXIT
for i in $(seq 1 60); do curl -s --max-time 2 "$LF_API_BASE/api/version" >/dev/null && break; sleep 1; done
echo "[smoke] node $(hostname) ollama $(curl -s $LF_API_BASE/api/version) query $QUERY plan $PLAN"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python - <<'EOF'
import json, os, urllib.request
want = {'qwen2.5:7b': '845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e',
        'llama3.2:3b': 'a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72'}
tags = json.load(urllib.request.urlopen(os.environ['LF_API_BASE'] + '/api/tags'))
got = {m['name']: m['digest'] for m in tags['models']}
for k, v in want.items():
    print('[smoke] digest', k, 'MATCHES validation' if got.get(k) == v else f'DIFFERS: {got.get(k)}')
    assert got.get(k) == v
EOF
for P in $PLAN; do                                   # PLAN may list several plans, space-separated
for M in qwen2.5:7b llama3.2:3b; do
  S=$(date +%s)
  python -m rewrite_fidelity smoke "$QUERY" "$P" --data data/study-v2 --model "ollama_chat/$M" \
    --out "$LF/smoke/${SLURM_JOB_ID}_${QUERY}_${P}_${M//[:.]/_}" --api-base "$LF_API_BASE"
  echo "[smoke] $P $M done in $(( $(date +%s) - S )) s"
  cat "$LF/smoke/${SLURM_JOB_ID}_${QUERY}_${P}_${M//[:.]/_}/runs.csv"
done
done
nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo "[smoke] finished $(date -Is)"
