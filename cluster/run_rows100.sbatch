#!/bin/bash
#SBATCH --job-name=lf_rows100
#SBATCH --output=/fs/nexus-scratch/%u/lotus_fidelity/logs/%x_%j.out
#SBATCH --error=/fs/nexus-scratch/%u/lotus_fidelity/logs/%x_%j.err
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jjohn111@umd.edu
# LOTUS rewrite fidelity, reduced run: all 20 queries, both models, first 100 rows of each prepared dataset
# (--row-limit 100), --fidelity-only, and REPEATS = 3 (stage 1) or 5 (stage 2, after extend_to_5_repeats.sh).
# DEVIATION from HANDOFF.md (all rows, 5 repeats, no --row-limit); see ../SETUP_CLUSTER.md.
#
#   stage 1:  sbatch run_rows100.sbatch                         -> outputs/rows100-rep3-fidelity-v3
#   stage 2:  bash extend_to_5_repeats.sh, then REPEATS=5 sbatch run_rows100.sbatch -> outputs/rows100-rep5-fidelity-v3
#
# Ollama 0.40.16 runs inside the job on 127.0.0.1:21434. After the runner finishes, the analysis runs in the same job.
# Slurm emails jjohn111@umd.edu when the job ends: COMPLETED = run complete, controls passed, analysis written;
# FAILED = control gate failed, a plan failed, the run is incomplete or analysis failed (see the .out log);
# TIMEOUT = hit 2 days; resubmitting the same command resumes from completed shards.
set -euo pipefail
source /fs/nexus-scratch/$USER/lotus_fidelity/env.sh
cd "$LF_PROJECT"
REPEATS=${REPEATS:-3}
case "$REPEATS" in
  3) OUT=outputs/rows100-rep3-fidelity-v3 ;;
  5) OUT=outputs/rows100-rep5-fidelity-v3
     [ -f "$OUT/EXTENSION_PROVENANCE.json" ] || { echo "run extend_to_5_repeats.sh first"; exit 2; } ;;
  *) echo "REPEATS must be 3 or 5"; exit 2 ;;
esac
if curl -s --max-time 2 "$LF_API_BASE/api/version" >/dev/null; then echo "port 21434 already in use on $(hostname); stopping"; exit 3; fi
ollama serve > "$LF/logs/ollama_serve_${SLURM_JOB_ID}.log" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null || true' EXIT
for i in $(seq 1 60); do curl -s --max-time 2 "$LF_API_BASE/api/version" >/dev/null && break; sleep 1; done
echo "[rows100] node $(hostname) ollama $(curl -s $LF_API_BASE/api/version) repeats $REPEATS out $OUT start $(date -Is)"
python -m rewrite_fidelity run --data data/study-v2 --out "$OUT" \
  --models ollama_chat/qwen2.5:7b ollama_chat/llama3.2:3b --repeats "$REPEATS" --row-limit 100 \
  --num-ctx 16384 --max-tokens 2048 --bootstrap 1000 --fidelity-only --api-base "$LF_API_BASE"
echo "[rows100] runner finished $(date -Is)"
kill $SP 2>/dev/null || true                       # the analysis needs no model server
python - "$OUT" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1] + '/completion.json')); g = json.load(open(sys.argv[1] + '/controls.json'))
print('[rows100] completion', c, 'controls', g['status'])
sys.exit(0 if c['status'] == 'complete' and g['status'] == 'passed' else 4)
EOF
python -m rewrite_fidelity analyse "$OUT" --bootstrap 1000
echo "[rows100] analysis finished $(date -Is); report: $LF_PROJECT/$OUT/report.md"
