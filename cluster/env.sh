# LOTUS rewrite-fidelity project on the UMIACS cluster: source this before any setup, test or run step.
# Everything (venv, Ollama, model weights, caches, temp files) stays on scratch; nothing defaults into home.
export LF=/fs/nexus-scratch/jjohn111/lotus_fidelity
export LF_PROJECT=$LF/LotusStuff-partner-fidelity-2026-11-19
export LF_VENV=/fs/nexus-scratch/jjohn111/venvs/lotus_fidelity
export PIP_CACHE_DIR=$LF/cache/pip
export XDG_CACHE_HOME=$LF/cache/xdg
export HF_HOME=$LF/cache/huggingface
export TMPDIR=$LF/cache/tmp
export OLLAMA_MODELS=$LF/ollama_models
export OLLAMA_HOST=127.0.0.1:21434          # own port: a shared node may run someone else's Ollama on 11434
export LF_API_BASE=http://127.0.0.1:21434    # pass as --api-base to rewrite_fidelity
export PATH=$LF/ollama/bin:$PATH
mkdir -p "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$HF_HOME" "$TMPDIR" "$OLLAMA_MODELS"
[ -f "$LF_VENV/bin/activate" ] && source "$LF_VENV/bin/activate"
