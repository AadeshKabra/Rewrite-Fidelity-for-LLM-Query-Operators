# Partner run package

Start with HANDOFF.md for setup and the exact full-run command.

Scope: all 20 queries, two local Ollama models, five repeats, fidelity and cost
only. Use --fidelity-only; accuracy is deferred for both datasets.

The fixed data/study-v2 inputs are included. Keep all rows, including papers
with unknown reference annotations. Required gold.csv files remain only for
loading/integrity checks; do not use them to report accuracy in this run.

Install Python dependencies and Ollama/model weights locally. No credentials,
venv, model weights, medical audit files or candidate pools are included.

outputs/fixes-v2-validation is historical small-sample validation evidence.
Do not seed the fresh full run from it. All actual full-run outputs are to be
created on the partner's machine.

PACKAGE_MANIFEST.json records SHA-256 hashes for every supplied payload file.
