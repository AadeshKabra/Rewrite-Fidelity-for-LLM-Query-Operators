#!/bin/bash
# Prepare stage 2 (repeats 3 and 4) of the 100-row run WITHOUT re-running repeats 0-2 and without editing package code.
#
# The runner saves one artifact per (query, plan, model, run_idx) and skips artifacts that already exist, but its
# experiment.json records `repeats` and it refuses an output folder whose settings differ. This script:
#   1. checks stage 1 is complete, its controls passed and its manifest says repeats = 3;
#   2. creates a NEW folder rows100-rep5-fidelity-v3 holding copies of stage 1's experiment.json (with ONLY `repeats`
#      changed from 3 to 5), artifacts/ and errors/ (failed attempts stay counted);
#   3. writes EXTENSION_PROVENANCE.json recording the source folder, its manifest hash, every copied file's hash and
#      the one edited key.
# Stage 1's folder is never modified. Then: REPEATS=5 sbatch run_rows100.sbatch. The runner checks the edited manifest
# against the live code, data, models and settings (anything else changed -> it refuses), resumes run_idx 0-2 from the
# copies, runs run_idx 3-4 (controls first, gate over all 5), and the analysis covers all five repeats.
set -euo pipefail
source /fs/nexus-scratch/$USER/lotus_fidelity/env.sh
cd "$LF_PROJECT"
python - <<'EOF'
import datetime, hashlib, json, pathlib, shutil, sys
import os
A = pathlib.Path(os.environ.get('LF_EXT_A', 'outputs/rows100-rep3-fidelity-v3'))   # test override only
B = pathlib.Path(os.environ.get('LF_EXT_B', 'outputs/rows100-rep5-fidelity-v3'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
if not A.is_dir(): sys.exit(f'stage 1 folder {A} not found')
if B.exists(): sys.exit(f'{B} already exists; not overwriting')
comp = json.loads((A / 'completion.json').read_text()); gate = json.loads((A / 'controls.json').read_text())
man = json.loads((A / 'experiment.json').read_text())
ROWS = int(os.environ.get('LF_EXT_ROWS', '100'))   # test override only
if comp['status'] != 'complete' or gate['status'] != 'passed' or man['repeats'] != 3 or man['row_limit'] != ROWS:
    sys.exit(f'stage 1 not eligible: completion {comp["status"]}, controls {gate["status"]}, repeats {man["repeats"]}, row_limit {man["row_limit"]}')
arts = sorted((A / 'artifacts').glob('*.json')); errs = sorted((A / 'errors').glob('*.json')) if (A / 'errors').is_dir() else []
if len(arts) != comp['n_runs']:
    sys.exit(f'{len(arts)} artifacts but completion says {comp["n_runs"]} runs')
B.mkdir(parents=True)
(B / 'artifacts').mkdir(); (B / 'errors').mkdir()
for p in arts: shutil.copy2(p, B / 'artifacts' / p.name)
for p in errs: shutil.copy2(p, B / 'errors' / p.name)
new = dict(man); new['repeats'] = 5
(B / 'experiment.json').write_text(json.dumps(new, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
changed = sorted(k for k in set(man) | set(new) if man.get(k) != new.get(k))
assert changed == ['repeats'], changed
prov = {'created': datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
        'purpose': 'extend the 100-row fidelity-only run from 3 to 5 repeats; run_idx 0-2 copied, run_idx 3-4 to be run',
        'source_folder': str(A.resolve()), 'source_manifest_sha256': sha(A / 'experiment.json'),
        'source_completion': comp, 'source_controls_status': gate['status'],
        'manifest_edit': {'key': 'repeats', 'from': 3, 'to': 5, 'all_other_keys_identical': True},
        'copied_artifacts': {p.name: sha(p) for p in arts}, 'copied_errors': {p.name: sha(p) for p in errs},
        'note': 'Not produced by the package runner. The runner itself verifies all other settings, code, data and '
                'model identities against this manifest before resuming.'}
(B / 'EXTENSION_PROVENANCE.json').write_text(json.dumps(prov, indent=2) + '\n', encoding='utf-8')
print(f'prepared {B}: {len(arts)} artifacts and {len(errs)} error records copied; manifest repeats 3 -> 5')
print('next: REPEATS=5 sbatch /fs/nexus-scratch/jjohn111/lotus_fidelity/cluster/run_rows100.sbatch')
EOF
