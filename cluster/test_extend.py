"""CPU test of the 3 -> 5 repeat extension (extend_to_5_repeats.sh) with the package's own fake model and fixture.

  1 stage 1: run_experiment(repeats=3, row_limit=2) -> complete, controls passed
  2 extend_to_5_repeats.sh on it -> new folder, provenance, manifest differs only in `repeats`; stage 1 unchanged
  3 stage 2: run_experiment(repeats=5) on the new folder -> run_idx 0-2 resumed with NO model calls for them, only
    run_idx 3-4 executed; complete; controls passed; analyse() accepts 5 repeats
  4 a stage-2 call with any other setting changed is refused by the runner

    source ../env.sh; python test_extend.py
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PROJ = Path(os.environ['LF_PROJECT'])
sys.path[:0] = [str(PROJ), str(PROJ / 'tests')]
os.chdir(PROJ / 'tests')                       # the package tests import their helpers from here

import pandas as pd                            # noqa: E402
from rewrite_fidelity.analysis import analyse  # noqa: E402
from rewrite_fidelity.data import save_subset  # noqa: E402
from rewrite_fidelity.experiment import read_logs, run_experiment  # noqa: E402
from test_experiment import ConstantLM         # noqa: E402

OK = True


def check(name, cond, **info):
    global OK
    OK &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name + ('  ' + json.dumps(info, default=str) if info else ''), flush=True)


def tree_hash(folder):
    h = hashlib.sha256()
    for p in sorted(Path(folder).rglob('*')):
        if p.is_file():
            h.update(str(p.relative_to(folder)).encode()); h.update(p.read_bytes())
    return h.hexdigest()


with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as t:
    t = Path(t)
    data, A, B = t / 'data', t / 'out' / 'rows-rep3', t / 'out' / 'rows-rep5'
    frame = pd.DataFrame({'text': ['great'] * 4, 'base_id': ['b0', 'b0', 'b1', 'b1']},
                         index=pd.Index(['r0', 'r1', 'r2', 'r3'], name='row_id'))
    for ds in ('movie', 'movie_join'):
        save_subset(data, ds, frame, pd.Series('POSITIVE', index=frame.index), 4, 724, {'fixture': True})
    calls = []

    def factory(name):
        m = ConstantLM(); calls.append(m); return m
    common = dict(data_dir=data, query_ids=['movie_push_positive', 'movie_batch_positive'], models=['fake'],
                  row_limit=2, model_factory=factory, identities=[{'name': 'fake'}], bootstrap=50, fidelity_only=True)
    r1 = run_experiment(out_dir=A, repeats=3, **common)
    check('1 stage 1 complete, controls passed', r1['status'] == 'complete'
          and json.loads((A / 'controls.json').read_text())['status'] == 'passed', result=r1)
    a_hash = tree_hash(A)
    env = dict(os.environ, LF_EXT_A=str(A), LF_EXT_B=str(B), LF_EXT_ROWS='2')
    p = subprocess.run(['bash', str(Path(__file__).with_name('extend_to_5_repeats.sh'))], env=env, capture_output=True, text=True)
    ma, mb = json.loads((A / 'experiment.json').read_text()), json.loads((B / 'experiment.json').read_text()) if B.exists() else {}
    prov = json.loads((B / 'EXTENSION_PROVENANCE.json').read_text()) if (B / 'EXTENSION_PROVENANCE.json').exists() else {}
    check('2 extension prepared; only `repeats` differs; provenance lists every artifact; stage 1 unchanged',
          p.returncode == 0 and sorted(k for k in set(ma) | set(mb) if ma.get(k) != mb.get(k)) == ['repeats']
          and mb.get('repeats') == 5 and len(prov.get('copied_artifacts', {})) == r1['n_runs'] and tree_hash(A) == a_hash,
          out=p.stdout[-300:], err=p.stderr[-300:])
    before = len(calls)
    r2 = run_experiment(out_dir=B, repeats=5, **common)
    d, runs = read_logs(B)
    new_msgs = sum(len(m.messages) for m in calls[before:])
    new_idx_calls = int(runs[runs.run_idx.astype(int) >= 3].n_llm_calls.sum())
    check('3 stage 2 complete; run_idx 0-4 present; model calls only for run_idx 3-4; controls passed',
          r2['status'] == 'complete' and r2['expected_runs'] == r1['expected_runs'] * 5 // 3
          and sorted(set(runs.run_idx.astype(int))) == [0, 1, 2, 3, 4] and new_msgs == new_idx_calls
          and json.loads((B / 'controls.json').read_text())['status'] == 'passed',
          result=r2, new_model_messages=new_msgs, logged_calls_for_idx_3_4=new_idx_calls)
    detailed, summary = analyse(B, n_bootstrap=50)
    check('3b analysis accepts the 5-repeat folder', len(detailed) == 2 and (B / 'report.md').exists(),
          repeats_seen=sorted(set(runs.run_idx.astype(int))))
    try:
        run_experiment(out_dir=B, repeats=5, **dict(common, bootstrap=51))
        refused = False
    except ValueError as e:
        refused = 'changed' in str(e)
    check('4 any other changed setting is refused by the runner', refused)
    check('stage 1 folder still unchanged at the end', tree_hash(A) == a_hash)
print('ALL PASS' if OK else 'SOME FAILED')
sys.exit(0 if OK else 1)
