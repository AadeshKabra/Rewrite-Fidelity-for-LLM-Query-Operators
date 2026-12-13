# Historical notes

These files are the team's working notes from building the harness. They are kept for traceability
and are **not** needed to understand or reproduce the report; start from the top-level
[README](../README.md) instead.

| File | What it was |
|---|---|
| `DEVELOPER_NOTES.md` | The original developer README: harness internals, data preparation and the deferred BioDEX labeling workflow. Some paths it mentions (`data/pilot/`, `reviews/`, `lotus_demo.py`, `config/protocol-v2.json`) were never part of this repository. |
| `HANDOFF.md` | Handoff between the two authors before the experiments (November 2026). |
| `START_HERE.md`, `PACKAGE_MANIFEST.json` | The package sent between machines, with file hashes from that time. |
| `PLAN_STATUS.md` | Implementation status before the experiments. |

Statements such as "the full experiment has not been started" describe the state at the time; the
experiments reported in the paper were run afterwards (see `cluster/` and `outputs/`).
