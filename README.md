# black-mass-backend-v2

Version 2.0.0. FastAPI service for the BlackMass-SMELT AI digital twin: a dynamic furnace model, estimator, bounded learned correction, economics and predictive advice for electric smelting of battery black mass.

**SYNTHETIC / UNCALIBRATED. Not for operating decisions. The service has no route that can write to a plant.**

## Run locally

```bash
python3.12 -m venv .venv
source .venv/bin/activate                 # PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000/docs. `/healthz` returns `{"status":"ok"}`.

## Use without the server

| Command | Gives |
|---|---|
| `python cli.py examples/request_nmc.json` | Element and energy ledger for an 8 h campaign |
| `python scripts/worked_example.py` | One predictive-control decision with all candidates, and one failed case |
| `python -m validation.run` | Comparison with the published trials |
| `python -m validation.identify` | Re-fit of nineteen constants on nine published cases (about ten minutes) |
| `python -m learning.train` | Re-train the heat-loss correction on synthetic campaigns |
| `python -m pip install -r requirements-dev.txt && python -m pytest -q` | 79 tests |

## API

| Method and path | Purpose |
|---|---|
| `GET /healthz`, `GET /readyz` | Process and dependency checks |
| `GET /api/v1/capabilities` | Presets, furnace types, refractories, profiles, limits |
| `POST /api/v1/simulate` | Campaign with ledgers, trends and one guarded advice |
| `POST /api/v1/assays/validate` | Wet to dry, blending, species reconstruction, admissibility |
| `POST /api/v1/runs`, `POST /runs/{id}/step`, `/events`, `/forecast`, `/advice`, `/acknowledgements` | Stateful run |
| `GET /api/v1/runs/{id}/state`, `/export`, `/stream` | State, signed export, server-sent events |
| `POST /api/v1/jobs`, `GET /api/v1/jobs/{id}` | `closed_loop`, `scenarios`, `monte_carlo` |
| `GET /api/v1/reference/{thermo,kinetics,validation,literature,model-card,prices}` | Reference data |

An acknowledgement is a log entry. It never actuates anything.

## Settings

| Variable | Default | Note |
|---|---|---|
| `ALLOWED_ORIGINS` | local ports 5173 and 8080 | Exact frontend origins, comma separated, no wildcard |
| `DB_PATH` | `data/runs.sqlite3` | Use a mounted disk to keep runs |
| `API_KEYS` | empty | `viewer:KEY1,operator:KEY2`. Empty means open demonstration mode |
| `RATE_PER_MIN` | 240 | Per client address |
| `MAX_BODY_BYTES` | 262144 | Larger payloads get 413 |
| `JOB_WORKERS` | 1 | Background job threads |
| `HISTORIAN_ENABLED` | false | Keep false on any public service |

## Layout

`twin/` physics, `control/` predictive control and guards, `estimation/` estimator and reconciliation, `learning/` correction and its guard, `adapters/` virtual plant, replay and read-only historian seam, `app/` API, `validation/` published cases, `docs/` equations, acceptance matrix, references and release notes.

Compatible client: `black-mass-frontend-v2` 2.0.x on API `v1`.
