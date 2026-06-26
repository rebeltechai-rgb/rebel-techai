# AGENTS.md

## Cursor Cloud specific instructions

This repo is a **Windows-only MetaTrader 5 (MT5) trading stack** (multiple Python
services under `Rebel *` directories, orchestrated on Windows by the root
`start_*.bat` launchers using `py -3.12`). The cloud dev box is Linux, so the
notes below describe what does and does not run here.

### Hard platform limitation
- The `MetaTrader5` PyPI package has **no Linux wheels** and cannot be installed
  in this environment. Every service that scans markets or places trades imports
  `MetaTrader5` and talks to a Windows MT5 terminal, so they **cannot run here**:
  all scanners (`rebel_intelligent_scanner*.py`, `rebel_scanner*.py`),
  `Rebel Trader/run.py`, `Rebel Trader Rules/run.py`, and
  `Rebel Master/Python/main.py`.
- The `start_*.bat` launchers assume `C:\Rebel Technologies\...` + `py -3.12` and
  are Windows-only.

### Dependencies
- The update script creates a venv at `.venv` and installs the cross-platform
  subset of the per-service `requirements.txt` files (i.e. everything **except**
  `MetaTrader5`). Always run Python via `.venv/bin/python`.
- `pandas_ta` drags in `numba`, which pins `numpy<2.3`; it is installed last in
  the update script so the resolver lands on a compatible numpy.

### What runs on Linux (use these to verify the env)
- Core signal / asset-class / score-threshold logic (pure pandas, no MT5):
  ```
  cd "Rebel Master/Python" && /workspace/.venv/bin/python test_thresholds.py
  ```
- Flask dashboard web app (config + symbol watchlist REST API + dark UI), no MT5:
  ```
  cd "Rebel Master/Python" && /workspace/.venv/bin/python rebel_dashboard.py
  ```
  Serves http://localhost:5000 .
- Static marketing page: `rebeltech.ai.html` (open in a browser).

### Non-obvious gotchas
- `rebel_dashboard.py` (and most `Rebel Master/ML/*` and `monitoring/*` scripts)
  hardcode Windows paths like `C:\Rebel Technologies\...`. On Linux those paths
  don't exist, so the dashboard's `GET /api/config|symbols|state` return `{}`.
  The `POST /api/symbols/add|remove` endpoints still succeed, but they write a
  file whose name is the literal string `C:\Rebel Technologies\Rebel Master\Config\symbol_lists.yaml`
  (backslashes included) into the current working directory. Clean these up with:
  `find . -maxdepth 1 -name 'C:*' -delete`.
- The committed ML datasets (`Rebel Master/ML/*.csv`) are tiny samples; the
  production trainer (`train_rf_v3_production.py`) requires 450+ rows and also
  uses hardcoded `C:\` paths, so it is not runnable as-is here.
