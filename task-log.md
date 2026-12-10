# SignalMind: Developer A task log

## T1. Install Python and Git (2026-12-10)
Environment: Claude's cloud workspace (Linux), used instead of your PC.
- python3.11 --version -> Python 3.11.18 (used for the project; matches CI)
- git --version -> git version 2.43.0
- CHECK Python >= 3.10: PASS
- CHECK git prints a version: PASS
- Nothing installed globally with pip.
- Commit: none (the repo is created in T2).

## T2. Create the project, git repo and venv (2026-12-10)
- mkdir signalmind && cd signalmind
- git init (branch main) -> signalmind/.git created
- python3.11 -m venv .venv -> signalmind/.venv created
- source .venv/bin/activate -> prompt shows (.venv), python is 3.11.18 inside the venv
- CHECK .git and .venv exist: PASS
- CHECK venv activates: PASS
- .venv is not committed (no commit made yet; .gitignore arrives with Drop 1 and ignores .venv/).
- OPTIONAL GitHub remote: skipped for now, needed by T22.
- Zip note: .venv is left out of every zip because it only works on the machine that built it. Recreate it with: python -m venv .venv

## T3. Create the data and output folders (2026-12-10)
- mkdir -p data/raw data/processed models results
- CHECK all four folders exist under signalmind/: PASS
- Drop 1 status: the zip from Developer B covers Drop 1's project files (pyproject.toml, requirements*.txt, config.yaml, .gitignore) but is missing signalmind/features.py, which prepare_data.py imports, plus the Part 1 training script and tests. T4 can install it; T5 will fail until B sends the missing files.

## T4. Take Drop 1 and install (2026-12-10)
- Unzipped Developer B's zip into signalmind/, merging folders (config.yaml came with it, as allowed for Drop 1).
- python -m pip install --upgrade pip; pip install -r requirements.txt; pip install -e .
- python -c "import lightgbm, sklearn, pandas; print('ok')" -> ok
- python -m pytest -q -> 3 passed, 3 skipped, 0 failed (API tests skip until models and data exist). One harmless deprecation warning from starlette about httpx.
- CHECK import prints ok: PASS
- CHECK pytest has no failures: PASS
- Commit: "Code drop 1" (70007a9)
- Warning for T5/T7: the drop has no signalmind/features.py, no scripts/train_baselines.py, and no leakage test (tests/test_features.py). pytest passes only because those tests are not there yet.

## Drop 1 update and optuna (2026-12-10)
- Merged Developer B's updated zip (features, metrics, models, stats, deep modules; all training scripts; conftest, test_features, test_stats). Kept our config.yaml.
- pytest -q -> 7 passed, 3 skipped, 0 failed (leakage tests in test_features.py now run and pass).
- Commit: "Code drop 1 (update from Developer B)"
- At the user's request, Developer A added optuna to requirements.txt (B's file; exception approved by the user). optuna 5.1.0 installed, pytest still 7 passed, 3 skipped.
- Commit: "Add optuna to requirements"
- Diff to send Developer B so the fix survives the next drop:
    --- a/requirements.txt
    +++ b/requirements.txt
    @@ -15 +15,2 @@
     ruff
    +optuna
