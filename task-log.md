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
