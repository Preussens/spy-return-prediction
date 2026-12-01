# CLAUDE.md — engineering instructions for this repository

Read PROGRESS.md first and resume from its "Next tasks" list. SPEC.md holds the
full requirements; EXPERIMENTS.md holds every recorded result. Source code, tests
and reproducible outputs in `results/` take precedence over claims in those docs.

## Environment (working — do not "fix")
- Windows, VS Code, **uv** with `.venv`, Python 3.12 (`.python-version`).
- PyTorch `2.15.0+cu132` from the `pytorch-cuda` index configured in `pyproject.toml`
  (`[tool.uv.sources]` / `[[tool.uv.index]]`). RTX 4090, CUDA runtime 13.2.
- Verify with:
  `uv run --locked python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()"`
- Never: reinstall/downgrade torch, remove the CUDA index, regenerate the lock for
  unrelated reasons, use `pip install` (it ignores the uv index and installs CPU torch).
- After any dependency change: `uv lock` then `uv sync --all-extras`, then re-run the check above.
- LightGBM runs on CPU; that is intended.

## Commands
- Tests: `uv run pytest -q -W error::UserWarning`
- Smoke test (fast, CI): `uv run python scripts/smoke_test.py`
- Full run on real Kaggle data: `uv run python scripts/run_pipeline.py [--seed N] [--feature-set relative|legacy] [--scaler standard|minmax] [--loss huber|mse|mae] [--huber-delta R]`
- Multi-seed summary + CSV in results/: `uv run python scripts/seed_sweep.py --tag <ExperimentID> [same flags]`
- OOS R² level-vs-timing split: `uv run python scripts/oos_r2_decomposition.py`
- Walk-forward (the primary evaluation; ~50 s/seed): `uv run python scripts/walk_forward.py --tag <ID> [--seeds ...] [same flags]`
  — judge models on its **clean** subset (excludes the contaminated 2016-08 → 2017-11 window).
- Backtest saved walk-forward predictions (no retraining, seconds): `uv run python scripts/backtest.py [--predictions ...] [--subset clean|all] [--cost-bps N]`
  — next-open execution is the default; same-close is an optimistic variant only.
- Feature-group ablation through walk-forward (~40 s/variant): `uv run python scripts/feature_ablation.py --tag <ID> [--groups ...] [--seeds ...]`
  — cross-asset data come only from the same Kaggle dataset (`data.load_kaggle_etf`, no synthetic fallback).
- Shared config flags (run_pipeline / seed_sweep / walk_forward): `--feature-set relative|legacy|extended`,
  `--scaler`, `--loss`, `--huber-delta`, `--architecture lstm|gru|lstm_small|mlp`, `--optimizer adam|adamw`,
  `--weight-decay`, `--grad-clip`, `--horizon N`, `--target simple|log|drift_adjusted` (all in `run_pipeline.add_config_args`).
- Compare saved walk-forward runs without retraining: `uv run python scripts/compare_runs.py <TAG> [<TAG> ...]`
- Distribution-shift diagnostics: `uv run python scripts/distribution_shift.py`
- CI sets `SPY_FORCE_SYNTHETIC=1`; never set it for research runs (the scripts refuse synthetic data anyway).
- Findings notebook (after re-running experiments): `uv run python scripts/build_findings_notebook.py`
  then `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/SPY_findings.ipynb`.
  Re-read its outputs and check every markdown claim against them before committing.
- The original course notebook `notebooks/CS3244GRP27_pytorch.ipynb` stays unchanged apart from its
  "superseded" banner (first cell); a byte-identical backup is `..._ORIGINAL_BACKUP.ipynb`. Both are git-ignored.
- README figures: `uv run python scripts/make_figures.py` (reads results/ only; re-run after re-running
  WF1_relative, backtest or FA1). Titles must state only what the chart shows — re-check them after re-runs.
- New models/baselines go in `experiment.fit_and_predict` so every script (and walk-forward) gets them.

## Git
- Repository: github.com/Preussens/spy-return-prediction (private), branch `main`.
  Commit, push, or run destructive git operations only with explicit approval from the user.
  Commit author for this repo is set locally to the GitHub no-reply address.
- The course notebook (group coursework) and `.claude/settings.local.json` are git-ignored on purpose;
  `notebooks/SPY_findings.ipynb` is ours and is committable.
- The GitHub CLI may not be on PATH in older sessions; call it as `"$env:ProgramFiles\GitHub CLI\gh.exe"`.

## Research principles (non-negotiable)
- Timing convention: row i's features are known at the close of day i; `target_col[i]`
  is the return Close[i] -> Close[i+1]; LSTM windows END on row i; the base price for
  reconstruction is Close[i]. Keep every model, metric and backtest on this convention.
- Fit every scaler / learned transform on training rows only.
- Choose thresholds, hyperparameters and early-stopping on validation data only.
  The 2016-08 → 2017-11 test window has ALREADY been looked at many times: it is not
  an untouched holdout, and results on it are exploratory.
- Always report a model next to the trivial baselines (always-up, buy-and-hold) and
  report balanced accuracy / AUC / %-predicted-up, not just accuracy.
- Never present synthetic-data results as market evidence. `run_pipeline.py` refuses
  synthetic data unless `--allow-synthetic` is passed.
- Record every experiment (including negative and contradictory results) in
  EXPERIMENTS.md with its command and raw output saved under `results/`.
- A constant predictor or a failure to beat baselines is a research finding, not a
  software bug: never "fix" tests or thresholds to make results look better.

## Code conventions
- Package: `src/spy_return_prediction/` (config, data, features, models, evaluate).
  Keep it flat and simple; add modules only when they earn their place.
- All hyperparameters live in `config.py` dataclasses.
- Every bug fix gets a regression test; every new function gets a unit test.
- Explain non-obvious maths/timing decisions in docstrings — the user is learning
  from this codebase and must be able to defend it in interviews.
