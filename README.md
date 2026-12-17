# Self-Healing ML Pipeline

A local, reproducible machine learning project that monitors synthetic transaction data for feature drift, checks whether newly labeled data is eligible for retraining, and promotes a candidate only after it passes performance gates.

## Problem and motivation

Production inputs can change after a model is trained. A distribution change is a useful signal to investigate, but it does not prove that model performance has declined. This project demonstrates a cautious lifecycle: detect feature drift, assess labeled-data eligibility, train an isolated candidate, compare it with the approved model on the same held-out records, and preserve the approved model unless every promotion requirement passes.

## Capabilities

- Deterministic synthetic fraud data with four isolated dataset splits.
- Leakage-safe scikit-learn preprocessing and Random Forest training.
- Statistical feature drift analysis with multiple-testing correction and PSI.
- Conditional candidate retraining using newly labeled candidate data.
- Evaluation and six-gate promotion decisions on fixed and recent labeled holdouts.
- Local model versioning, persisted run snapshots, recovery, and audit histories.
- Streamlit monitoring dashboard with explicit pipeline actions and read-only comparisons.

## Technology

Python 3.12, NumPy, Pandas, SciPy, scikit-learn, Streamlit, Plotly, Joblib, and pytest. Exact dependency versions are pinned in `requirements.txt`.

## Architecture

The dashboard delegates machine learning and persistence operations to a pipeline orchestrator and the modular `src/` components. Detailed module responsibilities, data flow, statistical methods, promotion criteria, and limitations are in [the architecture and methodology guide](docs/architecture.md).

## Run locally on Windows

From PowerShell at the repository root, verify Python 3.12 and create a virtual environment:

```powershell
py -3.12 --version
py -3.12 -m venv .venv
```

Install the listed dependencies, run tests, and launch the dashboard:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
```

The dashboard uses synthetic data and local files. It requires no cloud service, paid API, or external dataset. Initialize the reference baseline once, then use **Run complete pipeline** to generate a production batch and execute the drift, eligibility, training, evaluation, and gated promotion workflow. Individual actions and read-only historical comparisons are also available in the dashboard.

## Project status

Steps 1 through 7 are complete. The latest full-suite validation completed successfully with **141 tests passing in 49.01 seconds**.

## Limitations

- All transaction records and labels are synthetic; results do not establish performance on real financial data.
- Drift and promotion thresholds are configurable project-policy defaults, not universal statistical guarantees.
- The registry and run state use local persistence and a local single-writer lock. This is not a distributed or multi-host production service.
- JSONL audit histories are best-effort local logs, not transactional databases.

## License

MIT. See [LICENSE](LICENSE).
