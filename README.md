# ChurnGuard AI 2.0.0 | Research Edition

An end-to-end research prototype for calibrated telecommunications customer churn prediction, explainability and cost-sensitive retention planning. No paid services are required. Python 3.13.5 was used to produce the bundled model; pinned direct dependencies are in requirements.txt.

## Status and provenance

The bundled **demo** contains 2,500 deterministic synthetic records. The quick training run completed, and API integration tests passed. The full grid search was started but exceeded the execution limit; no full-run results are claimed. Public dataset URLs were verified but their files could not be downloaded in the development environment. No real-data performance, causal treatment effects, or production readiness is claimed. The IBM and Iranian adapters are implemented but have not been tested on their original files. Do not substitute synthetic metrics for thesis findings. The demo is for software verification only.

## Run on Windows (PowerShell)

Extract the ZIP, open its ChurnGuard-AI directory in a terminal, then:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
.\.venv\Scripts\python.exe -m uvicorn churnguard.api:app --host 127.0.0.1 --port 8000
```

Visit http://127.0.0.1:8000 for the dashboard and http://127.0.0.1:8000/docs for the API. Use Ctrl+C to stop the server. On macOS/Linux, use `python3.13 -m venv .venv`, `source .venv/bin/activate`, `pip install -r requirements.txt`, `export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, and `python -m uvicorn churnguard.api:app --host 127.0.0.1 --port 8000`.

## Train on the public datasets

With the virtual environment active (on Windows, replace `python` with `.\.venv\Scripts\python.exe` if not activated):

```sh
python -m churnguard.data telco
python -m churnguard.data iranian
python -m churnguard.train --dataset telco
python -m churnguard.train --dataset iranian
```

Use `--quick` for smoke tests (one configuration per model; 3-fold CV); omit for the full grid (5-fold CV). To use manually downloaded CSVs, place them in `data/telco.csv` and `data/iranian.csv` or supply `--input path/to/file.csv`. Use official dataset files only and record their checksum. The `--fp-cost` and `--fn-cost` flags configure relative misclassification costs (default 1 and 5). Costs must be defined before inspecting test results. Avoid repeated tuning against the test set. To reproduce the bundled run, use `python -m churnguard.data demo` then `python -m churnguard.train --dataset demo --quick`.

Select a trained dataset before starting the API: PowerShell `$env:CHURNGUARD_DATASET="telco"` or Unix `export CHURNGUARD_DATASET=telco`; supported values are demo, telco, iranian. Restart the server after retraining. Models are separate, not transferable between schemas.

## Dataset references

- IBM Telco Customer Churn: https://github.com/IBM/telco-customer-churn-on-icp4d ; 7,043 sample records. Original CSV: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv . Review upstream terms before redistributing. The data is a sample, not proof of live commercial behaviour.
- UCI Iranian Churn: https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset ; 3,150 customers, CC BY 4.0, DOI 10.24432/C5JW3Z. Predictors summarize the first nine months and outcome is measured at month twelve. These data are not bundled; downloader extracts the official archive. Iranian Status and Customer Value are excluded conservatively; age fields reserved for audit. IBM gender and senior status reserved for audit. IDs and targets are never predictors.

## Research design

Feature-identical rows are grouped before splitting to reduce duplicate leakage. Approximately 60% training, 10% calibration, 10% policy tuning and 20% untouched test, stratified by outcome and constrained by groups. Imputation, scaling and one-hot encoding are fitted within each training fold. Six classifiers (dummy prior, logistic regression, decision tree, random forest, extra trees, histogram gradient boosting) compete using cross-validated average precision. Class weighting is tuned for selected algorithms. Calibration uses independent logistic recalibration of log-odds; threshold minimizes policy-validation weighted false positives/false negatives. Report contains test metrics, calibration/PR/ROC curves, 300 group bootstrap intervals conditional on the fitted model, feature permutation importance and subgroup results. EDA covers the complete dataset and is descriptive only; avoid using holdout patterns to modify the model.

## Application

FastAPI serves a responsive, dependency-free browser dashboard, JSON prediction and CSV upload/export (client-side parsing), dynamic per-model input schema, local reference perturbation explanations, batch distribution shift checks and hypothetical campaign optimization. No external JS CDN. SQLite records only aggregate request statistics, no individual input features. See `/docs` for endpoint schemas. Risk bands use descriptive fixed cutoffs .3 and .6; the targeting flag uses the learned threshold. Campaign ranking maximizes positive expected contribution margin under a contact capacity: probability × assumed preventable fraction × monthly margin × months − contact cost. This is a hypothetical scenario, not treatment effect estimation. Drift uses binned total variation and a heuristic threshold of .2, with a minimum batch size of 100 for flags. Explanation is one-feature reference substitution, not SHAP and not causal. Correlated or logically dependent features may produce unrealistic combinations. Numeric input validation covers nonnegative finite values, not all domain-specific consistency rules.

## Reproduction artifacts

`artifacts/demo/report.json`, `splits.csv`, `test_predictions.csv`, `model.joblib`; `data/demo.csv`; `research/PROTOCOL.md`; `tests/test_system.py`. Other dataset runs generate matching directories. Run `python -m pytest -q` against the bundled demo (default dataset environment). `docker build -t churnguard .` and `docker run --rm -p 127.0.0.1:8000:8000 churnguard` are provided as an alternative; Docker build was not tested here. Direct dependencies are pinned, not a complete transitive lock. Load only trusted local joblib files; model files are executable pickle data. Local prototype has no auth, TLS, rate limiting, full input-size limits or production monitoring; never expose it publicly or upload confidential customer data without appropriate security review. No external deployment or real-world validation has been performed.
