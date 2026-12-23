# House price MLOps demo

An end-to-end machine learning pipeline on real data. It compares eight classic models against a baseline, tracks every run in MLflow, promotes a model only when it passes a quality gate, serves the model with FastAPI in Docker, checks for data drift and rolls back with one command. GitHub Actions runs the pipeline on every push. Everything runs on a CPU, for free, with no API keys.

```
data/  ->  train (CV, 9 candidates)  ->  quality gate  ->  MLflow registry (@champion)
                                                                   |
                       drift check  <-  FastAPI in Docker  <-  export model/
```

## Data

[California Housing](data/README.md): 20,640 census block groups from the 1990 U.S. Census (Pace & Barry, 1997), public domain. There are 8 features: income, house age, rooms, bedrooms, population, occupancy, latitude and longitude. The target is median house value in $100,000s, capped at $500,000. The data is split 80/20 with a fixed seed: 16,512 training rows and 4,128 test rows.

## Models

All candidates are compared by 5-fold cross-validated RMSE on the training rows only.

| Model | Why it is here | CV RMSE | CV R² |
|---|---|---|---|
| Mean baseline | Predicts the average price. Any real model must beat it | 1.156 | 0.00 |
| Linear regression | Simple and interpretable | 0.721 | 0.61 |
| Ridge (L2) | Shrinks coefficients of correlated features (rooms vs bedrooms) | 0.721 | 0.61 |
| Lasso (L1) | Can drop weak features entirely | 0.724 | 0.61 |
| Elastic Net | A mix of L1 and L2 | 0.722 | 0.61 |
| K-nearest neighbours | Similar blocks have similar prices: captures location | 0.636 | 0.70 |
| Decision tree | Non-linear and explainable, but high variance | 0.623 | 0.71 |
| Random forest | Averages many trees to cut variance | 0.513 | 0.80 |
| **Histogram gradient boosting** | Each tree fixes the last one's errors. Fast on 16k rows | **0.463** | **0.84** |

The winner is refit on all training rows and scored **once** on the test rows: **RMSE 0.459 (about $46k), R² 0.839**, 60% lower error than the baseline. Linear models plateau at R² 0.61 because price depends on location in ways a straight line in latitude and longitude cannot capture.

## Quality gate

`hpm/registry.py` registers a model only when all three checks pass:

1. Test R² ≥ 0.75.
2. Test RMSE at least 30% below the mean baseline.
3. Not more than 2% worse than the current champion. The 2% allowance stops noise from blocking a retrain.

If the gate passes, the new version gets the `champion` alias and the old one keeps `previous`. MLflow 3 deprecates stages, so aliases are used instead. If the gate fails, nothing is registered and `python -m hpm.train` exits 1, which stops CI.

## Run it (Windows PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:MLFLOW_DISABLE_AGENT_HINT = "1"

.\.venv\Scripts\python.exe -m pytest                       # 21 tests, about 1 minute
.\.venv\Scripts\python.exe -m hpm.train                    # all models, about 25 s
.\.venv\Scripts\python.exe -m hpm.train --only ridge       # gate fails, exit 1
.\.venv\Scripts\python.exe -m hpm.export                   # champion -> model/
.\.venv\Scripts\python.exe -m uvicorn hpm.api:app --port 8000
# open http://localhost:8000/docs to try /predict

.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
# open http://localhost:5000: runs, plots, registry and aliases

.\.venv\Scripts\python.exe -m hpm.drift --simulate income_shift   # 1 feature -> investigate
.\.venv\Scripts\python.exe -m hpm.drift --simulate new_region     # 3 features -> retrain
.\.venv\Scripts\python.exe -m hpm.registry show
.\.venv\Scripts\python.exe -m hpm.registry rollback               # champion <- previous

docker build -t house-price-api .
docker run --rm -p 8000:8000 house-price-api
```

On Linux or macOS, use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.

## Project layout

| File | Job |
|---|---|
| `hpm/config.py` | Paths, seed, gate and drift thresholds |
| `hpm/data.py` | Load, validate ranges and missing values, fixed split, data hash |
| `hpm/models.py` | The 9 candidates and the settings worth logging |
| `hpm/train.py` | Cross-validation, MLflow logging (params, metrics, plots, dataset, model) |
| `hpm/registry.py` | Quality gate, `champion`/`previous` aliases, rollback |
| `hpm/export.py` | Copies the champion to `model/` with `metadata.json` (version, run, data hash, commit) |
| `hpm/api.py` | FastAPI: `/health`, `/predict`, input checks, 503 when no model is loaded |
| `hpm/drift.py` | Per-feature Kolmogorov-Smirnov test, alert vs retrain advice |
| `Dockerfile` | Slim, non-root image with health check. No MLflow inside |
| `.github/workflows/ci.yml` | Test → train + gate → drift → export → build → smoke-test the container |

## Five-minute interview walk-through

**1. Problem and data (30 s).** "I predict California house prices from census data: 20,000 rows and 8 features. I chose it because it's public, large enough for cross-validation, and has real problems: a capped target and strong location effects."

**2. Model choice (60 s).** Show the table above or the `cv_comparison.png` plot in MLflow. "I start from a mean baseline so every number has a reference. The linear models all land at R² 0.61, so regularisation doesn't help: the problem is non-linearity, not overfitting. KNN and a single tree capture location but have high variance. The forest reduces variance, and gradient boosting wins at 0.84. I choose by cross-validation and touch the test set once, so the test score isn't inflated by selection."

**3. MLflow (60 s).** Open the UI. "Each run logs parameters, CV metrics, plots, the dataset with its hash, and the git commit, so I can trace any prediction back to its code and data. The model is logged with a signature and an input example. One detail: MLflow 3 saves sklearn models with skops, which blocks unknown types. I explicitly trust the one boosting type I created myself instead of switching the check off."

**4. Gate, registry, rollback (60 s).** Run `hpm.train --only ridge` to show a failed gate. Then run `hpm.registry rollback`. "Only a passing model gets registered. The API serves whatever holds the `champion` alias, so promotion and rollback are alias moves, with no retraining and nothing deleted."

**5. Serving and CI (60 s).** Show `/docs`. "Pydantic rejects out-of-range or unknown fields with a 422, so a typo like latitude 340 never reaches the model. The image doesn't contain MLflow, only scikit-learn and FastAPI, and runs as a non-root user. GitHub Actions runs the whole chain on every push, and a failed gate fails the build."

**6. Drift (30 s).** Run both drift simulations. "With thousands of rows almost any shift is statistically significant, so I flag a feature only when the KS gap is also at least 0.10. One drifted feature is an alert for a human. Several mean retrain, and the retrained model still has to pass the gate."

**Trade-offs to raise yourself:** the target is capped at $500k, so the API marks `at_cap`. The data is from 1990, so drift is guaranteed in real use. The drift check sees inputs only: real monitoring also needs delayed labels to track actual error. Hyperparameters are hand-set here, and a next step is a small search logged as nested runs.

## Notes

- scikit-learn is pinned to 1.9.0 rather than 1.10.0, because Windows Smart App Control on the development PC blocks a compiled file in the 1.10.0 wheel.
- `model/model.joblib` is a pickle. The API loads it only because our own pipeline writes it into the image. Never load one a user uploads.
