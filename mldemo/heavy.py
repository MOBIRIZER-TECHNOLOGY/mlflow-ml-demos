"""How does training scale with data size? Run locally, not in CI.

    python -m mldemo.heavy

Dataset: Covertype (UCI, CC BY 4.0): 581,012 forest cells, 54 features,
7 tree-cover classes, about 1,000x the tumour data. It downloads once
(~11 MB) into data/raw/, which git ignores.

We train the same two models on growing slices of the training rows and
score them on one fixed test set, measuring wall time and peak memory.
CPU only.
"""

import os
import threading
import time

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import psutil
from sklearn.datasets import fetch_covtype
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mldemo import config, datasets

SIZES = [5_000, 50_000, None]  # None = all training rows


def models():
    return {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)),
        # early_stopping=False: always 200 rounds, so sizes compare fairly.
        # learning_rate 0.05 + L2: with the default 0.1, training accuracy FELL
        # from 0.89 to 0.64 between 50 and 200 rounds on the 5k slice (rare
        # classes with 34 rows made it diverge). Falling *training* accuracy
        # means instability, not overfitting.
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, l2_regularization=1.0,
            early_stopping=False, random_state=config.SEED),
    }


def measure(fn):
    """Run fn, return (result, seconds, peak extra memory in MB)."""
    proc = psutil.Process()
    base = peak = proc.memory_info().rss
    done = threading.Event()

    def watch():
        nonlocal peak
        while not done.is_set():
            peak = max(peak, proc.memory_info().rss)
            time.sleep(0.02)

    t = threading.Thread(target=watch, daemon=True)
    t.start()
    t0 = time.perf_counter()
    out = fn()
    secs = time.perf_counter() - t0
    done.set()
    t.join()
    return out, secs, (peak - base) / 2**20


def score(model, X_tr, y_tr, X_te, y_te):
    model, secs, mem = measure(lambda: model.fit(X_tr, y_tr))
    pred = model.predict(X_te)
    return {"rows": len(X_tr), "fit_seconds": round(secs, 2), "peak_extra_mb": round(mem, 1),
            "accuracy": round(accuracy_score(y_te, pred), 4),
            "macro_f1": round(f1_score(y_te, pred, average="macro"), 4)}


def run():
    rows = []
    # Small reference: the tumour data from the classification demo.
    X, y = datasets.tumours()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=config.SEED)
    for name, model in models().items():
        rows.append({"data": "tumours (small)", "model": name, **score(model, X_tr, y_tr, X_te, y_te)})

    cov = fetch_covtype(data_home=config.DATA_DIR / "raw")
    X_tr, X_te, y_tr, y_te = train_test_split(cov.data, cov.target, test_size=0.2,
                                              stratify=cov.target, random_state=config.SEED)
    for n in SIZES:
        Xs, ys = (X_tr, y_tr) if n is None else (X_tr[:n], y_tr[:n])
        for name, model in models().items():
            rows.append({"data": "covertype", "model": name, **score(model, Xs, ys, X_te, y_te)})
            print(rows[-1], flush=True)

    mlflow.set_tracking_uri(config.TRACKING_URI)
    mlflow.set_experiment("heavy-data")
    for r in rows:
        with mlflow.start_run(run_name=f"{r['data']}-{r['model']}-{r['rows']}"):
            mlflow.log_params({"data": r["data"], "model": r["model"], "rows": r["rows"]})
            mlflow.log_metrics({k: r[k] for k in ("fit_seconds", "peak_extra_mb", "accuracy", "macro_f1")})

    lines = ["| Data | Model | Training rows | Fit time (s) | Peak extra memory (MB) | Accuracy | Macro F1 |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['data']} | {r['model']} | {r['rows']:,} | {r['fit_seconds']} | {r['peak_extra_mb']} "
              f"| {r['accuracy']} | {r['macro_f1']} |" for r in rows]
    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / "heavy_data.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    run()
