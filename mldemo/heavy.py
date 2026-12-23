"""How does training scale with data size, for every kind of learning?

    python -m mldemo.heavy            # about 3-4 minutes, CPU only

Heavy data: Covertype (UCI, CC BY 4.0), 581,012 forest cells with 54
features, about 1,000x the demo datasets. It downloads once (~11 MB)
into data/raw/, which git ignores. One dataset serves three tasks:
  - regression:      predict elevation (metres) from the other 53 features
  - classification:  predict the tree-cover type (7 classes)
  - clustering:      group cells by their 10 terrain measurements
For reinforcement learning, "bigger" means a bigger world: grids of
5x5, 10x10 and 15x15 cells (25 -> 225 states).

Each model is trained on growing slices and scored on one fixed test set,
with wall time and peak extra memory measured. Results go to
reports/heavy_data.md and to the MLflow experiment "heavy-data".
"""

import os
import threading
import time

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import numpy as np
import psutil
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.datasets import fetch_covtype
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    r2_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mldemo import config, datasets
from mldemo import reinforcement as rl

SIZES = [5_000, 50_000, None]  # None = all training rows


def measure(fn, *args, **kwargs):
    """Run fn(*args, **kwargs); return (result, seconds, peak extra memory in MB)."""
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
    out = fn(*args, **kwargs)
    secs = time.perf_counter() - t0
    done.set()
    t.join()
    return out, round(secs, 2), round((peak - base) / 2**20, 1)


def row(task, data, model, rows, secs, mb, **scores):
    r = {"task": task, "data": data, "model": model, "rows": rows,
         "fit_seconds": secs, "peak_extra_mb": mb, **{k: round(float(v), 4) for k, v in scores.items()}}
    print(r, flush=True)
    return r


def greedy(q):
    return lambda state: int(q[state].argmax())


def random_policy(rng):
    return lambda state: int(rng.integers(4))


def slices(X, y):
    for n in SIZES:
        yield (X, y) if n is None else (X[:n], y[:n])


def classification(cov):
    # early_stopping=False: always 200 rounds, so sizes compare fairly.
    # learning_rate 0.05 + L2: with the default 0.1, training accuracy FELL
    # from 0.89 to 0.64 between 50 and 200 rounds on the 5k slice (classes
    # with only 34 rows made it diverge). Falling *training* accuracy means
    # instability, not overfitting.
    models = {
        "logistic_regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)),
        "gradient_boosting": lambda: HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, l2_regularization=1.0,
            early_stopping=False, random_state=config.SEED),
    }
    out = []
    X, y = datasets.tumours()                       # the small demo data, for reference
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=config.SEED)
    for name, make in models.items():
        m, s, mb = measure(make().fit, X_tr, y_tr)
        p = m.predict(X_te)
        out.append(row("classification", "tumours (demo)", name, len(X_tr), s, mb,
                       accuracy=accuracy_score(y_te, p), macro_f1=f1_score(y_te, p, average="macro")))
    X_tr, X_te, y_tr, y_te = train_test_split(cov.data, cov.target, test_size=0.2,
                                              stratify=cov.target, random_state=config.SEED)
    for Xs, ys in slices(X_tr, y_tr):
        for name, make in models.items():
            m, s, mb = measure(make().fit, Xs, ys)
            p = m.predict(X_te)
            out.append(row("classification", "covertype", name, len(Xs), s, mb,
                           accuracy=accuracy_score(y_te, p), macro_f1=f1_score(y_te, p, average="macro")))
    return out


def regression(cov):
    models = {
        "linear_regression": lambda: make_pipeline(StandardScaler(), LinearRegression()),
        "gradient_boosting": lambda: HistGradientBoostingRegressor(max_iter=200, early_stopping=False,
                                                                   random_state=config.SEED),
    }
    out = []
    X, y, _ = datasets.housing()                    # the small demo data, for reference
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=config.SEED)
    for name, make in models.items():
        m, s, mb = measure(make().fit, X_tr, y_tr)
        p = m.predict(X_te)
        out.append(row("regression", "housing (demo)", name, len(X_tr), s, mb,
                       r2=r2_score(y_te, p), rmse=root_mean_squared_error(y_te, p)))
    # Elevation (column 0) from the other 53 features.
    X_tr, X_te, y_tr, y_te = train_test_split(cov.data[:, 1:], cov.data[:, 0], test_size=0.2,
                                              random_state=config.SEED)
    for Xs, ys in slices(X_tr, y_tr):
        for name, make in models.items():
            m, s, mb = measure(make().fit, Xs, ys)
            p = m.predict(X_te)
            out.append(row("regression", "covertype elevation (m)", name, len(Xs), s, mb,
                           r2=r2_score(y_te, p), rmse=root_mean_squared_error(y_te, p)))
    return out


def clustering(cov):
    # Full K-means looks at every point on every pass; mini-batch K-means
    # updates from small random batches, trading a little quality for speed.
    models = {
        "kmeans": lambda: KMeans(n_clusters=7, n_init=3, random_state=config.SEED),
        "minibatch_kmeans": lambda: MiniBatchKMeans(n_clusters=7, n_init=3, batch_size=4096,
                                                    random_state=config.SEED),
    }
    X = StandardScaler().fit_transform(cov.data[:, :10])   # the 10 terrain measurements
    perm = np.random.default_rng(config.SEED).permutation(len(X))
    X, y = X[perm], cov.target[perm]
    sample = slice(0, 10_000)  # silhouette is O(n^2), so score on a fixed 10k sample
    out = []
    for n in SIZES:
        Xs = X if n is None else X[:n]
        for name, make in models.items():
            m, s, mb = measure(make().fit, Xs)
            labels = m.predict(X[sample])
            out.append(row("clustering", "covertype terrain", name, len(Xs), s, mb,
                           silhouette=silhouette_score(X[sample], labels),
                           ari_vs_cover_type=adjusted_rand_score(y[sample], labels)))
    return out


def reinforcement():
    out = []
    for n, episodes in [(5, 3000), (10, 6000), (15, 12000)]:
        layout = rl.LAYOUT if n == 5 else rl.random_layout(n)
        steps = 4 * n * n
        q, s, mb = measure(rl.q_learning, episodes=episodes, layout=layout, max_steps=steps)
        res = rl.evaluate(greedy(q), runs=200, layout=layout, max_steps=steps)
        rnd = rl.evaluate(random_policy(np.random.default_rng(0)), runs=200, layout=layout, max_steps=steps)
        out.append(row("reinforcement", f"grid {n}x{n} ({n * n} states)", "q_learning", episodes,
                       s, mb, success_rate=res["success_rate"], avg_reward=res["avg_reward"],
                       random_success_rate=rnd["success_rate"]))
    return out


def table(rows, score_cols):
    head = ["Data", "Model", "Rows / episodes", "Fit time (s)", "Peak extra MB", *score_cols]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["data"], r["model"], f"{r['rows']:,}", r["fit_seconds"], r["peak_extra_mb"]]
        lines.append("| " + " | ".join(str(c) for c in cells + [r[c] for c in score_cols]) + " |")
    return "\n".join(lines)


def run():
    cov = fetch_covtype(data_home=config.DATA_DIR / "raw")
    sections = [
        ("Regression", regression(cov), ["r2", "rmse"]),
        ("Classification", classification(cov), ["accuracy", "macro_f1"]),
        ("Clustering", clustering(cov), ["silhouette", "ari_vs_cover_type"]),
        ("Reinforcement learning", reinforcement(), ["success_rate", "avg_reward", "random_success_rate"]),
    ]
    mlflow.set_tracking_uri(config.TRACKING_URI)
    mlflow.set_experiment("heavy-data")
    for _, rows, _ in sections:
        for r in rows:
            with mlflow.start_run(run_name=f"{r['task']}-{r['model']}-{r['rows']}"):
                mlflow.log_params({k: r[k] for k in ("task", "data", "model", "rows")})
                mlflow.log_metrics({k: v for k, v in r.items() if isinstance(v, float)})
    md = "\n\n".join(f"### {title}\n\n{table(rows, cols)}" for title, rows, cols in sections)
    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / "heavy_data.md").write_text(md + "\n", encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    run()
