"""Unsupervised learning: group wines by their chemistry, with no labels.

K-means needs k (the number of groups). We try k = 2..6 and keep the one
with the best silhouette. Then we check the groups are stable: refit on
random 80% samples and compare the labels with the adjusted Rand index
(ARI, 1 = identical grouping). The real grape variety is hidden from
training and used only at the end, as a sanity check a demo can afford.
"""

import mlflow
import mlflow.sklearn
import numpy as np
from mlflow.models import infer_signature
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mldemo import config, datasets, tracking


def kmeans(k, seed=config.SEED):
    # Scaling matters: K-means uses distances, and proline is in the hundreds
    # while hue is around 1.
    return make_pipeline(StandardScaler(), KMeans(n_clusters=k, n_init=10, random_state=seed))


def stability(X, k, model, runs=5):
    rng = np.random.default_rng(config.SEED)
    full = model.predict(X)
    scores = []
    for i in range(runs):
        idx = rng.choice(len(X), size=int(0.8 * len(X)), replace=False)
        sub = kmeans(k, seed=i).fit(X.iloc[idx])
        scores.append(adjusted_rand_score(full, sub.predict(X)))
    return float(np.mean(scores))


def train_clustering():
    X, hidden = datasets.wine()
    with mlflow.start_run(run_name="clustering"):
        sil = {}
        for k in range(2, 7):
            labels = kmeans(k).fit_predict(X)
            sil[k] = float(silhouette_score(StandardScaler().fit_transform(X), labels))
            mlflow.log_metric("silhouette_by_k", sil[k], step=k)
        k = max(sil, key=sil.get)
        model = kmeans(k).fit(X)
        labels = model.predict(X)
        Z = model[0].transform(X)
        metrics = {"k": k, "silhouette": sil[k],
                   "davies_bouldin": float(davies_bouldin_score(Z, labels)),
                   "stability_ari": stability(X, k, model),
                   "ari_vs_hidden_labels": float(adjusted_rand_score(hidden, labels))}
        mlflow.set_tags({"task": "clustering", "chosen_model": f"kmeans_k{k}"})
        mlflow.log_metrics(metrics)
        logged = mlflow.sklearn.log_model(model, name="model", input_example=X.head(3),
                                          signature=infer_signature(X.head(3), labels[:3]))
        promoted, msg = tracking.promote_if_better(
            "clustering", model, metrics, logged.model_uri,
            {"algorithm": f"kmeans_k{k}", "features": list(X.columns),
             "cluster_sizes": np.bincount(labels).tolist()})
        mlflow.set_tag("promotion", msg)
        return {"task": "clustering", "chosen": f"kmeans_k{k}", "metrics": metrics,
                "promoted": promoted, "message": msg,
                "floors_failed": tracking.check_floors("clustering", metrics)}
