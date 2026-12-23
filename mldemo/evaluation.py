"""Metrics for each kind of learning, and why each one is used.

Regression (a number):
  RMSE - typical error in the target's units; punishes big misses.
  MAE  - average absolute error; easier to explain, less swayed by outliers.
  R2   - share of the variance explained; 0 = no better than the mean.

Classification (a label):
  Recall    - of the real cancers, how many we caught. Missing one is the
              costly mistake here, so recall has an eval floor.
  Precision - of the cancer alerts, how many were real.
  F1        - balance of the two; used to choose and promote models.
  ROC-AUC   - ranking quality across every threshold.
  Accuracy is reported but can mislead when classes are unbalanced.

Clustering (no labels):
  Silhouette     - are points closer to their own cluster than to the next? (-1..1)
  Davies-Bouldin - cluster spread vs separation; lower is better.
  Stability ARI  - do we get the same clusters on resampled data? (0..1)
  ARI vs labels  - only possible in a demo where hidden labels exist.

Reinforcement learning (rewards):
  Average reward per episode, success rate, steps to goal, always
  compared with a random policy as the baseline.
"""

import matplotlib

matplotlib.use("Agg")  # no screen needed (CI, Docker)
import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics as m


def regression(y, pred):
    return {"test_rmse": float(np.sqrt(m.mean_squared_error(y, pred))),
            "test_mae": float(m.mean_absolute_error(y, pred)),
            "test_r2": float(m.r2_score(y, pred))}


def classification(y, pred, proba):
    return {"test_accuracy": float(m.accuracy_score(y, pred)),
            "test_precision": float(m.precision_score(y, pred, zero_division=0)),
            "test_recall": float(m.recall_score(y, pred)),
            "test_f1": float(m.f1_score(y, pred)),
            "test_roc_auc": float(m.roc_auc_score(y, proba))}


def scatter(y, pred, title):
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.scatter(y, pred, s=4, alpha=0.3)
    lim = [0, float(max(np.max(y), np.max(pred)))]
    ax.plot(lim, lim, color="black", linewidth=1)
    ax.set(xlabel="actual", ylabel="predicted", title=title)
    fig.tight_layout()
    return fig


def confusion(y, pred, labels, title):
    fig, ax = plt.subplots(figsize=(4, 4))
    m.ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=labels, ax=ax,
                                              colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def compare_classifiers(y, pred_a, pred_b, runs=1000, seed=0):
    """Is model A really better than model B on the same test rows?

    McNemar's test looks only at rows where exactly one model is right.
    The paired bootstrap resamples test rows and gives a 95% interval for
    the F1 difference. If the interval includes 0, the gain may be noise.
    """
    from scipy.stats import binomtest

    y, a, b = map(np.asarray, (y, pred_a, pred_b))
    only_a = int(((a == y) & (b != y)).sum())
    only_b = int(((a != y) & (b == y)).sum())
    p = binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(runs):
        i = rng.integers(0, len(y), len(y))
        diffs.append(m.f1_score(y[i], a[i]) - m.f1_score(y[i], b[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"mcnemar_p": float(p), "f1_diff_ci_low": float(lo), "f1_diff_ci_high": float(hi)}
