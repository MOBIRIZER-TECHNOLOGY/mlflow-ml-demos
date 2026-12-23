"""Metrics and plots shared by training and the quality gate."""

import matplotlib

matplotlib.use("Agg")  # no display needed (CI, Docker)
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def scores(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def predicted_vs_actual(y_true, y_pred, title):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, s=4, alpha=0.3)
    lim = [0, max(y_true.max(), y_pred.max())]
    ax.plot(lim, lim, color="black", linewidth=1)  # perfect predictions
    ax.set(xlabel="Actual ($100k)", ylabel="Predicted ($100k)", title=title)
    fig.tight_layout()
    return fig


def residuals(y_true, y_pred, title):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(y_true - y_pred, bins=60)
    ax.set(xlabel="Actual - predicted ($100k)", ylabel="Block groups", title=title)
    fig.tight_layout()
    return fig


def cv_comparison(results):
    """Bar chart of cross-validated RMSE for every candidate."""
    names = list(results)
    means = [results[n]["cv_rmse"] for n in names]
    stds = [results[n]["cv_rmse_std"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(names, means, xerr=stds)
    ax.invert_yaxis()
    ax.set(xlabel="5-fold CV RMSE ($100k), lower is better", title="Model comparison")
    fig.tight_layout()
    return fig
