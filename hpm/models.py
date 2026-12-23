"""The candidate models, from a mean-price baseline to gradient boosting.

Linear models and KNN get a StandardScaler, because they are sensitive
to feature scale. Tree models split on thresholds, so they do not need one.
"""

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from hpm.config import SEED

BASELINE = "mean_baseline"

# Types skops must be told to trust when MLflow saves these models.
TRUSTED_TYPES = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]


def scaled(model):
    return make_pipeline(StandardScaler(), model)


def candidates():
    """Name -> unfitted estimator. Order runs from simplest to most flexible."""
    return {
        # Predicts the training mean for every house: the floor to beat.
        BASELINE: DummyRegressor(strategy="mean"),
        # Ordinary least squares: interpretable coefficients, no tuning.
        "linear_regression": scaled(LinearRegression()),
        # L2 penalty shrinks coefficients; helps with correlated features
        # such as rooms and bedrooms.
        "ridge": scaled(Ridge(alpha=1.0)),
        # L1 penalty can set weak features to exactly zero.
        "lasso": scaled(Lasso(alpha=0.01, random_state=SEED)),
        # A mix of L1 and L2.
        "elastic_net": scaled(ElasticNet(alpha=0.01, l1_ratio=0.5, random_state=SEED)),
        # Averages the prices of the 10 most similar blocks; captures location
        # effects that a straight line cannot.
        "knn": scaled(KNeighborsRegressor(n_neighbors=10, weights="distance")),
        # One tree: non-linear and easy to explain, but overfits without a depth limit.
        "decision_tree": DecisionTreeRegressor(max_depth=10, min_samples_leaf=20, random_state=SEED),
        # Many decorrelated trees averaged: lower variance than one tree.
        "random_forest": RandomForestRegressor(
            n_estimators=100, max_depth=18, min_samples_leaf=3, n_jobs=-1, random_state=SEED
        ),
        # Trees added one at a time to fix the previous errors; binned
        # features make it fast on tens of thousands of rows.
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.08, max_leaf_nodes=31,
            early_stopping=True, validation_fraction=0.1, random_state=SEED,
        ),
    }


def key_params(model):
    """The handful of settings worth logging, without sklearn's long param dumps."""
    keep = {
        "alpha", "l1_ratio", "n_neighbors", "weights", "max_depth", "min_samples_leaf",
        "n_estimators", "max_iter", "learning_rate", "max_leaf_nodes", "strategy",
    }
    params = model.get_params()
    out = {k.split("__")[-1]: v for k, v in params.items() if k.split("__")[-1] in keep}
    out["scaled"] = "standardscaler" in params
    return out
