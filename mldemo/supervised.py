"""Supervised learning: regression (house prices) and classification (tumours).

Same recipe for both:
  1. clean the data, split 80/20 with a fixed seed
  2. compare a baseline and a few models by 5-fold cross-validation
     on the training rows only
  3. refit the best one, score it ONCE on the test rows
  4. log everything to MLflow, then promote only if it beats the champion
"""

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mldemo import config, datasets, evaluation, tracking

# MLflow saves sklearn models with skops, which refuses types it does not
# know. We trained these ourselves, so we trust this one boosting type.
TRUSTED = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor", "numpy.dtype"]


def linear(model):
    # Fill gaps with the training median, put features on one scale, then fit.
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


REGRESSORS = {
    "baseline_mean": DummyRegressor(),
    "linear_regression": linear(LinearRegression()),
    "gradient_boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1,
                                                       random_state=config.SEED),
}
CLASSIFIERS = {
    "baseline_majority": DummyClassifier(strategy="most_frequent"),
    # class_weight="balanced": the rarer class (malignant) counts more
    "logistic_regression": linear(LogisticRegression(max_iter=2000, class_weight="balanced")),
    "random_forest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                            random_state=config.SEED, n_jobs=-1),
}


def _select(candidates, X, y, folds, scoring):
    """Cross-validate every candidate in its own nested MLflow run."""
    scores = {}
    for name, model in candidates.items():
        with mlflow.start_run(run_name=name, nested=True):
            s = cross_val_score(model, X, y, cv=folds, scoring=scoring)
            scores[name] = float(s.mean())
            mlflow.log_metrics({f"cv_{scoring}": scores[name], "cv_std": float(s.std())})
    best = max((n for n in scores if not n.startswith("baseline")), key=scores.get)
    return best, scores


def _log_and_promote(task, name, model, X_train, metrics, info):
    mlflow.set_tags({"task": task, "chosen_model": name, "git_commit": tracking.git_commit()})
    mlflow.log_metrics(metrics)
    example = X_train.head(3)
    logged = mlflow.sklearn.log_model(model, name="model", input_example=example,
                                      signature=infer_signature(example, model.predict(example)),
                                      skops_trusted_types=TRUSTED)
    promoted, msg = tracking.promote_if_better(task, model, metrics, logged.model_uri,
                                               {"algorithm": name, **info})
    mlflow.set_tag("promotion", msg)
    return {"task": task, "chosen": name, "metrics": metrics, "promoted": promoted,
            "message": msg, "floors_failed": tracking.check_floors(task, metrics)}


def train_regression():
    X, y, cleaning = datasets.housing()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=config.TEST_SIZE,
                                              random_state=config.SEED)
    folds = KFold(config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    with mlflow.start_run(run_name="regression"):
        mlflow.log_params({f"cleaning_{k}": v for k, v in cleaning.items()})
        best, cv = _select(REGRESSORS, X_tr, y_tr, folds, "neg_root_mean_squared_error")
        model = clone(REGRESSORS[best]).fit(X_tr, y_tr)
        pred = model.predict(X_te)
        metrics = evaluation.regression(y_te, pred)
        base = clone(REGRESSORS["baseline_mean"]).fit(X_tr, y_tr).predict(X_te)
        lin = clone(REGRESSORS["linear_regression"]).fit(X_tr, y_tr)
        metrics["baseline_rmse"] = evaluation.regression(y_te, base)["test_rmse"]
        metrics["linear_regression_r2"] = evaluation.regression(y_te, lin.predict(X_te))["test_r2"]
        # Linear regression is interpretable: log what each feature adds per standard deviation.
        coefs = dict(zip(X.columns, lin[-1].coef_.round(3).tolist(), strict=False))
        mlflow.log_dict(coefs, "linear_regression_coefficients.json")
        fig = evaluation.scatter(y_te, pred, f"{best}: test rows")
        mlflow.log_figure(fig, "plots/pred_vs_actual.png")
        plt.close(fig)
        return _log_and_promote("regression", best, model, X_tr, metrics,
                                {"features": list(X.columns), "cv_rmse": {k: -v for k, v in cv.items()},
                                 "linear_coefficients": coefs})


def train_classification():
    X, y = datasets.tumours()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y,
                                              random_state=config.SEED)
    folds = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    with mlflow.start_run(run_name="classification"):
        best, cv = _select(CLASSIFIERS, X_tr, y_tr, folds, "f1")
        model = clone(CLASSIFIERS[best]).fit(X_tr, y_tr)
        pred, proba = model.predict(X_te), model.predict_proba(X_te)[:, 1]
        metrics = evaluation.classification(y_te, pred, proba)
        # Statistical check against the runner-up, on the same test rows.
        runner_up = max((n for n in cv if n not in (best, "baseline_majority")), key=cv.get)
        other = clone(CLASSIFIERS[runner_up]).fit(X_tr, y_tr).predict(X_te)
        mlflow.log_metrics({f"vs_runner_up_{k}": v for k, v in
                            evaluation.compare_classifiers(y_te, pred, other).items()})
        fig = evaluation.confusion(y_te, pred, ["benign", "malignant"], f"{best}: test rows")
        mlflow.log_figure(fig, "plots/confusion_matrix.png")
        plt.close(fig)
        return _log_and_promote("classification", best, model, X_tr, metrics,
                                {"features": list(X.columns), "cv_f1": cv})
