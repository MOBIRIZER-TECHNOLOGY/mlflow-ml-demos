"""Train every candidate, choose by cross-validation, then run the quality gate.

    python -m hpm.train            # all models
    python -m hpm.train --only ridge,knn

The test rows are used once, for the chosen model only, so the score
we report is not inflated by picking the best of many test results.
"""

import argparse
import subprocess
import time

import matplotlib.pyplot as plt
import mlflow
import mlflow.data
import mlflow.sklearn
import numpy as np
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_validate

from hpm import config, data, evaluate, models, registry


def setup_mlflow():
    mlflow.set_tracking_uri(config.TRACKING_URI)
    if mlflow.get_experiment_by_name(config.EXPERIMENT) is None:
        mlflow.create_experiment(config.EXPERIMENT, artifact_location=config.ARTIFACT_ROOT)
    mlflow.set_experiment(config.EXPERIMENT)


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, cwd=config.ROOT, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def cross_validate_model(model, X, y):
    folds = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    cv = cross_validate(model, X, y, cv=folds,
                        scoring=("neg_root_mean_squared_error", "r2"))
    rmse = -cv["test_neg_root_mean_squared_error"]
    return {
        "cv_rmse": float(rmse.mean()),
        "cv_rmse_std": float(rmse.std()),
        "cv_r2": float(cv["test_r2"].mean()),
        "fit_seconds": float(cv["fit_time"].mean()),
    }


def run(only=None):
    setup_mlflow()
    df = data.load()
    X_train, X_test, y_train, y_test = data.split(df)
    candidates = models.candidates()
    if only:
        candidates = {k: v for k, v in candidates.items() if k in only or k == models.BASELINE}

    with mlflow.start_run(run_name="model-selection") as parent:
        mlflow.set_tags({"git_commit": git_commit(), "data_hash": data.file_hash()})
        mlflow.log_params({"rows": len(df), "train_rows": len(X_train),
                           "test_rows": len(X_test), "cv_folds": config.CV_FOLDS,
                           "seed": config.SEED})
        mlflow.log_input(mlflow.data.from_pandas(df, source=str(config.DATA_CSV),
                                                 name="california_housing",
                                                 targets=config.TARGET), context="training")

        # 1. Cross-validate every candidate on the training rows only.
        results = {}
        for name, model in candidates.items():
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_params(models.key_params(model))
                res = cross_validate_model(model, X_train, y_train)
                mlflow.log_metrics(res)
                results[name] = res
                print(f"{name:24s} cv_rmse={res['cv_rmse']:.3f} +/-{res['cv_rmse_std']:.3f}"
                      f"  cv_r2={res['cv_r2']:.3f}  fit={res['fit_seconds']:.1f}s")

        fig = evaluate.cv_comparison(results)
        mlflow.log_figure(fig, "plots/cv_comparison.png")
        plt.close(fig)

        # 2. Choose the lowest CV error, refit on all training rows.
        best = min((n for n in results if n != models.BASELINE),
                   key=lambda n: results[n]["cv_rmse"])
        model = clone(candidates[best]).fit(X_train, y_train)
        baseline = clone(candidates[models.BASELINE]).fit(X_train, y_train)

        # 3. Score once on the untouched test rows.
        pred = model.predict(X_test)
        test = evaluate.scores(y_test, pred)
        base_test = evaluate.scores(y_test, baseline.predict(X_test))
        mlflow.set_tag("chosen_model", best)
        mlflow.log_params({f"chosen_{k}": v for k, v in models.key_params(model).items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test.items()})
        mlflow.log_metric("baseline_test_rmse", base_test["rmse"])
        for plot, fn in [("pred_vs_actual", evaluate.predicted_vs_actual),
                         ("residuals", evaluate.residuals)]:
            fig = fn(y_test.to_numpy(), pred, f"{best} on test rows")
            mlflow.log_figure(fig, f"plots/{plot}.png")
            plt.close(fig)

        # 4. Log the model with a signature and example, for the registry.
        example = X_train.head(3)
        info = mlflow.sklearn.log_model(
            model, name="model", input_example=example,
            signature=infer_signature(example, model.predict(example)),
            # MLflow saves sklearn models with skops, which refuses unknown types.
            # We built this model ourselves, so we trust its one custom type.
            skops_trusted_types=models.TRUSTED_TYPES,
        )
        print(f"\nchosen={best} test_rmse={test['rmse']:.3f} test_r2={test['r2']:.3f} "
              f"(baseline rmse={base_test['rmse']:.3f})")

        # 5. Quality gate, then register and promote only if it passes.
        decision = registry.gate_and_register(info.model_uri, parent.info.run_id,
                                              test, base_test)
        mlflow.set_tag("gate", "passed" if decision["passed"] else "failed")
        print("gate:", "PASSED" if decision["passed"] else "FAILED")
        for line in decision["reasons"]:
            print("  -", line)
        return {"chosen": best, "test": test, "baseline": base_test,
                "results": results, **decision}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="comma-separated model names (baseline always runs)")
    args = parser.parse_args()
    t0 = time.time()
    out = run(only=set(args.only.split(",")) if args.only else None)
    print(f"done in {time.time() - t0:.0f}s")
    raise SystemExit(0 if out["passed"] else 1)  # CI fails if the gate fails


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
