"""Compare a new batch of inputs with the training data, feature by feature.

    python -m hpm.drift --batch new_requests.csv
    python -m hpm.drift --simulate income_shift     # demo without real traffic

Two-sample Kolmogorov-Smirnov test per feature. With thousands of rows
even tiny shifts are "significant", so a feature is flagged only when the
p-value is small AND the KS statistic (largest gap between the two CDFs)
is at least 0.10.

An alert is not a retrain. One drifted feature -> look at it. More than
DRIFT_MAX_FEATURES drifted features -> recommend retraining, and the new
model still has to pass the quality gate before it replaces the champion.
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from hpm import config, data


def check(reference, batch):
    rows = []
    for col in config.FEATURES:
        stat, p = ks_2samp(reference[col], batch[col])
        drifted = p < config.DRIFT_P_VALUE and stat >= config.DRIFT_MIN_STATISTIC
        rows.append({"feature": col, "ks_statistic": round(float(stat), 4),
                     "p_value": float(p), "drifted": bool(drifted)})
    n = sum(r["drifted"] for r in rows)
    action = ("none" if n == 0 else
              "investigate" if n <= config.DRIFT_MAX_FEATURES else "retrain")
    return {"drifted_features": n, "action": action, "features": rows}


def simulate(kind, test_rows, seed=config.SEED):
    """Make a fake 'production' batch from the test rows."""
    batch = test_rows.copy()
    rng = np.random.default_rng(seed)
    if kind == "none":
        return batch
    if kind == "income_shift":   # incomes rise 30%, e.g. after inflation
        batch["median_income"] *= 1.3
    elif kind == "new_region":   # traffic moves to the south of the state
        batch = batch[batch["latitude"] < 34.5]
        batch["population"] *= rng.uniform(1.2, 1.6, len(batch))
    else:
        raise ValueError(kind)
    return batch


def main():
    parser = argparse.ArgumentParser()
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--batch", help="CSV with the feature columns")
    src.add_argument("--simulate", choices=["none", "income_shift", "new_region"])
    parser.add_argument("--no-fail", action="store_true", help="exit 0 even if drift is found")
    args = parser.parse_args()

    X_train, X_test, _, _ = data.split(data.load())
    batch = (pd.read_csv(args.batch) if args.batch else simulate(args.simulate, X_test))
    report = check(X_train, batch)

    for r in report["features"]:
        flag = "DRIFT" if r["drifted"] else "ok"
        print(f"{r['feature']:15s} KS={r['ks_statistic']:.3f} p={r['p_value']:.1e}  {flag}")
    print(f"drifted features: {report['drifted_features']} -> action: {report['action']}")

    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / "drift.json").write_text(json.dumps(report, indent=2))
    raise SystemExit(0 if args.no_fail or report["action"] == "none" else 1)


if __name__ == "__main__":
    main()
