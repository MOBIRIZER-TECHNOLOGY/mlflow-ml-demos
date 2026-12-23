"""Has the input data shifted since training? (house-price features)

    python -m mldemo.drift --simulate income_up

Kolmogorov-Smirnov test per feature, training rows vs a new batch. With
thousands of rows even tiny shifts are "significant", so a feature is
flagged only if p < 0.01 AND the KS statistic (largest gap between the
two distributions) is at least 0.1. One drifted feature is an alert for
a person to look at; two or more suggest retraining, and the retrained
model must still pass the evals and beat the champion.
"""

import argparse

from scipy.stats import ks_2samp
from sklearn.model_selection import train_test_split

from mldemo import config, datasets


def check(reference, batch, p_max=0.01, min_stat=0.1):
    drifted = {}
    for col in datasets.HOUSING_FEATURES:
        stat, p = ks_2samp(reference[col], batch[col])
        if p < p_max and stat >= min_stat:
            drifted[col] = round(float(stat), 3)
    action = "none" if not drifted else "investigate" if len(drifted) == 1 else "retrain"
    return {"drifted": drifted, "action": action}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", choices=["none", "income_up", "move_south"], default="income_up")
    args = parser.parse_args()
    X, _, _ = datasets.housing()
    train, batch = train_test_split(X, test_size=config.TEST_SIZE, random_state=config.SEED)
    batch = batch.copy()
    if args.simulate == "income_up":
        batch["median_income"] *= 1.3                   # incomes up 30%
    elif args.simulate == "move_south":
        batch = batch[batch["latitude"] < 34.5]         # traffic only from the south
    print(check(train, batch))


if __name__ == "__main__":
    main()
