"""Train all four demos, run the evals, promote only better models.

    python -m mldemo.train_all
    python -m mldemo.train_all --only clustering,reinforcement

Exit code 1 if any eval floor fails, so CI stops. "Kept the current
champion" is not a failure: it means the new model was not better.
"""

import argparse
import json
import time

from mldemo import config, reinforcement, supervised, tracking, unsupervised

DEMOS = {
    "regression": supervised.train_regression,
    "classification": supervised.train_classification,
    "clustering": unsupervised.train_clustering,
    "reinforcement": reinforcement.train_reinforcement,
}


def run(only=None):
    tracking.setup()
    results = []
    for task, train in DEMOS.items():
        if only and task not in only:
            continue
        t0 = time.time()
        res = train()
        res["seconds"] = round(time.time() - t0, 1)
        results.append(res)
        shown = ", ".join(f"{k}={v:.3f}" for k, v in res["metrics"].items())
        print(f"\n[{task}] {res['chosen']} ({res['seconds']}s)\n  {shown}\n  -> {res['message']}")
    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / "summary.json").write_text(json.dumps(results, indent=2))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="comma-separated: " + ",".join(DEMOS))
    args = parser.parse_args()
    results = run(set(args.only.split(",")) if args.only else None)
    failed = [r["task"] for r in results if r["floors_failed"]]
    print("\nevals:", "FAILED for " + ", ".join(failed) if failed else "all passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
