"""Drift monitoring for the house-price model, with Evidently.

The API appends every /predict/house request to logs/requests.jsonl
(git ignores logs/). This compares those requests with the training rows,
column by column, and writes an HTML report page.

    python -m mldemo.drift                            # use the logged requests
    python -m mldemo.drift --simulate income_up       # no traffic yet? fake a batch
    python -m mldemo.drift --send 300 --shift income_up --url http://127.0.0.1:8000
                                                      # send real requests to a running API first

Evidently picks the test per column from the data size. With our 16,512
training rows it uses a normalised Wasserstein distance (drift if >= 0.1):
with thousands of rows a p-value test would flag tiny, harmless shifts.

Batch size matters too: on 50-200 requests, random noise alone pushed 3-6
columns over the line in our tests. So no verdict below MIN_ROWS requests.

An alert is not a retrain: one drifted column -> a person investigates;
two or more -> retrain, and the new model must still pass the evals and
beat the champion before it is promoted.
"""

import argparse
import json
import os
import urllib.request

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from sklearn.model_selection import train_test_split

from mldemo import config, datasets

MIN_ROWS = 500
LOG = config.ROOT / "logs" / "requests.jsonl"
REPORT = config.REPORTS_DIR / "drift_report.html"


def reference():
    """The training rows: what the model learned from."""
    X, _, _ = datasets.housing()
    train, test = train_test_split(X, test_size=config.TEST_SIZE, random_state=config.SEED)
    return train, test


def shifted(rows, shift):
    rows = rows.copy()
    if shift == "income_up":
        rows["median_income"] *= 1.3                    # incomes up 30%
    elif shift == "move_south":
        rows = rows[rows["latitude"] < 34.5]            # traffic only from the south
    return rows


def check(ref, cur, html_path=None):
    """Run Evidently; return the drifted columns, their scores and an action."""
    cols = datasets.HOUSING_FEATURES
    dd = DataDefinition(numerical_columns=cols)
    snap = Report([DataDriftPreset()]).run(Dataset.from_pandas(cur[cols], data_definition=dd),
                                           Dataset.from_pandas(ref[cols], data_definition=dd))
    if html_path:
        html_path.parent.mkdir(exist_ok=True)
        snap.save_html(str(html_path))
    drifted, method = {}, None
    for m in snap.dict()["metrics"]:
        cfg = m["config"]
        if "column" not in cfg:
            continue
        method, score, limit = cfg["method"], float(m["value"]), float(cfg["threshold"])
        is_p_value = "p_value" in method.lower()
        if (score < limit) if is_p_value else (score >= limit):
            drifted[cfg["column"]] = round(score, 3)
    if len(cur) < MIN_ROWS:
        action = f"wait: only {len(cur)} requests, need {MIN_ROWS} for a verdict"
    else:
        action = "none" if not drifted else "investigate" if len(drifted) == 1 else "retrain"
    return {"rows": len(cur), "method": method, "drifted": drifted, "action": action}


def logged_requests(limit=50_000):
    """The newest `limit` requests, from the current log and its one backup."""
    if not LOG.exists():
        raise SystemExit(f"no requests logged yet at {LOG}; use --simulate or --send")
    lines = []
    for path in (LOG.with_suffix(".jsonl.1"), LOG):     # older file first
        if path.exists():
            lines += [ln for ln in path.read_text().splitlines() if ln.strip()]
    return pd.DataFrame([json.loads(ln)["features"] for ln in lines[-limit:]])


def send(url, n, shift):
    """Post n real test rows (optionally shifted) to a running API."""
    _, test = reference()
    rows = shifted(test, shift).head(n)
    for _, r in rows.iterrows():
        req = urllib.request.Request(f"{url}/predict/house", data=json.dumps(r.to_dict()).encode(),
                                     headers={"content-type": "application/json"})
        # The URL comes from the person running this command (default: localhost).
        urllib.request.urlopen(req, timeout=10).read()  # nosec B310
    print(f"sent {len(rows)} requests to {url}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", choices=["none", "income_up", "move_south"])
    parser.add_argument("--send", type=int, help="first send this many requests to the API")
    parser.add_argument("--shift", choices=["none", "income_up", "move_south"], default="none")
    parser.add_argument("--url", default=os.environ.get("MLDEMO_URL", "http://127.0.0.1:8000"))
    args = parser.parse_args()

    if args.send:
        send(args.url, args.send, args.shift)
        return
    ref, test = reference()
    cur = shifted(test, args.simulate) if args.simulate else logged_requests()
    result = check(ref, cur, REPORT)
    print(json.dumps(result, indent=2))
    print(f"report: {REPORT}")


if __name__ == "__main__":
    main()
