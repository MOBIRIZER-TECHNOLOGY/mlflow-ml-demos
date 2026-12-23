"""Quality gate, model registry and rollback.

A model is registered only if it passes the gate. The API always serves
the version with the "champion" alias; the one it replaced keeps the
"previous" alias, so a rollback is a single alias move.
"""

import argparse

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from hpm import config


def current(alias=config.CHAMPION):
    """The model version holding an alias, or None."""
    try:
        return MlflowClient().get_model_version_by_alias(config.REGISTERED_MODEL, alias)
    except MlflowException:
        return None


def check_gate(test, baseline, champion_rmse=None):
    """Return (passed, reasons). Pure function, so it is easy to unit test."""
    reasons, passed = [], True

    ok = test["r2"] >= config.MIN_TEST_R2
    passed &= ok
    reasons.append(f"test R2 {test['r2']:.3f} >= {config.MIN_TEST_R2}: {ok}")

    gain = 1 - test["rmse"] / baseline["rmse"]
    ok = gain >= config.MIN_GAIN_OVER_BASELINE
    passed &= ok
    reasons.append(f"RMSE {gain:.0%} below mean baseline (need {config.MIN_GAIN_OVER_BASELINE:.0%}): {ok}")

    if champion_rmse is None:
        reasons.append("no current champion: nothing to regress against")
    else:
        limit = champion_rmse * (1 + config.MAX_RMSE_REGRESSION)
        ok = test["rmse"] <= limit
        passed &= ok
        reasons.append(f"RMSE {test['rmse']:.3f} <= champion {champion_rmse:.3f} +"
                       f"{config.MAX_RMSE_REGRESSION:.0%}: {ok}")
    return bool(passed), reasons


def gate_and_register(model_uri, run_id, test, baseline):
    client = MlflowClient()
    champ = current()
    champ_rmse = None
    if champ is not None:
        champ_rmse = client.get_run(champ.run_id).data.metrics.get("test_rmse")

    passed, reasons = check_gate(test, baseline, champ_rmse)
    if not passed:
        return {"passed": False, "reasons": reasons, "version": None}

    mv = mlflow.register_model(model_uri, config.REGISTERED_MODEL,
                               tags={"test_rmse": f"{test['rmse']:.4f}", "run_id": run_id})
    if champ is not None:
        client.set_registered_model_alias(config.REGISTERED_MODEL, config.PREVIOUS, champ.version)
    client.set_registered_model_alias(config.REGISTERED_MODEL, config.CHAMPION, mv.version)
    reasons.append(f"registered version {mv.version} as {config.CHAMPION}")
    return {"passed": True, "reasons": reasons, "version": str(mv.version)}


def rollback(to_version=None):
    """Point "champion" back at "previous" (or a given version).

    Nothing is retrained or deleted: the old version is still in the
    registry, so this is fast and can itself be undone.
    """
    client = MlflowClient()
    champ = current()
    target = to_version or (current(config.PREVIOUS).version if current(config.PREVIOUS) else None)
    if target is None:
        raise SystemExit("nothing to roll back to: no 'previous' alias")
    client.set_registered_model_alias(config.REGISTERED_MODEL, config.CHAMPION, str(target))
    if champ is not None:
        client.set_registered_model_alias(config.REGISTERED_MODEL, config.PREVIOUS, champ.version)
    print(f"champion: version {champ.version if champ else None} -> {target}")
    return str(target)


def show():
    for alias in (config.CHAMPION, config.PREVIOUS):
        mv = current(alias)
        print(f"{alias:9s}: " + (f"version {mv.version} (run {mv.run_id[:8]})" if mv else "none"))


def main():
    mlflow.set_tracking_uri(config.TRACKING_URI)
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("show")
    rb = sub.add_parser("rollback")
    rb.add_argument("--to", help="version number; default is the 'previous' alias")
    args = parser.parse_args()
    if args.cmd == "rollback":
        rollback(args.to)
    show()


if __name__ == "__main__":
    main()
