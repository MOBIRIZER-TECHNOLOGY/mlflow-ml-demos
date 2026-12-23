"""Copy the current champion out of MLflow into model/, for the API.

The API container then needs only scikit-learn, not MLflow or the
registry database. model/metadata.json records exactly which registry
version and run it came from.
"""

import json
from datetime import datetime, timezone

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from hpm import config


def export(out_dir=config.MODEL_DIR):
    mlflow.set_tracking_uri(config.TRACKING_URI)
    uri = f"models:/{config.REGISTERED_MODEL}@{config.CHAMPION}"
    # The trusted-types list saved at training time travels with the model.
    model = mlflow.sklearn.load_model(uri)

    mv = MlflowClient().get_model_version_by_alias(config.REGISTERED_MODEL, config.CHAMPION)
    run = MlflowClient().get_run(mv.run_id)
    meta = {
        "registered_model": config.REGISTERED_MODEL,
        "version": str(mv.version),
        "run_id": mv.run_id,
        "algorithm": run.data.tags.get("chosen_model"),
        "data_hash": run.data.tags.get("data_hash"),
        "git_commit": run.data.tags.get("git_commit"),
        "test_metrics": {k: v for k, v in run.data.metrics.items() if k.startswith("test_")},
        "features": config.FEATURES,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    # joblib is a pickle: only load files your own pipeline produced.
    joblib.dump(model, out_dir / "model.joblib")
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"exported version {meta['version']} ({meta['algorithm']}) to {out_dir}")
    return meta


if __name__ == "__main__":
    export()
