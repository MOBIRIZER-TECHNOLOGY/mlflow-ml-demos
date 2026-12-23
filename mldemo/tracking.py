"""MLflow set-up, eval floors, and promote-only-if-better.

The current champion of each demo lives in models/ (committed to git):
models/<task>.joblib plus its scores in models/champions.json. A new model
replaces it only if it clears the eval floors AND beats the champion's
score by at least min_gain. Then it is also registered in the MLflow model
registry with the alias "champion".

Why git and not only the MLflow database? GitHub's runners start empty on
every run, so the CI job needs the current champion's score from somewhere
it can read without a server or secrets. The repo itself is that place.
"""

import json
import os

# subprocess runs one fixed git command (see git_commit), never user input.
import subprocess  # nosec B404

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # quieter logs

import joblib
import mlflow
from mlflow import MlflowClient

from mldemo import config


def setup():
    mlflow.set_tracking_uri(config.TRACKING_URI)
    if mlflow.get_experiment_by_name(config.EXPERIMENT) is None:
        mlflow.create_experiment(config.EXPERIMENT, artifact_location=config.ARTIFACT_ROOT)
    mlflow.set_experiment(config.EXPERIMENT)


def git_commit():
    try:
        # Fixed arguments, no user input, no shell: safe. git is found on PATH.
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT,  # nosec B603 B607
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def champions():
    return json.loads(config.CHAMPIONS.read_text()) if config.CHAMPIONS.exists() else {}


def check_floors(task, metrics):
    """Evals: every floor must hold, or the pipeline fails."""
    fails = [f"{m}={metrics[m]:.3f} < {lo}" for m, lo in config.TASKS[task]["floors"].items()
             if metrics[m] < lo]
    return fails


def is_better(task, metrics, current):
    spec = config.TASKS[task]
    if current is None:
        return True, "no champion yet"
    new, old = metrics[spec["metric"]], current["metrics"][spec["metric"]]
    gain = (new - old) if spec["higher_is_better"] else (old - new)
    word = "better" if gain >= spec["min_gain"] else "not better enough"
    return gain >= spec["min_gain"], f"{spec['metric']} {old:.4f} -> {new:.4f}: {word} (need {spec['min_gain']})"


def promote_if_better(task, model, metrics, model_uri, info):
    """Returns (promoted, message). Writes models/ only on promotion."""
    fails = check_floors(task, metrics)
    if fails:
        return False, "eval failed: " + "; ".join(fails)
    all_champs = champions()
    better, why = is_better(task, metrics, all_champs.get(task))
    if not better:
        return False, "kept current champion: " + why

    mv = mlflow.register_model(model_uri, config.TASKS[task]["registered_model"])
    MlflowClient().set_registered_model_alias(mv.name, "champion", mv.version)

    config.MODELS_DIR.mkdir(exist_ok=True)
    # joblib is a pickle: only ever load files this pipeline wrote itself.
    joblib.dump(model, config.MODELS_DIR / f"{task}.joblib")
    all_champs[task] = {"metrics": {k: round(v, 5) for k, v in metrics.items()},
                        "git_commit": git_commit(), **info}
    config.CHAMPIONS.write_text(json.dumps(all_champs, indent=2, sort_keys=True) + "\n")
    return True, f"promoted ({why}); registry version {mv.version}"
