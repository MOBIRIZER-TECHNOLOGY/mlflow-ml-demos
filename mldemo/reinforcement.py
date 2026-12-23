"""Reinforcement learning: Q-learning on a 5x5 grid.

The agent starts top-left and must reach the goal (G) bottom-right,
avoiding walls (#) and pits (X). Each step costs -1, the goal gives +10,
a pit gives -10 and ends the episode. The floor is "slippery": 10% of the
time the agent moves in a random direction, so the policy has to be safe,
not just short.

No labels: the agent learns only from rewards, by trial and error.
Q[state, action] = expected future reward; after each step
    Q[s,a] += alpha * (reward + gamma * max Q[s'] - Q[s,a])
Exploration: epsilon-greedy, epsilon falls from 1.0 to 0.05.

This module needs only numpy, so the API container can run episodes.
"""

import numpy as np

from mldemo import config

LAYOUT = ["S....",
          ".#.X.",
          ".#...",
          "...#.",
          ".X..G"]
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]   # up, right, down, left
ARROWS = "^>v<"
N = len(LAYOUT)
SLIP, MAX_STEPS = 0.1, 50


def step(state, action, rng, slip=SLIP):
    if rng.random() < slip:
        action = rng.integers(4)
    r, c = divmod(state, N)
    nr, nc = r + MOVES[action][0], c + MOVES[action][1]
    if not (0 <= nr < N and 0 <= nc < N) or LAYOUT[nr][nc] == "#":
        nr, nc = r, c                                   # bumped into a wall: stay
    cell = LAYOUT[nr][nc]
    if cell == "G":
        return nr * N + nc, 10.0, True
    if cell == "X":
        return nr * N + nc, -10.0, True
    return nr * N + nc, -1.0, False


def episode(policy, rng, slip=SLIP):
    """Run one episode. policy(state) -> action. Returns reward, path, reached goal."""
    s, total, path = 0, 0.0, [0]
    for _ in range(MAX_STEPS):
        s, r, done = step(s, policy(s), rng, slip)
        total += r
        path.append(int(s))
        if done:
            return total, path, r > 0
    return total, path, False


def q_learning(episodes=3000, alpha=0.1, gamma=0.95, seed=config.SEED):
    rng = np.random.default_rng(seed)
    q = np.zeros((N * N, 4))
    for ep in range(episodes):
        eps = max(0.05, 1.0 - ep / (0.7 * episodes))
        s = 0
        for _ in range(MAX_STEPS):
            a = rng.integers(4) if rng.random() < eps else int(q[s].argmax())
            s2, r, done = step(s, a, rng)
            target = r if done else r + gamma * q[s2].max()
            q[s, a] += alpha * (target - q[s, a])
            s = s2
            if done:
                break
    return q


def evaluate(policy, runs=500, seed=config.SEED + 1):
    rng = np.random.default_rng(seed)
    results = [episode(policy, rng) for _ in range(runs)]
    return {"avg_reward": float(np.mean([r[0] for r in results])),
            "success_rate": float(np.mean([r[2] for r in results])),
            "avg_steps": float(np.mean([len(r[1]) - 1 for r in results]))}


def policy_grid(q):
    """The learned best move in every open cell, as arrows."""
    return ["".join(ch if ch in "#XG" else ARROWS[int(q[r * N + c].argmax())]
                    for c, ch in enumerate(row)) for r, row in enumerate(LAYOUT)]


def train_reinforcement():
    import mlflow  # imported here so the API container does not need MLflow

    from mldemo import tracking

    params = {"episodes": 3000, "alpha": 0.1, "gamma": 0.95}
    with mlflow.start_run(run_name="reinforcement"):
        mlflow.log_params({**params, "slip": SLIP, "grid": "|".join(LAYOUT)})
        q = q_learning(**params)
        learned = evaluate(lambda s: int(q[s].argmax()))
        rng = np.random.default_rng(0)
        random = evaluate(lambda s: int(rng.integers(4)))
        metrics = {**learned, "random_avg_reward": random["avg_reward"],
                   "random_success_rate": random["success_rate"]}
        mlflow.set_tags({"task": "reinforcement", "chosen_model": "q_learning"})
        mlflow.log_metrics(metrics)
        mlflow.log_text("\n".join(policy_grid(q)), "policy.txt")
        logged = _log_policy_model(mlflow, q)
        model = {"q_table": q, "layout": LAYOUT}
        promoted, msg = tracking.promote_if_better(
            "reinforcement", model, metrics, logged.model_uri,
            {"algorithm": "q_learning", "policy": policy_grid(q), **params})
        mlflow.set_tag("promotion", msg)
        return {"task": "reinforcement", "chosen": "q_learning", "metrics": metrics,
                "promoted": promoted, "message": msg,
                "floors_failed": tracking.check_floors("reinforcement", metrics)}


def _log_policy_model(mlflow, q):
    """Wrap the Q-table as an MLflow pyfunc model so it can be registered."""
    import tempfile
    from pathlib import Path

    import mlflow.pyfunc
    import pandas as pd

    class GreedyPolicy(mlflow.pyfunc.PythonModel):
        def load_context(self, context):
            self.q = np.load(context.artifacts["q_table"])

        def predict(self, context, model_input, params=None):
            return self.q[np.asarray(model_input["state"], dtype=int)].argmax(axis=1)

    path = Path(tempfile.mkdtemp()) / "q_table.npy"
    np.save(path, q)
    return mlflow.pyfunc.log_model(name="model", python_model=GreedyPolicy(),
                                   artifacts={"q_table": str(path)},
                                   input_example=pd.DataFrame({"state": [0, 1]}))
