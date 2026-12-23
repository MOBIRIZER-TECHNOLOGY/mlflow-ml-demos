import numpy as np

from mldemo import reinforcement as rl


def test_walls_block_and_goal_ends():
    rng = np.random.default_rng(0)
    assert rl.step(0, 0, rng, slip=0) == (0, -1.0, False)      # up from the corner: stay
    assert rl.step(23, 1, rng, slip=0) == (24, 10.0, True)     # right into G


def test_q_learning_beats_random():
    q = rl.q_learning(episodes=2000)
    learned = rl.evaluate(lambda s: int(q[s].argmax()), runs=200)
    rng = np.random.default_rng(0)
    random = rl.evaluate(lambda s: int(rng.integers(4)), runs=200)
    assert learned["success_rate"] > 0.85 > random["success_rate"]
    assert learned["avg_reward"] > random["avg_reward"] + 20


def test_policy_grid_keeps_layout():
    grid = rl.policy_grid(np.zeros((25, 4)))
    assert grid[1][1] == "#" and grid[4][4] == "G" and grid[0][0] == "^"
