import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from env.edge_cloud_env import EdgeCloudSchedulingEnv


def rollout(seed, actions):
    env = EdgeCloudSchedulingEnv(max_steps=len(actions))
    obs, info = env.reset(seed=seed)
    trajectory = [(obs.copy(), info['workload_pattern'])]
    for action in actions:
        obs, reward, terminated, truncated, info = env.step(action)
        trajectory.append((obs.copy(), reward, terminated, truncated, dict(info)))
        if terminated or truncated:
            break
    env.close()
    return trajectory


def test_gymnasium_contract():
    check_env(EdgeCloudSchedulingEnv(), warn=True)


def test_reset_has_current_task_and_valid_observation():
    env = EdgeCloudSchedulingEnv()
    obs, info = env.reset(seed=42)
    assert env.observation_space.contains(obs)
    assert obs.dtype == np.float32
    assert np.any(obs[:4] > 0)
    assert info['tasks_arrived'] >= 3


def test_same_seed_and_actions_are_deterministic():
    first = rollout(123, [0, 1, 2, 3] * 10)
    second = rollout(123, [0, 1, 2, 3] * 10)
    assert len(first) == len(second)
    for left, right in zip(first, second):
        if isinstance(left[0], np.ndarray):
            np.testing.assert_allclose(left[0], right[0])
        assert left[1:] == right[1:]


def test_invalid_action_is_rejected():
    env = EdgeCloudSchedulingEnv()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(99)


def test_reward_is_sum_of_published_components():
    env = EdgeCloudSchedulingEnv()
    env.reset(seed=7)
    _, reward, _, _, info = env.step(0)
    assert reward == pytest.approx(sum(info['reward_components'].values()))


def test_four_actions_have_expected_effects():
    env = EdgeCloudSchedulingEnv(max_queue_size=20)
    env.reset(seed=9)
    completed = env.tasks_completed
    env.step(0)
    assert env.tasks_completed == completed + 1

    env.reset(seed=9)
    env.step(1)
    assert env.total_cost > 0

    env.reset(seed=9)
    env.step(2)
    assert env.current_task is None

    env.reset(seed=9)
    env.step(3)
    assert env.tasks_discarded == 1


def test_truncates_at_horizon_and_renders():
    env = EdgeCloudSchedulingEnv(render_mode='ansi', max_steps=3)
    env.reset(seed=5)
    truncated = False
    for _ in range(3):
        _, _, _, truncated, _ = env.step(1)
    assert truncated
    assert 'Fila:' in env.render()
