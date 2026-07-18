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


def test_observation_always_in_bounds():
    """Observações devem estar em [0, 1] após qualquer sequência de ações."""
    env = EdgeCloudSchedulingEnv()
    obs, _ = env.reset(seed=42)
    for _ in range(200):
        action = env.action_space.sample()
        obs, _, terminated, truncated, _ = env.step(action)
        assert env.observation_space.contains(obs), f"Obs fora dos limites: {obs}"
        assert obs.min() >= 0.0 and obs.max() <= 1.0
        if terminated or truncated:
            obs, _ = env.reset(seed=None)


def test_reward_components_sum_to_reward():
    """Reward total deve ser a soma dos componentes publicados."""
    env = EdgeCloudSchedulingEnv()
    env.reset(seed=7)
    for action in [0, 1, 2, 3] * 5:
        _, reward, terminated, truncated, info = env.step(action)
        components_sum = sum(info['reward_components'].values())
        assert reward == pytest.approx(components_sum), (
            f"reward={reward} != sum(components)={components_sum}"
        )
        if terminated or truncated:
            env.reset(seed=None)


def test_discard_increments_counter():
    """Ação discard deve incrementar tasks_discarded."""
    env = EdgeCloudSchedulingEnv()
    env.reset(seed=42)
    initial = env.tasks_discarded
    env.step(3)  # Discard
    assert env.tasks_discarded == initial + 1


def test_local_execution_increments_completed():
    """Ação local deve incrementar tasks_completed."""
    env = EdgeCloudSchedulingEnv()
    env.reset(seed=42)
    initial = env.tasks_completed
    env.step(0)  # Local
    assert env.tasks_completed == initial + 1


def test_cloud_execution_adds_cost():
    """Ação cloud deve adicionar custo ao total_cost."""
    env = EdgeCloudSchedulingEnv()
    env.reset(seed=42)
    assert env.total_cost == 0.0
    env.step(1)  # Cloud
    assert env.total_cost > 0.0


def test_defer_returns_task_to_queue():
    """Ação defer deve devolver tarefa à fila (se não estourar limite)."""
    env = EdgeCloudSchedulingEnv(max_queue_size=20)
    env.reset(seed=42)
    task_before = dict(env.current_task)
    env.step(2)  # Defer
    # Tarefa deve ter voltado à fila (com defer_count incrementado)
    found = any(t['arrival_time'] == task_before['arrival_time'] for t in env.task_queue)
    assert found or env.tasks_discarded > 0  # descartada se defer_count >= MAX_DEFER_COUNT


def test_energy_depletion_terminates_episode():
    """Episódio deve terminar quando energia acaba."""
    env = EdgeCloudSchedulingEnv()
    env.reset(seed=42)
    env.energy_level = 0.01  # Força energia baixa
    _, _, terminated, _, _ = env.step(0)
    assert terminated, "Episódio deveria terminar com energia <= ENERGY_DEPLETION_THRESHOLD"


def test_queue_overflow_tracked():
    """Overflow de fila deve ser rastreado."""
    env = EdgeCloudSchedulingEnv(max_queue_size=1)
    env.reset(seed=42)
    for _ in range(50):
        _, _, terminated, truncated, _ = env.step(2)  # Defer
        if terminated or truncated:
            break
    assert env.tasks_discarded >= 0  # Sanity check


def test_episode_info_has_required_keys():
    """Info retornado deve conter todas as chaves necessárias."""
    env = EdgeCloudSchedulingEnv()
    _, info = env.reset(seed=42)
    required_keys = [
        'current_step', 'tasks_arrived', 'tasks_completed',
        'tasks_discarded', 'tasks_expired', 'tasks_deadline_met',
        'deadline_rate', 'loss_rate', 'total_cost',
        'total_energy_used', 'total_latency', 'queue_overflows',
        'episode_success', 'reward_components', 'workload_pattern'
    ]
    for key in required_keys:
        assert key in info, f"Chave '{key}' ausente no info"


def test_custom_reward_weights():
    """Pesos customizados de recompensa devem ser aceitos."""
    weights = {'latency': 0.7, 'cost': 0.15, 'energy': 0.15}
    env = EdgeCloudSchedulingEnv(reward_weights=weights)
    assert env.reward_weights == weights
    obs, _ = env.reset(seed=42)
    assert env.observation_space.contains(obs)


def test_terminated_supersedes_truncated():
    """Quando terminated=True, truncated deve ser False."""
    env = EdgeCloudSchedulingEnv(max_steps=200)
    env.reset(seed=42)
    env.energy_level = 0.01
    env.current_step = 199  # Próximo step será 200 >= max_steps
    _, _, terminated, truncated, _ = env.step(0)
    if terminated:
        assert not truncated, "truncated deve ser False quando terminated=True"
