"""Testes parametrizados para agentes baseline."""

import numpy as np
import pytest

from env.edge_cloud_env import EdgeCloudSchedulingEnv
from agents.baselines import RandomAgent, FIFOLocalAgent, AlwaysCloudAgent, GreedyAgent


# Parametriza todos os agentes baseline
BASELINE_AGENTS = [
    ('RandomAgent', lambda: RandomAgent(seed=42)),
    ('FIFOLocalAgent', lambda: FIFOLocalAgent()),
    ('AlwaysCloudAgent', lambda: AlwaysCloudAgent()),
    ('GreedyAgent', lambda: GreedyAgent()),
]


@pytest.fixture
def env():
    env = EdgeCloudSchedulingEnv()
    yield env
    env.close()


@pytest.mark.parametrize("name,agent_factory", BASELINE_AGENTS, ids=[b[0] for b in BASELINE_AGENTS])
class TestBaselineAgents:
    """Testes comuns a todos os agentes baseline."""

    def test_predict_returns_valid_action(self, name, agent_factory, env):
        """predict() deve retornar ação válida (0-3)."""
        agent = agent_factory()
        obs, _ = env.reset(seed=42)
        for _ in range(20):
            action, _ = agent.predict(obs)
            assert action in [0, 1, 2, 3], f"{name} retornou ação inválida: {action}"
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                obs, _ = env.reset()

    def test_predict_returns_tuple(self, name, agent_factory, env):
        """predict() deve retornar (action, info)."""
        agent = agent_factory()
        obs, _ = env.reset(seed=42)
        result = agent.predict(obs)
        assert isinstance(result, tuple), f"{name}.predict() deve retornar tupla"
        assert len(result) == 2, f"{name}.predict() deve retornar tupla de 2 elementos"

    def test_completes_full_episode(self, name, agent_factory, env):
        """Agente deve conseguir completar um episódio inteiro."""
        agent = agent_factory()
        obs, _ = env.reset(seed=42)
        done = False
        steps = 0
        while not done:
            action, _ = agent.predict(obs)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
            assert steps <= 250, f"{name} não terminou em 250 steps"


def test_fifo_always_returns_zero():
    """FIFOLocalAgent deve sempre retornar ação 0."""
    agent = FIFOLocalAgent()
    obs = np.random.rand(12).astype(np.float32)
    for _ in range(100):
        action, _ = agent.predict(obs)
        assert action == 0


def test_cloud_always_returns_one():
    """AlwaysCloudAgent deve sempre retornar ação 1."""
    agent = AlwaysCloudAgent()
    obs = np.random.rand(12).astype(np.float32)
    for _ in range(100):
        action, _ = agent.predict(obs)
        assert action == 1


def test_greedy_local_when_resources_available():
    """GreedyAgent deve escolher local quando energia e CPU estão boas."""
    agent = GreedyAgent()
    # obs[6]=cpu_load=0.2 (baixo), obs[8]=energy=0.8 (alto)
    obs = np.array([0.5, 0.5, 0.5, 0.5, 0.3, 0.3, 0.2, 0.3, 0.8, 0.5, 0.5, 0.5], dtype=np.float32)
    action, _ = agent.predict(obs)
    assert action == 0, "Greedy deveria escolher local com energia alta e CPU baixa"


def test_greedy_cloud_when_resources_low_and_cost_low():
    """GreedyAgent deve escolher nuvem quando recursos locais estão baixos e nuvem barata."""
    agent = GreedyAgent()
    # obs[6]=cpu_load=0.9 (alto), obs[8]=energy=0.1 (baixo), obs[10]=cloud_cost=0.3 (baixo)
    obs = np.array([0.5, 0.5, 0.5, 0.5, 0.3, 0.3, 0.9, 0.3, 0.1, 0.5, 0.3, 0.5], dtype=np.float32)
    action, _ = agent.predict(obs)
    assert action == 1, "Greedy deveria escolher nuvem com CPU alta e custo baixo"


def test_random_agent_different_seeds_differ():
    """RandomAgent com seeds diferentes deve produzir sequências diferentes."""
    agent1 = RandomAgent(seed=0)
    agent2 = RandomAgent(seed=999)
    obs = np.random.rand(12).astype(np.float32)
    actions1 = [agent1.predict(obs)[0] for _ in range(50)]
    actions2 = [agent2.predict(obs)[0] for _ in range(50)]
    assert actions1 != actions2, "Seeds diferentes deveriam produzir ações diferentes"
