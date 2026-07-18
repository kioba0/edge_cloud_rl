"""Testes de validação das configurações experimentais."""

import pytest
from experiments.configs import (
    SEEDS, TOTAL_TIMESTEPS, EVAL_FREQ, N_EVAL_EPISODES,
    N_EVALUATION_EPISODES, EVALUATION_SEEDS, ALL_EXPERIMENTS,
    EXP1_CONFIGS, EXP2_CONFIGS, BASELINE_NAMES,
)


def test_seeds_are_unique():
    """Sementes devem ser únicas."""
    assert len(SEEDS) == len(set(SEEDS))


def test_seeds_minimum_count():
    """Deve haver pelo menos 5 sementes para análise estatística."""
    assert len(SEEDS) >= 5


def test_total_timesteps_positive():
    """Timesteps deve ser positivo."""
    assert TOTAL_TIMESTEPS > 0


def test_eval_freq_divides_timesteps():
    """Frequência de avaliação deve ser menor que total de timesteps."""
    assert EVAL_FREQ < TOTAL_TIMESTEPS


def test_evaluation_seeds_dont_overlap_with_training():
    """Seeds de avaliação não devem sobrepor com seeds de treino."""
    assert set(SEEDS).isdisjoint(set(EVALUATION_SEEDS))


def test_all_experiments_have_required_keys():
    """Cada configuração de experimento deve ter algorithm, env_kwargs e hyperparams."""
    for exp_name, exp_configs in ALL_EXPERIMENTS.items():
        for config_name, config in exp_configs.items():
            assert 'algorithm' in config, f"{exp_name}/{config_name}: falta 'algorithm'"
            assert 'env_kwargs' in config, f"{exp_name}/{config_name}: falta 'env_kwargs'"
            assert 'hyperparams' in config, f"{exp_name}/{config_name}: falta 'hyperparams'"


def test_exp1_has_three_algorithms():
    """Exp1 deve comparar pelo menos 3 algoritmos."""
    assert len(EXP1_CONFIGS) >= 3


def test_exp1_algorithms_are_valid():
    """Algoritmos do exp1 devem ser PPO, A2C ou DQN."""
    valid_algos = {'PPO', 'A2C', 'DQN'}
    for config_name, config in EXP1_CONFIGS.items():
        assert config['algorithm'] in valid_algos, (
            f"{config_name}: algoritmo '{config['algorithm']}' não é válido"
        )


def test_exp2_has_reward_shaping_variants():
    """Exp2 deve ter variantes de reward shaping."""
    assert len(EXP2_CONFIGS) >= 2


def test_reward_weights_sum_to_one():
    """Pesos de recompensa devem somar aproximadamente 1.0."""
    for exp_name, exp_configs in ALL_EXPERIMENTS.items():
        for config_name, config in exp_configs.items():
            weights = config.get('env_kwargs', {}).get('reward_weights', {})
            if weights:
                total = sum(weights.values())
                assert abs(total - 1.0) < 0.01, (
                    f"{exp_name}/{config_name}: pesos somam {total}, esperado ~1.0"
                )


def test_baselines_include_minimum_set():
    """Baselines devem incluir pelo menos Random e FIFO."""
    assert 'Random' in BASELINE_NAMES
    assert 'FIFO_Local' in BASELINE_NAMES


def test_n_eval_episodes_sufficient():
    """Avaliação deve usar episódios suficientes para estatísticas."""
    assert N_EVAL_EPISODES >= 10
    assert N_EVALUATION_EPISODES >= 20
