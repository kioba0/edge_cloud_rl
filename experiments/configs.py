"""Configurações dos experimentos de Aprendizagem por Reforço.

Define todas as configurações experimentais: algoritmos, hiperparâmetros,
pesos de recompensa e sementes para reprodutibilidade."""

# Sementes para reprodutibilidade (5 sementes obrigatórias)
SEEDS = [0, 42, 123, 256, 999]

# Timesteps de treinamento
TOTAL_TIMESTEPS = 100_000
EVAL_FREQ = 5_000
N_EVAL_EPISODES = 10
N_EVALUATION_EPISODES = 20  # Para avaliação final
EVALUATION_SEEDS = list(range(10000, 10020))  # cenários não vistos no treino

# ============================================================================
# EXPERIMENTO 1: Comparação de Algoritmos (PPO vs A2C vs DQN)
# ============================================================================
EXP1_CONFIGS = {
    'PPO': {
        'algorithm': 'PPO',
        'env_kwargs': {'reward_weights': {'latency': 0.4, 'cost': 0.3, 'energy': 0.3}},
        'hyperparams': {},
    },
    'A2C': {
        'algorithm': 'A2C',
        'env_kwargs': {'reward_weights': {'latency': 0.4, 'cost': 0.3, 'energy': 0.3}},
        'hyperparams': {},
    },
    'DQN': {
        'algorithm': 'DQN',
        'env_kwargs': {'reward_weights': {'latency': 0.4, 'cost': 0.3, 'energy': 0.3}},
        'hyperparams': {},
    },
}

# ============================================================================
# EXPERIMENTO 2: Reward Shaping (diferentes pesos na função de recompensa)
# Usa PPO como algoritmo base
# ============================================================================
EXP2_CONFIGS = {
    'LatencyFocus': {
        'algorithm': 'AUTO',
        'env_kwargs': {'reward_weights': {'latency': 0.7, 'cost': 0.15, 'energy': 0.15}},
        'hyperparams': {},
    },
    'CostFocus': {
        'algorithm': 'AUTO',
        'env_kwargs': {'reward_weights': {'latency': 0.15, 'cost': 0.7, 'energy': 0.15}},
        'hyperparams': {},
    },
}

# ============================================================================
# Configuração de Baselines
# ============================================================================
BASELINE_NAMES = ['Random', 'FIFO_Local', 'Always_Cloud', 'Greedy']

# Todas as configurações experimentais reunidas
ALL_EXPERIMENTS = {
    'exp1_algorithms': EXP1_CONFIGS,
    'exp2_reward_shaping': EXP2_CONFIGS,
}

# Nomes descritivos para exibição
EXPERIMENT_DESCRIPTIONS = {
    'exp1_algorithms': 'Experimento 1: Comparação de Algoritmos (PPO vs A2C vs DQN)',
    'exp2_reward_shaping': 'Experimento 2: Reward Shaping (Foco Latência vs Custo vs Balanceado)',
}
