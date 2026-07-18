"""Configurações dos experimentos de Aprendizagem por Reforço.

Define todas as configurações experimentais: algoritmos, hiperparâmetros,
pesos de recompensa e sementes para reprodutibilidade."""

import logging
from typing import List, Dict, Any, Union

logger = logging.getLogger(__name__)

# Sementes para reprodutibilidade (5 sementes obrigatórias)
SEEDS: List[int] = [0, 42, 123, 256, 999]

# Timesteps de treinamento
TOTAL_TIMESTEPS: int = 200_000
EVAL_FREQ: int = 5_000
N_EVAL_EPISODES: int = 20
N_EVALUATION_EPISODES: int = 20  # Para avaliação final
EVALUATION_SEEDS: List[int] = list(range(10000, 10020))  # cenários não vistos no treino

# ============================================================================
# EXPERIMENTO 1: Comparação de Algoritmos (PPO vs A2C vs DQN)
# ============================================================================
EXP1_CONFIGS: Dict[str, Dict[str, Any]] = {
    'PPO': {
        'algorithm': 'PPO',
        'env_kwargs': {'reward_weights': {'latency': 0.4, 'cost': 0.3, 'energy': 0.3}},
        'hyperparams': {
            'n_steps': 512,          # Reduzido de 2048: updates mais frequentes para episódios curtos
            'batch_size': 128,       # Aumentado de 64: menor variância no gradiente
            'ent_coef': 0.02,        # Levemente maior: encoraja exploração
            'use_lr_schedule': True,  # Decaimento linear do learning rate
        },
    },
    'A2C': {
        'algorithm': 'A2C',
        'env_kwargs': {'reward_weights': {'latency': 0.4, 'cost': 0.3, 'energy': 0.3}},
        'hyperparams': {
            'n_steps': 32,           # Aumentado de 5: menor variância nos updates
            'learning_rate': 3e-4,   # Reduzido de 7e-4: mais estável
            'ent_coef': 0.02,        # Encoraja exploração
            'use_lr_schedule': True,  # Decaimento linear do learning rate
        },
    },
    'DQN': {
        'algorithm': 'DQN',
        'env_kwargs': {'reward_weights': {'latency': 0.4, 'cost': 0.3, 'energy': 0.3}},
        'hyperparams': {
            'exploration_fraction': 0.4,  # Aumentado de 0.2: mais tempo de exploração
            'learning_starts': 2000,      # Aumentado: melhores amostras iniciais
            'use_lr_schedule': True,       # Decaimento linear do learning rate
        },
    },
}

# ============================================================================
# EXPERIMENTO 2: Reward Shaping (diferentes pesos na função de recompensa)
# Usa PPO como algoritmo base
# ============================================================================
EXP2_CONFIGS: Dict[str, Dict[str, Any]] = {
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
BASELINE_NAMES: List[str] = ['Random', 'FIFO_Local', 'Always_Cloud', 'Greedy']

# Todas as configurações experimentais reunidas
ALL_EXPERIMENTS: Dict[str, Dict[str, Dict[str, Any]]] = {
    'exp1_algorithms': EXP1_CONFIGS,
    'exp2_reward_shaping': EXP2_CONFIGS,
}

# Nomes descritivos para exibição
EXPERIMENT_DESCRIPTIONS: Dict[str, str] = {
    'exp1_algorithms': 'Experimento 1: Comparação de Algoritmos (PPO vs A2C vs DQN)',
    'exp2_reward_shaping': 'Experimento 2: Reward Shaping (Foco Latência vs Custo vs Balanceado)',
}
