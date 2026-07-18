"""Módulo de treinamento de agentes de Aprendizagem por Reforço.

Este módulo contém funções para treinar agentes PPO, A2C e DQN
usando a biblioteca Stable-Baselines3."""

import os
import numpy as np
import json
from stable_baselines3 import PPO, A2C, DQN
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy
from env.edge_cloud_env import EdgeCloudSchedulingEnv
import logging

logger = logging.getLogger(__name__)


class RewardLoggerCallback(BaseCallback):
    """Callback customizado para registrar recompensas durante o treinamento.
    
    Salva as recompensas episódicas em um arquivo numpy para posterior análise.
    """
    def __init__(self, log_dir, verbose=0):
        super().__init__(verbose)
        self.log_dir = log_dir
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_rewards = None  # Will be initialized in _on_training_start
    
    def _on_training_start(self):
        os.makedirs(self.log_dir, exist_ok=True)
        self.current_rewards = np.zeros(self.training_env.num_envs)
    
    def _on_step(self):
        # Acumula recompensas
        self.current_rewards += self.locals['rewards']
        
        # Verifica se algum episódio terminou
        for i, done in enumerate(self.locals['dones']):
            if done:
                self.episode_rewards.append(self.current_rewards[i])
                info = self.locals['infos'][i]
                ep_len = info.get('episode', {}).get('l', 0)
                self.episode_lengths.append(ep_len if ep_len > 0 else self.num_timesteps)
                self.current_rewards[i] = 0
        return True
    
    def _on_training_end(self):
        # Salva os dados de treinamento
        np.save(os.path.join(self.log_dir, 'episode_rewards.npy'), 
                np.array(self.episode_rewards))
        np.save(os.path.join(self.log_dir, 'episode_lengths.npy'),
                np.array(self.episode_lengths))


def create_env(reward_weights=None, render_mode=None):
    """Cria uma instância do ambiente com as configurações especificadas."""
    kwargs = {}
    if reward_weights is not None:
        kwargs['reward_weights'] = reward_weights
    if render_mode is not None:
        kwargs['render_mode'] = render_mode
    return EdgeCloudSchedulingEnv(**kwargs)



def linear_schedule(initial_value: float):
    """Retorna um schedule que decai linearmente o learning rate."""
    def func(progress_remaining: float) -> float:
        return progress_remaining * initial_value
    return func


def train_agent(algorithm, env_kwargs=None, hyperparams=None, 
                total_timesteps=100_000, seed=42, 
                save_dir='results/models', log_dir='results/logs',
                eval_freq=5000, n_eval_episodes=10):
    """Treina um agente de RL com a configuração especificada.
    
    Args:
        algorithm: str - 'PPO', 'A2C' ou 'DQN'
        env_kwargs: dict - argumentos para o construtor do ambiente
        hyperparams: dict - hiperparâmetros do algoritmo (opcional)
        total_timesteps: int - número total de timesteps de treinamento
        seed: int - semente para reprodutibilidade
        save_dir: str - diretório para salvar o modelo
        log_dir: str - diretório para salvar logs de treinamento
        eval_freq: int - frequência de avaliação (em timesteps)
        n_eval_episodes: int - número de episódios por avaliação
    
    Returns:
        model: modelo treinado
        training_data: dict com dados de treinamento (rewards, lengths)
    """
    if env_kwargs is None:
        env_kwargs = {}
    if hyperparams is None:
        hyperparams = {}
    
    # Cria diretórios
    run_name = f"{algorithm}_seed{seed}"
    model_path = os.path.join(save_dir, run_name)
    train_log_path = os.path.join(log_dir, run_name)
    os.makedirs(model_path, exist_ok=True)
    os.makedirs(train_log_path, exist_ok=True)
    
    # Cria ambientes de treino e avaliação
    train_env = Monitor(create_env(**env_kwargs))
    eval_env = Monitor(create_env(**env_kwargs))
    
    # Seleciona o algoritmo
    algo_map = {'PPO': PPO, 'A2C': A2C, 'DQN': DQN}
    if algorithm not in algo_map:
        raise ValueError(f"Algoritmo '{algorithm}' não suportado. Use: {list(algo_map.keys())}")
    
    AlgoClass = algo_map[algorithm]
    
    # Define hiperparâmetros padrão por algoritmo
    default_params = {
        'PPO': {'learning_rate': 3e-4, 'n_steps': 2048, 'batch_size': 64, 'n_epochs': 10,
                'gamma': 0.99, 'gae_lambda': 0.95, 'clip_range': 0.2,
                'policy_kwargs': dict(net_arch=dict(pi=[128, 128], vf=[128, 128]))},
        'A2C': {'learning_rate': 7e-4, 'n_steps': 5, 'gamma': 0.99, 'gae_lambda': 1.0,
                'ent_coef': 0.01, 'vf_coef': 0.5,
                'policy_kwargs': dict(net_arch=dict(pi=[128, 128], vf=[128, 128]))},
        'DQN': {'learning_rate': 1e-4, 'buffer_size': 50000, 'learning_starts': 1000,
                'batch_size': 64, 'tau': 1.0, 'gamma': 0.99, 'train_freq': 4,
                'exploration_fraction': 0.2, 'exploration_final_eps': 0.05,
                'policy_kwargs': dict(net_arch=[128, 128])}
    }
    
    # Mescla parâmetros padrão com os fornecidos
    params = {**default_params.get(algorithm, {}), **hyperparams}
    
    # Aplica learning rate schedule se configurado
    if params.pop('use_lr_schedule', False):
        params['learning_rate'] = linear_schedule(params['learning_rate'])
    
    # Cria o modelo
    model = AlgoClass('MlpPolicy', train_env, seed=seed, verbose=0, **params)
    
    # Configura callbacks
    reward_logger = RewardLoggerCallback(log_dir=train_log_path)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=model_path,
        log_path=train_log_path,
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
        verbose=0
    )
    
    # Treina o modelo
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=[reward_logger, eval_callback],
            progress_bar=False
        )
    except Exception as e:
        logger.error(f"ERRO durante treinamento: {e}")
        model.save(os.path.join(model_path, 'partial_model'))
        raise
    
    # Salva o modelo final
    model.save(os.path.join(model_path, 'final_model'))
    with open(os.path.join(model_path, 'model_metadata.json'), 'w', encoding='utf-8') as metadata_file:
        json.dump({
            'algorithm': algorithm, 'seed': seed, 'total_timesteps': total_timesteps,
            'env_kwargs': env_kwargs, 'hyperparams': params,
        }, metadata_file, indent=2, default=str)
    
    # Coleta dados de treinamento
    training_data = {
        'episode_rewards': np.array(reward_logger.episode_rewards),
        'episode_lengths': np.array(reward_logger.episode_lengths),
    }
    
    # Limpa ambientes
    train_env.close()
    eval_env.close()
    
    return model, training_data


def evaluate_agent(model_or_agent, env_kwargs=None, n_episodes=20, seed=42, episode_seeds=None):
    """Avalia política em sementes explícitas e preserva resultados por episódio."""
    if env_kwargs is None:
        env_kwargs = {}
    if episode_seeds is None:
        episode_seeds = list(range(seed, seed + n_episodes))
    else:
        episode_seeds = list(episode_seeds)

    env = create_env(**env_kwargs)
    episodes = []

    for episode_seed in episode_seeds:
        if hasattr(model_or_agent, 'set_seed'):
            model_or_agent.set_seed(episode_seed)
        obs, info = env.reset(seed=episode_seed)
        total_reward = 0.0
        actions = []
        done = False
        steps = 0

        while not done:
            action, _ = model_or_agent.predict(obs, deterministic=True)
            if isinstance(action, np.ndarray):
                action = int(action.item())
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            actions.append(int(action))
            steps += 1
            done = terminated or truncated

        episodes.append({
            'seed': int(episode_seed),
            'reward': total_reward,
            'steps': steps,
            'actions': actions,
            'final_info': info,
        })

    env.close()
    rewards = np.array([ep['reward'] for ep in episodes], dtype=float)
    results = {
        'mean_reward': float(np.mean(rewards)),
        'std_reward': float(np.std(rewards)),
        'min_reward': float(np.min(rewards)),
        'max_reward': float(np.max(rewards)),
        'all_rewards': rewards.tolist(),
        'all_actions': [ep['actions'] for ep in episodes],
        'episodes': episodes,
        'success_rate': float(np.mean([ep['final_info']['episode_success'] for ep in episodes])),
    }

    metric_keys = [
        'tasks_arrived', 'tasks_completed', 'tasks_discarded',
        'tasks_expired', 'tasks_deadline_met', 'deadline_rate',
        'loss_rate', 'total_cost', 'total_energy_used',
        'total_latency', 'queue_overflows', 'current_step',
    ]
    for key in metric_keys:
        values = [ep['final_info'].get(key, 0) for ep in episodes]
        results[f'mean_{key}'] = float(np.mean(values))
        results[f'std_{key}'] = float(np.std(values))

    return results
