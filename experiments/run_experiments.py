"""Script principal de execução dos experimentos.

Executa todos os experimentos definidos em configs.py, treina agentes com
múltiplas sementes e avalia contra baselines."""

import os
import json
import time
import numpy as np
import pandas as pd
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

from experiments.configs import (
    SEEDS, TOTAL_TIMESTEPS, EVAL_FREQ, N_EVAL_EPISODES,
    N_EVALUATION_EPISODES, EVALUATION_SEEDS, ALL_EXPERIMENTS, EXPERIMENT_DESCRIPTIONS,
    BASELINE_NAMES
)
from agents.train import train_agent, evaluate_agent, create_env
from agents.baselines import RandomAgent, FIFOLocalAgent, AlwaysCloudAgent, GreedyAgent
from gymnasium.spaces import Discrete


def get_baseline_agent(name: str):
    """Retorna uma instância do agente baseline pelo nome.

    Parâmetros:
        name: Nome do baseline ('Random', 'FIFO_Local', 'Always_Cloud', 'Greedy').

    Retorna:
        Instância do agente baseline correspondente.
    """
    agents = {
        'Random': RandomAgent(Discrete(4)),
        'FIFO_Local': FIFOLocalAgent(),
        'Always_Cloud': AlwaysCloudAgent(),
        'Greedy': GreedyAgent(),
    }
    return agents[name]


def run_single_experiment(config_name: str, config: dict, seed: int,
                          base_dir: str = 'results', total_timesteps=None) -> dict:
    """Executa um único treinamento com configuração e semente específicas.

    Parâmetros:
        config_name: Nome identificador da configuração.
        config: Dicionário com 'algorithm', 'env_kwargs' e 'hyperparams'.
        seed: Semente para reprodutibilidade.
        base_dir: Diretório base para salvar modelos e logs.

    Retorna:
        Dicionário com resultados do treinamento e avaliação.
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Treinando: {config_name} | Semente: {seed}")
    logger.info(f"{'='*60}")

    save_dir = os.path.join(base_dir, 'models', config_name)
    log_dir = os.path.join(base_dir, 'logs', config_name)

    start_time = time.time()

    # Treina o agente com os parâmetros especificados
    model, training_data = train_agent(
        algorithm=config['algorithm'],
        env_kwargs=config.get('env_kwargs', {}),
        hyperparams=config.get('hyperparams', {}),
        total_timesteps=total_timesteps or TOTAL_TIMESTEPS,
        seed=seed,
        save_dir=save_dir,
        log_dir=log_dir,
        eval_freq=EVAL_FREQ,
        n_eval_episodes=N_EVAL_EPISODES,
    )

    train_time = time.time() - start_time

    # Avalia o agente treinado com episódios dedicados
    eval_results = evaluate_agent(
        model,
        env_kwargs=config.get('env_kwargs', {}),
        n_episodes=N_EVALUATION_EPISODES,
        seed=seed,
        episode_seeds=EVALUATION_SEEDS
    )
    objective_eval_results = eval_results
    canonical_env = {'reward_weights': {'latency': 0.4, 'cost': 0.3, 'energy': 0.3}}
    eval_results = evaluate_agent(
        model,
        env_kwargs=canonical_env,
        episode_seeds=EVALUATION_SEEDS,
    )

    # Monta dicionário de resultados (exclui listas/arrays do nível principal)
    
    results = {
        'config_name': config_name,
        'algorithm': config['algorithm'],
        'seed': seed,
        'train_time_seconds': train_time,
        'training_rewards': training_data['episode_rewards'].tolist(),
        **{k: v for k, v in eval_results.items() if not isinstance(v, (list, np.ndarray))},
    }
    results['training_objective_mean_reward'] = objective_eval_results['mean_reward']
    results['training_reward_weights'] = config.get('env_kwargs', {}).get('reward_weights', {})
    results['episodes'] = eval_results['episodes']
    results['all_rewards'] = eval_results['all_rewards']

    # Calcula e salva distribuição de ações tomadas durante avaliação
    all_actions = [a for ep_actions in eval_results['all_actions'] for a in ep_actions]
    action_counts = np.bincount(all_actions, minlength=4)
    action_pcts = action_counts / len(all_actions) * 100
    results['action_distribution'] = {
        'local': float(action_pcts[0]),
        'cloud': float(action_pcts[1]),
        'defer': float(action_pcts[2]),
        'discard': float(action_pcts[3]),
    }

    logger.info(f"  Recompensa média: {eval_results['mean_reward']:.2f} ± {eval_results['std_reward']:.2f}")
    logger.info(f"  Tempo de treino: {train_time:.1f}s")

    return results


def run_baseline_evaluation(env_kwargs: dict = None) -> dict:
    """Avalia todos os agentes baseline com múltiplas sementes.

    Parâmetros:
        env_kwargs: Argumentos do ambiente (pesos de recompensa, etc.).

    Retorna:
        Dicionário com resultados agregados de cada baseline.
    """
    if env_kwargs is None:
        env_kwargs = {'reward_weights': {'latency': 0.4, 'cost': 0.3, 'energy': 0.3}}

    logger.info(f"\n{'='*60}")
    logger.info(f"Avaliando Baselines")
    logger.info(f"{'='*60}")

    baseline_results = {}

    for name in BASELINE_NAMES:
        agent = get_baseline_agent(name)

        # Avalia com múltiplas sementes para estatísticas robustas
        all_seed_results = []
        for seed in SEEDS:
            eval_results = evaluate_agent(
                agent,
                env_kwargs=env_kwargs,
                n_episodes=N_EVALUATION_EPISODES,
                seed=seed,
                episode_seeds=EVALUATION_SEEDS
            )
            all_seed_results.append(eval_results)

        # Agrega resultados entre sementes
        mean_rewards = [r['mean_reward'] for r in all_seed_results]
        all_rewards = [float(value) for run in all_seed_results for value in run['all_rewards']]

        aggregated = {
            'all_rewards': all_rewards,
            'config_name': f'Baseline_{name}',
            'algorithm': name,
            'mean_reward': float(np.mean(all_rewards)),
            'std_reward': float(np.std(all_rewards)),
            'min_reward': float(np.min(all_rewards)),
            'max_reward': float(np.max(all_rewards)),
        }

        # Agrega métricas detalhadas (média e desvio entre sementes)
        metric_keys = ['tasks_completed', 'tasks_discarded', 'tasks_deadline_met',
                       'total_cost', 'total_energy_used', 'total_latency',
                       'queue_overflows']
        for key in metric_keys:
            values = [r[f'mean_{key}'] for r in all_seed_results]
            aggregated[f'mean_{key}'] = float(np.mean(values))
            aggregated[f'std_{key}'] = float(np.std(values))

        # Distribuição de ações agregada entre todas as sementes
        all_actions = []
        for r in all_seed_results:
            for ep_actions in r['all_actions']:
                all_actions.extend(ep_actions)
        action_counts = np.bincount(all_actions, minlength=4)
        action_pcts = action_counts / len(all_actions) * 100
        aggregated['action_distribution'] = {
            'local': float(action_pcts[0]),
            'cloud': float(action_pcts[1]),
            'defer': float(action_pcts[2]),
            'discard': float(action_pcts[3]),
        }

        baseline_results[name] = aggregated
        logger.info(f"  {name}: {aggregated['mean_reward']:.2f} ± {aggregated['std_reward']:.2f}")

    return baseline_results


def run_all_experiments(base_dir: str = 'results', total_timesteps=None) -> dict:
    """Executa todos os experimentos e salva resultados.

    Fluxo de execução:
        1. Avalia baselines (Random, FIFO, Always Cloud, Greedy)
        2. Treina e avalia agentes RL para cada experimento
        3. Salva resultados em JSON e CSV

    Parâmetros:
        base_dir: Diretório base para salvar todos os artefatos.

    Retorna:
        Dicionário com todos os resultados (baselines + experimentos).
    """
    os.makedirs(base_dir, exist_ok=True)

    all_results = {
        'metadata': {
            'timestamp': datetime.now().isoformat(),
            'total_timesteps': total_timesteps or TOTAL_TIMESTEPS,
            'seeds': SEEDS,
            'n_eval_episodes': N_EVALUATION_EPISODES,
        },
        'experiments': {},
        'baselines': {},
    }

    # Executa avaliação dos baselines
    all_results['baselines'] = run_baseline_evaluation()

    # Executa cada experimento definido nas configurações
    for exp_name, exp_configs in ALL_EXPERIMENTS.items():
        logger.info(f"\n\n{'#'*60}")
        logger.info(f"  {EXPERIMENT_DESCRIPTIONS.get(exp_name, exp_name)}")
        logger.info(f"{'#'*60}")

        best_algorithm = None
        if exp_name == 'exp2_reward_shaping':
            exp1 = all_results['experiments']['exp1_algorithms']
            best_algorithm = max(
                exp1,
                key=lambda name: np.mean([r['mean_reward'] for r in exp1[name]])
            )
            exp_configs = {
                name: {**config, 'algorithm': best_algorithm}
                for name, config in exp_configs.items()
            }
            logger.info(f'  Melhor algoritmo selecionado: {best_algorithm}')
        exp_results = {}

        for config_name, config in exp_configs.items():
            config_results = []

            for seed in SEEDS:
                try:
                    result = run_single_experiment(
                        config_name, config, seed, base_dir, total_timesteps
                    )
                    config_results.append(result)
                except Exception as e:
                    logger.error(f"ERRO em {config_name} seed={seed}: {e}")
                    import traceback
                    traceback.print_exc()

            exp_results[config_name] = config_results

        if exp_name == 'exp2_reward_shaping':
            exp_results['Balanced'] = all_results['experiments']['exp1_algorithms'][best_algorithm]
        all_results['experiments'][exp_name] = exp_results

    exp1 = all_results['experiments']['exp1_algorithms']
    best_algorithm = max(exp1, key=lambda name: np.mean([r['mean_reward'] for r in exp1[name]]))
    best_run = max(exp1[best_algorithm], key=lambda result: result['mean_reward'])
    best_model = {
        'algorithm': best_algorithm,
        'seed': best_run['seed'],
        'path': os.path.join(base_dir, 'models', best_algorithm,
                             f"{best_algorithm}_seed{best_run['seed']}", 'final_model.zip'),
        'mean_reward': best_run['mean_reward'],
    }
    with open(os.path.join(base_dir, 'best_model.json'), 'w', encoding='utf-8') as f:
        json.dump(best_model, f, indent=2)


    # Salva resultados completos em JSON
    results_file = os.path.join(base_dir, 'all_results.json')

    # Função auxiliar para converter tipos NumPy para JSON serializável
    def convert_to_serializable(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, default=convert_to_serializable,
                  ensure_ascii=False)

    logger.info(f"\n\nResultados salvos em: {results_file}")

    # Cria DataFrame resumo para visualização rápida
    summary_rows = []

    # Adiciona resultados dos baselines ao resumo
    for name, result in all_results['baselines'].items():
        summary_rows.append({
            'Tipo': 'Baseline',
            'Nome': name,
            'Recompensa Média': result['mean_reward'],
            'Desvio Padrão': result['std_reward'],
            'Tarefas Completadas': result.get('mean_tasks_completed', 0),
            'Tarefas Descartadas': result.get('mean_tasks_discarded', 0),
            'Deadline Cumprido': result.get('mean_tasks_deadline_met', 0),
            'Custo Total': result.get('mean_total_cost', 0),
            'Energia Usada': result.get('mean_total_energy_used', 0),
        })

    # Adiciona resultados dos agentes RL ao resumo
    for exp_name, exp_configs in all_results['experiments'].items():
        for config_name, config_results in exp_configs.items():
            if config_results:
                rewards = [r['mean_reward'] for r in config_results]
                summary_rows.append({
                    'Tipo': 'RL',
                    'Nome': config_name,
                    'Recompensa Média': np.mean(rewards),
                    'Desvio Padrão': np.std(rewards),
                    'Tarefas Completadas': np.mean(
                        [r.get('mean_tasks_completed', 0) for r in config_results]),
                    'Tarefas Descartadas': np.mean(
                        [r.get('mean_tasks_discarded', 0) for r in config_results]),
                    'Deadline Cumprido': np.mean(
                        [r.get('mean_tasks_deadline_met', 0) for r in config_results]),
                    'Custo Total': np.mean(
                        [r.get('mean_total_cost', 0) for r in config_results]),
                    'Energia Usada': np.mean(
                        [r.get('mean_total_energy_used', 0) for r in config_results]),
                })

    # Salva resumo em CSV
    df_summary = pd.DataFrame(summary_rows)
    summary_file = os.path.join(base_dir, 'summary.csv')
    df_summary.to_csv(summary_file, index=False)
    logger.info(f"Resumo salvo em: {summary_file}")
    logger.info(f"\n{df_summary.to_string(index=False)}")

    return all_results
