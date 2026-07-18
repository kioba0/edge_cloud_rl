"""Script principal do projeto de Aprendizagem por Reforço.

Escalonamento de Tarefas em Edge/Cloud Computing.

Este script é o ponto de entrada unificado para:
- Treinar agentes de RL (PPO, A2C, DQN)
- Avaliar agentes contra baselines
- Gerar análises e gráficos
- Demonstrar o comportamento de um agente treinado

Uso:
    python main.py --all              # Executa pipeline completo
    python main.py --train            # Apenas treinamento
    python main.py --analyze          # Apenas análise (requer resultados)
    python main.py --render           # Demonstração visual
    python main.py --check            # Valida o ambiente
    python main.py --timesteps 50000  # Define timesteps de treinamento
"""

import argparse
import os
import sys
import time
import numpy as np
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger(__name__)


def check_environment():
    """Valida o ambiente Gymnasium customizado."""
    logger.info("\n" + "=" * 60)
    logger.info("  VALIDAÇÃO DO AMBIENTE")
    logger.info("=" * 60)
    
    from env.edge_cloud_env import EdgeCloudSchedulingEnv
    from gymnasium.utils.env_checker import check_env
    
    logger.info("\n1. Criando ambiente...")
    env = EdgeCloudSchedulingEnv()
    
    logger.info(f"   Observation space: {env.observation_space}")
    logger.info(f"   Action space: {env.action_space}")
    
    logger.info("\n2. Testando reset()...")
    obs, info = env.reset(seed=42)
    logger.info(f"   Observação: {obs}")
    logger.info(f"   Shape: {obs.shape}, dtype: {obs.dtype}")
    logger.info(f"   Info: {info}")
    
    logger.info("\n3. Testando step() com cada ação...")
    for action in range(4):
        action_names = ['Local', 'Nuvem', 'Adiar', 'Descartar']
        obs, reward, terminated, truncated, info = env.step(action)
        logger.info(f"   Ação {action} ({action_names[action]}): reward={reward:.3f}, "
              f"terminated={terminated}, truncated={truncated}")
    
    logger.info("\n4. Testando render()...")
    env_render = EdgeCloudSchedulingEnv(render_mode='ansi')
    env_render.reset(seed=42)
    env_render.step(0)
    output = env_render.render()
    if output:
        logger.info(output)
    
    logger.info("\n5. Executando check_env (validação do Gymnasium)...")
    try:
        env_check = EdgeCloudSchedulingEnv()
        check_env(env_check, warn=True)
        logger.info("   ✓ Ambiente passou em todas as verificações!")
    except Exception as e:
        logger.info(f"   ✗ Erro na validação: {e}")
        return False
    
    logger.info("\n6. Testando episódio completo...")
    env = EdgeCloudSchedulingEnv()
    obs, info = env.reset(seed=42)
    total_reward = 0
    steps = 0
    
    while True:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        if terminated or truncated:
            break
    
    logger.info(f"   Episódio completo em {steps} steps")
    logger.info(f"   Recompensa total: {total_reward:.2f}")
    logger.info(f"   Info final: {info}")
    
    env.close()
    logger.info("\n✓ Ambiente validado com sucesso!\n")
    return True


def render_demo(seed=None):
    """Compara baseline gulosa e melhor agente na mesma semente."""
    import json
    from agents.baselines import GreedyAgent
    from env.edge_cloud_env import EdgeCloudSchedulingEnv
    from stable_baselines3 import PPO, A2C, DQN

    if seed is None:
        seed = int(input("Semente escolhida para a demonstração: ").strip())

    descriptor_path = os.path.join('results', 'best_model.json')
    if not os.path.exists(descriptor_path):
        raise FileNotFoundError(
            "Execute o treinamento antes da demonstração: results/best_model.json ausente"
        )
    with open(descriptor_path, encoding='utf-8') as descriptor_file:
        descriptor = json.load(descriptor_file)

    classes = {'PPO': PPO, 'A2C': A2C, 'DQN': DQN}
    model = classes[descriptor['algorithm']].load(descriptor['path'])
    policies = [
        ('Baseline Greedy', GreedyAgent()),
        (f"{descriptor['algorithm']} treinado", model),
    ]
    action_names = ['LOCAL', 'NUVEM', 'ADIAR', 'DESCARTAR']

    logger.info(f"\nDemonstração na semente inédita {seed}")
    logger.info("=" * 72)
    for name, policy in policies:
        env = EdgeCloudSchedulingEnv(render_mode='ansi')
        if hasattr(policy, 'set_seed'):
            policy.set_seed(seed)
        obs, _ = env.reset(seed=seed)
        total_reward = 0.0
        trace = []
        done = False
        while not done:
            action, _ = policy.predict(obs, deterministic=True)
            if isinstance(action, np.ndarray):
                action = int(action.item())
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if len(trace) < 30:
                trace.append(action_names[int(action)])
            done = terminated or truncated

        logger.info(f"\n{name}: recompensa={total_reward:.2f}, sucesso={info['episode_success']}")
        logger.info(
            f"  prazo={info['deadline_rate']:.1%}, perdas={info['loss_rate']:.1%}, "
            f"custo={info['total_cost']:.2f}, energia={info['total_energy_used']:.2f}"
        )
        logger.info(f"  primeiras ações: {' -> '.join(trace)}")
        env.close()
def train_agents(timesteps=None):
    """Executa o treinamento de todos os agentes."""
    from experiments.run_experiments import run_all_experiments
    if timesteps is not None:
        logger.info(f"\n  Timesteps definidos para: {timesteps}")
    results = run_all_experiments(total_timesteps=timesteps)
    return results


def run_analysis():
    """Executa a análise dos resultados."""
    from analysis.analyze import run_full_analysis
    run_full_analysis()


def main():
    """Função principal com parsing de argumentos."""
    parser = argparse.ArgumentParser(
        description='Projeto de RL: Escalonamento de Tarefas Edge/Cloud',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos de uso:
  python main.py --all                    # Pipeline completo
  python main.py --all --timesteps 50000  # Pipeline com menos timesteps
  python main.py --check                  # Apenas validar ambiente
  python main.py --train                  # Apenas treinar
  python main.py --analyze                # Apenas analisar (precisa de resultados)
  python main.py --render                 # Demonstração visual
        """
    )
    
    parser.add_argument('--all', action='store_true',
                        help='Executa pipeline completo: validação + treino + análise')
    parser.add_argument('--check', action='store_true',
                        help='Valida o ambiente Gymnasium')
    parser.add_argument('--train', action='store_true',
                        help='Treina os agentes de RL')
    parser.add_argument('--analyze', action='store_true',
                        help='Gera análises e gráficos')
    parser.add_argument('--render', action='store_true',
                        help='Demonstra comportamento do agente')
    parser.add_argument('--seed', type=int, default=None,
                        help='Semente da demonstração; se omitida, solicita interativamente')
    parser.add_argument('--timesteps', type=int, default=None,
                        help='Número de timesteps de treinamento (padrão: 100000)')
    
    args = parser.parse_args()
    
    # Se nenhum argumento, mostra ajuda
    if not any([args.all, args.check, args.train, args.analyze, args.render]):
        parser.print_help()
        logger.info("\n⚠ Nenhuma ação especificada. Use --all para executar o pipeline completo.")
        return
    
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║   Aprendizagem por Reforço: Escalonamento Edge/Cloud       ║")
    print("║   Projeto de IA — Ambiente Gymnasium + Stable-Baselines3   ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    
    start_time = time.time()
    
    if args.all or args.check:
        success = check_environment()
        if not success and args.all:
            logger.info("\n✗ Ambiente não passou na validação. Abortando.")
            sys.exit(1)
    
    if args.all or args.train:
        train_agents(timesteps=args.timesteps)
    
    if args.all or args.analyze:
        run_analysis()
    
    if args.render:
        render_demo(seed=args.seed)
    
    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)
    
    logger.info(f"\n{'=' * 60}")
    logger.info(f"  Tempo total de execução: {minutes}m {seconds}s")
    logger.info(f"{'=' * 60}")


if __name__ == '__main__':
    main()
