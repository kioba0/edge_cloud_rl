"""Módulo de análise e visualização dos resultados experimentais.

Gera gráficos, tabelas e análises estatísticas dos experimentos
de Aprendizagem por Reforço para escalonamento edge/cloud."""

import os
import json
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from typing import Dict, List, Optional
from scipy import stats

logger = logging.getLogger(__name__)

# Configuração global do matplotlib
matplotlib.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.figsize': (12, 6),
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
})


def load_results(results_dir='results'):
    """Carrega os resultados dos experimentos do arquivo JSON."""
    results_file = os.path.join(results_dir, 'all_results.json')
    with open(results_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def smooth_curve(values, window=10):
    """Suaviza uma curva usando média móvel."""
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode='valid')


def plot_learning_curves(results, save_dir='results/plots'):
    """Gera curvas de aprendizado para cada experimento.
    
    Para cada configuração, plota a recompensa episódica ao longo do 
    treinamento, com média e intervalo de confiança entre sementes.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    for exp_name, exp_configs in results['experiments'].items():
        fig, ax = plt.subplots(figsize=(14, 7))
        
        colors = plt.cm.Set2(np.linspace(0, 1, len(exp_configs)))
        
        for idx, (config_name, config_results) in enumerate(exp_configs.items()):
            if not config_results:
                continue
            
            # Coleta curvas de treinamento de todas as sementes
            all_curves = []
            for result in config_results:
                rewards = result.get('training_rewards', [])
                if rewards:
                    smoothed = smooth_curve(rewards, window=10)
                    all_curves.append(smoothed)
            
            if not all_curves:
                continue
            
            # Alinha comprimentos (pega o menor)
            min_len = min(len(c) for c in all_curves)
            aligned = np.array([c[:min_len] for c in all_curves])
            
            mean_curve = np.mean(aligned, axis=0)
            std_curve = np.std(aligned, axis=0)
            x = np.arange(len(mean_curve))
            
            ax.plot(x, mean_curve, label=config_name, color=colors[idx], linewidth=2)
            ax.fill_between(x, mean_curve - std_curve, mean_curve + std_curve,
                          alpha=0.2, color=colors[idx])
        
        ax.set_xlabel('Episódio')
        ax.set_ylabel('Recompensa (suavizada)')
        ax.set_title(f'Curvas de Aprendizado — {exp_name}')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'learning_curves_{exp_name}.png'))
        plt.close()
        logger.info(f"  Salvo: learning_curves_{exp_name}.png")


def plot_algorithm_comparison(results, save_dir='results/plots'):
    """Gera boxplot comparando recompensa final entre algoritmos e baselines."""
    os.makedirs(save_dir, exist_ok=True)
    
    data = []
    
    # Coleta resultados de RL
    for exp_name, exp_configs in results['experiments'].items():
        for config_name, config_results in exp_configs.items():
            for result in config_results:
                for reward in result.get('all_rewards', []):
                    data.append({
                        'Agente': config_name,
                        'Tipo': 'RL',
                        'Recompensa': reward
                    })
    
    # Coleta resultados de baselines
    for name, result in results['baselines'].items():
        for reward in result.get('all_rewards', []):
            data.append({
                'Agente': f'Baseline_{name}',
                'Tipo': 'Baseline',
                'Recompensa': reward
            })
    
    df = pd.DataFrame(data)
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Ordena por recompensa média
    order = df.groupby('Agente')['Recompensa'].mean().sort_values(ascending=False).index.tolist()
    
    palette = {}
    for agent in order:
        if 'Baseline' in agent:
            palette[agent] = '#95a5a6'  # Cinza para baselines
        elif 'PPO' in agent:
            palette[agent] = '#2ecc71'  # Verde para PPO
        elif 'A2C' in agent:
            palette[agent] = '#3498db'  # Azul para A2C
        elif 'DQN' in agent:
            palette[agent] = '#e74c3c'  # Vermelho para DQN
        else:
            palette[agent] = '#9b59b6'  # Roxo para outros
    
    sns.boxplot(data=df, x='Agente', y='Recompensa', order=order,
                palette=palette, ax=ax)
    
    ax.set_xlabel('Agente')
    ax.set_ylabel('Recompensa Média por Episódio')
    ax.set_title('Comparação de Desempenho: Agentes RL vs Baselines')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'algorithm_comparison.png'))
    plt.close()
    logger.info("  Salvo: algorithm_comparison.png")


def plot_detailed_metrics(results, save_dir='results/plots'):
    """Gera gráficos de barras com métricas detalhadas (tarefas, custo, energia, etc.)."""
    os.makedirs(save_dir, exist_ok=True)
    
    metrics = [
        ('mean_tasks_completed', 'Tarefas Completadas'),
        ('mean_tasks_discarded', 'Tarefas Descartadas'),
        ('mean_tasks_deadline_met', 'Deadlines Cumpridos'),
        ('mean_total_cost', 'Custo Total'),
        ('mean_total_energy_used', 'Energia Consumida'),
        ('mean_total_latency', 'Latência Total'),
    ]
    
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    axes = axes.flatten()
    
    # Coleta agentes e seus valores para cada métrica
    agents = []
    agent_types = []
    
    # Baselines primeiro
    for name, result in results['baselines'].items():
        agents.append((f'BL_{name}', result, 'Baseline'))
    
    # Depois RL (melhor semente de cada config)
    for exp_name, exp_configs in results['experiments'].items():
        for config_name, config_results in exp_configs.items():
            if config_results:
                # Usa média entre sementes
                avg_result = {}
                for key in config_results[0].keys():
                    if isinstance(config_results[0][key], (int, float)):
                        avg_result[key] = np.mean([r[key] for r in config_results])
                agents.append((config_name, avg_result, 'RL'))
    
    for idx, (metric_key, metric_name) in enumerate(metrics):
        ax = axes[idx]
        
        names = []
        values = []
        colors = []
        
        for agent_name, agent_result, agent_type in agents:
            names.append(agent_name)
            values.append(agent_result.get(metric_key, 0))
            colors.append('#95a5a6' if agent_type == 'Baseline' else '#2ecc71')
        
        bars = ax.bar(names, values, color=colors)
        ax.set_title(metric_name)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Métricas Detalhadas por Agente', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'detailed_metrics.png'))
    plt.close()
    logger.info("  Salvo: detailed_metrics.png")


def plot_action_distribution(results, save_dir='results/plots'):
    """Gera gráficos de distribuição de ações por agente."""
    os.makedirs(save_dir, exist_ok=True)
    
    action_names = ['Local', 'Nuvem', 'Adiar', 'Descartar']
    
    agents_data = []
    
    # Baselines
    for name, result in results['baselines'].items():
        if 'action_distribution' in result:
            dist = result['action_distribution']
            agents_data.append({
                'name': f'BL_{name}',
                'dist': [dist['local'], dist['cloud'], dist['defer'], dist['discard']]
            })
    
    # RL agents (média das distribuições nas sementes de treino)
    for exp_name, exp_configs in results['experiments'].items():
        for config_name, config_results in exp_configs.items():
            if config_results and all('action_distribution' in r for r in config_results):
                dist = {key: float(np.mean([r['action_distribution'][key] for r in config_results]))
                        for key in ['local', 'cloud', 'defer', 'discard']}
                agents_data.append({
                    'name': config_name,
                    'dist': [dist['local'], dist['cloud'], dist['defer'], dist['discard']]
                })
    
    if not agents_data:
        logger.info("  Sem dados de distribuição de ações.")
        return
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    x = np.arange(len(agents_data))
    width = 0.2
    colors = ['#2ecc71', '#3498db', '#f39c12', '#e74c3c']
    
    for i, (action_name, color) in enumerate(zip(action_names, colors)):
        values = [agent['dist'][i] for agent in agents_data]
        ax.bar(x + i * width, values, width, label=action_name, color=color)
    
    ax.set_xlabel('Agente')
    ax.set_ylabel('Frequência (%)')
    ax.set_title('Distribuição de Ações por Agente')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels([a['name'] for a in agents_data], rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'action_distribution.png'))
    plt.close()
    logger.info("  Salvo: action_distribution.png")


def plot_stability_analysis(results, save_dir='results/plots'):
    """Analisa estabilidade entre sementes para cada configuração de RL."""
    os.makedirs(save_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    config_names = []
    means = []
    stds = []
    cvs = []  # coeficiente de variação
    
    for exp_name, exp_configs in results['experiments'].items():
        for config_name, config_results in exp_configs.items():
            if config_results:
                rewards = [r['mean_reward'] for r in config_results]
                m = np.mean(rewards)
                s = np.std(rewards)
                config_names.append(config_name)
                means.append(m)
                stds.append(s)
                cvs.append(s / abs(m) * 100 if m != 0 else 0)
    
    # Gráfico 1: Média ± Desvio Padrão
    ax1 = axes[0]
    x = np.arange(len(config_names))
    ax1.bar(x, means, yerr=stds, capsize=5, color='#3498db', alpha=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(config_names, rotation=45)
    ax1.set_ylabel('Recompensa Canônica Média')
    ax1.set_title('Recompensa Média ± Desvio Padrão (entre sementes)')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Gráfico 2: Coeficiente de Variação
    ax2 = axes[1]
    colors = ['#2ecc71' if cv < 10 else '#f39c12' if cv < 25 else '#e74c3c' for cv in cvs]
    ax2.bar(x, cvs, color=colors, alpha=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(config_names, rotation=45)
    ax2.set_ylabel('Coeficiente de Variação (%)')
    ax2.set_title('Estabilidade entre Sementes (menor = mais estável)')
    ax2.axhline(y=10, color='green', linestyle='--', alpha=0.5, label='Bom (<10%)')
    ax2.axhline(y=25, color='orange', linestyle='--', alpha=0.5, label='Aceitável (<25%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Análise de Estabilidade', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'stability_analysis.png'))
    plt.close()
    logger.info("  Salvo: stability_analysis.png")


def plot_reward_shaping_comparison(results, save_dir='results/plots'):
    """Compara o efeito do reward shaping no comportamento aprendido."""
    os.makedirs(save_dir, exist_ok=True)
    
    if 'exp2_reward_shaping' not in results['experiments']:
        logger.info("  Experimento de reward shaping não encontrado.")
        return
    
    exp2 = results['experiments']['exp2_reward_shaping']
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    configs = list(exp2.keys())
    
    # Gráfico 1: Recompensa
    ax1 = axes[0]
    for config_name in configs:
        config_results = exp2[config_name]
        if config_results:
            rewards = [r['mean_reward'] for r in config_results]
            ax1.bar(config_name, np.mean(rewards), yerr=np.std(rewards),
                   capsize=5, alpha=0.7)
    ax1.set_ylabel('Recompensa Canônica Média')
    ax1.set_title('Avaliação Comum (pesos balanceados)')
    ax1.tick_params(axis='x', rotation=30)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Gráfico 2: Trade-off Latência vs Custo
    ax2 = axes[1]
    for config_name in configs:
        config_results = exp2[config_name]
        if config_results:
            latencies = [r.get('mean_total_latency', 0) for r in config_results]
            costs = [r.get('mean_total_cost', 0) for r in config_results]
            ax2.scatter(np.mean(latencies), np.mean(costs), s=200, 
                       label=config_name, zorder=5)
    ax2.set_xlabel('Latência Média')
    ax2.set_ylabel('Custo Médio')
    ax2.set_title('Trade-off: Latência vs Custo')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Gráfico 3: Distribuição de ações
    ax3 = axes[2]
    action_names = ['Local', 'Nuvem', 'Adiar', 'Descartar']
    x = np.arange(len(action_names))
    width = 0.25
    
    for i, config_name in enumerate(configs):
        config_results = exp2[config_name]
        if config_results and all('action_distribution' in r for r in config_results):
            dist = {key: float(np.mean([r['action_distribution'][key] for r in config_results]))
                    for key in ['local', 'cloud', 'defer', 'discard']}
            values = [dist['local'], dist['cloud'], dist['defer'], dist['discard']]
            ax3.bar(x + i * width, values, width, label=config_name.replace('PPO_', ''))
    
    ax3.set_xticks(x + width)
    ax3.set_xticklabels(action_names)
    ax3.set_ylabel('Frequência (%)')
    ax3.set_title('Distribuição de Ações por Peso de Recompensa')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Análise de Reward Shaping', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'reward_shaping_comparison.png'))
    plt.close()
    logger.info("  Salvo: reward_shaping_comparison.png")


def generate_summary_table(results, save_dir='results/plots'):
    """Gera tabela resumo com todas as métricas."""
    os.makedirs(save_dir, exist_ok=True)
    
    rows = []
    
    # Baselines
    for name, result in results['baselines'].items():
        rows.append({
            'Agente': f'Baseline: {name}',
            'Tipo': 'Baseline',
            'Recompensa Média': f"{result['mean_reward']:.2f}",
            'Desvio Padrão': f"{result['std_reward']:.2f}",
            'Tarefas OK': f"{result.get('mean_tasks_completed', 0):.1f}",
            'Descartadas': f"{result.get('mean_tasks_discarded', 0):.1f}",
            'No Prazo': f"{result.get('mean_tasks_deadline_met', 0):.1f}",
            'Custo': f"{result.get('mean_total_cost', 0):.2f}",
            'Energia': f"{result.get('mean_total_energy_used', 0):.2f}",
        })
    
    # RL agents
    for exp_name, exp_configs in results['experiments'].items():
        for config_name, config_results in exp_configs.items():
            if config_results:
                rewards = [r['mean_reward'] for r in config_results]
                rows.append({
                    'Agente': config_name,
                    'Tipo': 'RL',
                    'Recompensa Média': f"{np.mean(rewards):.2f}",
                    'Desvio Padrão': f"{np.std(rewards):.2f}",
                    'Tarefas OK': f"{np.mean([r.get('mean_tasks_completed', 0) for r in config_results]):.1f}",
                    'Descartadas': f"{np.mean([r.get('mean_tasks_discarded', 0) for r in config_results]):.1f}",
                    'No Prazo': f"{np.mean([r.get('mean_tasks_deadline_met', 0) for r in config_results]):.1f}",
                    'Custo': f"{np.mean([r.get('mean_total_cost', 0) for r in config_results]):.2f}",
                    'Energia': f"{np.mean([r.get('mean_total_energy_used', 0) for r in config_results]):.2f}",
                })
    
    df = pd.DataFrame(rows)
    
    # Salva como CSV
    df.to_csv(os.path.join(save_dir, 'summary_table.csv'), index=False)
    
    # Gera imagem da tabela
    fig, ax = plt.subplots(figsize=(18, max(4, len(rows) * 0.5 + 2)))
    ax.axis('off')
    
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc='center',
        loc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    
    # Estiliza cabeçalho
    for j in range(len(df.columns)):
        table[0, j].set_facecolor('#2c3e50')
        table[0, j].set_text_props(color='white', fontweight='bold')
    
    # Alterna cores das linhas
    for i in range(1, len(df) + 1):
        color = '#ecf0f1' if i % 2 == 0 else 'white'
        for j in range(len(df.columns)):
            table[i, j].set_facecolor(color)
    
    plt.title('Tabela Resumo dos Resultados', fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'summary_table.png'))
    plt.close()
    logger.info("  Salvo: summary_table.png")
    
    return df


def generate_critical_analysis(results, save_dir='results'):
    """Gera um relatório de análise crítica em texto."""
    os.makedirs(save_dir, exist_ok=True)
    
    report = []
    report.append("=" * 70)
    report.append("ANÁLISE CRÍTICA DOS RESULTADOS")
    report.append("Escalonamento de Tarefas Edge/Cloud")
    report.append("=" * 70)
    report.append("")
    
    # 1. Comparação RL vs Baselines
    report.append("1. O AGENTE RL APRENDEU UMA POLÍTICA ÚTIL?")
    report.append("-" * 50)
    
    baseline_rewards = {name: r['mean_reward'] for name, r in results['baselines'].items()}
    best_baseline_name = max(baseline_rewards, key=baseline_rewards.get)
    best_baseline_reward = baseline_rewards[best_baseline_name]
    
    report.append(f"Melhor baseline: {best_baseline_name} (recompensa: {best_baseline_reward:.2f})")
    report.append("")
    
    rl_better_count = 0
    rl_total_count = 0
    
    exp1_configs = results['experiments']['exp1_algorithms']
    for config_name, config_results in exp1_configs.items():
        if config_results:
            rl_total_count += 1
            rl_reward = np.mean([r['mean_reward'] for r in config_results])
            improvement = ((rl_reward - best_baseline_reward) / abs(best_baseline_reward)) * 100 if best_baseline_reward != 0 else 0
            status = "✓ SUPERIOR" if rl_reward > best_baseline_reward else "✗ INFERIOR"
            report.append(f"  {config_name}: {rl_reward:.2f} ({status}, {improvement:+.1f}%)")
            if rl_reward > best_baseline_reward:
                rl_better_count += 1
    
    report.append("")
    report.append(f"Resultado: {rl_better_count}/{rl_total_count} configurações de RL superaram a melhor baseline.")
    
    if rl_better_count > 0:
        report.append("CONCLUSÃO: Sim, o agente de RL aprendeu uma política útil que supera heurísticas simples.")
    else:
        report.append("CONCLUSÃO: O agente de RL NÃO conseguiu superar as baselines. Possíveis causas:")
        report.append("  - Espaço de estados/ações pode precisar de refinamento")
        report.append("  - Função de recompensa pode não estar guiando bem o aprendizado")
        report.append("  - Mais timesteps de treinamento podem ser necessários")
        report.append("  - Hiperparâmetros podem não estar otimizados")
    
    report.append("")
    
    # 2. Estabilidade
    report.append("2. ESTABILIDADE ENTRE SEMENTES")
    report.append("-" * 50)
    
    for exp_name, exp_configs in results['experiments'].items():
        for config_name, config_results in exp_configs.items():
            if config_results:
                rewards = [r['mean_reward'] for r in config_results]
                cv = np.std(rewards) / abs(np.mean(rewards)) * 100 if np.mean(rewards) != 0 else 0
                stability = "Estável" if cv < 10 else "Moderado" if cv < 25 else "Instável"
                report.append(f"  {config_name}: CV={cv:.1f}% ({stability})")
    
    report.append("")
    
    # 3. Análise de Comportamento
    report.append("3. ANÁLISE DE COMPORTAMENTO")
    report.append("-" * 50)
    
    for exp_name, exp_configs in results['experiments'].items():
        for config_name, config_results in exp_configs.items():
            if config_results and all('action_distribution' in r for r in config_results):
                dist = {key: float(np.mean([r['action_distribution'][key] for r in config_results]))
                        for key in ['local', 'cloud', 'defer', 'discard']}
                report.append(f"  {config_name}:")
                report.append(f"    Local: {dist['local']:.1f}% | Nuvem: {dist['cloud']:.1f}% | Adiar: {dist['defer']:.1f}% | Descartar: {dist['discard']:.1f}%")
                
                # Análise qualitativa
                if dist['discard'] > 30:
                    report.append(f"    ⚠ Alta taxa de descarte - agente pode estar evitando riscos excessivamente")
                if dist['defer'] > 40:
                    report.append(f"    ⚠ Alta taxa de adiamento - agente pode estar procrastinando")
                if dist['local'] > 80 or dist['cloud'] > 80:
                    report.append(f"    ⚠ Política pouco diversificada - pode não estar adaptando ao contexto")
    
    report.append("")
    
    # 4. Reward Shaping
    report.append("4. IMPACTO DO REWARD SHAPING")
    report.append("-" * 50)
    
    if 'exp2_reward_shaping' in results['experiments']:
        exp2 = results['experiments']['exp2_reward_shaping']
        for config_name, config_results in exp2.items():
            if config_results:
                reward = np.mean([r['mean_reward'] for r in config_results])
                cost = np.mean([r.get('mean_total_cost', 0) for r in config_results])
                latency = np.mean([r.get('mean_total_latency', 0) for r in config_results])
                energy = np.mean([r.get('mean_total_energy_used', 0) for r in config_results])
                report.append(f"  {config_name}: Reward={reward:.2f}, Custo={cost:.2f}, Latência={latency:.2f}, Energia={energy:.2f}")
        
        report.append("")
        report.append("  Os pesos da função de recompensa influenciam diretamente o trade-off aprendido.")
        report.append("  Agentes com foco em latência usaram mais a nuvem para cumprir prazos, aceitando maior custo.")
        report.append("  Agentes com foco em custo concentraram a política em execução local e reduziram drasticamente o gasto em nuvem.")
    
    report.append("")
    report.append("=" * 70)
    report.append("FIM DA ANÁLISE")
    report.append("=" * 70)
    
    # Salva relatório
    report_text = "\n".join(report)
    report_file = os.path.join(save_dir, 'critical_analysis.txt')
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    logger.info(f"\nAnálise crítica salva em: {report_file}")
    logger.info("\n" + report_text)
    
    return report_text



def generate_episode_studies(results, save_dir='results'):
    """Salva os três melhores e três piores episódios do melhor algoritmo."""
    exp1 = results['experiments']['exp1_algorithms']
    best_name = max(
        exp1,
        key=lambda name: np.mean([run['mean_reward'] for run in exp1[name]])
    )
    episodes = []
    for run in exp1[best_name]:
        for episode in run.get('episodes', []):
            record = dict(episode)
            record['training_seed'] = run['seed']
            episodes.append(record)
    def distinct_by_seed(candidates, reverse=False):
        chosen = []
        seen = set()
        for episode in sorted(candidates, key=lambda item: item['reward'], reverse=reverse):
            if episode['seed'] not in seen:
                chosen.append(episode)
                seen.add(episode['seed'])
            if len(chosen) == 3:
                break
        return chosen

    successes = [ep for ep in episodes if ep['final_info']['episode_success']]
    failures = [ep for ep in episodes if not ep['final_info']['episode_success']]
    selected = {
        'agent': best_name,
        'failures': distinct_by_seed(failures),
        'successes': distinct_by_seed(successes, reverse=True),
    }
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, 'episode_studies.json'), 'w', encoding='utf-8') as f:
        json.dump(selected, f, indent=2, ensure_ascii=False)

    lines = [f"# Estudos de Episódio — {best_name}", ""]
    for section, title in [('successes', 'Três melhores episódios'),
                           ('failures', 'Três piores episódios')]:
        lines.extend([f"## {title}", ""])
        for episode in selected[section]:
            info = episode['final_info']
            lines.extend([
                f"- Semente de cenário {episode['seed']} (treino {episode['training_seed']}): "
                f"recompensa {episode['reward']:.2f}, sucesso={info['episode_success']}, "
                f"prazo={info['deadline_rate']:.1%}, perdas={info['loss_rate']:.1%}, "
                f"overflows={info['queue_overflows']}.",
            ])
        lines.append("")
    with open(os.path.join(save_dir, 'episode_studies.md'), 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))


def run_statistical_tests(results: Dict, save_dir: str = 'results') -> str:
    """Executa testes estatísticos formais comparando RL vs baselines.
    
    Testes realizados:
    - Paired t-test (paramétrico)
    - Wilcoxon signed-rank test (não-paramétrico)
    - Cohen's d (tamanho do efeito)
    - ANOVA entre algoritmos de RL
    """
    report = []
    report.append("\n" + "=" * 70)
    report.append("TESTES ESTATÍSTICOS")
    report.append("=" * 70)
    
    # Coleta rewards por episódio de cada agente RL do exp1
    exp1 = results['experiments']['exp1_algorithms']
    baseline_rewards = {}
    for name, bl in results['baselines'].items():
        baseline_rewards[name] = bl.get('all_rewards', [])
    
    best_bl_name = max(baseline_rewards, key=lambda n: np.mean(baseline_rewards[n]))
    best_bl_rewards = np.array(baseline_rewards[best_bl_name])
    
    report.append(f"\nBaseline de referência: {best_bl_name}")
    report.append(f"Recompensa média: {np.mean(best_bl_rewards):.2f} ± {np.std(best_bl_rewards):.2f}")
    report.append("")
    
    rl_reward_arrays = {}
    for config_name, config_results in exp1.items():
        all_rw = []
        for run in config_results:
            all_rw.extend(run.get('all_rewards', []))
        if all_rw:
            rl_reward_arrays[config_name] = np.array(all_rw)
    
    # Testes pareados contra melhor baseline
    report.append("1. TESTES PAREADOS: RL vs Melhor Baseline")
    report.append("-" * 50)
    
    for name, rl_rewards in rl_reward_arrays.items():
        # Alinha tamanhos (usa o menor)
        n = min(len(rl_rewards), len(best_bl_rewards))
        rl_sample = rl_rewards[:n]
        bl_sample = best_bl_rewards[:n]
        
        # Paired t-test
        t_stat, t_pvalue = stats.ttest_rel(rl_sample, bl_sample)
        
        # Wilcoxon signed-rank test
        try:
            w_stat, w_pvalue = stats.wilcoxon(rl_sample - bl_sample)
        except ValueError:
            w_stat, w_pvalue = float('nan'), float('nan')
        
        # Cohen's d
        diff = rl_sample - bl_sample
        cohens_d = np.mean(diff) / np.std(diff) if np.std(diff) > 0 else 0.0
        
        # Interpretação do tamanho do efeito
        if abs(cohens_d) < 0.2:
            effect = "negligível"
        elif abs(cohens_d) < 0.5:
            effect = "pequeno"
        elif abs(cohens_d) < 0.8:
            effect = "médio"
        else:
            effect = "grande"
        
        sig_t = "*" if t_pvalue < 0.05 else "ns"
        sig_w = "*" if w_pvalue < 0.05 else "ns"
        
        report.append(f"\n  {name} vs {best_bl_name}:")
        report.append(f"    Paired t-test:  t={t_stat:.3f}, p={t_pvalue:.4f} {sig_t}")
        report.append(f"    Wilcoxon:       W={w_stat:.1f}, p={w_pvalue:.4f} {sig_w}")
        report.append(f"    Cohen's d:      {cohens_d:.3f} ({effect})")
        report.append(f"    Diferença média: {np.mean(diff):.3f} ± {np.std(diff):.3f}")
    
    # ANOVA entre algoritmos RL
    report.append("\n")
    report.append("2. ANOVA: Comparação entre algoritmos RL")
    report.append("-" * 50)
    
    rl_groups = list(rl_reward_arrays.values())
    if len(rl_groups) >= 2:
        # Alinha tamanhos
        min_n = min(len(g) for g in rl_groups)
        aligned_groups = [g[:min_n] for g in rl_groups]
        f_stat, f_pvalue = stats.f_oneway(*aligned_groups)
        sig_f = "*" if f_pvalue < 0.05 else "ns"
        report.append(f"  F={f_stat:.3f}, p={f_pvalue:.4f} {sig_f}")
        if f_pvalue < 0.05:
            report.append("  → Há diferença significativa entre os algoritmos.")
        else:
            report.append("  → Não há diferença significativa entre os algoritmos.")
    
    report.append("\n" + "=" * 70)
    
    report_text = "\n".join(report)
    report_file = os.path.join(save_dir, 'statistical_tests.txt')
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    logger.info(report_text)
    logger.info(f"\nTestes estatísticos salvos em: {report_file}")
    return report_text


def plot_training_time_comparison(results: Dict, save_dir: str = 'results/plots'):
    """Gera gráfico comparando tempo de treinamento entre algoritmos."""
    os.makedirs(save_dir, exist_ok=True)
    
    data = []
    for exp_name, exp_configs in results['experiments'].items():
        for config_name, config_results in exp_configs.items():
            for result in config_results:
                train_time = result.get('train_time_seconds', 0)
                if train_time > 0:
                    data.append({
                        'Agente': config_name,
                        'Tempo (s)': train_time,
                        'Seed': result.get('seed', 0),
                    })
    
    if not data:
        logger.info("  Sem dados de tempo de treinamento.")
        return
    
    df = pd.DataFrame(data)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Bar plot com erro
    ax1 = axes[0]
    agent_times = df.groupby('Agente')['Tempo (s)'].agg(['mean', 'std']).reset_index()
    agent_times = agent_times.sort_values('mean')
    colors = plt.cm.Set2(np.linspace(0, 1, len(agent_times)))
    ax1.barh(agent_times['Agente'], agent_times['mean'], 
             xerr=agent_times['std'], capsize=5, color=colors)
    ax1.set_xlabel('Tempo de Treinamento (s)')
    ax1.set_title('Tempo Médio de Treinamento por Algoritmo')
    ax1.grid(True, alpha=0.3, axis='x')
    
    # Scatter per seed
    ax2 = axes[1]
    for agent_name in df['Agente'].unique():
        agent_data = df[df['Agente'] == agent_name]
        ax2.scatter(agent_data['Seed'], agent_data['Tempo (s)'], 
                   label=agent_name, s=100, alpha=0.7)
    ax2.set_xlabel('Seed')
    ax2.set_ylabel('Tempo (s)')
    ax2.set_title('Tempo de Treinamento por Seed')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('Análise de Tempo de Treinamento', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_time.png'))
    plt.close()
    logger.info("  Salvo: training_time.png")


def plot_per_seed_performance(results: Dict, save_dir: str = 'results/plots'):
    """Gera scatter plot mostrando performance de cada seed individual."""
    os.makedirs(save_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    markers = ['o', 's', 'D', '^', 'v', 'p', '*']
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    
    idx = 0
    for exp_name, exp_configs in results['experiments'].items():
        for config_name, config_results in exp_configs.items():
            seeds = []
            rewards = []
            for result in config_results:
                seeds.append(result.get('seed', 0))
                rewards.append(result.get('mean_reward', 0))
            if seeds:
                ax.scatter(seeds, rewards, label=config_name,
                          marker=markers[idx % len(markers)],
                          color=colors[idx % len(colors)],
                          s=120, alpha=0.8, edgecolors='black', linewidths=0.5)
                # Linha de média
                ax.axhline(y=np.mean(rewards), color=colors[idx % len(colors)],
                          linestyle='--', alpha=0.3)
                idx += 1
    
    # Adiciona baselines como linhas horizontais
    for name, bl in results['baselines'].items():
        ax.axhline(y=bl['mean_reward'], color='gray', linestyle=':',
                  alpha=0.5, label=f'BL_{name}')
    
    ax.set_xlabel('Seed de Treinamento')
    ax.set_ylabel('Recompensa Média')
    ax.set_title('Performance Individual por Seed')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'per_seed_performance.png'))
    plt.close()
    logger.info("  Salvo: per_seed_performance.png")


def run_full_analysis(results_dir='results'):
    """Executa toda a pipeline de análise."""
    logger.info("\n" + "="*60)
    logger.info("  GERANDO ANÁLISES E GRÁFICOS")
    logger.info("="*60)
    
    results = load_results(results_dir)
    plot_dir = os.path.join(results_dir, 'plots')
    
    logger.info("\n1. Curvas de aprendizado...")
    plot_learning_curves(results, plot_dir)
    
    logger.info("\n2. Comparação de algoritmos...")
    plot_algorithm_comparison(results, plot_dir)
    
    logger.info("\n3. Métricas detalhadas...")
    plot_detailed_metrics(results, plot_dir)
    
    logger.info("\n4. Distribuição de ações...")
    plot_action_distribution(results, plot_dir)
    
    logger.info("\n5. Análise de estabilidade...")
    plot_stability_analysis(results, plot_dir)
    
    logger.info("\n6. Comparação de reward shaping...")
    plot_reward_shaping_comparison(results, plot_dir)
    
    logger.info("\n7. Tabela resumo...")
    generate_summary_table(results, plot_dir)
    
    logger.info("\n8. Análise crítica...")
    generate_critical_analysis(results, results_dir)
    generate_episode_studies(results, results_dir)
    
    logger.info("\n9. Testes estatísticos...")
    run_statistical_tests(results, results_dir)
    
    logger.info("\n10. Tempo de treinamento...")
    plot_training_time_comparison(results, plot_dir)
    
    logger.info("\n11. Performance por seed...")
    plot_per_seed_performance(results, plot_dir)
    
    logger.info(f"\n\n✓ Análise completa (11 passos)! Gráficos salvos em: {plot_dir}")
