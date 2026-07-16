# Aprendizagem por Reforço: Escalonamento Edge/Cloud

Trabalho 4 — Grupo 3. Ambiente Gymnasium próprio no qual PPO, A2C e DQN aprendem a decidir entre processamento local, nuvem, adiamento e descarte.

## Resultado principal

Em cinco sementes de treinamento e 20 cenários inéditos, o DQN obteve recompensa canônica `12,73 ± 0,34`, 15,2% acima da melhor baseline (`FIFO_Local`: `11,05`). O experimento completo contém 25 treinos de 100.000 timesteps.

## Instalação

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Comandos validados

```bash
# Testes e contrato Gymnasium
pytest -q
python main.py --check

# Rodada final (25 modelos; cerca de 35 min na máquina usada)
python main.py --train

# Rodada curta para validar o pipeline
python main.py --train --timesteps 2000

# Gerar gráficos, tabelas e estudos de episódio
python main.py --analyze

# Semente solicitada interativamente
python main.py --render

# Semente informada por argumento
python main.py --render --seed 12345
```

## Modelagem

- Observação: 12 atributos normalizados da tarefa, fila, recursos e nuvem.
- Ações: local, nuvem, adiar e descartar.
- Episódio: até 200 passos; energia baixa pode terminar antecipadamente.
- Recompensa: prazo ponderado pela prioridade, custo, energia e penalidades por descarte, expiração, overflow e esgotamento.
- Workloads: uniforme, em rajadas e periódico.

## Protocolo

- Treino: sementes `0, 42, 123, 256, 999`.
- Avaliação comparativa não vista: sementes `10000` a `10019`.
- Holdout final independente: sementes `20000` a `20019`.
- Comparação: PPO × A2C × DQN sob pesos balanceados.
- Reward shaping: DQN balanceado × foco em latência × foco em custo.
- Baselines: Random, FIFO/Local, Always Cloud e Greedy.

## Artefatos

- `results/all_results.json`: resultados completos e episódios.
- `results/summary.csv`: resumo agregado.
- `results/plots/`: gráficos finais.
- `results/episode_studies.md`: três sucessos e três falhas.
- `results/holdout_validation.json`: validação final independente.
- `results/best_model.json`: modelo usado na demonstração.
- `relatorio/relatorio.pdf`: relatório final.
- `relatorio/slides_edge_cloud_rl.pptx`: apresentação.
- `relatorio/ficha_participacao_critica.pdf`: ficha para as apresentações dos colegas.

## Estrutura

```text
env/            ambiente Gymnasium
agents/         treinamento e baselines
experiments/    configurações e execução
analysis/       gráficos e análise crítica
tests/          testes automatizados
results/        modelos, métricas e gráficos
relatorio/      PDF e slides
main.py         CLI unificada
```

## Observação de reprodutibilidade

Resultados idênticos entre plataformas não são garantidos pelo PyTorch/SB3. As sementes, versões, configurações e cenários de avaliação foram fixados para permitir reprodução na mesma plataforma.
