# Roteiro da apresentação — até 20 minutos

1. **Capa (20s):** apresentar o problema e a ideia de política fundamentada em interação.
2. **Problema (1min):** explicar local, nuvem, adiamento e descarte.
3. **Por que RL (1min):** decisões sequenciais, incerteza e objetivos conflitantes.
4. **MDP (1min30s):** detalhar as 12 observações, quatro ações e término.
5. **Recompensa (1min30s):** explicar termos e por que prioridade entra em ganhos e perdas.
6. **Implementação (1min):** Gymnasium, determinismo, check_env e sete testes.
7. **Agentes (1min):** PPO, A2C, DQN e quatro baselines.
8. **Protocolo (1min30s):** cinco sementes, 25 modelos, avaliação comum e holdout independente.
9. **Curvas de treinamento (1min):** mostrar média e intervalo entre as cinco sementes.
10. **Resultado (1min30s):** DQN 12,73 ± 0,34; ganho de 15,2% sobre local.
11. **Estabilidade (45s):** CV de 2,7% e diferença entre variabilidade por episódio e por treino.
12. **Reward shaping (1min30s):** 71,6% dos prazos com foco em latência versus custo 0,075 com foco em custo.
13. **Comportamento (1min):** política concentrada, mas sensível aos pesos.
14. **Sucessos/falhas (1min):** três de cada, causas concretas e generalização imperfeita.
15. **Demonstração (3min):** solicitar semente e comparar Greedy × DQN.
16. **Conclusão (1min):** resultado, limitações e próximos passos.

## Perguntas de arguição

- **O estado é realmente Markov?** É uma aproximação: inclui recursos e condições atuais, mas agrega a fila; observabilidade parcial é uma limitação documentada.
- **Por que DQN?** As ações são discretas e DQN aprende valores de ação; foi comparado empiricamente com dois ator-crítico.
- **Por que gamma 0,99?** O horizonte é longo e decisões alteram energia/fila futura, então recompensas futuras precisam de peso relevante.
- **O agente só aprendeu “sempre local”?** Não: o DQN usa nuvem em 11,9% e melhora 15,2% sobre sempre local; ainda assim, a concentração é uma limitação real.
- **Como evitar comparação injusta no reward shaping?** Todas as políticas são reavaliadas nos mesmos cenários e sob a recompensa balanceada canônica.
- **Como provar generalização?** Treino, avaliação comparativa e holdout usam conjuntos disjuntos; a demonstração aceita qualquer semente informada na hora.
