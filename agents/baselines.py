"""Agentes baseline para comparação no ambiente Edge/Cloud."""

import numpy as np
from numpy.typing import NDArray
from typing import Any, Tuple


class RandomAgent:
    """Agente aleatório com gerador controlado por semente."""
    def __init__(self, action_space: Any = None, seed: int = 0) -> None:
        self.action_space = action_space
        self.set_seed(seed)

    def set_seed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def predict(self, observation: NDArray, deterministic: bool = False) -> Tuple[int, None]:
        return int(self.rng.integers(0, 4)), None


class FIFOLocalAgent:
    """Agente FIFO que sempre executa localmente (ação 0).
    Simula uma política 'primeiro a chegar, primeiro a ser servido' localmente."""
    def __init__(self, action_space: Any = None) -> None:
        pass
    
    def predict(self, observation: NDArray, deterministic: bool = False) -> Tuple[int, None]:
        return 0, None  # Sempre executa localmente


class AlwaysCloudAgent:
    """Agente que sempre envia para a nuvem (ação 1)."""
    def __init__(self, action_space: Any = None) -> None:
        pass
    
    def predict(self, observation: NDArray, deterministic: bool = False) -> Tuple[int, None]:
        return 1, None  # Sempre nuvem


class GreedyAgent:
    """Agente guloso baseado em heurísticas.
    
    Lógica:
    - Se energia > 0.3 e CPU load < 0.7: executa localmente (ação 0)
    - Se energia <= 0.3 ou CPU >= 0.7: envia para nuvem (ação 1) se custo da nuvem < 0.6
    - Se custo da nuvem >= 0.6 e tarefa não urgente (deadline > 0.5): adia (ação 2)
    - Caso contrário: descarta tarefas de baixa prioridade (< 0.3) (ação 3)
    - Default: nuvem
    
    Observation indices:
    0: task_size, 1: task_complexity, 2: task_deadline, 3: task_priority
    4: queue_length, 5: queue_avg_urgency, 6: local_cpu_load
    7: local_memory_usage, 8: energy_level, 9: cloud_latency
    10: cloud_cost_rate, 11: time_of_day
    """
    def __init__(self, action_space: Any = None) -> None:
        pass
    
    def predict(self, observation: NDArray, deterministic: bool = False) -> Tuple[int, None]:
        obs = observation
        energy = obs[8]
        cpu_load = obs[6]
        cloud_cost = obs[10]
        deadline = obs[2]
        priority = obs[3]
        
        # Se tem energia e CPU disponível, executa localmente
        if energy > 0.3 and cpu_load < 0.7:
            return 0, None
        
        # Se nuvem está barata, envia para nuvem
        if cloud_cost < 0.6:
            return 1, None
        
        # Se tarefa não é urgente, adia
        if deadline > 0.5:
            return 2, None
        
        # Se tarefa é de baixa prioridade, descarta
        if priority < 0.3:
            return 3, None
        
        # Default: nuvem
        return 1, None
