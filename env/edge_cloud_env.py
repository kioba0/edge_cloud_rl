"""Ambiente Gymnasium para escalonamento de tarefas em Edge/Cloud."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from collections import deque
import logging
from typing import Optional, Dict, Any, Tuple

logger = logging.getLogger(__name__)

class EdgeCloudSchedulingEnv(gym.Env):
    """
    Ambiente Gymnasium para escalonamento de tarefas em um sistema Edge/Cloud.
    O agente deve decidir como processar as tarefas recebidas (localmente, nuvem, adiar, descartar)
    otimizando latência, custo e energia.
    """
    
    metadata = {"render_modes": ["human", "ansi"]}

    # Constantes do ambiente
    CPU_DECAY_RATE = 0.85
    MEMORY_DECAY_RATE = 0.90
    ENERGY_DEPLETION_THRESHOLD = 0.05
    MAX_DEFER_COUNT = 3
    DEADLINE_TICK_REDUCTION = 0.05
    DEFER_DEADLINE_PENALTY = 0.1

    def __init__(self, render_mode: Optional[str] = None, max_steps: int = 200, max_queue_size: int = 10, reward_weights: Optional[Dict[str, float]] = None) -> None:
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.max_queue_size = max_queue_size
        
        if reward_weights is None:
            self.reward_weights = {'latency': 0.4, 'cost': 0.3, 'energy': 0.3}
        else:
            self.reward_weights = reward_weights
            
        # Observation Space (12 features)
        # 0: task_size, 1: task_complexity, 2: task_deadline, 3: task_priority
        # 4: queue_length, 5: queue_avg_urgency, 6: local_cpu_load
        # 7: local_memory_usage, 8: energy_level, 9: cloud_latency
        # 10: cloud_cost_rate, 11: time_of_day
        self.observation_space = spaces.Box(low=0, high=1, shape=(12,), dtype=np.float32)
        
        # Action Space (4 actions)
        # 0: Executar localmente
        # 1: Enviar para nuvem
        # 2: Adiar
        # 3: Descartar
        self.action_space = spaces.Discrete(4)
        
        # Estado interno
        self.task_queue = deque()
        self.current_task = None
        self.local_cpu_load = 0.0
        self.local_memory_usage = 0.0
        self.energy_level = 1.0
        self.cloud_latency = 0.5
        self.cloud_cost_rate = 0.5
        self.time_of_day = 0.0
        self.current_step = 0
        
        # Métricas
        self.tasks_completed = 0
        self.tasks_discarded = 0
        self.tasks_deadline_met = 0
        self.total_cost = 0.0
        self.total_energy_used = 0.0
        self.total_latency = 0.0
        self.queue_overflows = 0
        self.tasks_arrived = 0
        self.tasks_expired = 0
        self.last_reward_components = self._empty_reward_components()

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reinicia o ambiente para o estado inicial."""
        super().reset(seed=seed)
        
        # Reinicia estado
        self.task_queue = deque()
        self.current_task = None
        self.local_cpu_load = 0.0
        self.local_memory_usage = 0.0
        self.energy_level = 1.0
        self.time_of_day = self.np_random.random()
        self.cloud_latency = 0.3 + 0.4 * self.np_random.random()
        self.cloud_cost_rate = 0.3 + 0.4 * self.np_random.random()
        self.current_step = 0
        
        # Reinicia métricas
        self.tasks_completed = 0
        self.tasks_discarded = 0
        self.tasks_deadline_met = 0
        self.total_cost = 0.0
        self.total_energy_used = 0.0
        self.total_latency = 0.0
        self.queue_overflows = 0
        self.tasks_arrived = 0
        self.tasks_expired = 0
        self.last_reward_components = self._empty_reward_components()
        
        # Padrão de workload do episódio (dinâmica variável entre episódios)
        self.workload_pattern = self.np_random.choice(['uniform', 'bursty', 'periodic'])
        
        # Fila inicial
        num_initial = self.np_random.integers(3, 6)
        for _ in range(num_initial):
            self.task_queue.append(self._generate_task())
        self.current_task = self.task_queue.popleft()

        return self._get_obs(), self._get_info()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Executa um timestep do ambiente com a ação dada."""
        if not self.action_space.contains(action):
            raise ValueError(f"Ação inválida: {action}")

        # Se não há current_task e fila vazia, gera
        if self.current_task is None and len(self.task_queue) == 0:
            self._generate_arriving_tasks()
            
        # Pega current_task da fila se necessário
        if self.current_task is None and len(self.task_queue) > 0:
            self.current_task = self.task_queue.popleft()
            
        components = self._empty_reward_components()
        
        if self.current_task is not None:
            task = self.current_task
            t_size = task['size']
            t_comp = task['complexity']
            t_dead = task['deadline']
            t_prio = task['priority']
            
            if action == 0: # Local
                proc_time = (t_size * t_comp) / (1 - self.local_cpu_load + 0.1)
                energy_cost = 0.02 * t_size * t_comp
                
                self.local_cpu_load = min(1.0, self.local_cpu_load + t_size * 0.3)
                self.local_memory_usage = min(1.0, self.local_memory_usage + t_comp * 0.2)
                self.energy_level = max(0.0, self.energy_level - energy_cost)
                
                self.total_energy_used += energy_cost
                self.total_latency += proc_time
                self.tasks_completed += 1
                
                if proc_time <= t_dead:
                    self.tasks_deadline_met += 1
                    r_lat = 0.5 + 0.5 * t_prio
                else:
                    r_lat = -(0.5 + t_prio) * min(1.0, proc_time - t_dead)
                    
                components['deadline'] = self.reward_weights['latency'] * r_lat
                components['energy'] = -self.reward_weights['energy'] * energy_cost * 10
                self.current_task = None
                
            elif action == 1: # Cloud
                lat = self.cloud_latency + t_size * 0.1
                cost = self.cloud_cost_rate * t_size * t_comp
                net_energy = 0.005
                
                self.energy_level = max(0.0, self.energy_level - net_energy)
                
                self.total_cost += cost
                self.total_energy_used += net_energy
                self.total_latency += lat
                self.tasks_completed += 1
                
                if lat <= t_dead:
                    self.tasks_deadline_met += 1
                    r_lat = 0.5 + 0.5 * t_prio
                else:
                    r_lat = -(0.5 + t_prio) * min(1.0, lat - t_dead)
                    
                components['deadline'] = self.reward_weights['latency'] * r_lat
                components['cost'] = -self.reward_weights['cost'] * cost * 5
                components['energy'] = -self.reward_weights['energy'] * net_energy * 10
                self.current_task = None
                
            elif action == 2: # Defer
                task['defer_count'] += 1
                task['deadline'] = max(0.0, task['deadline'] - self.DEFER_DEADLINE_PENALTY)
                
                if task['defer_count'] >= self.MAX_DEFER_COUNT:
                    components['discard'] = -(1.0 + task['priority'])
                    self.current_task = None
                    self.tasks_discarded += 1
                elif len(self.task_queue) >= self.max_queue_size:
                    components['overflow'] = -(2.0 + task['priority'])
                    self.current_task = None
                    self.tasks_discarded += 1
                    self.queue_overflows += 1
                else:
                    self.task_queue.append(task)
                    self.current_task = None
                    components['defer'] = -0.1
                    
            elif action == 3: # Discard
                penalty = -2.0 * t_prio - 0.5
                components['discard'] = penalty
                self.tasks_discarded += 1
                self.current_task = None
                
        # Atualização de estado global
        self.local_cpu_load *= self.CPU_DECAY_RATE
        self.local_memory_usage *= self.MEMORY_DECAY_RATE
        
        self.time_of_day = (self.time_of_day + 1/self.max_steps) % 1.0
        
        # Ruído aleatório para latência e custo da nuvem
        self.cloud_latency = np.clip(self.cloud_latency + self.np_random.normal(0, 0.05), 0, 1)
        
        # Custo da nuvem baseado no horário (pico no meio do dia)
        base_cost = 0.2 + 0.6 * np.sin(np.pi * self.time_of_day)
        self.cloud_cost_rate = np.clip(base_cost + self.np_random.normal(0, 0.05), 0, 1)
        
        # Reduz deadline de todas as tarefas na fila
        for t in self.task_queue:
            t['deadline'] = max(0.0, t['deadline'] - self.DEADLINE_TICK_REDUCTION)

        active_tasks = []
        for task in self.task_queue:
            if task['deadline'] <= 0.0:
                self.tasks_expired += 1
                components['expiration'] -= 1.0 + task['priority']
            else:
                active_tasks.append(task)
        self.task_queue = deque(active_tasks)
            
        # Gera novas tarefas
        overflow_count = self._generate_arriving_tasks()
        if overflow_count:
            components['overflow'] -= float(overflow_count)
        
        self.current_step += 1
        
        # Condições de término
        terminated = bool(self.energy_level <= self.ENERGY_DEPLETION_THRESHOLD)
        if terminated:
            components['energy_depletion'] = -5.0
            
        truncated = bool(self.current_step >= self.max_steps) and not terminated
        
        reward = float(sum(components.values()))
        self.last_reward_components = components
        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def _get_obs(self):
        """Retorna a observação atual como array numpy."""
        if self.current_task:
            t_size = self.current_task['size']
            t_comp = self.current_task['complexity']
            t_dead = self.current_task['deadline']
            t_prio = self.current_task['priority']
        else:
            t_size, t_comp, t_dead, t_prio = 0.0, 0.0, 0.0, 0.0
            
        q_len = min(1.0, len(self.task_queue) / self.max_queue_size)
        if len(self.task_queue) > 0:
            q_urg = np.mean([1.0 - t['deadline'] for t in self.task_queue])
        else:
            q_urg = 0.0
            
        obs = np.array([
            t_size,
            t_comp,
            t_dead,
            t_prio,
            q_len,
            q_urg,
            self.local_cpu_load,
            self.local_memory_usage,
            self.energy_level,
            self.cloud_latency,
            self.cloud_cost_rate,
            self.time_of_day
        ], dtype=np.float32)
        
        return np.clip(obs, 0.0, 1.0)

    def _get_info(self):
        """Retorna métricas de acompanhamento."""
        handled = self.tasks_completed + self.tasks_discarded + self.tasks_expired
        deadline_rate = self.tasks_deadline_met / self.tasks_completed if self.tasks_completed else 0.0
        loss_rate = (self.tasks_discarded + self.tasks_expired) / handled if handled else 0.0
        success = bool(self.energy_level > 0.05 and deadline_rate >= 0.70 and loss_rate <= 0.20)
        return {
            'current_step': self.current_step,
            'tasks_arrived': self.tasks_arrived,
            'tasks_completed': self.tasks_completed,
            'tasks_discarded': self.tasks_discarded,
            'tasks_expired': self.tasks_expired,
            'tasks_deadline_met': self.tasks_deadline_met,
            'deadline_rate': deadline_rate,
            'loss_rate': loss_rate,
            'total_cost': self.total_cost,
            'total_energy_used': self.total_energy_used,
            'total_latency': self.total_latency,
            'queue_overflows': self.queue_overflows,
            'episode_success': success,
            'reward_components': dict(self.last_reward_components),
            'workload_pattern': self.workload_pattern
        }

    def _generate_task(self):
        """Gera uma tarefa aleatória."""
        self.tasks_arrived += 1
        return {
            'size': self.np_random.random(),
            'complexity': self.np_random.random(),
            'deadline': 0.2 + 0.8 * self.np_random.random(),
            'priority': self.np_random.random(),
            'defer_count': 0,
            'arrival_time': self.current_step
        }

    def _generate_arriving_tasks(self):
        """Gera novas tarefas que chegam dependendo do workload_pattern."""
        num_tasks = 0
        if self.workload_pattern == 'uniform':
            if self.np_random.random() < 0.5:
                num_tasks = 1
        elif self.workload_pattern == 'bursty':
            if self.np_random.random() < 0.1:
                num_tasks = self.np_random.integers(2, 5)
        elif self.workload_pattern == 'periodic':
            if np.sin(self.current_step * 0.2) > 0.5:
                num_tasks = self.np_random.integers(1, 3)
                
        overflow_count = 0
        for _ in range(num_tasks):
            if len(self.task_queue) < self.max_queue_size:
                self.task_queue.append(self._generate_task())
            else:
                self.tasks_arrived += 1
                self.tasks_discarded += 1
                self.queue_overflows += 1
                overflow_count += 1
        return overflow_count

    
    @staticmethod
    def _empty_reward_components():
        return {
            'deadline': 0.0, 'cost': 0.0, 'energy': 0.0, 'defer': 0.0,
            'discard': 0.0, 'expiration': 0.0, 'overflow': 0.0,
            'energy_depletion': 0.0,
        }

    def render(self) -> Optional[str]:
        """Renderização textual simples para depuração."""
        if self.render_mode not in ["human", "ansi"]:
            return
            
        s = f"\nStep: {self.current_step}/{self.max_steps} | Hora: {self.time_of_day:.2f}\n"
        s += f"Energia: {self.energy_level:.2f} | CPU: {self.local_cpu_load:.2f} | Mem: {self.local_memory_usage:.2f}\n"
        s += f"Nuvem Latência: {self.cloud_latency:.2f} | Custo: {self.cloud_cost_rate:.2f}\n"
        
        q_len = len(self.task_queue)
        s += f"Fila: {q_len}/{self.max_queue_size}\n"
        
        if self.current_task:
            t = self.current_task
            s += f"Tarefa Atual: Tam={t['size']:.2f}, Comp={t['complexity']:.2f}, Prazo={t['deadline']:.2f}, Prio={t['priority']:.2f}\n"
        else:
            s += "Nenhuma Tarefa Atual\n"
            
        s += (f"Métricas: Concluídas={self.tasks_completed}, Descartadas={self.tasks_discarded}, "
              f"Expiradas={self.tasks_expired}, No Prazo={self.tasks_deadline_met}\n")
        
        if self.render_mode == "human":
            logger.info(s)
        return s
