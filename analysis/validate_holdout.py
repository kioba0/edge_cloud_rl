"""Validação final independente em cenários não usados na seleção do modelo."""
import csv
import json
from pathlib import Path
import numpy as np
from stable_baselines3 import DQN
from agents.train import evaluate_agent
from experiments.run_experiments import get_baseline_agent

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
HOLDOUT_SEEDS = list(range(20000, 20020))
TRAIN_SEEDS = [0, 42, 123, 256, 999]
CANONICAL_ENV = {"reward_weights": {"latency": 0.4, "cost": 0.3, "energy": 0.3}}

def compact(result):
    keys = ["mean_reward", "std_reward", "min_reward", "max_reward", "success_rate",
            "mean_deadline_rate", "mean_loss_rate", "mean_total_cost",
            "mean_total_energy_used", "mean_total_latency", "mean_queue_overflows"]
    return {key: float(result[key]) for key in keys}

def main():
    fifo_raw = evaluate_agent(get_baseline_agent("FIFO_Local"), CANONICAL_ENV,
                              episode_seeds=HOLDOUT_SEEDS)
    fifo = compact(fifo_raw)
    fifo["episode_rewards"] = fifo_raw["all_rewards"]
    runs = []
    for seed in TRAIN_SEEDS:
        path = RESULTS / "models" / "DQN" / f"DQN_seed{seed}" / "final_model.zip"
        raw = evaluate_agent(DQN.load(path), CANONICAL_ENV, episode_seeds=HOLDOUT_SEEDS)
        runs.append({"training_seed": seed, **compact(raw), "episode_rewards": raw["all_rewards"]})
    run_means = np.array([run["mean_reward"] for run in runs])
    paired = np.array([reward - baseline for run in runs
                       for reward, baseline in zip(run["episode_rewards"], fifo["episode_rewards"])])
    aggregate = {
        "mean_reward": float(run_means.mean()),
        "std_between_training_seeds": float(run_means.std()),
        "mean_deadline_rate": float(np.mean([run["mean_deadline_rate"] for run in runs])),
        "mean_success_rate": float(np.mean([run["success_rate"] for run in runs])),
        "mean_paired_improvement_over_fifo": float(paired.mean()),
        "all_training_runs_outperform_fifo": bool(np.all(run_means > fifo["mean_reward"])),
    }
    rng = np.random.default_rng(20260716)
    boot = np.array([rng.choice(paired, len(paired), replace=True).mean() for _ in range(10000)])
    aggregate["paired_improvement_bootstrap_95_ci"] = [float(np.quantile(boot, 0.025)),
                                                          float(np.quantile(boot, 0.975))]
    output = {"purpose": "Independent final validation after algorithm selection",
              "holdout_seeds": HOLDOUT_SEEDS, "dqn_runs": runs,
              "dqn_aggregate": aggregate, "fifo_local": fifo}
    with (RESULTS / "holdout_validation.json").open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)
    fields = ["policy", "training_seed", "mean_reward", "std_reward",
              "mean_deadline_rate", "success_rate"]
    with (RESULTS / "holdout_validation.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerow({"policy": "FIFO_Local", "training_seed": "", **fifo})
        for run in runs:
            writer.writerow({"policy": "DQN", **run})
    print(json.dumps({"dqn": aggregate, "fifo": compact(fifo_raw)}, indent=2))

if __name__ == "__main__":
    main()
