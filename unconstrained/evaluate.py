"""
Evaluate all baselines and (optionally) the trained RL agent.

Runs N episodes per policy on seeded environments, prints a summary table,
saves results/comparison.csv, and generates a comparison bar chart.

Visualization developed with Claude Sonnet 4.6.
"""

import argparse
import os
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from env.harvest_env import HarvestDispatchEnv
from baselines import random_policy, nearest_policy, urgency_policy, mip_policy



def rollout(env, policy_fn, seed):
    obs, _ = env.reset(seed=seed)
    total_reward = 0.0
    total_spoiled = total_overflow = 0
    done = False

    while not done:
        action = policy_fn(env)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward  += reward
        total_spoiled += info["step_spoiled"]
        total_overflow += info["step_overflow"]
        done = terminated or truncated

    return {
        "reward":   total_reward,
        "spoiled":  total_spoiled,
        "overflow": total_overflow,
    }


def evaluate_policy(policy_fn, n_episodes, base_seed, config_path):
    env  = HarvestDispatchEnv(config_path=config_path)
    rows = []
    for ep in range(n_episodes):
        row = rollout(env, policy_fn, seed=base_seed + ep)
        row["episode"] = ep
        rows.append(row)
    return pd.DataFrame(rows)



def evaluate_rl(model_path, vecnorm_path, n_episodes, base_seed, config_path):
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker
    from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

    model = MaskablePPO.load(model_path)

    def _env_fn():
        e = HarvestDispatchEnv(config_path=config_path)
        return ActionMasker(e, lambda x: x.action_masks())

    rows = []
    for ep in range(n_episodes):
        env = HarvestDispatchEnv(config_path=config_path)
        wrapped = ActionMasker(env, lambda x: x.action_masks())

        if os.path.exists(vecnorm_path):
            dummy   = DummyVecEnv([_env_fn])
            vecnorm = VecNormalize.load(vecnorm_path, dummy)
            vecnorm.training   = False
            vecnorm.norm_reward = False
        else:
            vecnorm = None

        obs, _ = wrapped.reset(seed=base_seed + ep)
        total_reward = total_spoiled = total_overflow = 0
        done = False

        while not done:
            masks  = wrapped.action_masks()
            obs_in = vecnorm.normalize_obs(obs[None])[0] if vecnorm else obs
            action, _ = model.predict(obs_in, action_masks=masks, deterministic=True)
            obs, reward, terminated, truncated, info = wrapped.step(action)
            total_reward  += reward
            total_spoiled += info["step_spoiled"]
            total_overflow += info["step_overflow"]
            done = terminated or truncated

        rows.append({
            "episode":  ep,
            "reward":   total_reward,
            "spoiled":  total_spoiled,
            "overflow": total_overflow,
        })
        if vecnorm:
            vecnorm.close()

    return pd.DataFrame(rows)



def summarize(df, name):
    return {
        "policy":         name,
        "mean_reward":    df["reward"].mean(),
        "std_reward":     df["reward"].std(),
        "mean_spoiled":   df["spoiled"].mean(),
        "mean_overflow":  df["overflow"].mean(),
    }


def plot_comparison(summaries, save_path="results/comparison.png"):
    names     = [s["policy"] for s in summaries]
    rewards   = [s["mean_reward"] for s in summaries]
    reward_sd = [s["std_reward"]  for s in summaries]
    spoiled   = [s["mean_spoiled"] for s in summaries]

    colors = ["#4C72B0"] * len(names)
    if "ppo" in names:
        colors[names.index("ppo")] = "#DD8452"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.bar(names, rewards, yerr=reward_sd, capsize=4, color=colors, alpha=0.85)
    ax1.set_title("Mean episode reward (100 episodes)")
    ax1.set_ylabel("Reward")
    ax1.tick_params(axis="x", rotation=15)
    ax1.axhline(0, color="k", lw=0.5)

    ax2.bar(names, spoiled, color=colors, alpha=0.85)
    ax2.set_title("Mean bins spoiled per episode")
    ax2.set_ylabel("Bins spoiled")
    ax2.tick_params(axis="x", rotation=15)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")
    plt.show()



def run(config_path="config.yaml", n_episodes=100, include_rl=False,
        model_path="models/best_model", vecnorm_path="models/vecnorm.pkl"):

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    base_seed = cfg["eval_seed"]

    policies = {
        "random":  random_policy,
        "nearest": nearest_policy,
        "urgency": urgency_policy,
        "mip":     mip_policy,
    }

    summaries = []
    all_dfs   = []

    for name, fn in policies.items():
        print(f"Evaluating {name} ({n_episodes} episodes)...")
        df = evaluate_policy(fn, n_episodes, base_seed, config_path)
        df["policy"] = name
        all_dfs.append(df)
        s = summarize(df, name)
        summaries.append(s)
        print(f"  reward {s['mean_reward']:8.1f} ± {s['std_reward']:.1f}  "
              f"spoiled {s['mean_spoiled']:6.1f}  overflow {s['mean_overflow']:6.1f}")

    if include_rl and os.path.exists(model_path + ".zip"):
        print(f"Evaluating PPO ({n_episodes} episodes)...")
        df = evaluate_rl(model_path, vecnorm_path, n_episodes, base_seed, config_path)
        df["policy"] = "ppo"
        all_dfs.append(df)
        s = summarize(df, "ppo")
        summaries.append(s)
        print(f"  reward {s['mean_reward']:8.1f} ± {s['std_reward']:.1f}  "
              f"spoiled {s['mean_spoiled']:6.1f}  overflow {s['mean_overflow']:6.1f}")

        heuristics = [s for s in summaries if s["policy"] != "ppo"]
        best = max(heuristics, key=lambda s: s["mean_reward"])
        ppo  = next(s for s in summaries if s["policy"] == "ppo")
        diff = ppo["mean_reward"] - best["mean_reward"]
        pct  = 100 * diff / abs(best["mean_reward"])
        print(f"\nPPO vs best heuristic ({best['policy']}): {pct:+.1f}%")

    os.makedirs("results", exist_ok=True)
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv("results/comparison.csv", index=False)
    pd.concat(all_dfs, ignore_index=True).to_csv("results/all_episodes.csv", index=False)
    print("\nSaved results/comparison.csv and results/all_episodes.csv")

    plot_comparison(summaries)
    return summary_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",   default="config.yaml")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--rl",       action="store_true")
    parser.add_argument("--model",    default="models/best_model")
    args = parser.parse_args()
    run(config_path=args.config, n_episodes=args.episodes,
        include_rl=args.rl, model_path=args.model)
