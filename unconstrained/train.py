"""
Train a MaskablePPO agent on HarvestDispatchEnv.

MaskablePPO handles action masking so the agent never tries to re-dispatch
trucks that are already moving. VecNormalize normalizes observations and
rewards, which significantly improves PPO convergence.

Logging (DomainMetricsCallback) developed with Claude Sonnet 4.6.
"""

import argparse
import os
import yaml

import numpy as np
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, BaseCallback
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from env.harvest_env import HarvestDispatchEnv


class DomainMetricsCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self._spoiled  = []
        self._overflow = []

    def _on_step(self):
        for info in self.locals.get("infos", []):
            self._spoiled.append(info.get("step_spoiled", 0))
            self._overflow.append(info.get("step_overflow", 0))
            if "terminal_observation" in info:
                self.logger.record("episode/bins_spoiled",  np.mean(self._spoiled))
                self.logger.record("episode/bins_overflow", np.mean(self._overflow))
                self._spoiled  = []
                self._overflow = []
        return True


def make_env_fn(config_path):
    def _init():
        env = HarvestDispatchEnv(config_path=config_path)
        return ActionMasker(env, lambda e: e.action_masks())
    return _init


def train(config_path="config.yaml", timesteps=None, resume=None):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    total_steps = timesteps if timesteps is not None else cfg["total_timesteps"]
    n_envs      = cfg["n_envs"]
    seed        = cfg["seed"]

    os.makedirs("models", exist_ok=True)
    os.makedirs("logs",   exist_ok=True)

    vec_env = make_vec_env(make_env_fn(config_path), n_envs=n_envs, seed=seed)
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True,
                           clip_obs=10.0, gamma=cfg["gamma"])

    eval_env = make_vec_env(make_env_fn(config_path), n_envs=1, seed=seed + 999)
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False,
                            clip_obs=10.0, training=False, gamma=cfg["gamma"])

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path="models/",
        log_path="logs/eval",
        eval_freq=max(5000 // n_envs, 1),
        n_eval_episodes=20,
        deterministic=True,
        verbose=1,
    )
    ckpt_cb = CheckpointCallback(
        save_freq=max(50000 // n_envs, 1),
        save_path="models/checkpoints/",
        name_prefix="harvest_ppo",
    )

    if resume:
        print(f"Resuming from {resume}...")
        if os.path.exists("models/vecnorm.pkl"):
            vec_env = VecNormalize.load("models/vecnorm.pkl", vec_env.venv)
            vec_env.training   = True
            vec_env.norm_reward = True
        model = MaskablePPO.load(resume, env=vec_env)
    else:
        model = MaskablePPO(
            "MlpPolicy",
            vec_env,
            learning_rate=cfg["learning_rate"],
            n_steps=cfg["n_steps"],
            batch_size=cfg["batch_size"],
            n_epochs=cfg["n_epochs"],
            gamma=cfg["gamma"],
            gae_lambda=cfg["gae_lambda"],
            clip_range=cfg["clip_range"],
            ent_coef=cfg["ent_coef"],
            policy_kwargs={"net_arch": [256, 256]},
            verbose=1,
            seed=seed,
            tensorboard_log="logs/tensorboard",
        )

    print(f"Training MaskablePPO for {total_steps:,} steps ({n_envs} parallel envs)...")
    model.learn(
        total_timesteps=total_steps,
        callback=[eval_cb, ckpt_cb, DomainMetricsCallback()],
        progress_bar=True,
    )

    model.save("models/final_model")
    vec_env.save("models/vecnorm.pkl")
    print("Saved models/final_model.zip and models/vecnorm.pkl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",     default="config.yaml")
    parser.add_argument("--timesteps",  type=int, default=None)
    parser.add_argument("--resume",     default=None, help="path to model zip to resume from")
    args = parser.parse_args()
    train(config_path=args.config, timesteps=args.timesteps, resume=args.resume)
