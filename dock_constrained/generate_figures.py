"""
generate_figures.py — generates all report figures for the harvest-dispatch project.

Generated with Claude Sonnet 4.6 (directions by Justin Selbert).

Figures written to figures/:
  fig0_spoilage_comparison.png  -- bins spoiled: unconstrained vs dock-constrained
  fig1_reward_comparison.png    -- grouped bar: reward by policy, both environments
  fig2_training_curves.png      -- smoothed EvalCallback reward over training steps
  fig3_reward_distribution.png  -- violin plots of episode reward distributions
  fig4_reward_decomposition.png -- stacked bar: spoilage / overflow / urgency / idle
  fig5_field_heatmap.png        -- spatial heatmap of per-field spoilage by policy
  fig6_spoilage_over_time.png   -- mean bins-expired per step over episode timeline
  fig7_truck_states.png         -- fraction of truck-steps in each FSM state per policy
  fig8_episode_animation.gif    -- side-by-side MIP vs PPO animated episode
"""

import sys, os, yaml
sys.path.insert(0, ".")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.animation as manim
from matplotlib.colors import Normalize
import matplotlib.cm as cm

from env.harvest_env import HarvestDispatchEnv
from env.entities import TruckState
from baselines import random_policy, nearest_policy, urgency_policy, mip_policy

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

UNCON_DIR   = "../unconstrained"
CON_DIR   = "."
OUT_DIR  = "figures"
os.makedirs(OUT_DIR, exist_ok=True)

POLICY_COLORS = {
    "random":  "#9e9e9e",
    "nearest": "#e57373",
    "urgency": "#64b5f6",
    "mip":     "#81c784",
    "ppo":     "#ff8f00",
}
POLICY_ORDER = ["nearest", "random", "urgency", "mip", "ppo"]

STATE_COLORS = {
    TruckState.IDLE:              "#aaaaaa",
    TruckState.EN_ROUTE_TO_FIELD: "#4c72b0",
    TruckState.LOADING:           "#f28e2b",
    TruckState.EN_ROUTE_TO_PH:    "#e15759",
    TruckState.WAITING_AT_DOCK:   "#b07aa1",
}
STATE_LABELS = {
    TruckState.IDLE:              "Idle",
    TruckState.EN_ROUTE_TO_FIELD: "→ Field",
    TruckState.LOADING:           "Loading",
    TruckState.EN_ROUTE_TO_PH:    "→ PH",
    TruckState.WAITING_AT_DOCK:   "Dock wait",
}

EVAL_SEED  = 100
N_DETAILED = 30   # episodes used for live-rollout figures (keep fast)

plt.rcParams.update({
    "font.family":    "sans-serif",
    "font.size":      11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.dpi":     150,
})


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def load_rl_model(model_path, vecnorm_path, env_fn):
    """Load a trained MaskablePPO with frozen VecNormalize stats."""
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker
    from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

    model   = MaskablePPO.load(model_path)
    vecnorm = None
    if vecnorm_path and os.path.exists(vecnorm_path):
        dummy   = DummyVecEnv([env_fn])
        vecnorm = VecNormalize.load(vecnorm_path, dummy)
        vecnorm.training    = False
        vecnorm.norm_reward = False
    return model, vecnorm


def rollout_detailed(env, policy_fn, seed, cfg,
                     model=None, vecnorm=None, track_fields=False):
    """
    Run one episode.  Returns a dict with:
      total_reward, spoiled, overflow,
      reward_components (per step: spoilage, overflow, urgency_idle list),
      step_spoiled_list, truck_state_counts (per step × state),
      field_spoilage (per field, total episode; only if track_fields=True),
      frames (list of state dicts for animation; only if track_fields=True)
    """
    from sb3_contrib.common.wrappers import ActionMasker
    wrapped = ActionMasker(env, lambda e: e.action_masks())
    obs, _ = wrapped.reset(seed=seed)

    total_reward = 0.0
    step_spoiled_list = []
    rc_spoilage  = []
    rc_overflow  = []
    rc_urgency   = []
    rc_idle      = []
    truck_state_counts = []  # per step, list of TruckState values
    field_spoilage = np.zeros(env.n_fields)
    frames = []
    done = False

    while not done:
        if model is not None:
            masks  = wrapped.action_masks()
            obs_in = vecnorm.normalize_obs(obs[None])[0] if vecnorm else obs
            action, _ = model.predict(obs_in, action_masks=masks, deterministic=True)
        else:
            action = policy_fn(env)

        # animation frame: snapshot before step
        if track_fields:
            t = env.step_count
            sl = env.shelf_life
            frame = {
                "step": t,
                "fields": [
                    {
                        "x": f.x, "y": f.y,
                        "bins": len(f.bins),
                        "urgency": min(1.0, (t - min(f.bins)) / sl) if f.bins else 0.0,
                    }
                    for f in env.fields
                ],
                "trucks": [
                    {
                        "x": tr.x, "y": tr.y,
                        "state": tr.state,
                        "load": tr.current_load,
                        "dest_type": tr.dest_type,
                        "dest_id": tr.dest_id,
                    }
                    for tr in env.trucks
                ],
                "phs": [
                    {
                        "x": ph.x, "y": ph.y,
                        "queue_frac": len(ph.queue) / ph.queue_capacity,
                        "dock_frac": sum(
                            1 for tr in env.trucks
                            if tr.state == TruckState.WAITING_AT_DOCK
                            and tr.dest_id == ph.ph_id
                        ) / ph.dock_capacity,
                    }
                    for ph in env.packinghouses
                ],
                "total_spoiled": env.total_spoiled,
            }
            frames.append(frame)

        obs, reward, terminated, truncated, info = wrapped.step(action)
        done = terminated or truncated

        total_reward += reward
        step_spoiled_list.append(info["step_spoiled"])

        # reward component decomposition
        sp = -cfg["spoilage_penalty"] * info["step_spoiled"]
        ov = -cfg["overflow_penalty"] * info["step_overflow"]
        idle = sum(1 for tr in env.trucks if tr.is_idle)
        bins_exist = sum(len(f.bins) for f in env.fields) > 0
        id_ = -cfg["idle_truck_penalty"] * idle if bins_exist else 0.0
        ur = reward - sp - ov - id_
        rc_spoilage.append(sp)
        rc_overflow.append(ov)
        rc_urgency.append(ur)
        rc_idle.append(id_)

        truck_state_counts.append([tr.state for tr in env.trucks])

    return {
        "total_reward": total_reward,
        "spoiled":      info["total_spoiled"],
        "overflow":     sum(rc_overflow) / cfg["overflow_penalty"] * -1,
        "step_spoiled": step_spoiled_list,
        "rc_spoilage":  sum(rc_spoilage),
        "rc_overflow":  sum(rc_overflow),
        "rc_urgency":   sum(rc_urgency),
        "rc_idle":      sum(rc_idle),
        "truck_states": truck_state_counts,
        "field_spoilage": field_spoilage,
        "frames":       frames,
    }


def run_episodes(policy_fn, n, config_path, model=None, vecnorm=None,
                 track_fields=False, base_seed=EVAL_SEED):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    results = []
    for ep in range(n):
        env = HarvestDispatchEnv(config_path=config_path)
        r   = rollout_detailed(env, policy_fn, seed=base_seed + ep, cfg=cfg,
                               model=model, vecnorm=vecnorm,
                               track_fields=track_fields)
        results.append(r)
    return results, cfg


# ---------------------------------------------------------------------------
# Figure 1: Policy reward comparison — uncon and con side by side
# ---------------------------------------------------------------------------

def fig1_reward_comparison():
    print("Figure 1: reward comparison...")
    uncon = pd.read_csv(os.path.join(UNCON_DIR, "results", "comparison.csv"))
    con = pd.read_csv(os.path.join(CON_DIR, "results", "comparison.csv"))
    # rename ppo rows
    uncon["policy"] = uncon["policy"].replace({"ppo": "ppo"})
    con["policy"] = con["policy"].replace({"ppo": "ppo"})

    policies = [p for p in POLICY_ORDER if p in uncon["policy"].values]
    x        = np.arange(len(policies))
    width    = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for ax_idx, (df, label) in enumerate([(uncon, "Unconstrained (no dock limit, shelf life = 35)"),
                                           (con, "Dock-Constrained (capacity = 2, shelf life = 25)")]):
        ax = axes[ax_idx]
        rewards = []
        errs    = []
        colors  = []
        for p in policies:
            row = df[df["policy"] == p]
            if len(row):
                rewards.append(row["mean_reward"].values[0])
                errs.append(row["std_reward"].values[0])
            else:
                rewards.append(0); errs.append(0)
            colors.append(POLICY_COLORS[p])

        bars = ax.bar(x, rewards, yerr=errs, capsize=5, color=colors,
                      alpha=0.85, width=0.65, edgecolor="white", linewidth=0.8)

        # annotate PPO improvement over MIP
        if "ppo" in policies and "mip" in policies:
            ppo_r = rewards[policies.index("ppo")]
            mip_r = rewards[policies.index("mip")]
            pct   = 100 * (ppo_r - mip_r) / abs(mip_r)
            ax.annotate(
                f"PPO vs MIP\n{pct:+.1f}%",
                xy=(policies.index("ppo"), ppo_r),
                xytext=(policies.index("ppo") + 0.5, ppo_r * 0.85),
                fontsize=8.5, color="#cc5500",
                arrowprops=dict(arrowstyle="->", color="#cc5500", lw=1.2),
            )

        ax.set_xticks(x)
        ax.set_xticklabels([p.upper() for p in policies])
        ax.set_ylabel("Mean episode reward")
        ax.set_title(label)
        ax.axhline(0, color="black", lw=0.5)
        ax.yaxis.grid(True, alpha=0.3)
        ax.set_axisbelow(True)

    legend_patches = [mpatches.Patch(color=POLICY_COLORS[p], label=p.upper())
                      for p in policies]
    fig.legend(handles=legend_patches, loc="lower center", ncol=len(policies),
               bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.suptitle("Mean episode reward by policy", fontsize=13, y=1.01)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "fig1_reward_comparison.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  saved {path}")


# ---------------------------------------------------------------------------
# Figure 2: Training curves
# ---------------------------------------------------------------------------

def fig2_training_curves():
    print("Figure 2: training curves...")
    fig, ax = plt.subplots(figsize=(8, 4))

    for version, label, color, ls in [
        ("uncon", "Unconstrained (shelf life = 35)", "#4c72b0", "-"),
        ("con", "Dock-Constrained (shelf life = 25, dock cap = 2)", "#e15759", "--"),
    ]:
        npz_path = os.path.join(
            UNCON_DIR if version == "uncon" else CON_DIR,
            "logs", "eval", "evaluations.npz"
        )
        d       = np.load(npz_path)
        steps   = d["timesteps"] / 1e6            # millions
        rewards = d["results"].mean(axis=1)       # mean over 20 eval episodes

        # smoothed curve
        window = 20
        smooth = pd.Series(rewards).rolling(window, center=True, min_periods=1).mean()

        # rolling best (what EvalCallback actually tracks)
        best_so_far = np.maximum.accumulate(rewards)

        ax.plot(steps, rewards, alpha=0.18, color=color, lw=0.8)
        ax.plot(steps, smooth,  color=color, lw=2.0, ls=ls, label=f"{label}")
        ax.plot(steps, best_so_far, color=color, lw=1.0, ls=":", alpha=0.6)

    ax.set_xlabel("Training steps (millions)")
    ax.set_ylabel("Mean episode reward (20 eval episodes)")
    ax.set_title("Training curves — EvalCallback reward (solid=smoothed, dotted=rolling best)")
    ax.legend(frameon=False)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "fig2_training_curves.png")
    plt.savefig(path)
    plt.close()
    print(f"  saved {path}")


# ---------------------------------------------------------------------------
# Figure 3: Reward distribution (violin plots)
# ---------------------------------------------------------------------------

def fig3_reward_distribution():
    print("Figure 3: reward distribution...")
    uncon = pd.read_csv(os.path.join(UNCON_DIR, "results", "all_episodes.csv"))
    con = pd.read_csv(os.path.join(CON_DIR, "results", "all_episodes.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)

    for ax, df, title in [
        (axes[0], uncon, "Unconstrained — episode reward distribution (100 episodes each)"),
        (axes[1], con, "Dock-Constrained — episode reward distribution (100 episodes each)"),
    ]:
        policies = [p for p in POLICY_ORDER if p in df["policy"].values]
        data     = [df[df["policy"] == p]["reward"].values for p in policies]
        colors   = [POLICY_COLORS[p] for p in policies]

        parts = ax.violinplot(data, positions=range(len(policies)),
                              showmedians=True, showextrema=True)
        for i, (pc, color) in enumerate(zip(parts["bodies"], colors)):
            pc.set_facecolor(color)
            pc.set_alpha(0.7)
        parts["cmedians"].set_color("black")
        parts["cmedians"].set_linewidth(1.5)
        for part in ["cbars", "cmins", "cmaxes"]:
            parts[part].set_color("black")
            parts[part].set_linewidth(0.8)

        ax.set_xticks(range(len(policies)))
        ax.set_xticklabels([p.upper() for p in policies])
        ax.set_ylabel("Episode reward")
        ax.set_title(title)
        ax.yaxis.grid(True, alpha=0.3)
        ax.set_axisbelow(True)
        ax.axhline(0, color="k", lw=0.5)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "fig3_reward_distribution.png")
    plt.savefig(path)
    plt.close()
    print(f"  saved {path}")


# ---------------------------------------------------------------------------
# Figure 4: Reward decomposition (stacked bar)
# ---------------------------------------------------------------------------

def fig4_reward_decomposition(model, vecnorm):
    print("Figure 4: reward decomposition...")
    config = os.path.join(CON_DIR, "config.yaml")

    policies = {
        "nearest": (nearest_policy, None, None),
        "urgency": (urgency_policy, None, None),
        "mip":     (mip_policy,     None, None),
        "ppo":     (None,           model, vecnorm),
    }

    components = {"spoilage": [], "overflow": [], "urgency": [], "idle": []}
    labels = []

    for name, (fn, mdl, vn) in policies.items():
        results, _ = run_episodes(fn, N_DETAILED, config, model=mdl, vecnorm=vn)
        components["spoilage"].append(np.mean([r["rc_spoilage"] for r in results]))
        components["overflow"].append(np.mean([r["rc_overflow"] for r in results]))
        components["urgency"].append(np.mean([r["rc_urgency"]  for r in results]))
        components["idle"].append(np.mean([r["rc_idle"]     for r in results]))
        labels.append(name.upper())

    x      = np.arange(len(labels))
    width  = 0.55
    comp_colors = {
        "spoilage": "#e15759",
        "overflow": "#f28e2b",
        "urgency":  "#76b7b2",
        "idle":     "#b0b0b0",
    }

    fig, ax = plt.subplots(figsize=(8, 5))
    bottoms = np.zeros(len(labels))
    for comp, color in comp_colors.items():
        vals = np.array(components[comp])
        ax.bar(x, vals, width, bottom=bottoms, color=color,
               label=comp.capitalize(), edgecolor="white", linewidth=0.6)
        bottoms += vals

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean episode reward contribution")
    ax.set_title("Reward decomposition by component (Dock-Constrained, 30 episodes each)")
    ax.legend(frameon=False, loc="lower right")
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    ax.axhline(0, color="k", lw=0.5)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "fig4_reward_decomposition.png")
    plt.savefig(path)
    plt.close()
    print(f"  saved {path}")


# ---------------------------------------------------------------------------
# Figure 5: Field spoilage heatmap
# ---------------------------------------------------------------------------

def fig5_field_heatmap(model, vecnorm):
    """
    Estimate spoilage burden per field by running episodes and recording
    the total bins spoiled per episode vs field urgency profile.
    Strategy: run N episodes, for each step record each field's bins_before_expire.
    We instrument via a patched _expire_bins so we get exact per-field counts.
    """
    print("Figure 5: field spoilage heatmap...")
    import types
    config = os.path.join(CON_DIR, "config.yaml")
    with open(config) as f:
        cfg = yaml.safe_load(f)

    f_pos = cfg["fixed_field_positions"]
    ph_pos = cfg["fixed_ph_positions"]

    def patched_expire_bins(self):
        """Override to record per-field expiry."""
        t = self.step_count
        threshold = self.shelf_life
        total = 0
        for i, field in enumerate(self.fields):
            before = len(field.bins)
            field.bins = [ts for ts in field.bins if t - ts < threshold]
            expired = before - len(field.bins)
            self._field_expired[i] += expired
            total += expired
        for ph in self.packinghouses:
            before   = len(ph.queue)
            ph.queue = [ts for ts in ph.queue if t - ts < threshold]
            total   += before - len(ph.queue)
        return total

    def run_heatmap(policy_fn, mdl, vn):
        from sb3_contrib.common.wrappers import ActionMasker
        per_field = np.zeros(cfg["n_fields"])
        for ep in range(N_DETAILED):
            env = HarvestDispatchEnv(config_path=config)
            env._field_expired = np.zeros(cfg["n_fields"])
            env._expire_bins   = types.MethodType(patched_expire_bins, env)
            wrapped = ActionMasker(env, lambda e: e.action_masks())
            obs, _  = wrapped.reset(seed=EVAL_SEED + ep)
            if mdl and vn:
                from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
                from sb3_contrib.common.wrappers import ActionMasker as AM2
                def _env_fn():
                    e2 = HarvestDispatchEnv(config_path=config)
                    return AM2(e2, lambda x: x.action_masks())
                dummy  = DummyVecEnv([_env_fn])
                vecn   = VecNormalize.load(vn, dummy)
                vecn.training = False; vecn.norm_reward = False
            else:
                vecn = None
            done = False
            while not done:
                if mdl:
                    masks  = wrapped.action_masks()
                    obs_in = vecn.normalize_obs(obs[None])[0] if vecn else obs
                    action, _ = mdl.predict(obs_in, action_masks=masks, deterministic=True)
                else:
                    action = policy_fn(env)
                obs, _, term, trunc, _ = wrapped.step(action)
                done = term or trunc
            per_field += env._field_expired
            if vecn:
                vecn.close()
        return per_field / N_DETAILED

    policies_hm = {
        "nearest": (nearest_policy, None, None),
        "urgency": (urgency_policy, None, None),
        "mip":     (mip_policy,     None, None),
        "ppo":     (None, model, "models/vecnorm.pkl"),
    }
    heatmaps = {name: run_heatmap(fn, m, v)
                for name, (fn, m, v) in policies_hm.items()}

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    axes = axes.flatten()
    vmax = max(h.max() for h in heatmaps.values())
    grid = cfg["grid_size"]

    for ax, (name, spoil) in zip(axes, heatmaps.items()):
        # PH positions
        for (px, py) in ph_pos:
            ax.add_patch(plt.Rectangle((px - 0.3, py - 0.3), 0.6, 0.6,
                                        color="#dddddd", zorder=1))
            ax.text(px, py, "PH", ha="center", va="center",
                    fontsize=7, color="#555555", zorder=2)

        # field circles scaled by spoilage, colored by spoilage intensity
        sc = ax.scatter(
            [p[0] for p in f_pos], [p[1] for p in f_pos],
            s=[(s / vmax) * 1800 + 80 for s in spoil],
            c=spoil, cmap="YlOrRd", vmin=0, vmax=vmax,
            zorder=3, edgecolors="black", linewidths=0.6,
        )
        for i, (fp, sp) in enumerate(zip(f_pos, spoil)):
            ax.text(fp[0], fp[1] + 0.55, f"{sp:.0f}", ha="center",
                    fontsize=8, color="#333333", zorder=4)

        ax.set_xlim(-0.5, grid + 0.5)
        ax.set_ylim(-0.5, grid + 0.5)
        ax.set_aspect("equal")
        ax.set_title(f"{name.upper()} — mean bins spoiled/field/ep")
        ax.set_xlabel("x (km)")
        ax.set_ylabel("y (km)")
        ax.set_facecolor("#f9f9f9")

    fig.colorbar(sc, ax=axes, shrink=0.6, label="Mean bins spoiled per episode",
                 fraction=0.02, pad=0.04)
    fig.suptitle("Per-field spoilage heatmap — Dock-Constrained environment (30 episodes)", fontsize=13)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "fig5_field_heatmap.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  saved {path}")


# ---------------------------------------------------------------------------
# Figure 6: Spoilage rate over time
# ---------------------------------------------------------------------------

def fig6_spoilage_over_time(model, vecnorm):
    print("Figure 6: spoilage over time...")
    config = os.path.join(CON_DIR, "config.yaml")

    policies = {
        "nearest": (nearest_policy, None, None),
        "urgency": (urgency_policy, None, None),
        "mip":     (mip_policy,     None, None),
        "ppo":     (None, model, vecnorm),
    }

    fig, ax = plt.subplots(figsize=(9, 4.5))

    for name, (fn, mdl, vn) in policies.items():
        results, cfg = run_episodes(fn, N_DETAILED, config, model=mdl, vecnorm=vn)
        # step_spoiled is a list of length episode_steps per result
        mat  = np.array([r["step_spoiled"] for r in results])  # N x T
        mean = mat.mean(axis=0)
        std  = mat.std(axis=0)

        # smooth with rolling window
        smooth = pd.Series(mean).rolling(8, center=True, min_periods=1).mean().values
        steps  = np.arange(len(smooth))

        ax.plot(steps, smooth, color=POLICY_COLORS[name],
                lw=2.0, label=name.upper())
        ax.fill_between(steps,
                        smooth - std * 0.3,
                        smooth + std * 0.3,
                        color=POLICY_COLORS[name], alpha=0.12)

    # annotate morning peak
    with open(config) as f:
        cfg = yaml.safe_load(f)
    ax.axvline(0, color="gray", lw=0.8, ls=":", alpha=0.6)
    ax.text(5, ax.get_ylim()[1] * 0.9, "Morning\npeak", fontsize=8,
            color="gray", ha="left")

    ax.set_xlabel("Episode step")
    ax.set_ylabel("Mean bins spoiled per step")
    ax.set_title("Spoilage rate over episode timeline — Dock-Constrained environment (smoothed)")
    ax.legend(frameon=False)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "fig6_spoilage_over_time.png")
    plt.savefig(path)
    plt.close()
    print(f"  saved {path}")


# ---------------------------------------------------------------------------
# Figure 7: Truck state occupancy
# ---------------------------------------------------------------------------

def fig7_truck_states(model, vecnorm):
    print("Figure 7: truck state occupancy...")
    config = os.path.join(CON_DIR, "config.yaml")

    policies = {
        "nearest": (nearest_policy, None, None),
        "urgency": (urgency_policy, None, None),
        "mip":     (mip_policy,     None, None),
        "ppo":     (None, model, vecnorm),
    }

    states = [TruckState.IDLE, TruckState.EN_ROUTE_TO_FIELD,
              TruckState.LOADING, TruckState.EN_ROUTE_TO_PH,
              TruckState.WAITING_AT_DOCK]

    state_fracs = {name: np.zeros(len(states)) for name in policies}

    for name, (fn, mdl, vn) in policies.items():
        results, cfg = run_episodes(fn, N_DETAILED, config, model=mdl, vecnorm=vn)
        counts = np.zeros(len(states))
        total  = 0
        for r in results:
            for step_states in r["truck_states"]:
                for s in step_states:
                    counts[states.index(s)] += 1
                    total += 1
        state_fracs[name] = counts / total

    x     = np.arange(len(policies))
    names = list(policies.keys())
    width = 0.55

    fig, ax = plt.subplots(figsize=(8, 5))
    bottoms = np.zeros(len(names))
    for i, state in enumerate(states):
        vals = [state_fracs[n][i] for n in names]
        ax.bar(x, vals, width, bottom=bottoms,
               color=STATE_COLORS[state], label=STATE_LABELS[state],
               edgecolor="white", linewidth=0.6)
        # label inside bar if tall enough
        for xi, (v, b) in enumerate(zip(vals, bottoms)):
            if v > 0.04:
                ax.text(xi, b + v / 2, f"{v:.0%}", ha="center", va="center",
                        fontsize=8, color="white", fontweight="bold")
        bottoms += np.array(vals)

    ax.set_xticks(x)
    ax.set_xticklabels([n.upper() for n in names])
    ax.set_ylabel("Fraction of truck-steps")
    ax.set_title("Truck state occupancy by policy — Dock-Constrained environment (30 episodes)")
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "fig7_truck_states.png")
    plt.savefig(path)
    plt.close()
    print(f"  saved {path}")


# ---------------------------------------------------------------------------
# Figure 8: Animated episode (MIP vs PPO side by side)
# ---------------------------------------------------------------------------

def fig8_animation(model, vecnorm):
    print("Figure 8: episode animation (this takes a moment)...")
    config = os.path.join(CON_DIR, "config.yaml")
    with open(config) as f:
        cfg = yaml.safe_load(f)

    def record_episode(policy_fn, mdl, vn, seed=42):
        """Run one episode collecting a frame dict per step."""
        from sb3_contrib.common.wrappers import ActionMasker
        frames = []

        env     = HarvestDispatchEnv(config_path=config)
        wrapped = ActionMasker(env, lambda e: e.action_masks())
        obs, _  = wrapped.reset(seed=seed)

        if mdl and vn:
            from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
            from sb3_contrib.common.wrappers import ActionMasker as AM2
            def _env_fn():
                e2 = HarvestDispatchEnv(config_path=config)
                return AM2(e2, lambda x: x.action_masks())
            dummy = DummyVecEnv([_env_fn])
            vecn  = VecNormalize.load(vn, dummy)
            vecn.training = False; vecn.norm_reward = False
        else:
            vecn = None

        done = False
        while not done:
            t  = env.step_count
            sl = env.shelf_life

            # capture frame BEFORE the action is executed
            frame = {
                "step": t,
                "total_spoiled": env.total_spoiled,
                "fields": [
                    {"x": f.x, "y": f.y,
                     "bins": len(f.bins),
                     "urgency": min(1.0, (t - min(f.bins)) / sl) if f.bins else 0.0}
                    for f in env.fields
                ],
                "trucks": [
                    {"x": tr.x, "y": tr.y, "state": int(tr.state),
                     "load": tr.current_load,
                     "dest_type": tr.dest_type, "dest_id": tr.dest_id}
                    for tr in env.trucks
                ],
                "phs": [
                    {"x": ph.x, "y": ph.y,
                     "queue_frac": len(ph.queue) / ph.queue_capacity,
                     "dock_frac": sum(
                         1 for tr in env.trucks
                         if tr.state == TruckState.WAITING_AT_DOCK
                         and tr.dest_id == ph.ph_id
                     ) / ph.dock_capacity}
                    for ph in env.packinghouses
                ],
            }
            frames.append(frame)

            if mdl:
                masks  = wrapped.action_masks()
                obs_in = vecn.normalize_obs(obs[None])[0] if vecn else obs
                action, _ = mdl.predict(obs_in, action_masks=masks, deterministic=True)
            else:
                action = policy_fn(env)
            obs, _, term, trunc, _ = wrapped.step(action)
            done = term or trunc

        if vecn:
            vecn.close()
        return frames

    print("  recording MIP episode...")
    mip_frames = record_episode(mip_policy, None, None, seed=42)
    print("  recording PPO episode...")
    ppo_frames = record_episode(None, model, "models/vecnorm.pkl", seed=42)

    n_frames = min(len(mip_frames), len(ppo_frames))
    grid = cfg["grid_size"]

    # --- set up the figure ---
    fig, (ax_mip, ax_ppo) = plt.subplots(1, 2, figsize=(12, 5.5))
    fig.patch.set_facecolor("#f5f5f5")

    # state color map (int → color)
    s_colors = {int(k): v for k, v in STATE_COLORS.items()}

    def draw_frame(ax, frames, frame_idx, title):
        ax.cla()
        ax.set_xlim(-0.3, grid + 0.3)
        ax.set_ylim(-0.3, grid + 0.3)
        ax.set_aspect("equal")
        ax.set_facecolor("#f0f4f8")
        ax.set_title(title, fontsize=11, pad=4)
        ax.set_xlabel("x (km)"); ax.set_ylabel("y (km)")
        # grid lines
        for v in range(0, int(grid) + 1, 2):
            ax.axvline(v, color="white", lw=0.5, alpha=0.7)
            ax.axhline(v, color="white", lw=0.5, alpha=0.7)

        fr = frames[frame_idx]

        # packinghouses
        for ph in fr["phs"]:
            color = cm.YlOrRd(ph["queue_frac"])
            ax.add_patch(plt.Rectangle(
                (ph["x"] - 0.45, ph["y"] - 0.45), 0.9, 0.9,
                color=color, zorder=3, linewidth=1.5,
                edgecolor="#666666" if ph["dock_frac"] > 0 else "#cccccc"
            ))
            if ph["dock_frac"] > 0:
                ax.text(ph["x"], ph["y"] + 0.6, f"dock {ph['dock_frac']:.0%}",
                        ha="center", fontsize=6.5, color="#aa2222", zorder=5)

        # fields: size ∝ bin count, color ∝ urgency
        max_q = cfg["max_field_queue"]
        for field in fr["fields"]:
            if field["bins"] > 0:
                size  = 200 + (field["bins"] / max_q) * 1400
                color = cm.RdYlGn_r(field["urgency"])
                ax.scatter(field["x"], field["y"], s=size, c=[color],
                           zorder=4, edgecolors="black", linewidths=0.6)
            else:
                ax.scatter(field["x"], field["y"], s=80, c="#dddddd",
                           zorder=4, edgecolors="gray", linewidths=0.4)
            ax.text(field["x"], field["y"] - 0.55,
                    str(field["bins"]), ha="center", fontsize=6.5,
                    color="#333333", zorder=5)

        # trucks: colored by state
        for tr in fr["trucks"]:
            color = s_colors[tr["state"]]
            marker = "D" if tr["state"] == int(TruckState.WAITING_AT_DOCK) else "o"
            ax.scatter(tr["x"], tr["y"], s=120, c=[color],
                       marker=marker, zorder=6, edgecolors="black", linewidths=0.8)
            # destination line
            if tr["dest_type"] == "field" and tr["dest_id"] is not None:
                dest = fr["fields"][tr["dest_id"]]
                ax.plot([tr["x"], dest["x"]], [tr["y"], dest["y"]],
                        color="#4c72b0", lw=0.7, ls="--", alpha=0.5, zorder=2)
            elif tr["dest_type"] == "ph" and tr["dest_id"] is not None:
                dest = fr["phs"][tr["dest_id"]]
                ax.plot([tr["x"], dest["x"]], [tr["y"], dest["y"]],
                        color="#e15759", lw=0.7, ls="--", alpha=0.5, zorder=2)

        ax.text(0.02, 0.98,
                f"Step {fr['step']:3d}/200\nSpoiled: {fr['total_spoiled']}",
                transform=ax.transAxes, fontsize=9, va="top",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7))

    # legend (once, outside loop)
    state_patches = [mpatches.Patch(color=STATE_COLORS[s], label=STATE_LABELS[s])
                     for s in [TruckState.IDLE, TruckState.EN_ROUTE_TO_FIELD,
                                TruckState.LOADING, TruckState.EN_ROUTE_TO_PH,
                                TruckState.WAITING_AT_DOCK]]
    fig.legend(handles=state_patches, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.06), frameon=False, fontsize=8)

    def animate(i):
        draw_frame(ax_mip, mip_frames, i, "MIP policy")
        draw_frame(ax_ppo, ppo_frames, i, "PPO policy")
        return []

    ani = manim.FuncAnimation(fig, animate, frames=n_frames,
                              interval=120, blit=False)

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    path = os.path.join(OUT_DIR, "fig8_episode_animation.gif")
    ani.save(path, writer="pillow", fps=8)
    plt.close()
    print(f"  saved {path}")


# ---------------------------------------------------------------------------
# Figure bonus: Spoilage comparison bar (uncon vs con, for report intro)
# ---------------------------------------------------------------------------

def fig_spoilage_comparison():
    print("Figure bonus: bins spoiled comparison...")
    uncon = pd.read_csv(os.path.join(UNCON_DIR, "results", "comparison.csv"))
    con = pd.read_csv(os.path.join(CON_DIR, "results", "comparison.csv"))

    policies = [p for p in POLICY_ORDER if p in uncon["policy"].values]
    x        = np.arange(len(policies))
    width    = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for ax, df, label in [
        (axes[0], uncon, "Unconstrained (no dock limit, shelf life = 35)"),
        (axes[1], con, "Dock-Constrained (capacity = 2, shelf life = 25)"),
    ]:
        spoiled = []
        colors  = []
        for p in policies:
            row = df[df["policy"] == p]
            spoiled.append(row["mean_spoiled"].values[0] if len(row) else 0)
            colors.append(POLICY_COLORS[p])

        ax.bar(x, spoiled, color=colors, alpha=0.85, width=0.65,
               edgecolor="white", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([p.upper() for p in policies])
        ax.set_ylabel("Mean bins spoiled per episode")
        ax.set_title(label)
        ax.yaxis.grid(True, alpha=0.3)
        ax.set_axisbelow(True)

    legend_patches = [mpatches.Patch(color=POLICY_COLORS[p], label=p.upper())
                      for p in policies]
    fig.legend(handles=legend_patches, loc="lower center", ncol=len(policies),
               bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.suptitle("Mean bins spoiled per episode by policy", fontsize=13, y=1.01)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "fig0_spoilage_comparison.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  saved {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Loading PPO model...")
    from sb3_contrib.common.wrappers import ActionMasker
    def _env_fn():
        e = HarvestDispatchEnv(config_path="config.yaml")
        return ActionMasker(e, lambda x: x.action_masks())
    model, vecnorm = load_rl_model("models/best_model", "models/vecnorm.pkl", _env_fn)
    print("  loaded.\n")

    fig1_reward_comparison()
    fig_spoilage_comparison()
    fig2_training_curves()
    fig3_reward_distribution()
    fig4_reward_decomposition(model, vecnorm)
    fig5_field_heatmap(model, vecnorm)
    fig6_spoilage_over_time(model, vecnorm)
    fig7_truck_states(model, vecnorm)
    fig8_animation(model, vecnorm)

    print(f"\nAll figures saved to {OUT_DIR}/")
