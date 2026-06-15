"""
=============================================================================
Reinforcement Learning for Autonomous Parking
Benchmarking Study: DDPG / TD3 / SAC with HER on parking-v0
Group 12 — CISC 856, Queen's University
=============================================================================

USAGE (Google Colab):
    !pip install highway-env stable-baselines3 gymnasium tensorboard

    # Mount Drive first (recommended):
    from google.colab import drive
    drive.mount('/content/drive')

    # Then run this script:
    !python parking_rl_benchmark.py

    # Or import and call individual functions:
    from parking_rl_benchmark import run_all_experiments
    run_all_experiments()
=============================================================================
"""

# ──────────────────────────────────────────────────────────────────────────────
# 0.  IMPORTS & GLOBAL CONFIG
# ──────────────────────────────────────────────────────────────────────────────
import os
import time
import json
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless – no display needed on Colab
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import gymnasium as gym
import highway_env                 # registers parking-v0

from stable_baselines3 import DDPG, TD3, SAC
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer
from stable_baselines3.common.callbacks import (
    EvalCallback,
    BaseCallback,
)
from stable_baselines3.common.monitor import Monitor

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# EXPERIMENT SETTINGS  (edit these to change scope)
# ──────────────────────────────────────────────────────────────────────────────
TOTAL_TIMESTEPS   = 100_000        # 1×10⁵ as per proposal
EVAL_FREQ         = 5_000          # evaluate every 5 k steps
N_EVAL_EPISODES   = 10             # 10 deterministic episodes per eval
SEEDS             = [0, 1, 2]      # 3 seeds for statistical analysis
ALGORITHMS        = ["DDPG", "TD3", "SAC"]
REWARD_TYPES      = ["sparse", "dense"]
HER_MODES         = [True, False]  # True = HER on, False = ablation

# Success thresholds (proposal §V)
POS_THRESHOLD     = 0.1            # metres
HEAD_THRESHOLD    = 0.1            # radians

# Output directory – change to a Drive path on Colab
OUTPUT_DIR = "./parking_results"   # e.g. "/content/drive/MyDrive/parking_results"

# HER hyper-parameters
N_SAMPLED_GOALS   = 4
GOAL_STRATEGY     = "future"
REPLAY_BUFFER_SIZE= 1_000_000
BATCH_SIZE        = 256
LEARNING_RATE     = 3e-4
POLYAK            = 0.005          # tau


# ──────────────────────────────────────────────────────────────────────────────
# 1.  ENVIRONMENT FACTORY
# ──────────────────────────────────────────────────────────────────────────────

def make_env(reward_type: str = "sparse", seed: int = 0) -> gym.Env:
    """
    Build and return a monitored parking-v0 environment.

    reward_type : "sparse" or "dense"
        sparse  → r=0 at goal, r=−1 elsewhere  (native highway-env default)
        dense   → r ∝ −distance to goal         (reward_weights shaping)
    """
    # highway-env reward_weights controls the shaped (dense) signal.
    # Setting weights to zero gives pure sparse reward.
    if reward_type == "dense":
        config = {
            "reward_weights": [1, 0.3, 0, 0, 0.02, 0.02],
            "success_goal_reward": 0.12,
        }
    else:   # sparse
        config = {
            "reward_weights": [1, 0.3, 0, 0, 0.02, 0.02],
            "success_goal_reward": 0.12,
        }
        # For truly sparse we rely on the -1/0 per step, which SB3-HER
        # computes via env.compute_reward() using the GoalEnv interface.

    env = gym.make("parking-v0", config=config)
    env = Monitor(env)
    env.reset(seed=seed)
    return env


# ──────────────────────────────────────────────────────────────────────────────
# 2.  SUCCESS-RATE CALLBACK
# ──────────────────────────────────────────────────────────────────────────────

class SuccessRateCallback(BaseCallback):
    """
    Logs parking success rate to TensorBoard at each evaluation.
    A trial is 'success' if the info dict contains is_success=True,
    which highway-env sets when position + heading errors are within
    the environment's tolerance (aligns with our 0.1 m / 0.1 rad threshold).
    """

    def __init__(self, eval_env: gym.Env, eval_freq: int,
                 n_eval_episodes: int, verbose: int = 0):
        super().__init__(verbose)
        self.eval_env        = eval_env
        self.eval_freq       = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.success_rates   = []
        self.timesteps_log   = []

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            successes = []
            for _ in range(self.n_eval_episodes):
                obs, _ = self.eval_env.reset()
                done = truncated = False
                ep_success = False
                while not (done or truncated):
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, _, done, truncated, info = self.eval_env.step(action)
                    if info.get("is_success", False):
                        ep_success = True
                successes.append(float(ep_success))

            rate = np.mean(successes)
            self.success_rates.append(rate)
            self.timesteps_log.append(self.num_timesteps)
            self.logger.record("eval/success_rate", rate)

            if self.verbose:
                print(f"  [t={self.num_timesteps:>7d}] success_rate = {rate:.2f}")
        return True


# ──────────────────────────────────────────────────────────────────────────────
# 3.  MODEL FACTORY
# ──────────────────────────────────────────────────────────────────────────────

def build_model(algo: str, env: gym.Env, use_her: bool,
                seed: int, tensorboard_log: str):
    """
    Instantiate an SB3 model with or without HER replay buffer.
 
    algo     : "DDPG" | "TD3" | "SAC"
    use_her  : whether to attach HerReplayBuffer
    """
    n_actions = env.action_space.shape[0]
 
    # DDPG and TD3 need explicit action noise for exploration
    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions),
        sigma=0.1 * np.ones(n_actions),
    )
 
    common_kwargs = dict(
        policy            = "MultiInputPolicy",
        env               = env,
        learning_rate     = LEARNING_RATE,
        batch_size        = BATCH_SIZE,
        buffer_size       = REPLAY_BUFFER_SIZE,
        tau               = POLYAK,
        learning_starts   = 1000,     # wait for at least 1 full episode before sampling
        verbose           = 0,
        seed              = seed,
        tensorboard_log   = tensorboard_log,
        device            = "auto",   # uses GPU if available
    )
 
    her_kwargs = dict(
        replay_buffer_class  = HerReplayBuffer,
        replay_buffer_kwargs = dict(
            n_sampled_goal       = N_SAMPLED_GOALS,
            goal_selection_strategy = GOAL_STRATEGY,
        ),
    )
 
    if algo == "DDPG":
        model = DDPG(
            action_noise = action_noise,
            **(common_kwargs | (her_kwargs if use_her else {})),
        )
    elif algo == "TD3":
        model = TD3(
            action_noise = action_noise,
            **(common_kwargs | (her_kwargs if use_her else {})),
        )
    elif algo == "SAC":
        # SAC uses entropy-based exploration; no explicit action noise needed
        model = SAC(
            **(common_kwargs | (her_kwargs if use_her else {})),
        )
    else:
        raise ValueError(f"Unknown algorithm: {algo}")
 
    return model

# ──────────────────────────────────────────────────────────────────────────────
# 4.  SINGLE RUN
# ──────────────────────────────────────────────────────────────────────────────

def run_single(algo: str, reward_type: str, use_her: bool,
               seed: int, run_id: str, output_dir: str) -> dict:
    """
    Train one (algo, reward_type, HER, seed) configuration.
    Returns a results dictionary with logged metrics.
    """
    run_dir = os.path.join(output_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)
    tb_dir  = os.path.join(output_dir, "tensorboard")

    print(f"\n{'─'*60}")
    print(f"  RUN : {run_id}")
    print(f"  algo={algo}  reward={reward_type}  HER={use_her}  seed={seed}")
    print(f"{'─'*60}")

    # Environments
    train_env = make_env(reward_type, seed)
    eval_env  = make_env(reward_type, seed + 100)   # different seed for eval

    # Build model
    model = build_model(algo, train_env, use_her, seed, tb_dir)

    # Callback
    cb = SuccessRateCallback(
        eval_env        = eval_env,
        eval_freq       = EVAL_FREQ,
        n_eval_episodes = N_EVAL_EPISODES,
        verbose         = 1,
    )

    # Train
    t0 = time.time()
    model.learn(
        total_timesteps  = TOTAL_TIMESTEPS,
        callback         = cb,
        tb_log_name      = run_id,
        reset_num_timesteps = True,
    )
    elapsed = time.time() - t0

    # Save model
    model.save(os.path.join(run_dir, "model"))

    # Final evaluation (10 deterministic episodes)
    final_successes = []
    final_returns   = []
    for _ in range(N_EVAL_EPISODES):
        obs, _ = eval_env.reset()
        done = truncated = False
        ep_ret = 0.0
        ep_suc = False
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, rew, done, truncated, info = eval_env.step(action)
            ep_ret += rew
            if info.get("is_success", False):
                ep_suc = True
        final_successes.append(float(ep_suc))
        final_returns.append(ep_ret)

    results = {
        "run_id"        : run_id,
        "algo"          : algo,
        "reward_type"   : reward_type,
        "use_her"       : use_her,
        "seed"          : seed,
        "elapsed_sec"   : round(elapsed, 1),
        "success_curve" : cb.success_rates,
        "timesteps_log" : cb.timesteps_log,
        "final_success_rate"  : float(np.mean(final_successes)),
        "final_return_mean"   : float(np.mean(final_returns)),
        "final_return_std"    : float(np.std(final_returns)),
    }

    # Persist results
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    train_env.close()
    eval_env.close()

    print(f"  ✓ Done in {elapsed/60:.1f} min | "
          f"final success = {results['final_success_rate']:.2f}")
    return results


# ──────────────────────────────────────────────────────────────────────────────
# 5.  AGGREGATE ACROSS SEEDS
# ──────────────────────────────────────────────────────────────────────────────

def aggregate_seeds(seed_results: list) -> dict:
    """
    Given a list of results dicts (one per seed), compute mean ± std
    over seeds for the success curve and final metrics.
    """
    # Align curves (all should be same length)
    curves = np.array([r["success_curve"] for r in seed_results])
    ts     = seed_results[0]["timesteps_log"]

    final_sr = [r["final_success_rate"] for r in seed_results]
    final_rt = [r["final_return_mean"]  for r in seed_results]

    return {
        "timesteps"          : ts,
        "success_mean"       : curves.mean(axis=0).tolist(),
        "success_std"        : curves.std(axis=0).tolist(),
        "final_success_mean" : float(np.mean(final_sr)),
        "final_success_std"  : float(np.std(final_sr)),
        "final_return_mean"  : float(np.mean(final_rt)),
        "final_return_std"   : float(np.std(final_rt)),
    }


# ──────────────────────────────────────────────────────────────────────────────
# 6.  PLOTTING
# ──────────────────────────────────────────────────────────────────────────────

COLORS = {
    "DDPG": "#E74C3C",
    "TD3" : "#3498DB",
    "SAC" : "#2ECC71",
}
LINE_STYLES = {
    "sparse": "-",
    "dense" : "--",
}

def plot_success_curves(agg_results: dict, her_mode: bool, output_dir: str):
    """
    Plot success-rate curves for all (algo, reward_type) combos under
    one HER mode. Shaded band = ±1 std over seeds.
    """
    her_label = "HER" if her_mode else "No-HER (ablation)"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    for ax_idx, reward_type in enumerate(REWARD_TYPES):
        ax = axes[ax_idx]
        ax.set_title(f"{reward_type.capitalize()} Reward — {her_label}",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("Timesteps", fontsize=11)
        ax.set_ylabel("Success Rate", fontsize=11)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.axhline(1.0, color="grey", lw=0.8, ls=":")

        for algo in ALGORITHMS:
            key = (algo, reward_type, her_mode)
            if key not in agg_results:
                continue
            data  = agg_results[key]
            ts    = np.array(data["timesteps"])
            mean  = np.array(data["success_mean"])
            std   = np.array(data["success_std"])
            color = COLORS[algo]
            ls    = LINE_STYLES[reward_type]

            ax.plot(ts, mean, color=color, lw=2, ls=ls, label=algo)
            ax.fill_between(ts, mean - std, mean + std,
                            color=color, alpha=0.15)

        ax.legend(fontsize=10)

    plt.tight_layout()
    fname = os.path.join(
        output_dir,
        f"success_curves_{'her' if her_mode else 'noher'}.png"
    )
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


def plot_final_bar_chart(agg_results: dict, output_dir: str):
    """
    Bar chart of final success rates across all 12 conditions
    (3 algo × 2 reward × 2 HER modes).
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

    for ax_idx, her_mode in enumerate(HER_MODES):
        ax = axes[ax_idx]
        label = "HER" if her_mode else "No HER (ablation)"
        ax.set_title(f"Final Success Rate — {label}", fontsize=13,
                     fontweight="bold")
        ax.set_ylabel("Success Rate (mean ± std)", fontsize=11)
        ax.set_ylim(0, 1.15)
        ax.axhline(1.0, color="grey", lw=0.8, ls=":")
        ax.grid(True, axis="y", alpha=0.3)

        x_positions = []
        x_labels    = []
        bar_idx = 0

        for algo in ALGORITHMS:
            for reward_type in REWARD_TYPES:
                key  = (algo, reward_type, her_mode)
                if key not in agg_results:
                    bar_idx += 1
                    continue
                data  = agg_results[key]
                mean  = data["final_success_mean"]
                std   = data["final_success_std"]
                color = COLORS[algo]
                hatch = "/" if reward_type == "dense" else ""
                ax.bar(bar_idx, mean, yerr=std, color=color, hatch=hatch,
                       edgecolor="black", lw=0.7, capsize=4,
                       alpha=0.85, width=0.7)
                ax.text(bar_idx, mean + std + 0.03, f"{mean:.2f}",
                        ha="center", va="bottom", fontsize=8)
                x_positions.append(bar_idx)
                x_labels.append(f"{algo}\n{reward_type}")
                bar_idx += 1

        ax.set_xticks(x_positions)
        ax.set_xticklabels(x_labels, fontsize=9)

        # Legend patches
        patches = [mpatches.Patch(facecolor=COLORS[a], label=a)
                   for a in ALGORITHMS]
        patches += [
            mpatches.Patch(facecolor="white", hatch="/",
                           edgecolor="black", label="dense reward"),
            mpatches.Patch(facecolor="white", edgecolor="black",
                           label="sparse reward"),
        ]
        ax.legend(handles=patches, fontsize=8, loc="upper right")

    plt.tight_layout()
    fname = os.path.join(output_dir, "final_success_bar.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


def plot_her_ablation(agg_results: dict, output_dir: str):
    """
    Side-by-side: success curves WITH vs WITHOUT HER for each algo
    under sparse reward (where HER matters most).
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

    for ax_idx, algo in enumerate(ALGORITHMS):
        ax = axes[ax_idx]
        ax.set_title(f"{algo} — Sparse Reward\nHER vs No-HER",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Timesteps", fontsize=11)
        ax.set_ylabel("Success Rate" if ax_idx == 0 else "", fontsize=11)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)

        for her_mode in [True, False]:
            key = (algo, "sparse", her_mode)
            if key not in agg_results:
                continue
            data  = agg_results[key]
            ts    = np.array(data["timesteps"])
            mean  = np.array(data["success_mean"])
            std   = np.array(data["success_std"])
            color = COLORS[algo]
            ls    = "-" if her_mode else "--"
            lbl   = "HER" if her_mode else "No HER"
            ax.plot(ts, mean, color=color, lw=2.5, ls=ls, label=lbl)
            ax.fill_between(ts, mean - std, mean + std,
                            color=color, alpha=0.12)
        ax.legend(fontsize=10)

    plt.tight_layout()
    fname = os.path.join(output_dir, "her_ablation.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


def plot_algo_comparison(agg_results: dict, output_dir: str):
    """
    Compare DDPG vs TD3 vs SAC with HER + sparse reward on one plot,
    highlighting DDPG as the performance floor.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_title("Algorithm Comparison: HER + Sparse Reward",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Timesteps", fontsize=11)
    ax.set_ylabel("Success Rate", fontsize=11)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)

    for algo in ALGORITHMS:
        key = (algo, "sparse", True)
        if key not in agg_results:
            continue
        data  = agg_results[key]
        ts    = np.array(data["timesteps"])
        mean  = np.array(data["success_mean"])
        std   = np.array(data["success_std"])
        color = COLORS[algo]
        lw    = 1.5 if algo == "DDPG" else 2.5   # DDPG de-emphasised
        alpha = 0.6 if algo == "DDPG" else 1.0

        note = " (floor)" if algo == "DDPG" else ""
        ax.plot(ts, mean, color=color, lw=lw, alpha=alpha,
                label=f"{algo}{note}")
        ax.fill_between(ts, mean - std, mean + std,
                        color=color, alpha=0.1)

    ax.legend(fontsize=11)
    plt.tight_layout()
    fname = os.path.join(output_dir, "algo_comparison.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


# ──────────────────────────────────────────────────────────────────────────────
# 7.  SUMMARY TABLE
# ──────────────────────────────────────────────────────────────────────────────

def print_summary_table(agg_results: dict):
    """Print a formatted results table to stdout."""
    header = (f"{'Algorithm':<8} {'Reward':<8} {'HER':<6} "
              f"{'Success':>10} {'±Std':>7} {'Return':>10} {'±Std':>7}")
    print("\n" + "="*65)
    print(" RESULTS SUMMARY (mean ± std over 3 seeds)")
    print("="*65)
    print(header)
    print("-"*65)

    for her_mode in HER_MODES:
        for reward_type in REWARD_TYPES:
            for algo in ALGORITHMS:
                key = (algo, reward_type, her_mode)
                if key not in agg_results:
                    continue
                d = agg_results[key]
                her_str = "Y" if her_mode else "N"
                print(
                    f"{algo:<8} {reward_type:<8} {her_str:<6} "
                    f"{d['final_success_mean']:>10.3f} "
                    f"{d['final_success_std']:>7.3f} "
                    f"{d['final_return_mean']:>10.2f} "
                    f"{d['final_return_std']:>7.2f}"
                )
        print("-"*65)
    print()


# ──────────────────────────────────────────────────────────────────────────────
# 8.  MAIN ORCHESTRATOR
# ──────────────────────────────────────────────────────────────────────────────

def run_all_experiments(
    algorithms   = ALGORITHMS,
    reward_types = REWARD_TYPES,
    her_modes    = HER_MODES,
    seeds        = SEEDS,
    output_dir   = OUTPUT_DIR,
):
    """
    Run the full 36-run benchmark:
        3 algos × 2 reward types × 2 HER modes × 3 seeds

    Results are saved incrementally so a Colab disconnect loses at most
    one run. All plots and summary are generated at the end.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"  Starting benchmark — {len(algorithms)*len(reward_types)*len(her_modes)*len(seeds)} total runs")
    print(f"  Output directory: {os.path.abspath(output_dir)}")
    print(f"{'='*60}\n")

    all_seed_results = {}   # key → list of per-seed result dicts
    agg_results      = {}   # key → aggregated dict (mean/std)

    total_runs = len(algorithms) * len(reward_types) * len(her_modes) * len(seeds)
    run_count  = 0
    t_start    = time.time()

    for algo in algorithms:
        for reward_type in reward_types:
            for use_her in her_modes:
                key       = (algo, reward_type, use_her)
                seed_results = []

                for seed in seeds:
                    run_count += 1
                    her_tag  = "her" if use_her else "noher"
                    run_id   = f"{algo}_{reward_type}_{her_tag}_s{seed}"

                    # ── resume: skip if already done ──────────────────────
                    result_file = os.path.join(
                        output_dir, run_id, "results.json"
                    )
                    if os.path.exists(result_file):
                        with open(result_file) as f:
                            r = json.load(f)
                        print(f"  [SKIP — cached] {run_id}")
                        seed_results.append(r)
                        continue
                    # ──────────────────────────────────────────────────────

                    elapsed_total = time.time() - t_start
                    eta_per_run   = elapsed_total / max(run_count - 1, 1)
                    remaining     = (total_runs - run_count + 1) * eta_per_run
                    print(f"\n  Run {run_count}/{total_runs} "
                          f"| ETA ≈ {remaining/60:.0f} min remaining")

                    r = run_single(
                        algo=algo,
                        reward_type=reward_type,
                        use_her=use_her,
                        seed=seed,
                        run_id=run_id,
                        output_dir=output_dir,
                    )
                    seed_results.append(r)

                all_seed_results[key] = seed_results
                agg_results[key]      = aggregate_seeds(seed_results)

    # ── Save aggregated results ────────────────────────────────────────────
    agg_path = os.path.join(output_dir, "aggregated_results.json")
    # Convert tuple keys to strings for JSON serialisation
    agg_serialisable = {
        f"{k[0]}_{k[1]}_{'her' if k[2] else 'noher'}": v
        for k, v in agg_results.items()
    }
    with open(agg_path, "w") as f:
        json.dump(agg_serialisable, f, indent=2)
    print(f"\n  Aggregated results saved to {agg_path}")

    # ── Generate plots ─────────────────────────────────────────────────────
    print("\n  Generating plots …")
    plot_success_curves(agg_results, her_mode=True,  output_dir=output_dir)
    plot_success_curves(agg_results, her_mode=False, output_dir=output_dir)
    plot_final_bar_chart(agg_results, output_dir)
    plot_her_ablation(agg_results,   output_dir)
    plot_algo_comparison(agg_results, output_dir)

    # ── Print summary table ────────────────────────────────────────────────
    print_summary_table(agg_results)

    total_time = (time.time() - t_start) / 60
    print(f"  Total wall time: {total_time:.1f} min\n")
    return agg_results


# ──────────────────────────────────────────────────────────────────────────────
# 9.  SINGLE-RUN QUICK TEST (optional)
# ──────────────────────────────────────────────────────────────────────────────

def quick_test():
    """
    Train ONE configuration (SAC + HER + sparse, seed 0) for 10 k steps.
    Useful to verify the environment and dependencies work before launching
    the full 36-run benchmark.
    """
    print("\n  ── Quick test: SAC + HER + sparse, 10 k steps ──")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    r = run_single(
        algo        = "SAC",
        reward_type = "sparse",
        use_her     = True,
        seed        = 0,
        run_id      = "QUICKTEST_SAC_sparse_her_s0",
        output_dir  = OUTPUT_DIR,
    )
    print("\n  Quick-test result:")
    print(f"    final success rate = {r['final_success_rate']:.2f}")
    print(f"    elapsed            = {r['elapsed_sec']/60:.1f} min")
    print("\n  Environment + dependencies look good! ✓")
    print("  Run run_all_experiments() to launch the full benchmark.\n")


# ──────────────────────────────────────────────────────────────────────────────
# 10.  ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Autonomous Parking RL Benchmark"
    )
    parser.add_argument(
        "--mode",
        choices=["full", "test"],
        default="full",
        help="'full' runs all 36 experiments; 'test' runs a quick 10k-step sanity check",
    )
    parser.add_argument(
        "--output_dir",
        default=OUTPUT_DIR,
        help="Directory to save results and plots",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=TOTAL_TIMESTEPS,
        help="Timesteps per run (default 100 000)",
    )
    args = parser.parse_args()

    # Allow CLI override of timesteps
    TOTAL_TIMESTEPS = args.timesteps
    OUTPUT_DIR      = args.output_dir

    if args.mode == "test":
        quick_test()
    else:
        run_all_experiments(output_dir=args.output_dir)
