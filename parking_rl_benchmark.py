"""
=============================================================================
Reinforcement Learning for Autonomous Parking
Benchmarking Study: DDPG / TD3 / SAC with HER on parking-v0
Group 12 — CISC 856, Queen's University
=============================================================================
"""

import os, time, json, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import gymnasium as gym
import highway_env

from stable_baselines3 import DDPG, TD3, SAC
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# GLOBAL CONFIG
# ──────────────────────────────────────────────────────────────────────────────
TOTAL_TIMESTEPS    = 100_000
EVAL_FREQ          = 5_000
N_EVAL_EPISODES    = 10
SEEDS              = [0, 1, 2]
ALGORITHMS         = ["DDPG", "TD3", "SAC"]
REWARD_TYPES       = ["sparse", "dense"]
HER_MODES          = [True, False]

OUTPUT_DIR         = "./parking_results"

N_SAMPLED_GOALS    = 4
GOAL_STRATEGY      = "future"
REPLAY_BUFFER_SIZE = 1_000_000
BATCH_SIZE         = 256
LEARNING_RATE      = 3e-4
POLYAK             = 0.005

# FIX: must be > max episode length so at least 1 full episode
# is in the buffer before HER tries to sample.
# parking-v0 default max steps = 100, so 200 is safe.
LEARNING_STARTS    = 200



# ──────────────────────────────────────────────────────────────────────────────
# 1.  ENVIRONMENT FACTORY
# ──────────────────────────────────────────────────────────────────────────────

def make_env(reward_type: str = "sparse", seed: int = 0) -> gym.Env:
    config = {
        "reward_weights": [1, 0.3, 0, 0, 0.02, 0.02],
        "success_goal_reward": 0.12,
    }
    env = gym.make("parking-v0", config=config)
    env = Monitor(env)
    env.reset(seed=seed)
    return env


# ──────────────────────────────────────────────────────────────────────────────
# 2.  SUCCESS-RATE CALLBACK
# ──────────────────────────────────────────────────────────────────────────────

class SuccessRateCallback(BaseCallback):
    def __init__(self, eval_env, eval_freq, n_eval_episodes, verbose=0):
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

def build_model(algo: str, env, use_her: bool, seed: int, tensorboard_log: str):
    n_actions = env.action_space.shape[0]
    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions),
        sigma=0.1 * np.ones(n_actions),
    )

    common_kwargs = dict(
        policy          = "MultiInputPolicy",
        env             = env,
        learning_rate   = LEARNING_RATE,
        batch_size      = BATCH_SIZE,
        buffer_size     = REPLAY_BUFFER_SIZE,
        tau             = POLYAK,
        learning_starts = LEARNING_STARTS,   # <-- THE FIX
        verbose         = 0,
        seed            = seed,
        tensorboard_log = tensorboard_log,
        device          = "auto",
    )

    her_kwargs = dict(
        replay_buffer_class  = HerReplayBuffer,
        replay_buffer_kwargs = dict(
            n_sampled_goal          = N_SAMPLED_GOALS,
            goal_selection_strategy = GOAL_STRATEGY,
        ),
    )

    if algo == "DDPG":
        model = DDPG(action_noise=action_noise,
                     **(common_kwargs | (her_kwargs if use_her else {})))
    elif algo == "TD3":
        model = TD3(action_noise=action_noise,
                    **(common_kwargs | (her_kwargs if use_her else {})))
    elif algo == "SAC":
        model = SAC(**(common_kwargs | (her_kwargs if use_her else {})))
    else:
        raise ValueError(f"Unknown algorithm: {algo}")

    return model


# ──────────────────────────────────────────────────────────────────────────────
# 4.  SINGLE RUN
# ──────────────────────────────────────────────────────────────────────────────

def run_single(algo, reward_type, use_her, seed, run_id, output_dir):
    run_dir = os.path.join(output_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)
    tb_dir  = os.path.join(output_dir, "tensorboard")

    print(f"\n{'─'*60}")
    print(f"  RUN : {run_id}")
    print(f"  algo={algo}  reward={reward_type}  HER={use_her}  seed={seed}")
    print(f"{'─'*60}")

    train_env = make_env(reward_type, seed)
    eval_env  = make_env(reward_type, seed + 100)

    model = build_model(algo, train_env, use_her, seed, tb_dir)

    cb = SuccessRateCallback(
        eval_env=eval_env,
        eval_freq=EVAL_FREQ,
        n_eval_episodes=N_EVAL_EPISODES,
        verbose=1,
    )

    t0 = time.time()
    model.learn(
        total_timesteps     = TOTAL_TIMESTEPS,
        callback            = cb,
        tb_log_name         = run_id,
        reset_num_timesteps = True,
    )
    elapsed = time.time() - t0

    model.save(os.path.join(run_dir, "model"))

    final_successes, final_returns = [], []
    for _ in range(N_EVAL_EPISODES):
        obs, _ = eval_env.reset()
        done = truncated = False
        ep_ret, ep_suc = 0.0, False
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, rew, done, truncated, info = eval_env.step(action)
            ep_ret += rew
            if info.get("is_success", False):
                ep_suc = True
        final_successes.append(float(ep_suc))
        final_returns.append(ep_ret)

    results = {
        "run_id"             : run_id,
        "algo"               : algo,
        "reward_type"        : reward_type,
        "use_her"            : use_her,
        "seed"               : seed,
        "elapsed_sec"        : round(elapsed, 1),
        "success_curve"      : cb.success_rates,
        "timesteps_log"      : cb.timesteps_log,
        "final_success_rate" : float(np.mean(final_successes)),
        "final_return_mean"  : float(np.mean(final_returns)),
        "final_return_std"   : float(np.std(final_returns)),
    }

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

def aggregate_seeds(seed_results):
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

COLORS      = {"DDPG": "#E74C3C", "TD3": "#3498DB", "SAC": "#2ECC71"}
LINE_STYLES = {"sparse": "-", "dense": "--"}


def plot_success_curves(agg_results, her_mode, output_dir):
    her_label = "HER" if her_mode else "No-HER (ablation)"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax_idx, reward_type in enumerate(REWARD_TYPES):
        ax = axes[ax_idx]
        ax.set_title(f"{reward_type.capitalize()} Reward — {her_label}",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("Timesteps"); ax.set_ylabel("Success Rate")
        ax.set_ylim(-0.05, 1.05); ax.grid(True, alpha=0.3)
        for algo in ALGORITHMS:
            key = (algo, reward_type, her_mode)
            if key not in agg_results: continue
            d = agg_results[key]
            ts = np.array(d["timesteps"]); mean = np.array(d["success_mean"]); std = np.array(d["success_std"])
            ax.plot(ts, mean, color=COLORS[algo], lw=2, ls=LINE_STYLES[reward_type], label=algo)
            ax.fill_between(ts, mean-std, mean+std, color=COLORS[algo], alpha=0.15)
        ax.legend()
    plt.tight_layout()
    fname = os.path.join(output_dir, f"success_curves_{'her' if her_mode else 'noher'}.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {fname}")


def plot_final_bar_chart(agg_results, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    for ax_idx, her_mode in enumerate(HER_MODES):
        ax = axes[ax_idx]
        ax.set_title(f"Final Success Rate — {'HER' if her_mode else 'No HER'}", fontsize=13, fontweight="bold")
        ax.set_ylabel("Success Rate (mean ± std)"); ax.set_ylim(0, 1.15)
        ax.grid(True, axis="y", alpha=0.3)
        x_positions, x_labels, bar_idx = [], [], 0
        for algo in ALGORITHMS:
            for reward_type in REWARD_TYPES:
                key = (algo, reward_type, her_mode)
                if key not in agg_results: bar_idx += 1; continue
                d = agg_results[key]
                ax.bar(bar_idx, d["final_success_mean"], yerr=d["final_success_std"],
                       color=COLORS[algo], hatch="/" if reward_type=="dense" else "",
                       edgecolor="black", lw=0.7, capsize=4, alpha=0.85, width=0.7)
                ax.text(bar_idx, d["final_success_mean"]+d["final_success_std"]+0.03,
                        f"{d['final_success_mean']:.2f}", ha="center", fontsize=8)
                x_positions.append(bar_idx); x_labels.append(f"{algo}\n{reward_type}"); bar_idx += 1
        ax.set_xticks(x_positions); ax.set_xticklabels(x_labels, fontsize=9)
    plt.tight_layout()
    fname = os.path.join(output_dir, "final_success_bar.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {fname}")


def plot_her_ablation(agg_results, output_dir):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    for ax_idx, algo in enumerate(ALGORITHMS):
        ax = axes[ax_idx]
        ax.set_title(f"{algo} — Sparse\nHER vs No-HER", fontsize=12, fontweight="bold")
        ax.set_xlabel("Timesteps"); ax.set_ylim(-0.05, 1.05); ax.grid(True, alpha=0.3)
        for her_mode in [True, False]:
            key = (algo, "sparse", her_mode)
            if key not in agg_results: continue
            d = agg_results[key]
            ts = np.array(d["timesteps"]); mean = np.array(d["success_mean"]); std = np.array(d["success_std"])
            ax.plot(ts, mean, color=COLORS[algo], lw=2.5, ls="-" if her_mode else "--",
                    label="HER" if her_mode else "No HER")
            ax.fill_between(ts, mean-std, mean+std, color=COLORS[algo], alpha=0.12)
        ax.legend()
    plt.tight_layout()
    fname = os.path.join(output_dir, "her_ablation.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {fname}")


def plot_algo_comparison(agg_results, output_dir):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_title("Algorithm Comparison: HER + Sparse Reward", fontsize=13, fontweight="bold")
    ax.set_xlabel("Timesteps"); ax.set_ylabel("Success Rate")
    ax.set_ylim(-0.05, 1.05); ax.grid(True, alpha=0.3)
    for algo in ALGORITHMS:
        key = (algo, "sparse", True)
        if key not in agg_results: continue
        d = agg_results[key]
        ts = np.array(d["timesteps"]); mean = np.array(d["success_mean"]); std = np.array(d["success_std"])
        lw = 1.5 if algo == "DDPG" else 2.5
        ax.plot(ts, mean, color=COLORS[algo], lw=lw, label=f"{algo}{' (floor)' if algo=='DDPG' else ''}")
        ax.fill_between(ts, mean-std, mean+std, color=COLORS[algo], alpha=0.1)
    ax.legend()
    plt.tight_layout()
    fname = os.path.join(output_dir, "algo_comparison.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {fname}")


# ──────────────────────────────────────────────────────────────────────────────
# 7.  SUMMARY TABLE
# ──────────────────────────────────────────────────────────────────────────────

def print_summary_table(agg_results):
    print("\n" + "="*65)
    print(" RESULTS SUMMARY (mean ± std over 3 seeds)")
    print("="*65)
    print(f"{'Algorithm':<8} {'Reward':<8} {'HER':<6} {'Success':>10} {'±Std':>7} {'Return':>10} {'±Std':>7}")
    print("-"*65)
    for her_mode in HER_MODES:
        for reward_type in REWARD_TYPES:
            for algo in ALGORITHMS:
                key = (algo, reward_type, her_mode)
                if key not in agg_results: continue
                d = agg_results[key]
                print(f"{algo:<8} {reward_type:<8} {'Y' if her_mode else 'N':<6} "
                      f"{d['final_success_mean']:>10.3f} {d['final_success_std']:>7.3f} "
                      f"{d['final_return_mean']:>10.2f} {d['final_return_std']:>7.2f}")
        print("-"*65)


# ──────────────────────────────────────────────────────────────────────────────
# 8.  MAIN ORCHESTRATOR
# ──────────────────────────────────────────────────────────────────────────────

def run_all_experiments(algorithms=None, reward_types=None, her_modes=None,
                        seeds=None, output_dir=None):
    algorithms   = algorithms   or ALGORITHMS
    reward_types = reward_types or REWARD_TYPES
    her_modes    = her_modes    or HER_MODES
    seeds        = seeds        or SEEDS
    output_dir   = output_dir   or OUTPUT_DIR

    os.makedirs(output_dir, exist_ok=True)
    total_runs = len(algorithms) * len(reward_types) * len(her_modes) * len(seeds)
    print(f"\n{'='*60}")
    print(f"  Starting benchmark — {total_runs} total runs")
    print(f"  Output directory: {os.path.abspath(output_dir)}")
    print(f"{'='*60}\n")

    agg_results = {}
    run_count   = 0
    t_start     = time.time()

    for algo in algorithms:
        for reward_type in reward_types:
            for use_her in her_modes:
                key          = (algo, reward_type, use_her)
                seed_results = []
                her_tag      = "her" if use_her else "noher"

                for seed in seeds:
                    run_count += 1
                    run_id      = f"{algo}_{reward_type}_{her_tag}_s{seed}"
                    result_file = os.path.join(output_dir, run_id, "results.json")

                    if os.path.exists(result_file):
                        with open(result_file) as f:
                            r = json.load(f)
                        print(f"  [SKIP — cached] {run_id}")
                        seed_results.append(r)
                        continue

                    elapsed_total = time.time() - t_start
                    eta_per_run   = elapsed_total / max(run_count - 1, 1)
                    remaining     = (total_runs - run_count + 1) * eta_per_run
                    print(f"\n  Run {run_count}/{total_runs} | ETA ≈ {remaining/60:.0f} min remaining")

                    r = run_single(algo=algo, reward_type=reward_type, use_her=use_her,
                                   seed=seed, run_id=run_id, output_dir=output_dir)
                    seed_results.append(r)

                if seed_results:
                    agg_results[key] = aggregate_seeds(seed_results)

    # Save aggregated results
    agg_path = os.path.join(output_dir, "aggregated_results.json")
    with open(agg_path, "w") as f:
        json.dump({f"{k[0]}_{k[1]}_{'her' if k[2] else 'noher'}": v
                   for k, v in agg_results.items()}, f, indent=2)
    print(f"\n  Aggregated results saved to {agg_path}")

    print("\n  Generating plots …")
    plot_success_curves(agg_results, her_mode=True,  output_dir=output_dir)
    plot_success_curves(agg_results, her_mode=False, output_dir=output_dir)
    plot_final_bar_chart(agg_results, output_dir)
    plot_her_ablation(agg_results,   output_dir)
    plot_algo_comparison(agg_results, output_dir)

    print_summary_table(agg_results)
    print(f"\n  Total wall time: {(time.time()-t_start)/60:.1f} min\n")
    return agg_results


# ──────────────────────────────────────────────────────────────────────────────
# 9.  QUICK TEST
# ──────────────────────────────────────────────────────────────────────────────

def quick_test():
    print("\n  ── Quick test: SAC + HER + sparse, 10 k steps ──")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    r = run_single(algo="SAC", reward_type="sparse", use_her=True,
                   seed=0, run_id="QUICKTEST_SAC_sparse_her_s0",
                   output_dir=OUTPUT_DIR)
    print(f"\n  final success rate = {r['final_success_rate']:.2f}")
    print(f"  elapsed            = {r['elapsed_sec']/60:.1f} min")
    print("\n  ✓ Environment + dependencies look good!")


# ──────────────────────────────────────────────────────────────────────────────
# 10.  ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "test"], default="full")
    parser.add_argument("--output_dir", default=OUTPUT_DIR)
    parser.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS)
    args = parser.parse_args()
    TOTAL_TIMESTEPS = args.timesteps
    OUTPUT_DIR      = args.output_dir
    if args.mode == "test":
        quick_test()
    else:
        run_all_experiments(output_dir=args.output_dir)
