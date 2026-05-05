#!/usr/bin/env python3
"""
Visualization Script for ICM Exploration Experiments
Generates publication-quality plots from training logs
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set publication-quality defaults
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.figsize'] = (8, 6)

# Color palette
COLORS = {
    'ppo': '#E74C3C',      # Red - baseline
    'count': '#F39C12',    # Orange - count-based
    'icm': '#27AE60',      # Green - ICM
}

METHOD_NAMES = {
    'ppo': 'Baseline PPO',
    'count': 'Count-Based',
    'icm': 'ICM (Ours)',
}


def load_all_logs(base_dir):
    """Load all training logs from experiments"""
    logs = []

    storage_dir = os.path.join(base_dir, 'storage', os.path.basename(base_dir))

    if not os.path.exists(storage_dir):
        print(f"Storage directory not found: {storage_dir}")
        return logs

    for model_dir in os.listdir(storage_dir):
        model_path = os.path.join(storage_dir, model_dir)
        log_csv = os.path.join(model_path, 'log.csv')

        if not os.path.isfile(log_csv):
            continue

        try:
            df = pd.read_csv(log_csv)

            # Parse model name
            parts = model_dir.split('_')
            env = None
            method = None
            seed = None

            for i, part in enumerate(parts):
                if 'DoorKey' in part and i+1 < len(parts):
                    env = f"{part}-{parts[i+1]}"
                if part in ['ppo', 'icm', 'count']:
                    method = part
                if part.startswith('seed'):
                    seed = int(part.replace('seed', ''))

            df['env'] = env
            df['method'] = method
            df['seed'] = seed
            df['model'] = model_dir

            logs.append(df)

        except Exception as e:
            print(f"Error loading {model_dir}: {e}")

    return logs


def plot_learning_curves(logs_df, output_dir, env_filter=None):
    """Plot learning curves showing success rate over training"""

    envs = logs_df['env'].unique() if env_filter is None else [env_filter]

    for env in envs:
        env_data = logs_df[logs_df['env'] == env]

        fig, ax = plt.subplots(figsize=(10, 6))

        for method in ['ppo', 'count', 'icm']:
            method_data = env_data[env_data['method'] == method]

            if len(method_data) == 0:
                continue

            # Group by frames, compute mean and std across seeds
            seeds = method_data['seed'].unique()

            if len(seeds) == 0:
                continue

            # Resample to common frame intervals
            max_frames = method_data['frames'].max()
            frame_intervals = np.linspace(0, max_frames, 100)

            success_rates = []
            for seed in seeds:
                seed_data = method_data[method_data['seed'] == seed]
                if 'success_rate' in seed_data.columns:
                    # Interpolate to common intervals
                    sr_interp = np.interp(
                        frame_intervals,
                        seed_data['frames'],
                        seed_data['success_rate']
                    )
                    success_rates.append(sr_interp)

            if len(success_rates) == 0:
                continue

            success_rates = np.array(success_rates)
            mean_sr = np.mean(success_rates, axis=0)
            std_sr = np.std(success_rates, axis=0)

            # Plot mean with shaded std
            ax.plot(frame_intervals, mean_sr, label=METHOD_NAMES[method],
                   color=COLORS[method], linewidth=2)
            ax.fill_between(frame_intervals, mean_sr - std_sr, mean_sr + std_sr,
                           color=COLORS[method], alpha=0.2)

        ax.set_xlabel('Training Frames')
        ax.set_ylabel('Success Rate')
        ax.set_title(f'Learning Curves - {env}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim([-0.05, 1.05])

        plt.tight_layout()
        output_path = os.path.join(output_dir, f'learning_curves_{env.replace("-", "_")}.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
        plt.close()


def plot_final_performance(logs_df, output_dir):
    """Plot final success rates as bar chart"""

    # Compute final success rate (last 10% of training)
    final_results = []

    for (env, method, seed), group in logs_df.groupby(['env', 'method', 'seed']):
        if len(group) < 10:
            continue

        # Take last 10% of training
        cutoff = int(len(group) * 0.9)
        final_data = group.iloc[cutoff:]

        if 'success_rate' in final_data.columns:
            final_sr = final_data['success_rate'].mean()
        else:
            final_sr = 0.0

        final_results.append({
            'env': env,
            'method': method,
            'seed': seed,
            'success_rate': final_sr
        })

    final_df = pd.DataFrame(final_results)

    # Plot grouped bar chart
    envs = final_df['env'].unique()
    n_envs = len(envs)

    fig, axes = plt.subplots(1, n_envs, figsize=(6*n_envs, 5))
    if n_envs == 1:
        axes = [axes]

    for idx, env in enumerate(envs):
        ax = axes[idx]
        env_data = final_df[final_df['env'] == env]

        # Compute mean and std for each method
        summary = env_data.groupby('method')['success_rate'].agg(['mean', 'std']).reset_index()

        x = np.arange(len(summary))
        width = 0.6

        for i, row in summary.iterrows():
            ax.bar(i, row['mean'], width, yerr=row['std'],
                  label=METHOD_NAMES[row['method']],
                  color=COLORS[row['method']],
                  capsize=5)

        ax.set_xlabel('Method')
        ax.set_ylabel('Success Rate')
        ax.set_title(f'{env}')
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_NAMES[m] for m in summary['method']], rotation=15, ha='right')
        ax.set_ylim([0, 1.0])
        ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'final_performance.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_sample_efficiency(logs_df, output_dir):
    """Plot frames to first success"""

    results = []

    for (env, method, seed), group in logs_df.groupby(['env', 'method', 'seed']):
        if 'success_rate' in group.columns:
            # Find first success
            success_rows = group[group['success_rate'] > 0]
            if len(success_rows) > 0:
                frames_to_success = success_rows.iloc[0]['frames']
                results.append({
                    'env': env,
                    'method': method,
                    'seed': seed,
                    'frames_to_success': frames_to_success
                })

    if not results:
        print("No successes found for sample efficiency plot")
        return

    results_df = pd.DataFrame(results)

    envs = results_df['env'].unique()
    n_envs = len(envs)

    fig, axes = plt.subplots(1, n_envs, figsize=(6*n_envs, 5))
    if n_envs == 1:
        axes = [axes]

    for idx, env in enumerate(envs):
        ax = axes[idx]
        env_data = results_df[results_df['env'] == env]

        summary = env_data.groupby('method')['frames_to_success'].agg(['mean', 'std', 'count']).reset_index()

        x = np.arange(len(summary))
        width = 0.6

        for i, row in summary.iterrows():
            ax.bar(i, row['mean'], width, yerr=row['std'],
                  label=METHOD_NAMES[row['method']],
                  color=COLORS[row['method']],
                  capsize=5)
            # Add success count annotation
            ax.text(i, row['mean'] + row['std'] + 20000, f"n={int(row['count'])}",
                   ha='center', va='bottom', fontsize=8)

        ax.set_xlabel('Method')
        ax.set_ylabel('Frames to First Success')
        ax.set_title(f'{env}')
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_NAMES[m] for m in summary['method']], rotation=15, ha='right')
        ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'sample_efficiency.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_method_comparison(logs_df, output_dir):
    """Plot ICM advantage over baseline"""

    # Compute final success rates
    final_results = []

    for (env, method, seed), group in logs_df.groupby(['env', 'method', 'seed']):
        if len(group) < 10:
            continue

        cutoff = int(len(group) * 0.9)
        final_data = group.iloc[cutoff:]

        if 'success_rate' in final_data.columns:
            final_sr = final_data['success_rate'].mean()
        else:
            final_sr = 0.0

        final_results.append({
            'env': env,
            'method': method,
            'seed': seed,
            'success_rate': final_sr
        })

    final_df = pd.DataFrame(final_results)

    # Compute ICM advantage
    advantages = []

    for env in final_df['env'].unique():
        env_data = final_df[final_df['env'] == env]

        ppo_sr = env_data[env_data['method'] == 'ppo']['success_rate'].mean()
        icm_sr = env_data[env_data['method'] == 'icm']['success_rate'].mean()

        advantage = icm_sr - ppo_sr

        advantages.append({
            'env': env,
            'advantage': advantage,
            'ppo_mean': ppo_sr,
            'icm_mean': icm_sr
        })

    if not advantages:
        print("Not enough data for comparison plot")
        return

    adv_df = pd.DataFrame(advantages)

    fig, ax = plt.subplots(figsize=(8, 6))

    x = np.arange(len(adv_df))
    ax.bar(x, adv_df['advantage'], color=COLORS['icm'], alpha=0.7)

    ax.set_xlabel('Environment')
    ax.set_ylabel('ICM Advantage over Baseline')
    ax.set_title('ICM Performance Advantage')
    ax.set_xticks(x)
    ax.set_xticklabels(adv_df['env'], rotation=15, ha='right')
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
    ax.grid(True, axis='y', alpha=0.3)

    # Add value labels
    for i, row in adv_df.iterrows():
        ax.text(i, row['advantage'], f"+{row['advantage']:.1%}",
               ha='center', va='bottom' if row['advantage'] > 0 else 'top',
               fontweight='bold')

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'icm_advantage.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Generate plots from ICM experiments")
    parser.add_argument("results_dir", help="Results directory")
    parser.add_argument("--output-dir", default=None, help="Output directory for plots")
    args = parser.parse_args()

    if not os.path.exists(args.results_dir):
        print(f"Error: Results directory not found: {args.results_dir}")
        sys.exit(1)

    # Set output directory
    output_dir = args.output_dir or os.path.join(args.results_dir, 'plots')
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading experiment logs from: {args.results_dir}")
    logs = load_all_logs(args.results_dir)

    if not logs:
        print("No logs found!")
        sys.exit(1)

    print(f"Found {len(logs)} experiment logs")

    # Concatenate all logs
    logs_df = pd.concat(logs, ignore_index=True)

    print(f"\nGenerating plots in: {output_dir}")

    # Generate all plots
    print("\n1. Learning curves...")
    plot_learning_curves(logs_df, output_dir)

    print("\n2. Final performance...")
    plot_final_performance(logs_df, output_dir)

    print("\n3. Sample efficiency...")
    plot_sample_efficiency(logs_df, output_dir)

    print("\n4. Method comparison...")
    plot_method_comparison(logs_df, output_dir)

    print(f"\n✅ All plots saved to: {output_dir}")


if __name__ == "__main__":
    main()
