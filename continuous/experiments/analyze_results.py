#!/usr/bin/env python3
"""
Statistical Analysis of ICM Exploration Experiments
Analyzes training logs and computes statistics, effect sizes, and comparisons
"""

import os
import sys
import csv
import json
import argparse
import numpy as np
from scipy import stats
from pathlib import Path
import pandas as pd


def load_training_log(log_path):
    """Load training log CSV file"""
    if not os.path.exists(log_path):
        return None

    try:
        df = pd.read_csv(log_path)
        return df
    except Exception as e:
        print(f"Error loading {log_path}: {e}")
        return None


def compute_success_rate(df, window=100):
    """Compute success rate over last N episodes"""
    if df is None or 'success_rate' not in df.columns:
        return 0.0

    # Get last window rows
    last_rows = df.tail(window)
    if 'success_rate' in last_rows.columns:
        return last_rows['success_rate'].mean()

    return 0.0


def compute_sample_efficiency(df):
    """Compute frames to first success"""
    if df is None:
        return None

    # Look for first successful episode
    success_cols = ['success_rate', 'SR', 'success']
    for col in success_cols:
        if col in df.columns:
            success_episodes = df[df[col] > 0]
            if len(success_episodes) > 0:
                return success_episodes.iloc[0]['frames']

    return None  # Never succeeded


def parse_model_name(model_name):
    """Parse model name to extract environment, method, seed"""
    parts = model_name.split('_')

    # Try to extract info
    info = {
        'env': None,
        'method': None,
        'seed': None
    }

    for i, part in enumerate(parts):
        if 'DoorKey' in part:
            # Extract environment
            if i+1 < len(parts):
                info['env'] = f"{part}-{parts[i+1]}"

        if part in ['ppo', 'icm', 'count']:
            info['method'] = part

        if part.startswith('seed'):
            try:
                info['seed'] = int(part.replace('seed', ''))
            except:
                pass

    return info


def collect_experiment_results(base_dir):
    """Collect results from all experiments in directory"""
    results = []

    storage_dir = os.path.join(base_dir, 'storage', os.path.basename(base_dir))

    if not os.path.exists(storage_dir):
        print(f"Storage directory not found: {storage_dir}")
        return results

    # Iterate through all model directories
    for model_dir in os.listdir(storage_dir):
        model_path = os.path.join(storage_dir, model_dir)
        log_csv = os.path.join(model_path, 'log.csv')

        if not os.path.isfile(log_csv):
            continue

        # Load log
        df = load_training_log(log_csv)
        if df is None:
            continue

        # Parse model info
        info = parse_model_name(model_dir)

        # Compute metrics
        success_rate = compute_success_rate(df)
        frames_to_success = compute_sample_efficiency(df)

        results.append({
            'model': model_dir,
            'env': info['env'],
            'method': info['method'],
            'seed': info['seed'],
            'success_rate': success_rate,
            'frames_to_success': frames_to_success,
            'total_frames': df.iloc[-1]['frames'] if 'frames' in df.columns else 0
        })

    return results


def compute_statistics(results_df, group_by=['method', 'env']):
    """Compute summary statistics grouped by method and environment"""
    stats_summary = []

    for group_keys, group_df in results_df.groupby(group_by):
        if isinstance(group_keys, tuple):
            method, env = group_keys
        else:
            method = group_keys
            env = 'all'

        success_rates = group_df['success_rate'].dropna()
        frames_to_success = group_df['frames_to_success'].dropna()

        stats_summary.append({
            'method': method,
            'env': env,
            'n_seeds': len(group_df),
            'success_rate_mean': success_rates.mean(),
            'success_rate_std': success_rates.std(),
            'success_rate_se': success_rates.sem(),
            'frames_to_success_mean': frames_to_success.mean() if len(frames_to_success) > 0 else None,
            'frames_to_success_std': frames_to_success.std() if len(frames_to_success) > 0 else None,
            'n_succeeded': len(frames_to_success)
        })

    return pd.DataFrame(stats_summary)


def cohens_d(group1, group2):
    """Compute Cohen's d effect size"""
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)

    # Pooled standard deviation
    pooled_std = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2))

    # Cohen's d
    d = (np.mean(group1) - np.mean(group2)) / pooled_std

    return d


def perform_comparisons(results_df):
    """Perform pairwise statistical comparisons"""
    comparisons = []

    methods = results_df['method'].unique()
    envs = results_df['env'].unique()

    for env in envs:
        env_data = results_df[results_df['env'] == env]

        # Compare all pairs of methods
        for i, method1 in enumerate(methods):
            for method2 in methods[i+1:]:
                group1 = env_data[env_data['method'] == method1]['success_rate'].dropna()
                group2 = env_data[env_data['method'] == method2]['success_rate'].dropna()

                if len(group1) < 2 or len(group2) < 2:
                    continue

                # T-test
                t_stat, p_value = stats.ttest_ind(group1, group2)

                # Cohen's d
                effect_size = cohens_d(group1, group2)

                # Confidence interval (95%)
                ci_diff = stats.t.interval(
                    0.95,
                    len(group1) + len(group2) - 2,
                    loc=np.mean(group1) - np.mean(group2),
                    scale=stats.sem(np.concatenate([group1, group2]))
                )

                comparisons.append({
                    'env': env,
                    'method1': method1,
                    'method2': method2,
                    'mean_diff': np.mean(group1) - np.mean(group2),
                    't_statistic': t_stat,
                    'p_value': p_value,
                    'significant': p_value < 0.05,
                    'cohens_d': effect_size,
                    'effect_interpretation': interpret_effect_size(abs(effect_size)),
                    'ci_lower': ci_diff[0],
                    'ci_upper': ci_diff[1]
                })

    return pd.DataFrame(comparisons)


def interpret_effect_size(d):
    """Interpret Cohen's d effect size"""
    d = abs(d)
    if d < 0.2:
        return 'negligible'
    elif d < 0.5:
        return 'small'
    elif d < 0.8:
        return 'medium'
    else:
        return 'large'


def generate_report(stats_df, comparisons_df, output_file):
    """Generate text report of analysis"""
    report = []
    report.append("="*80)
    report.append("ICM EXPLORATION EXPERIMENTS - STATISTICAL ANALYSIS")
    report.append("="*80)
    report.append("")

    # Summary statistics
    report.append("SUMMARY STATISTICS")
    report.append("-"*80)
    for _, row in stats_df.iterrows():
        report.append(f"\n{row['method'].upper()} - {row['env']}")
        report.append(f"  N seeds: {row['n_seeds']}")
        report.append(f"  Success Rate: {row['success_rate_mean']:.1%} ± {row['success_rate_std']:.1%}")
        if row['frames_to_success_mean'] is not None:
            report.append(f"  Frames to Success: {row['frames_to_success_mean']:.0f} ± {row['frames_to_success_std']:.0f}")
            report.append(f"  Success Count: {row['n_succeeded']}/{row['n_seeds']}")

    report.append("\n")
    report.append("="*80)
    report.append("PAIRWISE COMPARISONS")
    report.append("="*80)

    for _, row in comparisons_df.iterrows():
        report.append(f"\n{row['env']}: {row['method1']} vs {row['method2']}")
        report.append(f"  Mean Difference: {row['mean_diff']:.1%}")
        report.append(f"  t-statistic: {row['t_statistic']:.3f}, p-value: {row['p_value']:.4f} {'***' if row['p_value'] < 0.001 else '**' if row['p_value'] < 0.01 else '*' if row['p_value'] < 0.05 else 'ns'}")
        report.append(f"  Cohen's d: {row['cohens_d']:.3f} ({row['effect_interpretation']})")
        report.append(f"  95% CI: [{row['ci_lower']:.1%}, {row['ci_upper']:.1%}]")

    report.append("\n")
    report.append("="*80)
    report.append("INTERPRETATION")
    report.append("="*80)
    report.append("* p < 0.05: *, p < 0.01: **, p < 0.001: ***, ns: not significant")
    report.append("Effect sizes: negligible < 0.2, small < 0.5, medium < 0.8, large >= 0.8")

    # Write report
    with open(output_file, 'w') as f:
        f.write('\n'.join(report))

    return '\n'.join(report)


def main():
    parser = argparse.ArgumentParser(description="Analyze ICM experiment results")
    parser.add_argument("results_dir", help="Results directory containing experiment data")
    parser.add_argument("--output", default="analysis_report.txt", help="Output report file")
    args = parser.parse_args()

    if not os.path.exists(args.results_dir):
        print(f"Error: Results directory not found: {args.results_dir}")
        sys.exit(1)

    print("Collecting experiment results...")
    results = collect_experiment_results(args.results_dir)

    if not results:
        print("No results found!")
        sys.exit(1)

    results_df = pd.DataFrame(results)
    print(f"Found {len(results)} experiments")

    # Compute statistics
    print("\nComputing statistics...")
    stats_df = compute_statistics(results_df)

    # Perform comparisons
    print("Performing statistical comparisons...")
    comparisons_df = perform_comparisons(results_df)

    # Generate report
    output_path = os.path.join(args.results_dir, args.output)
    print(f"\nGenerating report: {output_path}")
    report = generate_report(stats_df, comparisons_df, output_path)

    # Save detailed results as JSON
    json_path = os.path.join(args.results_dir, "analysis_detailed.json")
    analysis_data = {
        'summary_statistics': stats_df.to_dict('records'),
        'comparisons': comparisons_df.to_dict('records'),
        'raw_results': results
    }
    with open(json_path, 'w') as f:
        json.dump(analysis_data, f, indent=2)

    print(f"\n✅ Analysis complete!")
    print(f"   Report: {output_path}")
    print(f"   Detailed data: {json_path}")
    print("\n" + report)


if __name__ == "__main__":
    main()
