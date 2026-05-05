#!/usr/bin/env python3
"""
Main Continuous Experiments Runner

Runs baseline comparison experiments on continuous environments:
- PointMaze (4 distances)
- SimplifiedAntMaze (3 distances)

Compares 3 methods:
1. PPO (baseline)
2. Pseudo-Count (state hashing)
3. ICM (curiosity)
"""

import argparse
import subprocess
import json
import os
from datetime import datetime
import time

def run_experiment(algo, env, seed, frames, ir_coef, bins, folder_name):
    """Run a single experiment."""

    cmd = [
        "python", "-m", "scripts.train",
        "--algo", algo,
        "--env", env,
        "--frames", str(frames),
        "--seed", str(seed),
        "--folder-name", folder_name,
        "--entropy-coef", "0.0005",
        "--lr", "0.0001",
        "--procs", "4",
        "--save-interval", "0",
        "--no-wandb"
    ]

    # Add intrinsic reward if not baseline PPO
    if algo != "ppo":
        cmd.extend(["--ir-coef", str(ir_coef)])

    # Add bins for pseudo-count
    if algo == "ppo_pseudo_count":
        cmd.extend(["--bins", str(bins)])

    print(f"Running: {algo} on {env}, seed={seed}")
    print(f"Command: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=True, text=True)

    return {
        'algo': algo,
        'env': env,
        'seed': seed,
        'returncode': result.returncode,
        'success': result.returncode == 0
    }


def main():
    parser = argparse.ArgumentParser(description="Continuous Main Experiments")

    parser.add_argument("--environments", nargs='+', type=str,
                        default=["PointMaze-d10-v0"],
                        help="Environments to test")

    parser.add_argument("--methods", nargs='+', type=str,
                        default=["ppo", "pseudo_count", "icm"],
                        choices=["ppo", "pseudo_count", "icm"],
                        help="Methods to compare")

    parser.add_argument("--seeds", nargs='+', type=int,
                        default=[1, 2, 3, 4, 5],
                        help="Random seeds")

    parser.add_argument("--frames", type=int, default=500000,
                        help="Training frames (500k for PointMaze, 1M for AntMaze)")

    parser.add_argument("--ir-coef", type=float, default=0.005,
                        help="Intrinsic reward coefficient")

    parser.add_argument("--bins", type=int, default=10,
                        help="Bins for pseudo-count")

    args = parser.parse_args()

    # Map method names to algorithms
    algo_map = {
        "ppo": "ppo",
        "pseudo_count": "ppo_pseudo_count",
        "icm": "ppo_icm_alain"
    }

    # Create results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_name = f"results_continuous_{timestamp}"

    print("="*70)
    print("CONTINUOUS MAIN EXPERIMENTS")
    print("="*70)
    print(f"Environments: {args.environments}")
    print(f"Methods: {args.methods}")
    print(f"Seeds: {args.seeds}")
    print(f"Frames per run: {args.frames:,}")
    print(f"Total experiments: {len(args.environments) * len(args.methods) * len(args.seeds)}")
    print(f"Results folder: storage/{folder_name}")
    print("="*70)

    # Confirm with user
    response = input("\nStart experiments? (y/n): ")
    if response.lower() != 'y':
        print("Aborted.")
        return

    # Run experiments
    results = []
    total = len(args.environments) * len(args.methods) * len(args.seeds)
    count = 0

    for env in args.environments:
        for method in args.methods:
            algo = algo_map[method]

            for seed in args.seeds:
                count += 1
                print(f"\n[{count}/{total}] {env}, {method}, seed={seed}")
                print("-" * 70)

                start_time = time.time()

                result = run_experiment(
                    algo=algo,
                    env=env,
                    seed=seed,
                    frames=args.frames,
                    ir_coef=args.ir_coef,
                    bins=args.bins,
                    folder_name=folder_name
                )

                elapsed = time.time() - start_time
                result['time_seconds'] = elapsed

                results.append(result)

                if result['success']:
                    print(f"✅ Completed in {elapsed/60:.1f} minutes")
                else:
                    print(f"❌ Failed")

    # Save summary
    summary = {
        'config': {
            'environments': args.environments,
            'methods': args.methods,
            'seeds': args.seeds,
            'frames': args.frames,
            'ir_coef': args.ir_coef,
            'bins': args.bins,
            'folder_name': folder_name,
            'timestamp': timestamp
        },
        'results': results,
        'total_experiments': total,
        'successful': sum(1 for r in results if r['success']),
        'failed': sum(1 for r in results if not r['success'])
    }

    summary_file = f"experiments/continuous_main_summary_{timestamp}.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "="*70)
    print("EXPERIMENTS COMPLETE")
    print("="*70)
    print(f"Successful: {summary['successful']}/{total}")
    print(f"Failed: {summary['failed']}/{total}")
    print(f"Summary saved to: {summary_file}")
    print("\nAnalyze results with:")
    print(f"  python experiments/analyze_results.py storage/{folder_name}")
    print("="*70)


if __name__ == "__main__":
    main()
