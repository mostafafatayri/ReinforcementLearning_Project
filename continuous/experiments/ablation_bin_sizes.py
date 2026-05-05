#!/usr/bin/env python3
"""
Ablation Study: Bin Size Sensitivity for Pseudo-Count Exploration

Tests how bin granularity affects pseudo-count exploration performance.

Research Question:
- What is the optimal bin size for state hashing?
- Too coarse: Different states get same hash (poor discrimination)
- Too fine: Every state is unique (no generalization)

Bin sizes to test: 5, 10, 15, 20, 30, 50
"""

import argparse
import subprocess
import json
import os
from datetime import datetime
import time

def run_experiment(env, bins, seed, frames, ir_coef, folder_name):
    """Run a single pseudo-count experiment with specific bin size."""

    cmd = [
        "python", "-m", "scripts.train",
        "--algo", "ppo_pseudo_count",
        "--env", env,
        "--frames", str(frames),
        "--seed", str(seed),
        "--folder-name", folder_name,
        "--ir-coef", str(ir_coef),
        "--bins", str(bins),  # KEY PARAMETER
        "--entropy-coef", "0.0005",
        "--lr", "0.0001",
        "--procs", "4",
        "--save-interval", "0",
        "--no-wandb"
    ]

    print(f"Running: bins={bins}, seed={seed}")
    print(f"Command: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=True, text=True)

    return {
        'bins': bins,
        'seed': seed,
        'returncode': result.returncode,
        'success': result.returncode == 0
    }


def main():
    parser = argparse.ArgumentParser(description="Bin Size Ablation Study")

    parser.add_argument("--environment", type=str, default="PointMaze-d10-v0",
                        choices=["PointMaze-d5-v0", "PointMaze-d10-v0",
                                "PointMaze-d15-v0", "PointMaze-d20-v0"],
                        help="Environment to test on")

    parser.add_argument("--bin-sizes", nargs='+', type=int,
                        default=[5, 10, 15, 20, 30, 50],
                        help="Bin sizes to test (e.g., 5 10 20)")

    parser.add_argument("--seeds", nargs='+', type=int,
                        default=[1, 2, 3],
                        help="Random seeds")

    parser.add_argument("--frames", type=int, default=500000,
                        help="Training frames per experiment")

    parser.add_argument("--ir-coef", type=float, default=0.005,
                        help="Intrinsic reward coefficient")

    args = parser.parse_args()

    # Create results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_name = f"ablation_bins_{timestamp}"

    print("="*70)
    print("BIN SIZE ABLATION STUDY")
    print("="*70)
    print(f"Environment: {args.environment}")
    print(f"Bin sizes: {args.bin_sizes}")
    print(f"Seeds: {args.seeds}")
    print(f"Frames per run: {args.frames:,}")
    print(f"Total experiments: {len(args.bin_sizes) * len(args.seeds)}")
    print(f"Results folder: storage/{folder_name}")
    print("="*70)

    # Confirm with user
    response = input("\nStart experiments? (y/n): ")
    if response.lower() != 'y':
        print("Aborted.")
        return

    # Run experiments
    results = []
    total = len(args.bin_sizes) * len(args.seeds)
    count = 0

    for bins in args.bin_sizes:
        for seed in args.seeds:
            count += 1
            print(f"\n[{count}/{total}] Bins={bins}, Seed={seed}")
            print("-" * 70)

            start_time = time.time()

            result = run_experiment(
                env=args.environment,
                bins=bins,
                seed=seed,
                frames=args.frames,
                ir_coef=args.ir_coef,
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
            'environment': args.environment,
            'bin_sizes': args.bin_sizes,
            'seeds': args.seeds,
            'frames': args.frames,
            'ir_coef': args.ir_coef,
            'folder_name': folder_name,
            'timestamp': timestamp
        },
        'results': results,
        'total_experiments': total,
        'successful': sum(1 for r in results if r['success']),
        'failed': sum(1 for r in results if not r['success'])
    }

    summary_file = f"experiments/ablation_bins_summary_{timestamp}.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "="*70)
    print("ABLATION STUDY COMPLETE")
    print("="*70)
    print(f"Successful: {summary['successful']}/{total}")
    print(f"Failed: {summary['failed']}/{total}")
    print(f"Summary saved to: {summary_file}")
    print("\nAnalyze results with:")
    print(f"  python experiments/analyze_results.py storage/{folder_name}")
    print("="*70)


if __name__ == "__main__":
    main()
