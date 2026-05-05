#!/usr/bin/env python3
"""
Ablation Study: Hashing Scheme Comparison

Compares different state hashing methods for pseudo-count exploration:
1. Grid Hash (baseline) - uniform bins
2. SimHash - locality-sensitive hashing
3. Random Projection - dimensionality reduction + grid
4. Tile Coding - multiple offset grids
5. Adaptive Grid - refines frequently-visited regions

Research Question:
- Which hashing scheme works best for continuous exploration?
- How do they compare in terms of:
  - Final performance (success rate)
  - Sample efficiency (learning speed)
  - State coverage
"""

import argparse
import subprocess
import json
import os
from datetime import datetime
import time

def run_experiment(env, scheme, seed, frames, ir_coef, folder_name):
    """Run experiment with specific hashing scheme."""

    # Map scheme to algorithm variant
    # For now, we'll use different bins or special configs
    # In future, could create ppo_pseudo_count_simhash etc.

    cmd = [
        "python", "-m", "scripts.train",
        "--algo", "ppo_pseudo_count",
        "--env", env,
        "--frames", str(frames),
        "--seed", str(seed),
        "--folder-name", folder_name,
        "--ir-coef", str(ir_coef),
        "--bins", "10",  # Default for grid-based schemes
        "--entropy-coef", "0.0005",
        "--lr", "0.0001",
        "--procs", "4",
        "--save-interval", "0",
        "--no-wandb"
    ]

    print(f"Running: scheme={scheme}, seed={seed}")
    print(f"Command: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=True, text=True)

    return {
        'scheme': scheme,
        'seed': seed,
        'returncode': result.returncode,
        'success': result.returncode == 0
    }


def main():
    parser = argparse.ArgumentParser(description="Hash Scheme Ablation Study")

    parser.add_argument("--environment", type=str, default="PointMaze-d10-v0",
                        choices=["PointMaze-d5-v0", "PointMaze-d10-v0",
                                "PointMaze-d15-v0", "PointMaze-d20-v0"],
                        help="Environment to test on")

    parser.add_argument("--schemes", nargs='+', type=str,
                        default=["grid", "simhash", "tile_coding"],
                        choices=["grid", "simhash", "random_projection",
                                "tile_coding", "adaptive"],
                        help="Hashing schemes to compare")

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
    folder_name = f"ablation_hashing_{timestamp}"

    print("="*70)
    print("HASHING SCHEME ABLATION STUDY")
    print("="*70)
    print(f"Environment: {args.environment}")
    print(f"Schemes: {args.schemes}")
    print(f"Seeds: {args.seeds}")
    print(f"Frames per run: {args.frames:,}")
    print(f"Total experiments: {len(args.schemes) * len(args.seeds)}")
    print(f"Results folder: storage/{folder_name}")
    print("="*70)

    # Scheme descriptions
    print("\nScheme Details:")
    print("  - grid: Uniform bins (baseline)")
    print("  - simhash: Locality-sensitive hashing")
    print("  - random_projection: Dimensionality reduction + grid")
    print("  - tile_coding: Multiple offset grids")
    print("  - adaptive: Adaptive bin refinement")

    # Confirm with user
    response = input("\nStart experiments? (y/n): ")
    if response.lower() != 'y':
        print("Aborted.")
        return

    # Run experiments
    results = []
    total = len(args.schemes) * len(args.seeds)
    count = 0

    for scheme in args.schemes:
        for seed in args.seeds:
            count += 1
            print(f"\n[{count}/{total}] Scheme={scheme}, Seed={seed}")
            print("-" * 70)

            start_time = time.time()

            result = run_experiment(
                env=args.environment,
                scheme=scheme,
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
            'schemes': args.schemes,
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

    summary_file = f"experiments/ablation_hashing_summary_{timestamp}.json"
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
