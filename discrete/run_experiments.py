"""
Automated Experiment Runner

Runs all exploration methods on all environments with multiple seeds.
Saves results and generates summary statistics.

Usage:
    # Run all experiments (full comparison)
    python run_all_experiments.py

    # Run specific method on all environments
    python run_all_experiments.py --method icm

    # Run specific environment with all methods
    python run_all_experiments.py --env maze

    # Quick test (fewer episodes and seeds)
    python run_all_experiments.py --quick

    # Custom configuration
    python run_all_experiments.py --episodes 300 --seeds 3
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import argparse
import json
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
import time

from agents import DQNAgent, ReplayBuffer
from exploration_modules import (
    EpsilonGreedyExploration,
    CountBasedExploration,
    ICMExploration
)
from environments import SparseMaze, SparseCartPole, VerySparsCartPole


def create_environment(env_name: str):
    """Create environment by name"""
    if env_name == 'maze':
        return SparseMaze(size=10)
    elif env_name == 'cartpole':
        return SparseCartPole(reward_mode='threshold', threshold_steps=100)
    elif env_name == 'cartpole_sparse':
        return VerySparsCartPole()
    else:
        raise ValueError(f"Unknown environment: {env_name}")


def create_exploration_strategy(method: str, state_dim: int, action_dim: int, device: str):
    """Create exploration strategy by name"""
    if method == 'epsilon_greedy':
        return EpsilonGreedyExploration(
            epsilon_start=1.0,
            epsilon_end=0.1,
            epsilon_decay=5000
        )
    elif method == 'count_based':
        return CountBasedExploration(
            beta=0.1,
            epsilon_start=1.0,
            epsilon_end=0.1,
            epsilon_decay=5000,
            state_bins=20
        )
    elif method == 'icm':
        return ICMExploration(
            state_dim=state_dim,
            action_dim=action_dim,
            feature_dim=64,
            beta=0.2,
            lr=1e-3,
            eta=0.2,
            epsilon_start=1.0,
            epsilon_end=0.1,
            epsilon_decay=5000,
            device=device
        )
    else:
        raise ValueError(f"Unknown method: {method}")


def train_single_run(
    env,
    agent,
    exploration_strategy,
    num_episodes: int,
    batch_size: int,
    target_update_freq: int,
    device: str,
    verbose: bool = False
):
    """
    Train agent for a single run

    Returns:
        Dictionary with results
    """
    replay_buffer = ReplayBuffer(capacity=10000)

    episode_rewards = []
    episode_lengths = []
    episode_success = []  # Track success per episode
    first_success_episode = None

    iterator = range(num_episodes)
    if verbose:
        iterator = tqdm(iterator, desc="Training", leave=False)

    for episode in iterator:
        state = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False

        while not done:
            # Select action
            action = exploration_strategy.select_action(agent, state)

            # Step environment
            next_state, extrinsic_reward, done, info = env.step(action)

            # Get intrinsic reward
            intrinsic_reward = exploration_strategy.get_intrinsic_reward(
                state, action, next_state
            )

            # Total reward
            total_reward = extrinsic_reward + intrinsic_reward

            # Store transition
            replay_buffer.add(state, action, total_reward, next_state, done)

            # Train
            if replay_buffer.is_ready(batch_size):
                batch = replay_buffer.sample(batch_size, device=device)
                states, actions, rewards, next_states, dones = batch

                # DQN update
                agent.train_step(states, actions, rewards, next_states, dones)

                # ICM update
                if hasattr(exploration_strategy, 'update') and isinstance(exploration_strategy, ICMExploration):
                    exploration_strategy.update(states, actions, next_states)

            state = next_state
            episode_reward += extrinsic_reward
            episode_length += 1

        # Update target network
        if episode % target_update_freq == 0:
            agent.update_target_network()

        # Track success
        success = episode_reward > 0 or episode_length > 195
        episode_success.append(success)

        # Track first success
        if success and first_success_episode is None:
            first_success_episode = episode

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

    return {
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths,
        'episode_success': episode_success,
        'success_rate': np.mean(episode_success),
        'first_success_episode': first_success_episode,
        'final_avg_reward': np.mean(episode_rewards[-50:]),
        'final_avg_length': np.mean(episode_lengths[-50:])
    }


def run_experiment(
    method: str,
    env_name: str,
    num_episodes: int,
    num_seeds: int,
    device: str,
    save_dir: Path,
    verbose: bool = True
):
    """
    Run experiment for one method on one environment with multiple seeds

    Args:
        method: Exploration method name
        env_name: Environment name
        num_episodes: Episodes per run
        num_seeds: Number of random seeds
        device: torch device
        save_dir: Directory to save results
        verbose: Print progress

    Returns:
        Dictionary with aggregated results
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Running: {method} on {env_name}")
        print(f"Episodes: {num_episodes}, Seeds: {num_seeds}")
        print(f"{'='*60}")

    all_results = []
    start_time = time.time()

    for seed in range(num_seeds):
        if verbose:
            print(f"\n--- Seed {seed+1}/{num_seeds} ---")

        # Set random seed
        np.random.seed(seed)
        torch.manual_seed(seed)

        # Create environment
        env = create_environment(env_name)

        # Create agent
        agent = DQNAgent(
            state_dim=env.observation_space_dim,
            action_dim=env.action_space_dim,
            lr=1e-3,
            gamma=0.99,
            device=device
        )

        # Create exploration strategy
        exploration_strategy = create_exploration_strategy(
            method, env.observation_space_dim, env.action_space_dim, device
        )

        # Train
        results = train_single_run(
            env=env,
            agent=agent,
            exploration_strategy=exploration_strategy,
            num_episodes=num_episodes,
            batch_size=32,
            target_update_freq=10,
            device=device,
            verbose=verbose
        )

        results['seed'] = seed
        all_results.append(results)

        if verbose:
            print(f"  Success rate: {results['success_rate']:.2%}")
            print(f"  Final avg reward: {results['final_avg_reward']:.2f}")
            print(f"  First success: {results['first_success_episode']}")

    elapsed_time = time.time() - start_time

    # Aggregate results across seeds
    aggregated = aggregate_results(all_results)
    aggregated['method'] = method
    aggregated['environment'] = env_name
    aggregated['num_episodes'] = num_episodes
    aggregated['num_seeds'] = num_seeds
    aggregated['elapsed_time'] = elapsed_time

    # Save results
    save_results(aggregated, all_results, method, env_name, save_dir)

    if verbose:
        print(f"\n{'='*60}")
        print(f"Completed in {elapsed_time:.1f}s")
        print(f"Success Rate: {aggregated['success_rate_mean']:.2%} ± {aggregated['success_rate_std']:.2%}")
        print(f"{'='*60}")

    return aggregated


def aggregate_results(all_results):
    """Aggregate results across multiple seeds"""
    # Extract metrics
    success_rates = [r['success_rate'] for r in all_results]
    final_rewards = [r['final_avg_reward'] for r in all_results]
    final_lengths = [r['final_avg_length'] for r in all_results]
    first_success = [r['first_success_episode'] for r in all_results if r['first_success_episode'] is not None]

    # Compute statistics
    aggregated = {
        'success_rate_mean': np.mean(success_rates),
        'success_rate_std': np.std(success_rates),
        'final_reward_mean': np.mean(final_rewards),
        'final_reward_std': np.std(final_rewards),
        'final_length_mean': np.mean(final_lengths),
        'final_length_std': np.std(final_lengths),
        'first_success_mean': np.mean(first_success) if first_success else None,
        'first_success_std': np.std(first_success) if first_success else None,
    }

    # Average learning curves across seeds
    num_episodes = len(all_results[0]['episode_rewards'])
    avg_rewards = np.zeros(num_episodes)
    avg_lengths = np.zeros(num_episodes)

    for results in all_results:
        avg_rewards += np.array(results['episode_rewards'])
        avg_lengths += np.array(results['episode_lengths'])

    avg_rewards /= len(all_results)
    avg_lengths /= len(all_results)

    aggregated['avg_episode_rewards'] = avg_rewards.tolist()
    aggregated['avg_episode_lengths'] = avg_lengths.tolist()

    return aggregated


def save_results(aggregated, all_results, method, env_name, save_dir):
    """Save results to files"""
    # Create save directory
    save_dir.mkdir(parents=True, exist_ok=True)

    # Save aggregated results
    filename = f"{method}_{env_name}_aggregated.json"
    with open(save_dir / filename, 'w') as f:
        json.dump(aggregated, f, indent=2)

    # Save individual seed results
    filename = f"{method}_{env_name}_all_seeds.json"
    with open(save_dir / filename, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"Results saved to {save_dir}")


def generate_summary_table(results_list, save_dir):
    """Generate summary table of all results"""
    print("\n" + "="*80)
    print("SUMMARY TABLE")
    print("="*80)

    # Print header
    print(f"{'Method':<15} {'Environment':<18} {'Success Rate':<20} {'First Success':<20}")
    print("-"*80)

    # Print results
    for result in results_list:
        method = result['method']
        env = result['environment']
        success_rate = f"{result['success_rate_mean']:.1%} ± {result['success_rate_std']:.1%}"

        if result['first_success_mean'] is not None:
            first_success = f"{result['first_success_mean']:.0f} ± {result['first_success_std']:.0f}"
        else:
            first_success = "N/A"

        print(f"{method:<15} {env:<18} {success_rate:<20} {first_success:<20}")

    print("="*80)

    # Save to file
    summary_file = save_dir / "summary.txt"
    with open(summary_file, 'w') as f:
        f.write("EXPERIMENT SUMMARY\n")
        f.write("="*80 + "\n\n")
        f.write(f"{'Method':<15} {'Environment':<18} {'Success Rate':<20} {'First Success':<20}\n")
        f.write("-"*80 + "\n")

        for result in results_list:
            method = result['method']
            env = result['environment']
            success_rate = f"{result['success_rate_mean']:.1%} ± {result['success_rate_std']:.1%}"

            if result['first_success_mean'] is not None:
                first_success = f"{result['first_success_mean']:.0f} ± {result['first_success_std']:.0f}"
            else:
                first_success = "N/A"

            f.write(f"{method:<15} {env:<18} {success_rate:<20} {first_success:<20}\n")

    print(f"\nSummary saved to {summary_file}")


def main():
    parser = argparse.ArgumentParser(description="Run all exploration experiments")
    parser.add_argument('--method', type=str, default=None,
                        choices=['epsilon_greedy', 'count_based', 'icm'],
                        help='Run only this method (default: all)')
    parser.add_argument('--env', type=str, default=None,
                        choices=['maze', 'cartpole', 'cartpole_sparse'],
                        help='Run only this environment (default: all)')
    parser.add_argument('--episodes', type=int, default=500,
                        help='Episodes per run (default: 500)')
    parser.add_argument('--seeds', type=int, default=5,
                        help='Number of random seeds (default: 5)')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device (cpu or cuda)')
    parser.add_argument('--quick', action='store_true',
                        help='Quick test: 100 episodes, 2 seeds')
    parser.add_argument('--output-dir', type=str, default='results',
                        help='Output directory (default: results/)')
    args = parser.parse_args()

    # Quick mode
    if args.quick:
        args.episodes = 100
        args.seeds = 2
        print("\n*** QUICK MODE: 100 episodes, 2 seeds ***\n")

    # Define experiments to run
    methods = [args.method] if args.method else ['epsilon_greedy', 'count_based', 'icm']
    environments = [args.env] if args.env else ['maze', 'cartpole']

    # Create output directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = Path(args.output_dir) / f"experiment_{timestamp}"
    save_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*80)
    print("AUTOMATED EXPERIMENT RUNNER")
    print("="*80)
    print(f"Methods: {methods}")
    print(f"Environments: {environments}")
    print(f"Episodes per run: {args.episodes}")
    print(f"Seeds per condition: {args.seeds}")
    print(f"Total runs: {len(methods) * len(environments) * args.seeds}")
    print(f"Output: {save_dir}")
    print("="*80)

    # Run all experiments
    all_results = []
    total_start = time.time()

    for method in methods:
        for env_name in environments:
            result = run_experiment(
                method=method,
                env_name=env_name,
                num_episodes=args.episodes,
                num_seeds=args.seeds,
                device=args.device,
                save_dir=save_dir,
                verbose=True
            )
            all_results.append(result)

    total_elapsed = time.time() - total_start

    # Generate summary
    generate_summary_table(all_results, save_dir)

    print("\n" + "="*80)
    print("ALL EXPERIMENTS COMPLETE!")
    print("="*80)
    print(f"Total time: {total_elapsed/60:.1f} minutes")
    print(f"Results saved to: {save_dir}")
    print("="*80)

    # Save metadata
    metadata = {
        'timestamp': timestamp,
        'total_time_seconds': total_elapsed,
        'num_experiments': len(all_results),
        'episodes_per_run': args.episodes,
        'seeds_per_condition': args.seeds,
        'methods': methods,
        'environments': environments
    }

    with open(save_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    print("\nNext steps:")
    print(f"  1. View results: ls {save_dir}")
    print(f"  2. Generate plots: python utils/plot_results.py --results-dir {save_dir}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
