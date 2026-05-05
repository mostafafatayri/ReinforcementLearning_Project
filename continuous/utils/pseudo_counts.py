"""
Pseudo-Count Exploration for Continuous State Spaces

Based on:
- "Count-Based Exploration with Neural Density Models" (Ostrovski et al., 2017)
- Uses state hashing to discretize continuous states for counting

For continuous environments like PointMaze, we cannot count exact state visits
(states are never exactly the same). Instead, we hash states into discrete bins.
"""

import numpy as np
from collections import defaultdict


class PseudoCountExploration:
    """
    State hashing for count-based exploration in continuous spaces.

    Maps continuous states to discrete bins, then counts bin visits.
    Intrinsic reward is based on visit count: r_int = 1/sqrt(count)
    """

    def __init__(self, state_dim, bins_per_dim=10, state_bounds=None):
        """
        Args:
            state_dim: Dimension of state space
            bins_per_dim: Number of bins per dimension (granularity of discretization)
            state_bounds: Optional (min, max) for each dimension. If None, learned online.
        """
        self.state_dim = state_dim
        self.bins_per_dim = bins_per_dim

        # State visit counts (hash -> count)
        self.state_counts = defaultdict(int)

        # State bounds for normalization
        if state_bounds is None:
            # Will be learned from data
            self.state_min = None
            self.state_max = None
            self.bounds_initialized = False
        else:
            self.state_min = np.array(state_bounds[0])
            self.state_max = np.array(state_bounds[1])
            self.bounds_initialized = True

        # Statistics
        self.total_states_seen = 0
        self.unique_states_seen = 0

    def _update_bounds(self, state):
        """Update state bounds (min/max) based on observed states."""
        if not self.bounds_initialized:
            self.state_min = state.copy()
            self.state_max = state.copy()
            self.bounds_initialized = True
        else:
            self.state_min = np.minimum(self.state_min, state)
            self.state_max = np.maximum(self.state_max, state)

    def _normalize_state(self, state):
        """Normalize state to [0, 1] based on observed bounds."""
        if not self.bounds_initialized:
            return np.zeros_like(state)

        # Avoid division by zero
        range_vals = self.state_max - self.state_min
        range_vals = np.where(range_vals > 0, range_vals, 1.0)

        normalized = (state - self.state_min) / range_vals
        return np.clip(normalized, 0.0, 1.0)

    def hash_state(self, state):
        """
        Hash continuous state to discrete bin indices.

        Args:
            state: Continuous state vector (numpy array)

        Returns:
            tuple: Discrete bin indices (hashable)
        """
        # Update bounds with this state
        self._update_bounds(state)

        # Normalize to [0, 1]
        normalized = self._normalize_state(state)

        # Discretize into bins
        binned = np.floor(normalized * self.bins_per_dim).astype(int)

        # Clip to valid range (in case of numerical errors)
        binned = np.clip(binned, 0, self.bins_per_dim - 1)

        # Convert to hashable tuple
        return tuple(binned)

    def get_count(self, state):
        """
        Get visit count for a state.

        Args:
            state: Continuous state vector

        Returns:
            int: Number of times this state bin has been visited
        """
        state_hash = self.hash_state(state)
        return self.state_counts[state_hash]

    def increment_count(self, state):
        """
        Increment visit count for a state.

        Args:
            state: Continuous state vector
        """
        state_hash = self.hash_state(state)

        # Track if this is a new state
        if self.state_counts[state_hash] == 0:
            self.unique_states_seen += 1

        self.state_counts[state_hash] += 1
        self.total_states_seen += 1

    def get_intrinsic_reward(self, state):
        """
        Compute exploration bonus based on visit count.

        Uses 1/sqrt(count) as in classical count-based exploration.

        Args:
            state: Continuous state vector

        Returns:
            float: Intrinsic reward (exploration bonus)
        """
        count = self.get_count(state)

        # Exploration bonus: higher for less-visited states
        # Add 1 to avoid division by zero on first visit
        intrinsic_reward = 1.0 / np.sqrt(count + 1)

        return intrinsic_reward

    def add_transition(self, state):
        """
        Process a transition (update counts and bounds).

        Args:
            state: Continuous state vector

        Returns:
            float: Intrinsic reward for this state
        """
        # Get intrinsic reward BEFORE incrementing (based on current count)
        intrinsic_reward = self.get_intrinsic_reward(state)

        # Update count
        self.increment_count(state)

        return intrinsic_reward

    def get_statistics(self):
        """Get statistics about state coverage."""
        return {
            'total_states_seen': self.total_states_seen,
            'unique_states_seen': self.unique_states_seen,
            'coverage': self.unique_states_seen / max(self.total_states_seen, 1),
            'bins_per_dim': self.bins_per_dim,
            'state_bounds': (self.state_min, self.state_max) if self.bounds_initialized else None
        }

    def reset_counts(self):
        """Reset all counts (for new episode or experiment)."""
        self.state_counts.clear()
        self.total_states_seen = 0
        self.unique_states_seen = 0


class AdaptiveBinning:
    """
    Adaptive binning that adjusts granularity based on state density.

    Uses coarser bins in dense regions, finer bins in sparse regions.
    This is more advanced than fixed binning.
    """

    def __init__(self, state_dim, initial_bins=10, max_bins=50):
        """
        Args:
            state_dim: Dimension of state space
            initial_bins: Initial bins per dimension
            max_bins: Maximum bins per dimension
        """
        self.state_dim = state_dim
        self.bins_per_dim = initial_bins
        self.max_bins = max_bins

        # Use PseudoCountExploration as base
        self.base_counter = PseudoCountExploration(state_dim, initial_bins)

    def adapt_bins(self, coverage):
        """
        Adapt bin granularity based on state coverage.

        If coverage is low (many unique states), use coarser bins.
        If coverage is high (few unique states), use finer bins.
        """
        if coverage < 0.3 and self.bins_per_dim < self.max_bins:
            # Low coverage -> increase bins (finer discretization)
            self.bins_per_dim = min(self.bins_per_dim + 2, self.max_bins)
            self.base_counter.bins_per_dim = self.bins_per_dim
        elif coverage > 0.7 and self.bins_per_dim > 5:
            # High coverage -> decrease bins (coarser discretization)
            self.bins_per_dim = max(self.bins_per_dim - 2, 5)
            self.base_counter.bins_per_dim = self.bins_per_dim

    def hash_state(self, state):
        return self.base_counter.hash_state(state)

    def add_transition(self, state):
        intrinsic_reward = self.base_counter.add_transition(state)

        # Adapt bins every 1000 states
        if self.base_counter.total_states_seen % 1000 == 0:
            stats = self.base_counter.get_statistics()
            self.adapt_bins(stats['coverage'])

        return intrinsic_reward

    def get_intrinsic_reward(self, state):
        return self.base_counter.get_intrinsic_reward(state)

    def get_statistics(self):
        return self.base_counter.get_statistics()
