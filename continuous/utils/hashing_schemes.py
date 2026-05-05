"""
Multiple State Hashing Schemes for Continuous Spaces

Compares different approaches to discretizing continuous states:
1. Grid Hashing (uniform bins) - baseline
2. SimHash (locality-sensitive hashing)
3. Random Projection Hash
4. Learned Hash (auto-encoder based)
"""

import numpy as np
from collections import defaultdict
import hashlib


class GridHash:
    """
    Simple grid-based hashing (uniform bins).
    Same as PseudoCountExploration but isolated for comparison.
    """

    def __init__(self, state_dim, bins_per_dim=10, state_bounds=None):
        self.state_dim = state_dim
        self.bins_per_dim = bins_per_dim

        if state_bounds is None:
            self.state_min = None
            self.state_max = None
            self.bounds_initialized = False
        else:
            self.state_min = np.array(state_bounds[0])
            self.state_max = np.array(state_bounds[1])
            self.bounds_initialized = True

    def _update_bounds(self, state):
        if not self.bounds_initialized:
            self.state_min = state.copy()
            self.state_max = state.copy()
            self.bounds_initialized = True
        else:
            self.state_min = np.minimum(self.state_min, state)
            self.state_max = np.maximum(self.state_max, state)

    def hash_state(self, state):
        self._update_bounds(state)

        if not self.bounds_initialized:
            return tuple([0] * self.state_dim)

        range_vals = self.state_max - self.state_min
        range_vals = np.where(range_vals > 0, range_vals, 1.0)

        normalized = (state - self.state_min) / range_vals
        normalized = np.clip(normalized, 0.0, 1.0)

        binned = np.floor(normalized * self.bins_per_dim).astype(int)
        binned = np.clip(binned, 0, self.bins_per_dim - 1)

        return tuple(binned)


class SimHash:
    """
    Locality-Sensitive Hashing using random hyperplanes.

    States close in continuous space are likely to have same hash.
    Better than grid for high-dimensional spaces.

    Based on: Charikar, "Similarity estimation techniques from rounding algorithms"
    """

    def __init__(self, state_dim, num_bits=32, seed=42):
        """
        Args:
            state_dim: State dimensionality
            num_bits: Number of hash bits (higher = finer granularity)
            seed: Random seed for hyperplanes
        """
        self.state_dim = state_dim
        self.num_bits = num_bits

        # Generate random hyperplanes
        np.random.seed(seed)
        self.hyperplanes = np.random.randn(num_bits, state_dim)

        # For normalization
        self.state_min = None
        self.state_max = None
        self.bounds_initialized = False

    def _update_bounds(self, state):
        if not self.bounds_initialized:
            self.state_min = state.copy()
            self.state_max = state.copy()
            self.bounds_initialized = True
        else:
            self.state_min = np.minimum(self.state_min, state)
            self.state_max = np.maximum(self.state_max, state)

    def hash_state(self, state):
        """Hash state using random hyperplanes."""
        self._update_bounds(state)

        # Normalize state
        if self.bounds_initialized:
            range_vals = self.state_max - self.state_min
            range_vals = np.where(range_vals > 0, range_vals, 1.0)
            normalized = (state - self.state_min) / range_vals
        else:
            normalized = state

        # Project onto hyperplanes
        projections = self.hyperplanes @ normalized

        # Convert to binary hash
        hash_bits = tuple((projections > 0).astype(int))

        return hash_bits


class RandomProjectionHash:
    """
    Random projection followed by quantization.

    Projects high-dimensional states to lower dimension,
    then applies grid hashing.

    Good for very high-dimensional continuous spaces.
    """

    def __init__(self, state_dim, projection_dim=8, bins_per_dim=10, seed=42):
        """
        Args:
            state_dim: Original state dimensionality
            projection_dim: Reduced dimensionality
            bins_per_dim: Bins per projected dimension
            seed: Random seed
        """
        self.state_dim = state_dim
        self.projection_dim = projection_dim
        self.bins_per_dim = bins_per_dim

        # Random projection matrix
        np.random.seed(seed)
        self.projection_matrix = np.random.randn(projection_dim, state_dim)

        # Normalize projection matrix
        norms = np.linalg.norm(self.projection_matrix, axis=1, keepdims=True)
        self.projection_matrix /= norms

        # Grid hash for projected space
        self.grid_hash = GridHash(projection_dim, bins_per_dim)

    def hash_state(self, state):
        """Project then grid hash."""
        # Project to lower dimension
        projected = self.projection_matrix @ state

        # Grid hash the projection
        return self.grid_hash.hash_state(projected)


class TileCodeHash:
    """
    Tile coding - multiple offset grids.

    Creates multiple overlapping grid discretizations.
    More robust than single grid.

    Classic RL method from Sutton & Barto.
    """

    def __init__(self, state_dim, num_tilings=8, bins_per_dim=10, state_bounds=None):
        """
        Args:
            state_dim: State dimensionality
            num_tilings: Number of overlapping grids
            bins_per_dim: Bins per dimension per tiling
            state_bounds: Optional fixed bounds
        """
        self.state_dim = state_dim
        self.num_tilings = num_tilings
        self.bins_per_dim = bins_per_dim

        # Create offset grids
        self.grids = []
        for i in range(num_tilings):
            # Each tiling has a different offset
            offset_fraction = i / num_tilings
            grid = GridHash(state_dim, bins_per_dim, state_bounds)
            self.grids.append((grid, offset_fraction))

    def hash_state(self, state):
        """Hash using all tilings."""
        hashes = []

        for grid, offset in self.grids:
            # Apply offset
            offset_state = state + offset * (1.0 / self.bins_per_dim)
            h = grid.hash_state(offset_state)
            hashes.append(h)

        # Combine all tiling hashes
        return tuple(hashes)


class AdaptiveGridHash:
    """
    Adaptive grid that refines bins in frequently visited regions.

    Starts with coarse bins, splits bins that are visited often.
    More efficient than uniform fine-grained hashing.
    """

    def __init__(self, state_dim, initial_bins=5, max_bins=50, split_threshold=100):
        """
        Args:
            state_dim: State dimensionality
            initial_bins: Starting bins per dimension
            max_bins: Maximum bins per dimension
            split_threshold: Visit count to trigger split
        """
        self.state_dim = state_dim
        self.bins_per_dim = initial_bins
        self.max_bins = max_bins
        self.split_threshold = split_threshold

        self.grid_hash = GridHash(state_dim, initial_bins)
        self.bin_visit_counts = defaultdict(int)
        self.total_visits = 0

    def hash_state(self, state):
        """Hash and track visits for adaptation."""
        h = self.grid_hash.hash_state(state)

        # Track visits
        self.bin_visit_counts[h] += 1
        self.total_visits += 1

        # Periodically adapt
        if self.total_visits % 1000 == 0:
            self._adapt_bins()

        return h

    def _adapt_bins(self):
        """Refine bins in high-visit regions."""
        # Find most-visited bin
        if not self.bin_visit_counts:
            return

        max_visits = max(self.bin_visit_counts.values())

        # If a bin is visited very often, increase granularity
        if max_visits > self.split_threshold and self.bins_per_dim < self.max_bins:
            self.bins_per_dim = min(self.bins_per_dim + 2, self.max_bins)
            self.grid_hash.bins_per_dim = self.bins_per_dim

            # Reset visit counts (new bins)
            self.bin_visit_counts.clear()


# Factory function to create hashers
def create_hasher(scheme, state_dim, **kwargs):
    """
    Factory to create a state hasher.

    Args:
        scheme: Hashing scheme name
            - 'grid': Uniform grid
            - 'simhash': Locality-sensitive hashing
            - 'random_projection': Random projection + grid
            - 'tile_coding': Multiple offset grids
            - 'adaptive': Adaptive refinement
        state_dim: State dimensionality
        **kwargs: Scheme-specific parameters

    Returns:
        Hasher object with hash_state() method
    """

    if scheme == 'grid':
        bins = kwargs.get('bins_per_dim', 10)
        bounds = kwargs.get('state_bounds', None)
        return GridHash(state_dim, bins, bounds)

    elif scheme == 'simhash':
        num_bits = kwargs.get('num_bits', 32)
        seed = kwargs.get('seed', 42)
        return SimHash(state_dim, num_bits, seed)

    elif scheme == 'random_projection':
        proj_dim = kwargs.get('projection_dim', 8)
        bins = kwargs.get('bins_per_dim', 10)
        seed = kwargs.get('seed', 42)
        return RandomProjectionHash(state_dim, proj_dim, bins, seed)

    elif scheme == 'tile_coding':
        num_tilings = kwargs.get('num_tilings', 8)
        bins = kwargs.get('bins_per_dim', 10)
        bounds = kwargs.get('state_bounds', None)
        return TileCodeHash(state_dim, num_tilings, bins, bounds)

    elif scheme == 'adaptive':
        initial_bins = kwargs.get('initial_bins', 5)
        max_bins = kwargs.get('max_bins', 50)
        threshold = kwargs.get('split_threshold', 100)
        return AdaptiveGridHash(state_dim, initial_bins, max_bins, threshold)

    else:
        raise ValueError(f"Unknown hashing scheme: {scheme}")
