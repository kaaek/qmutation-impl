"""Stable seeds for every random draw."""

import zlib

import numpy as np

from qmutation.circuits import Basis


def seed_for(master_seed: int, mutant_id: str, basis: Basis) -> np.random.SeedSequence:
    """Return the seed of one (mutant, basis) cell.

    We hash with zlib.crc32 because Python's hash changes between runs.
    """
    return np.random.SeedSequence(
        [master_seed, zlib.crc32(mutant_id.encode()), zlib.crc32(basis.encode())]
    )
