"""Stable seeds for every random draw."""

import zlib

import numpy as np

from qmutation.circuits import Setting


def seed_for(master_seed: int, mutant_id: str, basis: Setting) -> np.random.SeedSequence:
    """Return the seed of one (mutant, setting) cell.

    `basis` is the setting key: "Z", "X" or "Y" for a same-letter setting, so those
    seeds do not depend on the qubit count, else one letter per wire.

    We hash with zlib.crc32 because Python's hash changes between runs.
    """
    return np.random.SeedSequence(
        [master_seed, zlib.crc32(mutant_id.encode()), zlib.crc32(basis.encode())]
    )
