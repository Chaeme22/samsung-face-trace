"""Parse the on-device `face_data` binary file.

Samsung Gallery stores 128-dim float32 face embeddings as fixed 512-byte
blocks inside `/data/data/com.samsung.cmh/files/face_data`. Block index 0
is a header and is skipped. Empty (all-zero) blocks are also skipped.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict

import numpy as np

SLOT_SIZE: int = 512
VEC_DIM: int = 128


def load_face_data(path: str | Path) -> Dict[int, np.ndarray]:
    """Load every non-empty face_data block as an L2-normalized 128-d vector.

    Parameters
    ----------
    path : str | Path
        Path to the `face_data` binary file.

    Returns
    -------
    dict[int, np.ndarray]
        Mapping ``{block_index: unit_vector}``. Block 0 (header) and any
        all-zero block are omitted.
    """
    path = Path(path)
    raw = path.read_bytes()
    total = len(raw) // SLOT_SIZE

    vecs: Dict[int, np.ndarray] = {}
    zero_block = b"\x00" * SLOT_SIZE
    for i in range(1, total):
        slot = raw[i * SLOT_SIZE : (i + 1) * SLOT_SIZE]
        if slot == zero_block:
            continue
        v = np.array(struct.unpack(f"{VEC_DIM}f", slot), dtype=np.float32)
        n = float(np.linalg.norm(v))
        if n > 0:
            vecs[i] = v / n
    return vecs


def block_count(path: str | Path) -> int:
    """Total number of 512-byte blocks in the file (including header + empties)."""
    return Path(path).stat().st_size // SLOT_SIZE
