"""Shared pytest fixtures for samsung-face-trace tests.

Tests run against synthetic ``face_data`` / ``cmh.db`` files generated on
the fly inside a temporary directory; no real device data is required.
"""

from __future__ import annotations

import sqlite3
import struct
from pathlib import Path

import numpy as np
import pytest

SLOT_SIZE = 512
VEC_DIM = 128


def _make_unit_vector(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(VEC_DIM).astype(np.float32)
    v /= float(np.linalg.norm(v))
    return v


def _pack_vector(v: np.ndarray) -> bytes:
    return struct.pack(f"{VEC_DIM}f", *v.astype(np.float32))


@pytest.fixture
def fake_face_data(tmp_path: Path) -> Path:
    """Build a face_data file with a deterministic mix of vectors + gaps.

    Layout (each slot is 512 bytes):
        slot 0  -> header (zeros) -- skipped by the parser
        slot 1  -> vector A (seed 1)
        slot 2  -> empty (zeros) -- skipped by the parser
        slot 3  -> vector B (seed 3)
        slot 4  -> vector C (seed 4)
    """
    path = tmp_path / "face_data"
    blocks = [b"\x00" * SLOT_SIZE]                # header
    blocks.append(_pack_vector(_make_unit_vector(1)))
    blocks.append(b"\x00" * SLOT_SIZE)            # empty
    blocks.append(_pack_vector(_make_unit_vector(3)))
    blocks.append(_pack_vector(_make_unit_vector(4)))
    path.write_bytes(b"".join(blocks))
    return path


@pytest.fixture
def fake_cmh_db(tmp_path: Path) -> Path:
    """Build a minimal cmh.db with three persons and a deleted face row."""
    path = tmp_path / "cmh.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE files (
            _id INTEGER PRIMARY KEY,
            media_id INTEGER UNIQUE,
            _data TEXT,
            datetaken INTEGER,
            date_added INTEGER,
            mime_type TEXT
        );
        CREATE TABLE faces (
            _id INTEGER PRIMARY KEY,
            media_id INTEGER,
            face_data INTEGER,
            recommended_id INTEGER DEFAULT 0,
            group_id INTEGER DEFAULT 0,
            data TEXT,
            pos_left INTEGER DEFAULT 0,
            pos_top INTEGER DEFAULT 0,
            pos_right INTEGER DEFAULT 0,
            pos_bottom INTEGER DEFAULT 0
        );
        """
    )
    conn.executemany(
        "INSERT INTO files (media_id, _data, datetaken, date_added, mime_type) "
        "VALUES (?, ?, ?, ?, ?)",
        [
            (101, "/DCIM/a.jpg", 1700000000000, 1700000000, "image/jpeg"),
            (102, "/DCIM/b.jpg", 1700001000000, 1700001000, "image/jpeg"),
            (103, "/DCIM/c.jpg", 1700002000000, 1700002000, "image/jpeg"),
            # Note: media_id 999 is referenced by a face row below but has no
            # files entry -- represents a face whose photo has been deleted.
        ],
    )
    conn.executemany(
        "INSERT INTO faces "
        "(media_id, face_data, recommended_id, data, "
        " pos_left, pos_top, pos_right, pos_bottom) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (101, 1, 100025, "/DCIM/a.jpg", 10, 10, 90, 90),
            (102, 3, 100025, "/DCIM/b.jpg", 12, 12, 88, 88),
            (103, 4, 100027, "/DCIM/c.jpg", 20, 20, 80, 80),
            # Face row whose media_id has no files row (deleted photo).
            (999, 0, 0, None, 0, 0, 0, 0),
        ],
    )
    conn.commit()
    conn.close()
    return path
