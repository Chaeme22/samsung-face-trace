"""Tests for ``samsung_face_trace.core.face_data``."""

from __future__ import annotations

import numpy as np
import pytest

from samsung_face_trace.core import face_data


def test_load_face_data_skips_header_and_empty_blocks(fake_face_data):
    """The header at slot 0 and any all-zero block must be omitted."""
    vecs = face_data.load_face_data(fake_face_data)
    # Fixture wrote vectors at slots 1, 3, 4 (slot 0 = header, slot 2 = empty).
    assert sorted(vecs.keys()) == [1, 3, 4]


def test_loaded_vectors_are_unit_length(fake_face_data):
    """All returned vectors are L2-normalised to unit length."""
    vecs = face_data.load_face_data(fake_face_data)
    for slot, v in vecs.items():
        assert v.shape == (face_data.VEC_DIM,)
        assert v.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(v), 1.0, atol=1e-6)


def test_block_count_includes_header(fake_face_data):
    """``block_count`` counts every 512-byte block including the header."""
    assert face_data.block_count(fake_face_data) == 5


def test_empty_file_yields_empty_dict(tmp_path):
    p = tmp_path / "empty"
    p.write_bytes(b"")
    assert face_data.load_face_data(p) == {}
    assert face_data.block_count(p) == 0


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        face_data.load_face_data(tmp_path / "does_not_exist")
