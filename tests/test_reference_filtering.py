"""Regression tests for live ``face_data`` reference filtering."""

from __future__ import annotations

import numpy as np

from samsung_face_trace.backends import bc_unified
from samsung_face_trace.commands.match import _gcn_neighbor_rows


def test_stage_b_does_not_report_extra_referenced_slot_as_deleted():
    query = np.zeros(128, dtype=np.float32)
    query[0] = 1.0
    face_vecs = {
        10: query.copy(),
        11: query.copy(),
    }

    _results, deleted_hits = bc_unified.stage_b(
        query,
        face_vecs,
        by_person={},
        extra_mapped_slots={11},
    )

    assert [slot for slot, _cos, _score in deleted_hits] == [10]


def test_stage_c_does_not_report_extra_referenced_slot_as_deleted():
    neighbors = [
        (10, 0, 0.999),
        (11, 0, 0.999),
        (12, 100025, 0.999),
    ]

    deleted_hits = bc_unified._collect_gcn_deleted_hits(
        neighbors, extra_mapped_slots={11}
    )

    assert deleted_hits == [(10, 0.999)]


def test_gcn_rows_distinguish_referenced_zero_rid_from_orphan():
    outputs = [
        (10, 0, 0.9, 0.1, 0.9),
        (11, 0, 0.9, 0.1, 0.9),
    ]

    rows = _gcn_neighbor_rows(
        outputs,
        threshold=0.8,
        reference_sources={11: ("contacts",)},
    )

    assert rows[0]["is_orphan"] is True
    assert rows[0]["reference_sources"] == []
    assert rows[1]["is_orphan"] is False
    assert rows[1]["reference_sources"] == ["contacts"]
