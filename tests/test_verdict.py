"""Tests for the unified verdict decision tree (English variant).

The verdict logic in :mod:`samsung_face_trace.commands.match` translates
Stage B's legacy Korean labels (``★확정★`` / ``후보`` / ``미매칭``) and
combines them with Stage C's rid + neighbour count to produce one of
seven verdict codes.
"""

from __future__ import annotations

import pytest

from samsung_face_trace.commands.match import _unified_verdict_en


# Stage B row format (from bc_unified.stage_b):
#   (rid, total, neighbour_count, ratio, max_cos, max_score,
#    verdict_label, is_virtual, best_slot)
def _b_row(rid, verdict, is_virtual=False, max_cos=0.9, size=10):
    return (rid, size, 8, 0.8, max_cos, 0.95, verdict, is_virtual, 1)


def test_strong_confirm_when_both_stages_agree():
    b_results = [_b_row(100025, "★확정★")]
    out = _unified_verdict_en(
        b_results=b_results,
        c_top_rid=100025, c_top_count=8, c_neighbors=[(1, 100025, 0.99)] * 8,
        b_deleted_hits=[], c_deleted_hits=[],
    )
    assert out["final_verdict"] == "MATCH_CONFIRMED"
    assert out["final_rid"] == 100025


def test_conflict_when_stages_pick_different_rids():
    b_results = [_b_row(100025, "★확정★")]
    out = _unified_verdict_en(
        b_results=b_results,
        c_top_rid=100027, c_top_count=6, c_neighbors=[(1, 100027, 0.99)] * 6,
        b_deleted_hits=[], c_deleted_hits=[],
    )
    assert out["final_verdict"] == "AMBIGUOUS"
    assert out["final_rid"] is None


def test_b_confirm_when_only_b_has_strong():
    b_results = [_b_row(100025, "★확정★")]
    out = _unified_verdict_en(
        b_results=b_results,
        c_top_rid=None, c_top_count=0, c_neighbors=[],
        b_deleted_hits=[], c_deleted_hits=[],
    )
    assert out["final_verdict"] == "MATCHED_TO_PHOTO"


def test_weak_candidate_when_only_b_candidate():
    b_results = [_b_row(100025, "후보")]
    out = _unified_verdict_en(
        b_results=b_results,
        c_top_rid=None, c_top_count=0, c_neighbors=[],
        b_deleted_hits=[], c_deleted_hits=[],
    )
    assert out["final_verdict"] == "POSSIBLE_MATCH"


def test_c_confirm_when_only_c_matches():
    b_results = [_b_row(100025, "미매칭")]
    out = _unified_verdict_en(
        b_results=b_results,
        c_top_rid=100027, c_top_count=5, c_neighbors=[(1, 100027, 0.99)] * 5,
        b_deleted_hits=[], c_deleted_hits=[],
    )
    assert out["final_verdict"] == "MATCHED_TO_GROUP"
    assert out["final_rid"] == 100027


def test_deleted_person_cluster_when_b_strong_on_virtual():
    """A virtual cluster (vrid < 0) strongly matched in Stage B => deleted person."""
    b_results = [_b_row(-1, "★확정★", is_virtual=True)]
    out = _unified_verdict_en(
        b_results=b_results,
        c_top_rid=None, c_top_count=0, c_neighbors=[],
        b_deleted_hits=[(5, 0.99, 0.99)],
        c_deleted_hits=[(5, 0.99)],
    )
    assert out["final_verdict"] == "DELETED_PERSON_GROUP"


def test_deleted_trace_match_when_only_orphan_hits():
    """No live or virtual match, but orphan blocks matched => deleted trace."""
    b_results = [_b_row(100025, "미매칭")]
    out = _unified_verdict_en(
        b_results=b_results,
        c_top_rid=None, c_top_count=0, c_neighbors=[],
        b_deleted_hits=[(7, 0.81, 0.91)],
        c_deleted_hits=[],
    )
    assert out["final_verdict"] == "DELETED_PHOTO_TRACE"


def test_no_match_when_nothing_hits():
    b_results = [_b_row(100025, "미매칭")]
    out = _unified_verdict_en(
        b_results=b_results,
        c_top_rid=None, c_top_count=0, c_neighbors=[],
        b_deleted_hits=[], c_deleted_hits=[],
    )
    assert out["final_verdict"] == "NO_MATCH"
    assert out["final_rid"] is None


@pytest.mark.parametrize("verdict", [
    "MATCH_CONFIRMED", "MATCHED_TO_PHOTO", "MATCHED_TO_GROUP", "POSSIBLE_MATCH",
    "AMBIGUOUS", "DELETED_PHOTO_TRACE", "DELETED_PERSON_GROUP", "NO_MATCH",
])
def test_every_verdict_has_an_explanation(verdict):
    from samsung_face_trace.commands.match import _EXPLANATIONS_EN
    assert verdict in _EXPLANATIONS_EN
    assert len(_EXPLANATIONS_EN[verdict]) > 30
