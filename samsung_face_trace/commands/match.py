"""``samsung-face-trace match`` -- identify a single photo against the device.

Pipeline (mirrors the on-device ``FaceClusteringSystem``):

1. Extract a 128-d embedding from the query photo using the Samsung
   pipeline (Quram IFAST decode -> face detect -> 13-pt landmark ->
   alignment -> MobileFace ncnn).
2. Stage B  : cosine-rule matching against every cmh.db cluster (rid),
              plus virtual clusters built from orphan blocks (the
              on-device ``clusteringFace`` algorithm applied to
              ``face_data`` slots that have no corresponding
              ``cmh.db.faces`` row, i.e. deleted-photo traces).
3. Stage C  : GCN inference on a 41-node mini-graph around the query.
4. Verdict  : combine the two stages with the on-device merge rules.

All numerical heavy lifting lives in
:mod:`samsung_face_trace.backends.bc_unified`. This command layer is
only data-shaping + Rich rendering + JSON export.
"""

from __future__ import annotations

import contextlib
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from rich.console import Console

from samsung_face_trace.backends import bc_unified
from samsung_face_trace.core import cmh_db, embedding
from samsung_face_trace.core.adb import pull_artifacts
from samsung_face_trace.core.face_data import load_face_data
from samsung_face_trace.reporting.spinner import FaceSpinner
from samsung_face_trace.reporting.tables import render_match, write_json


# Cosine threshold above which an orphan block is reported as a "deleted-photo trace".
DELETED_TRACE_COS_THRESHOLD = 0.70


# ---------------------------------------------------------------------------
# Unified verdict logic (English explanations)
# ---------------------------------------------------------------------------


_EXPLANATIONS_EN: Dict[str, str] = {
    "MATCH_CONFIRMED": (
        "Both the cosine rule check (Stage B) and the graph-based GCN inference "
        "(Stage C) point to the same registered person. The match is consistent "
        "across two independent criteria. This photo is highly likely to depict "
        "a person who is currently in the gallery."
    ),
    "MATCHED_TO_PHOTO": (
        "Stage B (cosine rule) confirms a registered person, but Stage C "
        "(GCN inference) did not reach the same conclusion. The direct "
        "similarity is strong; the gallery's auto-clustering may have split "
        "this person across multiple groups."
    ),
    "MATCHED_TO_GROUP": (
        "Stage C (GCN inference) points to a registered person but Stage B "
        "(cosine rule) did not pass its 65% ratio threshold. Visual similarity "
        "to other people in the gallery may be confounding the cosine view; "
        "manual inspection of the matched group is advisable."
    ),
    "POSSIBLE_MATCH": (
        "Stage B flagged a candidate person but did not reach strong "
        "confirmation, and Stage C did not corroborate. Identification is "
        "possible but evidence is weak; manual review recommended."
    ),
    "AMBIGUOUS": (
        "Stages B and C point to different registered persons. This can happen "
        "when two visually similar people both appear in the gallery. Automatic "
        "judgement is withheld; manually compare the representative photos of "
        "both candidate groups."
    ),
    "DELETED_PHOTO_TRACE": (
        "No registered person matched, but one or more orphan blocks in "
        "face_data (i.e. blocks with no corresponding cmh.db.faces row) match "
        "the query with high cosine similarity. This person was very likely "
        "in the gallery before, but their photos have been deleted; the "
        "embedding fragments remain in face_data."
    ),
    "DELETED_PERSON_GROUP": (
        "The strongest match is to a virtual cluster of orphan blocks (vrid<0) "
        "rather than a registered person. Several photos of this person appear "
        "to have been deleted as a group, leaving only embedding fragments. "
        "Strong evidence the person was in the gallery and was deliberately "
        "removed."
    ),
    "NO_MATCH": (
        "Neither stage produced a match. The query person does not appear to "
        "be registered in the gallery and no orphan blocks suggest a deleted "
        "presence either."
    ),
}


def _unified_verdict_en(
    b_results,
    c_top_rid,
    c_top_count,
    c_neighbors,
    b_deleted_hits,
    c_deleted_hits,
) -> Dict[str, Any]:
    """Decide the final verdict and produce an English explanation.

    Mirrors :func:`bc_unified.unified_verdict`'s decision tree but keeps
    output language- and presentation-neutral. Stage B's verdict labels
    come from the legacy module in Korean and are translated locally.
    """
    def _en_verdict(v: str) -> str:
        return {"★확정★": "STRONG", "후보": "CANDIDATE", "미매칭": "NONE"}.get(v, v)

    b_confirm = [r for r in b_results if r[6] == "★확정★"]
    b_candidate = [r for r in b_results if r[6] == "후보"]
    b_top = (b_confirm[0] if b_confirm else (b_candidate[0] if b_candidate else None))
    b_top_rid = b_top[0] if b_top else None
    b_top_verdict = _en_verdict(b_top[6]) if b_top else "NONE"
    b_top_is_virtual = bool(b_top and b_top[0] is not None and b_top[0] < 0)

    has_deleted_trace = bool(b_deleted_hits) or bool(c_deleted_hits)

    def _wrap(verdict: str, rid: Optional[int]) -> Dict[str, Any]:
        return {
            "final_verdict": verdict,
            "final_rid": rid,
            "b_top_rid": b_top_rid,
            "b_top_verdict": b_top_verdict,
            "c_top_rid": c_top_rid,
            "c_top_count": c_top_count,
            "b_top_is_virtual": b_top_is_virtual,
            "explanation": _EXPLANATIONS_EN[verdict],
        }

    if b_top_is_virtual and b_top_verdict in ("STRONG", "CANDIDATE"):
        return _wrap("DELETED_PERSON_GROUP", b_top_rid)

    if b_top_rid and c_top_rid and b_top_rid == c_top_rid:
        return _wrap("MATCH_CONFIRMED", b_top_rid)

    if b_top_rid and c_top_rid and b_top_rid != c_top_rid:
        return _wrap("AMBIGUOUS", None)

    if b_top_rid and not c_top_rid:
        if b_top_verdict == "STRONG":
            return _wrap("MATCHED_TO_PHOTO", b_top_rid)
        return _wrap("POSSIBLE_MATCH", b_top_rid)

    if c_top_rid and not b_top_rid:
        return _wrap("MATCHED_TO_GROUP", c_top_rid)

    if has_deleted_trace:
        return _wrap("DELETED_PHOTO_TRACE", None)

    return _wrap("NO_MATCH", None)


# ---------------------------------------------------------------------------
# Data shaping helpers for the renderer
# ---------------------------------------------------------------------------


def _live_person_rows(b_results, top_n: int = 8) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for r in b_results[:top_n]:
        rid, size, _neighbor, _ratio, max_cos, _max_score, verdict, is_virtual, _best = r
        if is_virtual:
            continue
        rows.append(
            {
                "rid": rid,
                "size": size,
                "cos": max_cos,
                "verdict": {
                    "★확정★": "STRONG",
                    "후보": "CANDIDATE",
                    "미매칭": "none",
                }.get(verdict, verdict),
            }
        )
    return rows


def _gcn_neighbor_rows(
    gcn_outputs,
    threshold: float,
    reference_sources: Optional[Mapping[int, Sequence[str]]] = None,
) -> List[Dict[str, Any]]:
    """Reshape Stage C output for ``render_match``.

    ``gcn_outputs`` is a list of ``(slot, rid, cos, gcn_diff, gcn_same)``
    -- one row per top-10 neighbour of the query.
    """
    reference_sources = reference_sources or {}
    rows: List[Dict[str, Any]] = []
    for slot, rid, cos, gcn_diff, gcn_same in gcn_outputs:
        sources = list(reference_sources.get(int(slot), ()))
        rows.append({
            "slot": int(slot),
            "rid": int(rid),
            "is_orphan": int(rid) == 0 and not sources,
            "reference_sources": sources,
            "cos": float(cos),
            "gcn_diff": float(gcn_diff),
            "gcn_same": float(gcn_same),
            "passes": float(gcn_same) > threshold,
        })
    return rows


def _deleted_trace_rows(b_deleted_hits, c_deleted_hits) -> List[Dict[str, Any]]:
    """Merge orphan-block hits from Stage B and Stage C into one table."""
    by_block: Dict[int, Dict[str, Any]] = {}
    for slot, cos, _score in b_deleted_hits:
        if cos < DELETED_TRACE_COS_THRESHOLD:
            continue
        by_block[slot] = {
            "block_id": int(slot),
            "cos": float(cos),
            "remark": "matched (cosine)",
        }
    for slot, prob in c_deleted_hits:
        entry = by_block.get(slot)
        if entry is None:
            by_block[slot] = {
                "block_id": int(slot),
                "cos": float(prob),
                "remark": "matched (GCN)",
            }
        else:
            entry["remark"] = "matched (cosine + GCN)"
    rows = sorted(by_block.values(), key=lambda r: -r["cos"])
    return rows


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(
    *,
    image_path: Path,
    db_path: Optional[Path],
    face_data_path: Optional[Path],
    models_dir: Path,
    use_adb: bool,
    serial: Optional[str],
    gcn_threshold: float,
    json_out: Optional[Path],
    console: Optional[Console] = None,
    interactive: bool = True,
) -> int:
    """Execute the match command. Returns a process exit code.

    ``interactive`` controls whether progress is shown as the animated
    :class:`FaceSpinner`. The TUI passes ``interactive=False`` because
    its own widget handles the spinner, and Live frames written to the
    captured buffer would mangle the final result text.
    """
    console = console or Console()

    # TensorFlow's oneDNN / XNNPACK info notices come from C++ and must be
    # silenced via env vars before tensorflow is first imported.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

    @contextlib.contextmanager
    def _noop_spin(label: str):
        console.print(f"[cyan]{label}[/cyan]")
        yield

    def _spin(label: str):
        """Multi-line animated face spinner with blinking eyes + sparkles."""
        if not interactive:
            return _noop_spin(label)
        return FaceSpinner(console, label)

    def _execute(resolved_db: Path, resolved_fd: Path) -> int:
        timings: List[Tuple[str, float]] = []

        # Load data
        t0 = time.perf_counter()
        with _spin("Loading face_data + cmh.db..."):
            face_vecs = load_face_data(resolved_fd)
            by_person = cmh_db.load_clusters(resolved_db)
            rid_map = cmh_db.slot_to_rid_map(by_person)
            # FaceService treats a slot as reusable only when none of the four
            # reference tables points at it.  Keep the same union here so live
            # key-face, contact, and backup slots cannot become deletion traces.
            reference_sources = cmh_db.load_face_data_references(resolved_db)
            referenced_slots = set(reference_sources)
            face_slots = {
                slot for items in by_person.values() for slot, _ in items
            }
            non_face_referenced_slots = referenced_slots - face_slots
        timings.append(("Load face_data + cmh.db", time.perf_counter() - t0))

        # Extract query embedding
        t0 = time.perf_counter()
        with _spin("Detecting face and extracting embedding..."):
            query_vec = embedding.extract_embedding(image_path, models_dir)
        timings.append(("Extract query embedding", time.perf_counter() - t0))
        if query_vec is None:
            console.print(
                "[red]Face detection failed: no face was found in the query image.[/red]"
            )
            return 2

        # Virtual clusters from orphan blocks. A block is an orphan only when
        # faces, key_faces, contacts, and faces_backup all leave it unreferenced.
        with _spin("Building virtual clusters from orphan blocks..."):
            virtual = bc_unified.build_virtual_clusters(
                face_vecs, referenced_slots
            )

        # Stage B
        t0 = time.perf_counter()
        with _spin("Stage 1: cosine-rule matching..."):
            b_results, b_deleted_hits = bc_unified.stage_b(
                query_vec, face_vecs, by_person, virtual,
                extra_mapped_slots=non_face_referenced_slots,
            )
        timings.append(("Stage 1: cosine rule matching", time.perf_counter() - t0))

        # Stage C -- this is the slow one (~3-5 s); the spinner makes it
        # obvious that the tool has not frozen.
        t0 = time.perf_counter()
        with _spin("Stage 2: GCN graph inference (this is the slow step)..."):
            gcn_outputs, neighbors, c_top_rid, c_top_count, c_deleted_hits = (
                bc_unified.stage_c(
                    query_vec,
                    face_vecs,
                    rid_map,
                    gcn_threshold,
                    extra_mapped_slots=non_face_referenced_slots,
                )
            )
        timings.append(("Stage 2: GCN verification", time.perf_counter() - t0))

        # Unified verdict
        t0 = time.perf_counter()
        verdict = _unified_verdict_en(
            b_results, c_top_rid, c_top_count, neighbors,
            b_deleted_hits, c_deleted_hits,
        )
        timings.append(("Stage 3: cross-validate", time.perf_counter() - t0))

        # Image dimensions for the header (best-effort)
        image_size = None
        try:
            from PIL import Image
            with Image.open(image_path) as im:
                image_size = (im.width, im.height)
        except Exception:
            pass

        live_rows = _live_person_rows(b_results)
        gcn_rows = _gcn_neighbor_rows(
            gcn_outputs, gcn_threshold, reference_sources
        )
        gcn_pass_n = sum(1 for r in gcn_rows if r["passes"])
        del_rows = _deleted_trace_rows(b_deleted_hits, c_deleted_hits)

        # If we have a real (positive) matched rid, fetch its photo list
        # from cmh.db so the user can see which device-side photos belong
        # to that person.
        matched_photos: Optional[List[Dict[str, Any]]] = None
        matched_total: Optional[int] = None
        if verdict["final_rid"] is not None and verdict["final_rid"] > 0:
            from samsung_face_trace.commands.query import (
                _entries_to_rows as _q_rows,
            )
            entries = cmh_db.list_photos_for_person(resolved_db, verdict["final_rid"])
            matched_photos = _q_rows(entries)
            matched_total = len(matched_photos)

        render_match(
            console=console,
            query_path=image_path,
            image_size=image_size,
            faces_detected=1,
            stage_timings=timings,
            live_persons=live_rows,
            deleted_traces=del_rows,
            final_verdict=verdict["final_verdict"],
            final_rid=verdict["final_rid"],
            explanation=verdict["explanation"],
            matched_photos=matched_photos,
            matched_photo_count=matched_total,
            gcn_neighbors=gcn_rows,
            gcn_top_rid=c_top_rid,
            gcn_pass_count=gcn_pass_n,
            gcn_threshold=gcn_threshold,
        )

        if json_out is not None:
            write_json(
                json_out,
                {
                    "command": "match",
                    "query": str(image_path),
                    "embedding_norm": float(np.linalg.norm(query_vec)),
                    "live_persons": live_rows,
                    "deleted_traces": del_rows,
                    "verdict": verdict,
                    "timings_seconds": {name: secs for name, secs in timings},
                },
            )
            console.print(f"\n[dim]JSON written to {json_out}[/dim]")

        return 0

    if use_adb:
        with pull_artifacts(serial=serial) as artifacts:
            return _execute(artifacts.cmh_db, artifacts.face_data)
    else:
        assert db_path is not None and face_data_path is not None
        return _execute(db_path, face_data_path)
