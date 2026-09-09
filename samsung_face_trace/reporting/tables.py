"""Rich-based output rendering and JSON export helpers."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


_VERDICT_STYLE: Dict[str, str] = {
    "MATCH_CONFIRMED": "bold green",
    "MATCHED_TO_PHOTO": "green",
    "MATCHED_TO_GROUP": "yellow",
    "POSSIBLE_MATCH": "yellow",
    "AMBIGUOUS": "bold red",
    "DELETED_PHOTO_TRACE": "bold magenta",
    "DELETED_PERSON_GROUP": "bold magenta",
    "NO_MATCH": "dim",
}


def _verdict_text(verdict: str) -> Text:
    return Text(verdict, style=_VERDICT_STYLE.get(verdict, "white"))


# ---------------------------------------------------------------------------
# match command output
# ---------------------------------------------------------------------------


def render_match(
    *,
    console: Console,
    query_path: Path,
    image_size: Optional[Sequence[int]],
    faces_detected: int,
    stage_timings: Sequence[tuple[str, float]],
    live_persons: Sequence[Dict[str, Any]],
    deleted_traces: Sequence[Dict[str, Any]],
    final_verdict: str,
    final_rid: Optional[int],
    explanation: str,
    matched_photos: Optional[Sequence[Dict[str, Any]]] = None,
    matched_photo_count: Optional[int] = None,
    matched_photo_limit: int = 20,
    gcn_neighbors: Optional[Sequence[Dict[str, Any]]] = None,
    gcn_top_rid: Optional[int] = None,
    gcn_pass_count: Optional[int] = None,
    gcn_threshold: float = 0.98,
) -> None:
    """Render the full match-command output to the console."""
    # Header panel
    if image_size is not None:
        header = f"{query_path.name}  ({image_size[0]}x{image_size[1]}, {faces_detected} face)"
    else:
        header = f"{query_path.name}  ({faces_detected} face)"
    console.print(Panel(header, title="Query", title_align="left", expand=False))

    # Stage timings
    for label, secs in stage_timings:
        console.print(f"  {label:<32} [green]done[/green]  ({secs:.2f}s)")
    console.print()

    # Stage B detail table -- one row per candidate cluster.
    # The "Stage B verdict" column shows only what the cosine-rule check
    # decided for that cluster on its own (STRONG/CANDIDATE/none); the
    # final overall verdict lives below and combines Stage B with the
    # GCN check.
    live_table = Table(
        title="Stage B (cosine rule) -- candidate clusters",
        title_style="bold",
        title_justify="left",
        show_lines=False,
    )
    live_table.add_column("rid", justify="right")
    live_table.add_column("photos", justify="right")
    live_table.add_column("cos", justify="right")
    live_table.add_column("Stage B verdict")
    if not live_persons:
        live_table.add_row("-", "-", "-", "no candidate")
    else:
        for row in live_persons:
            verdict = row.get("verdict", "")
            style = _VERDICT_STYLE.get(verdict, "")
            live_table.add_row(
                str(row.get("rid", "")),
                str(row.get("size", "")),
                f"{row.get('cos', 0.0):.4f}",
                Text(verdict, style=style),
            )
    console.print(live_table)
    console.print()

    # Stage C detail -- top-10 GCN neighbours
    if gcn_neighbors:
        gcn_table = Table(
            title=(
                "Stage C (GCN graph) -- top-10 neighbours of the query"
            ),
            title_style="bold",
            title_justify="left",
            show_lines=False,
        )
        gcn_table.add_column("#", justify="right")
        gcn_table.add_column("block", justify="right")
        gcn_table.add_column("rid", justify="right")
        gcn_table.add_column("cos", justify="right")
        gcn_table.add_column("GCN same-cluster", justify="right")
        gcn_table.add_column("vote")
        for i, n in enumerate(gcn_neighbors, 1):
            passes = bool(n.get("passes"))
            vote_text = Text(
                "★ same" if passes else " ",
                style="bold green" if passes else "dim",
            )
            rid = n.get("rid", 0)
            if rid:
                rid_text = f"{rid}"
            elif n.get("is_orphan", True):
                rid_text = "[dim]0 (orphan)[/dim]"
            else:
                sources = ",".join(n.get("reference_sources", []))
                rid_text = f"[dim]0 (referenced: {sources})[/dim]"
            gcn_table.add_row(
                str(i),
                str(n.get("slot", "")),
                rid_text,
                f"{n.get('cos', 0.0):.4f}",
                f"{n.get('gcn_same', 0.0):.4f}",
                vote_text,
            )
        console.print(gcn_table)
        if gcn_top_rid is not None and gcn_pass_count is not None:
            console.print(
                f"  [dim]GCN majority vote: rid={gcn_top_rid} "
                f"({gcn_pass_count}/10 neighbours pass "
                f"GCN same-cluster > {gcn_threshold:.2f})[/dim]"
            )
        elif gcn_pass_count is not None:
            console.print(
                f"  [dim]No registered rid reached majority "
                f"(only {gcn_pass_count}/10 neighbours pass)[/dim]"
            )
        console.print()

    # Deleted traces table
    if deleted_traces:
        del_table = Table(
            title="Deleted-photo traces (orphan blocks in face_data)",
            title_style="bold",
            title_justify="left",
        )
        del_table.add_column("block_id", justify="right")
        del_table.add_column("cos", justify="right")
        del_table.add_column("remark")
        for row in deleted_traces:
            del_table.add_row(
                str(row.get("block_id", "")),
                f"{row.get('cos', 0.0):.4f}",
                row.get("remark", ""),
            )
        console.print(del_table)
        console.print()

    # Final verdict
    console.print(Text("Result: ", style="bold"), end="")
    console.print(_verdict_text(final_verdict), end="")
    if final_rid is not None:
        console.print(f"  rid={final_rid}", style="bold")
    else:
        console.print()
    if deleted_traces:
        console.print(
            f"Also matched with {len(deleted_traces)} deleted-photo trace(s) "
            f"(cos >= 0.70)",
            style="magenta",
        )

    # Matched person's photos (only when we have a registered rid match)
    if (
        final_rid is not None
        and final_rid > 0
        and matched_photos is not None
    ):
        total = matched_photo_count if matched_photo_count is not None else len(matched_photos)
        shown = min(len(matched_photos), matched_photo_limit)
        console.print()
        mtable = Table(
            title=(
                f"Photos registered to rid={final_rid} -- "
                f"total {total} photo(s), showing {shown}"
            ),
            title_style="bold",
            title_justify="left",
            show_lines=False,
        )
        mtable.add_column("#", justify="right")
        mtable.add_column("photo_id", justify="right")
        mtable.add_column("path")
        mtable.add_column("taken_at")
        for i, p in enumerate(matched_photos[:matched_photo_limit], 1):
            mtable.add_row(
                str(i),
                str(p.get("face_id", "")),
                p.get("path", "") or "(no path)",
                p.get("taken_at", "") or "-",
            )
        console.print(mtable)
        if total > shown:
            console.print(f"  [dim]+ {total - shown} more photo(s) "
                          f"-- use `query --person {final_rid}` to list all[/dim]")

    console.print()
    console.print(Panel(explanation, title="Interpretation", title_align="left",
                        border_style="dim"))


# ---------------------------------------------------------------------------
# query command output
# ---------------------------------------------------------------------------


def render_query(
    *,
    console: Console,
    person_id: int,
    photos: Sequence[Dict[str, Any]],
) -> None:
    if not photos:
        console.print(
            f"[yellow]No photos registered to person rid={person_id}.[/yellow]\n"
            f"This rid may not exist in cmh.db, or all photos have been deleted."
        )
        return

    console.print(
        Panel(
            f"Person rid={person_id}   |   {len(photos)} photo(s)",
            title="Person",
            title_align="left",
            expand=False,
        )
    )

    table = Table(show_lines=False)
    table.add_column("photo_id", justify="right")
    table.add_column("block", justify="right")
    table.add_column("path")
    table.add_column("taken_at")
    table.add_column("mime")

    for p in photos:
        table.add_row(
            str(p.get("face_id", "")),
            str(p.get("face_data_slot", "")),
            p.get("path", "") or "(no path)",
            p.get("taken_at", "") or "-",
            p.get("mime_type", "") or "-",
        )
    console.print(table)


# ---------------------------------------------------------------------------
# JSON export
# ---------------------------------------------------------------------------


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    payload.setdefault("generated_at", datetime.now(timezone.utc).isoformat())
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
