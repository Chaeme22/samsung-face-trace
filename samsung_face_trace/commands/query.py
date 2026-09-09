"""`samsung-face-trace query` — list every photo registered to a person."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from rich.console import Console

from samsung_face_trace.core import cmh_db
from samsung_face_trace.core.adb import pull_artifacts
from samsung_face_trace.reporting.tables import render_query, write_json


def _format_taken_at(date_taken_ms: Optional[int]) -> str:
    if not date_taken_ms:
        return ""
    try:
        # cmh.db stores datetaken in milliseconds since epoch (UTC).
        dt = datetime.fromtimestamp(date_taken_ms / 1000.0, tz=timezone.utc)
        return dt.strftime("%Y-%m-%d %H:%M")
    except (OverflowError, OSError, ValueError):
        return str(date_taken_ms)


def _entries_to_rows(entries) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for e in entries:
        rows.append(
            {
                "face_id": e.face_id,
                "media_id": e.media_id,
                "face_data_slot": e.face_data_slot,
                "path": e.path,
                "taken_at": _format_taken_at(e.date_taken_ms),
                "date_taken_ms": e.date_taken_ms,
                "mime_type": e.mime_type,
                "bbox": list(e.bbox),
            }
        )
    return rows


def run(
    *,
    person_id: int,
    db_path: Optional[Path],
    use_adb: bool,
    serial: Optional[str],
    json_out: Optional[Path],
    console: Optional[Console] = None,
) -> int:
    """Execute the query command. Returns a process exit code."""
    console = console or Console()

    def _execute(resolved_db: Path) -> int:
        entries = cmh_db.list_photos_for_person(resolved_db, person_id)
        rows = _entries_to_rows(entries)
        render_query(console=console, person_id=person_id, photos=rows)
        if json_out is not None:
            write_json(
                json_out,
                {
                    "command": "query",
                    "person_id": person_id,
                    "photo_count": len(rows),
                    "photos": rows,
                },
            )
            console.print(f"\n[dim]JSON written to {json_out}[/dim]")
        return 0

    if use_adb:
        with pull_artifacts(serial=serial) as artifacts:
            return _execute(artifacts.cmh_db)
    else:
        assert db_path is not None
        return _execute(db_path)
