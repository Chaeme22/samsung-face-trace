"""Query helpers for the on-device `cmh.db` SQLite database.

CMH (Content Management Helper) is Samsung's gallery metadata provider.
This module exposes two read-only operations needed by the CLI:

* :func:`load_clusters` — group all face rows by ``recommended_id`` so each
  person cluster (rid) can be inspected.
* :func:`list_photos_for_person` — list every photo currently registered to
  a given rid, joined with file metadata.

The database is opened read-only and never written to.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# A face row as it sits in cmh.db.faces.
# slot = face_data block index, path = original photo path if available.
FaceRow = Tuple[int, str]

FACE_DATA_REFERENCE_TABLES = (
    "faces",
    "key_faces",
    "contacts",
    "faces_backup",
)


@dataclass(frozen=True)
class PhotoEntry:
    """One photo registered to a person cluster."""

    face_id: int
    media_id: int
    face_data_slot: int
    path: str
    date_taken_ms: Optional[int]
    date_added_s: Optional[int]
    mime_type: Optional[str]
    bbox: Tuple[int, int, int, int]  # left, top, right, bottom


def _connect_readonly(path: str | Path) -> sqlite3.Connection:
    uri = f"file:{Path(path).resolve().as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def load_face_data_references(
    db_path: str | Path,
) -> Dict[int, Tuple[str, ...]]:
    """Return every live ``face_data`` slot and its referring tables.

    FaceService considers references from ``faces``, ``key_faces``,
    ``contacts``, and ``faces_backup`` when finding reusable slots.  Firmware
    versions do not always expose every table or column, so absent schema
    elements are skipped rather than treated as an error.
    """

    conn = _connect_readonly(db_path)
    try:
        existing_tables = {
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        references: Dict[int, set[str]] = {}

        for table in FACE_DATA_REFERENCE_TABLES:
            if table not in existing_tables:
                continue
            columns = {
                str(row[1])
                for row in conn.execute(f'PRAGMA table_info("{table}")')
            }
            if "face_data" not in columns:
                continue

            for (value,) in conn.execute(
                f'SELECT face_data FROM "{table}" WHERE face_data IS NOT NULL'
            ):
                try:
                    slot = int(value)
                except (TypeError, ValueError):
                    continue
                references.setdefault(slot, set()).add(table)

        return {
            slot: tuple(
                table
                for table in FACE_DATA_REFERENCE_TABLES
                if table in sources
            )
            for slot, sources in references.items()
        }
    finally:
        conn.close()


def load_clusters(db_path: str | Path) -> Dict[int, List[FaceRow]]:
    """Return ``{recommended_id: [(face_data_slot, photo_path), ...]}``.

    ``recommended_id == 0`` is kept as the bucket of unclustered faces;
    callers that care only about real persons should filter it out.
    """
    conn = _connect_readonly(db_path)
    try:
        by_person: Dict[int, List[FaceRow]] = {}
        for slot, rid, fp in conn.execute(
            "SELECT face_data, recommended_id, data FROM faces"
        ):
            by_person.setdefault(int(rid), []).append((int(slot), fp or ""))
        return by_person
    finally:
        conn.close()


def slot_to_rid_map(
    by_person: Dict[int, List[FaceRow]]
) -> Dict[int, Tuple[int, str]]:
    """Build the inverse mapping ``{slot: (rid, photo_path)}``."""
    rid_map: Dict[int, Tuple[int, str]] = {}
    for rid, items in by_person.items():
        for slot, fp in items:
            rid_map[slot] = (rid, fp)
    return rid_map


@dataclass(frozen=True)
class ContactLink:
    """A face_data block that belongs to a contact's synced profile photo.

    cmh.db's ``contacts`` table links a phonebook contact (and its profile
    picture) to a ``face_data`` embedding slot. A block referenced here is
    therefore *not* an orphan: it is a contact-synced profile photo, which
    means the gallery person was linked to a phonebook contact AND a profile
    image was synced for it.
    """

    slot: int
    contacts_id: Optional[int]
    display_name: str
    photo_uri: Optional[str]
    photo_thumb_uri: Optional[str]


def load_contact_slots(db_path: str | Path) -> Dict[int, ContactLink]:
    """Return ``{face_data_slot: ContactLink}`` for every contacts row whose
    profile photo has a ``face_data`` block.

    Returns an empty dict when the ``contacts`` table or its ``face_data``
    column is absent (older firmware), so callers can union the result
    unconditionally.
    """
    conn = _connect_readonly(db_path)
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(contacts)")}
        if "face_data" not in cols:
            return {}
        out: Dict[int, ContactLink] = {}
        for slot, cid, name, puri, turi in conn.execute(
            "SELECT face_data, contacts_id, display_name, photo_uri, "
            "photo_thumb_uri FROM contacts WHERE face_data IS NOT NULL"
        ):
            out[int(slot)] = ContactLink(
                slot=int(slot),
                contacts_id=int(cid) if cid is not None else None,
                display_name=name or "",
                photo_uri=puri,
                photo_thumb_uri=turi,
            )
        return out
    except sqlite3.OperationalError:
        return {}
    finally:
        conn.close()


def list_photos_for_person(
    db_path: str | Path, person_id: int
) -> List[PhotoEntry]:
    """Return every photo currently registered to ``person_id``.

    Joins ``faces`` with ``files`` on ``media_id`` so file metadata
    (path, capture time, mime type) is included. Photos whose file row has
    been deleted from ``files`` are omitted — that is the expected
    behaviour because deleted photos no longer have file metadata.
    """
    conn = _connect_readonly(db_path)
    try:
        rows = conn.execute(
            """
            SELECT
                f._id,
                f.media_id,
                f.face_data,
                COALESCE(fi._data, f.data, '')      AS path,
                fi.datetaken,
                fi.date_added,
                fi.mime_type,
                f.pos_left, f.pos_top, f.pos_right, f.pos_bottom
            FROM faces  AS f
            LEFT JOIN files AS fi ON fi.media_id = f.media_id
            WHERE f.recommended_id = ?
            ORDER BY fi.datetaken IS NULL, fi.datetaken ASC, f._id ASC
            """,
            (int(person_id),),
        ).fetchall()
        return [
            PhotoEntry(
                face_id=int(face_id),
                media_id=int(media_id),
                face_data_slot=int(slot),
                path=path or "",
                date_taken_ms=int(dt) if dt is not None else None,
                date_added_s=int(da) if da is not None else None,
                mime_type=mt,
                bbox=(int(l or 0), int(t or 0), int(r or 0), int(b or 0)),
            )
            for face_id, media_id, slot, path, dt, da, mt, l, t, r, b in rows
        ]
    finally:
        conn.close()


def person_summary(db_path: str | Path) -> List[Tuple[int, int]]:
    """List ``(person_id, photo_count)`` for every non-zero rid."""
    conn = _connect_readonly(db_path)
    try:
        rows = conn.execute(
            """
            SELECT recommended_id, COUNT(*) AS n
            FROM faces
            WHERE recommended_id != 0
            GROUP BY recommended_id
            ORDER BY n DESC
            """
        ).fetchall()
        return [(int(rid), int(n)) for rid, n in rows]
    finally:
        conn.close()
