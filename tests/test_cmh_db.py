"""Tests for ``samsung_face_trace.core.cmh_db``."""

from __future__ import annotations

import sqlite3

import pytest

from samsung_face_trace.core import cmh_db


def test_load_clusters_groups_by_recommended_id(fake_cmh_db):
    by_person = cmh_db.load_clusters(fake_cmh_db)
    # rid 100025 has two photos, 100027 has one, 0 (unclustered) has one.
    assert sorted(by_person.keys()) == [0, 100025, 100027]
    assert len(by_person[100025]) == 2
    assert len(by_person[100027]) == 1


def test_slot_to_rid_map_inverse(fake_cmh_db):
    by_person = cmh_db.load_clusters(fake_cmh_db)
    rid_map = cmh_db.slot_to_rid_map(by_person)
    # Every (slot, rid) in by_person should round-trip through rid_map.
    for rid, items in by_person.items():
        for slot, _path in items:
            assert rid_map[slot][0] == rid


def test_list_photos_for_person_joins_files(fake_cmh_db):
    photos = cmh_db.list_photos_for_person(fake_cmh_db, 100025)
    assert len(photos) == 2
    paths = {p.path for p in photos}
    assert paths == {"/DCIM/a.jpg", "/DCIM/b.jpg"}
    # Bbox should be a 4-tuple of ints.
    for p in photos:
        assert isinstance(p.bbox, tuple) and len(p.bbox) == 4


def test_list_photos_handles_missing_person(fake_cmh_db):
    assert cmh_db.list_photos_for_person(fake_cmh_db, 999999) == []


def test_person_summary_excludes_zero_rid(fake_cmh_db):
    summary = cmh_db.person_summary(fake_cmh_db)
    rids = {rid for rid, _ in summary}
    assert 0 not in rids
    assert 100025 in rids and 100027 in rids
    counts = dict(summary)
    assert counts[100025] == 2
    assert counts[100027] == 1


def test_load_clusters_is_read_only(fake_cmh_db, tmp_path):
    """Open via load_clusters and verify the DB file is not modified."""
    import os
    before = os.stat(fake_cmh_db).st_mtime_ns
    cmh_db.load_clusters(fake_cmh_db)
    after = os.stat(fake_cmh_db).st_mtime_ns
    assert before == after


def test_load_face_data_references_unions_all_supported_tables(tmp_path):
    db_path = tmp_path / "references.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE faces (face_data INTEGER);
        CREATE TABLE key_faces (face_data INTEGER);
        CREATE TABLE contacts (face_data INTEGER);
        CREATE TABLE faces_backup (face_data INTEGER);

        INSERT INTO faces VALUES (1), (2);
        INSERT INTO key_faces VALUES (2), (3);
        INSERT INTO contacts VALUES (4), (NULL);
        INSERT INTO faces_backup VALUES (2), (5);
        """
    )
    conn.commit()
    conn.close()

    references = cmh_db.load_face_data_references(db_path)

    assert references == {
        1: ("faces",),
        2: ("faces", "key_faces", "faces_backup"),
        3: ("key_faces",),
        4: ("contacts",),
        5: ("faces_backup",),
    }


def test_load_face_data_references_tolerates_schema_variations(tmp_path):
    db_path = tmp_path / "partial.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE faces (face_data);
        CREATE TABLE key_faces (_id INTEGER);
        INSERT INTO faces VALUES (7), ('invalid'), (NULL);
        """
    )
    conn.commit()
    conn.close()

    assert cmh_db.load_face_data_references(db_path) == {7: ("faces",)}
