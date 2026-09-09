"""Tests for ``samsung_face_trace.core.adb`` (offline contracts only).

The real adb binary is not invoked; we patch ``shutil.which`` and
``subprocess.run`` to exercise the error-handling paths.
"""

from __future__ import annotations

import subprocess
from unittest.mock import patch

import pytest

from samsung_face_trace.core import adb


def test_adb_not_on_path_raises(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(adb.AdbError, match="adb not found on PATH"):
        adb.list_devices()


def test_list_devices_parses_output(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/adb")

    fake = subprocess.CompletedProcess(
        args=["adb", "devices"],
        returncode=0,
        stdout="List of devices attached\nABCDEF1234\tdevice\nFFFF\tunauthorized\n",
        stderr="",
    )
    with patch("samsung_face_trace.core.adb.subprocess.run", return_value=fake):
        serials = adb.list_devices()
    # 'unauthorized' is excluded; only 'device' status counts.
    assert serials == ["ABCDEF1234"]


def test_list_devices_nonzero_exit_raises(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/adb")
    fake = subprocess.CompletedProcess(
        args=["adb", "devices"], returncode=1, stdout="", stderr="boom",
    )
    with patch("samsung_face_trace.core.adb.subprocess.run", return_value=fake):
        with pytest.raises(adb.AdbError, match="adb devices.*failed"):
            adb.list_devices()


def test_pull_artifacts_requires_device(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/adb")
    fake = subprocess.CompletedProcess(
        args=["adb", "devices"], returncode=0,
        stdout="List of devices attached\n", stderr="",
    )
    with patch("samsung_face_trace.core.adb.subprocess.run", return_value=fake):
        with pytest.raises(adb.AdbError, match="No adb devices"):
            with adb.pull_artifacts():
                pass


def test_pull_artifacts_rejects_unknown_serial(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/adb")
    fake = subprocess.CompletedProcess(
        args=["adb", "devices"], returncode=0,
        stdout="List of devices attached\nABCDEF\tdevice\n", stderr="",
    )
    with patch("samsung_face_trace.core.adb.subprocess.run", return_value=fake):
        with pytest.raises(adb.AdbError, match="not connected"):
            with adb.pull_artifacts(serial="WRONG"):
                pass


def test_pull_artifacts_rejects_ambiguous_when_multiple_devices(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/adb")
    fake = subprocess.CompletedProcess(
        args=["adb", "devices"], returncode=0,
        stdout="List of devices attached\nAAA\tdevice\nBBB\tdevice\n", stderr="",
    )
    with patch("samsung_face_trace.core.adb.subprocess.run", return_value=fake):
        with pytest.raises(adb.AdbError, match="Multiple devices"):
            with adb.pull_artifacts():
                pass
