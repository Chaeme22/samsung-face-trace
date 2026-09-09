"""Pull `cmh.db` and `face_data` from a connected Samsung device via adb.

``cmh.db`` always lives under ``/data/data/com.samsung.cmh/``, while the
``face_data`` blob's parent package varies: newer Samsung firmware keeps
it under ``com.samsung.faceservice/face/`` and older builds keep it
under ``com.samsung.cmh/files/``. Both candidates are probed.

Reading either path requires root. The package never escalates
privileges on its own; the device is expected to be in a state where
``adb shell su -c cat <path>`` succeeds (i.e. Magisk or a userdebug
build with adb root).

This module is intentionally a thin wrapper. It shells out to the
system ``adb`` binary, so users are responsible for installing
platform-tools and pre-authorising the device.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional


# Candidate on-device paths. The face_data file's location varies between
# Samsung firmware revisions (faceservice subdir on most recent builds,
# the cmh subdir on a couple of older ones), so we probe each candidate
# in order and use the first one that exists.
CMH_DB_REMOTES: List[str] = [
    "/data/data/com.samsung.cmh/databases/cmh.db",
]
FACE_DATA_REMOTES: List[str] = [
    "/data/data/com.samsung.faceservice/face/face_data",
    "/data/data/com.samsung.cmh/files/face_data",
]


class AdbError(RuntimeError):
    """Raised when an adb invocation fails."""


@dataclass(frozen=True)
class ExtractedArtifacts:
    """Local paths to the two files pulled from the device."""

    cmh_db: Path
    face_data: Path


def _adb_path() -> str:
    found = shutil.which("adb")
    if not found:
        raise AdbError(
            "adb not found on PATH. Install Android platform-tools and "
            "re-run, or pass --db / --face-data to use offline mode."
        )
    return found


def _run_adb(args: List[str], serial: Optional[str] = None) -> subprocess.CompletedProcess:
    cmd = [_adb_path()]
    if serial:
        cmd += ["-s", serial]
    cmd += args
    return subprocess.run(cmd, capture_output=True, text=True)


def list_devices() -> List[str]:
    """Return the serials of devices currently visible to adb."""
    proc = _run_adb(["devices"])
    if proc.returncode != 0:
        raise AdbError(f"`adb devices` failed: {proc.stderr.strip()}")
    serials: List[str] = []
    for line in proc.stdout.splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            serials.append(parts[0])
    return serials


def _pull_with_root(remote: str, local: Path, serial: Optional[str]) -> None:
    """Copy ``remote`` to ``local`` using ``su`` because /data/data is root-only.

    Strategy: ``adb shell su -c "cat <remote>"`` and stream stdout into a
    local file. This avoids ``adb pull``'s permission-check failure on
    non-rooted directories.
    """
    cmd = [_adb_path()]
    if serial:
        cmd += ["-s", serial]
    cmd += ["exec-out", "su", "-c", f"cat {remote}"]

    with open(local, "wb") as out:
        proc = subprocess.run(cmd, stdout=out, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise AdbError(
            f"Failed to pull {remote} (return code {proc.returncode}).\n"
            f"stderr: {proc.stderr.decode(errors='replace').strip()}\n"
            f"Hint: ensure the device is rooted and `su` is available, "
            f"or pull the file manually and pass --db / --face-data."
        )
    if local.stat().st_size == 0:
        # SHM is often zero bytes on a freshly-opened WAL DB; only treat
        # zero-byte main db / face_data as an error.
        if not remote.endswith("-shm"):
            raise AdbError(
                f"Pulled {remote} but the file is empty. The path may not "
                f"exist on this device, or `su` returned no output."
            )


def _file_exists_remote(remote: str, serial: str) -> bool:
    """Return True if ``remote`` exists on the device (probed via su)."""
    cmd = [_adb_path(), "-s", serial, "shell",
           f"su -c 'test -f {remote} && echo OK'"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0 and proc.stdout.strip() == "OK"


def _first_existing(candidates: List[str], serial: str) -> Optional[str]:
    for path in candidates:
        if _file_exists_remote(path, serial):
            return path
    return None


def resolve_device(serial: Optional[str] = None) -> str:
    """Verify that exactly one rooted device matches, and return its serial.

    Raises :class:`AdbError` if zero or multiple devices are visible (and
    a serial was not pinned), or if the requested serial is missing.
    """
    devices = list_devices()
    if not devices:
        raise AdbError("No adb devices found. Plug in a device or run `adb start-server`.")
    if serial and serial not in devices:
        raise AdbError(
            f"Requested serial '{serial}' not connected. "
            f"Visible devices: {', '.join(devices) or '(none)'}"
        )
    if not serial and len(devices) > 1:
        raise AdbError(
            f"Multiple devices connected; specify one with --serial. "
            f"Visible: {', '.join(devices)}"
        )
    return serial or devices[0]


@contextmanager
def pull_artifacts(serial: Optional[str] = None) -> Iterator[ExtractedArtifacts]:
    """Pull cmh.db (with WAL/SHM if present) and face_data into a temp directory.

    cmh.db is a write-ahead-log SQLite database. The ``-wal`` and ``-shm``
    sidecars hold uncommitted writes that have not yet been checkpointed
    into the main db file. Reading the main db without them yields a
    stale snapshot — e.g. immediately after photos are deleted from the
    Gallery, the faces-row purge sits in the WAL until the next
    checkpoint. Both sidecars are pulled when they exist and placed next
    to the main db file so that SQLite auto-merges them on open.

    Yields :class:`ExtractedArtifacts` whose paths remain valid only for
    the duration of the ``with`` block; the temporary directory is
    removed on exit.

    Raises
    ------
    AdbError
        If adb is not installed, no device is connected, the requested
        ``serial`` is not visible, or either source file cannot be
        located / pulled.
    """
    serial = resolve_device(serial)

    cmh_remote = _first_existing(CMH_DB_REMOTES, serial)
    if cmh_remote is None:
        raise AdbError(
            "cmh.db not found at any known location on the device:\n  "
            + "\n  ".join(CMH_DB_REMOTES)
        )
    fd_remote = _first_existing(FACE_DATA_REMOTES, serial)
    if fd_remote is None:
        raise AdbError(
            "face_data not found at any known location on the device:\n  "
            + "\n  ".join(FACE_DATA_REMOTES)
        )

    tmp = Path(tempfile.mkdtemp(prefix="samsung_face_trace_"))
    try:
        cmh_local = tmp / "cmh.db"
        fd_local = tmp / "face_data"
        _pull_with_root(cmh_remote, cmh_local, serial)
        # Pull WAL / SHM sidecars if they exist on the device. SQLite will
        # auto-merge them on open as long as they sit next to the main db.
        for suffix in ("-wal", "-shm"):
            wal_remote = cmh_remote + suffix
            if _file_exists_remote(wal_remote, serial):
                try:
                    _pull_with_root(wal_remote, tmp / f"cmh.db{suffix}", serial)
                except AdbError:
                    # Sidecar might disappear mid-pull during an active
                    # checkpoint. Missing sidecars are harmless — the main
                    # db is still valid on its own.
                    pass
        _pull_with_root(fd_remote, fd_local, serial)
        yield ExtractedArtifacts(cmh_db=cmh_local, face_data=fd_local)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
