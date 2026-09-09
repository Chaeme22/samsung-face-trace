"""``samsung-face-trace extract-models`` -- pull Samsung models from a device.

The Samsung Gallery face-recognition stack is not redistributed with this
package. Each user must extract the model files from their own rooted
Samsung Galaxy device. This command automates the seven required files:

* ``MobileFace.param`` / ``MobileFace.bin``      -- from /system/saiv/face/fr/
* ``model_gcn_128_1_10n.tflite``                  -- from /system/saiv/face/
* ``libFace_Landmark_Engine.camera.samsung.so``   -- from /system/lib64/
* ``lib/FaceBoxRefine.param.bin`` / ``.bin``      -- carved from the .so
* ``lib/FaceLandmark.param.bin``  / ``.bin``      -- carved from the .so

The two pairs of ``Face{BoxRefine,Landmark}.{param.bin,bin}`` are not
distinct files on disk: they are ncnn model blobs embedded inside the
landmark engine shared library at fixed offsets recovered with Ghidra.
The default offsets below come from the reference device used while
authoring this package; other Samsung models may differ -- pass
``--so-offsets`` if you need to override.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rich.console import Console
from rich.table import Table

from samsung_face_trace.core import adb


# Candidate on-device paths to try, in order. Some devices keep the engine
# .so under /system/saiv/face/ instead of /system/lib64/.
_DEVICE_PATHS: Dict[str, List[str]] = {
    "MobileFace.param": [
        "/system/saiv/face/fr/MobileFace.param",
    ],
    "MobileFace.bin": [
        "/system/saiv/face/fr/MobileFace.bin",
    ],
    "model_gcn_128_1_10n.tflite": [
        "/system/saiv/face/model_gcn_128_1_10n.tflite",
        "/system/saiv/face/cluster_pb/model_gcn_128_1_10n.tflite",
    ],
    "libFace_Landmark_Engine.camera.samsung.so": [
        "/system/lib64/libFace_Landmark_Engine.camera.samsung.so",
        "/system/saiv/face/libFace_Landmark_Engine.camera.samsung.so",
    ],
}


# ncnn .param.bin starts with a 4-byte magic number. We scan for this to
# locate the two embedded models inside the .so without relying on
# hardcoded offsets (which shift between Samsung firmware versions).
NCNN_PARAM_MAGIC = bytes.fromhex("dd857600")


@dataclass(frozen=True)
class SoEmbeddedModel:
    """An ncnn model pair carved out of the landmark engine .so.

    ``param_size`` is the byte length of the ``.param.bin`` (network
    architecture). It is stable across Samsung firmware revisions for a
    given architecture, so we hardcode the reference values.

    The ``.bin`` weights file does **not** have a hardcoded size. Instead,
    we carve everything from ``.param.bin``'s end up to the next ncnn
    magic (or end of the .so for the last pair). ncnn loads only the
    bytes the architecture demands and ignores any trailing padding, so
    over-carving is safe.
    """

    pair_name: str          # e.g. "FaceBoxRefine"
    param_size: int         # bytes (architecturally fixed)


# Reference .param.bin sizes for the two embedded ncnn pairs. Verified
# byte-identical across the reference device and S21 (One UI 7) -- the
# Samsung architecture is stable; only weights and code rev differ.
DEFAULT_EMBED_PAIRS: Tuple[SoEmbeddedModel, ...] = (
    SoEmbeddedModel("FaceBoxRefine", param_size=9_712),
    SoEmbeddedModel("FaceLandmark",  param_size=13_624),
)


def _scan_param_offsets(so_bytes: bytes) -> List[int]:
    """Return every offset in ``so_bytes`` where an ncnn .param.bin starts."""
    offsets: List[int] = []
    i = 0
    while True:
        j = so_bytes.find(NCNN_PARAM_MAGIC, i)
        if j < 0:
            break
        offsets.append(j)
        i = j + 1
    return offsets


def _trim_trailing_zeros(data: bytes, alignment: int = 16) -> bytes:
    """Drop trailing zero padding (keep up to ``alignment`` zeros for safety).

    ncnn typically aligns sections to 16 bytes; preserving a small zero
    tail avoids accidentally chopping into the last layer's weights.
    """
    n = len(data)
    while n > alignment and data[n - 1] == 0:
        n -= 1
    # round back up to alignment so we don't half-chop a float
    n = ((n + alignment - 1) // alignment) * alignment
    return data[: min(n, len(data))]


def _strip_text_header(data: bytes, max_header: int = 4096) -> Tuple[bytes, int]:
    """Skip a Samsung-firmware ASCII text header in front of ncnn weights.

    Newer Samsung firmware revisions prepend printf-style format strings
    (e.g. ``"CFaceBoxRefinementCls load_param bytes %d, failed!"``) before
    the actual ncnn weight stream. After the text, there is a variable
    number of zero bytes followed by the first non-zero weight byte.
    Standard ncnn weights begin with a 4-byte storage-format flag (whose
    value is ``0x00000000`` for FP32), so the correct start is exactly
    four bytes before the first non-zero byte.

    Returns ``(stripped_bytes, header_length)`` where ``header_length`` is
    the number of bytes dropped from the front of ``data``.
    """
    if not data:
        return data, 0
    first = data[0]
    if not (0x41 <= first <= 0x5A or 0x61 <= first <= 0x7A):
        return data, 0
    # Strategy: find the first run of >=4 consecutive zero bytes (the
    # alignment padding between the text and the weight stream), then
    # walk past every zero byte that follows. The real ncnn weight
    # stream begins at the first non-zero byte; back up four bytes so we
    # keep the FP32 storage flag (00 00 00 00) at the front.
    search_end = min(max_header, len(data))
    zero_run_start = -1
    i = 0
    while i < search_end:
        if data[i] == 0 and data[i + 1 : i + 4] == b"\x00\x00\x00":
            zero_run_start = i
            break
        i += 1
    if zero_run_start < 0:
        return data, 0
    # Advance past every consecutive zero byte.
    j = zero_run_start
    while j < len(data) and data[j] == 0:
        j += 1
    header_len = max(0, j - 4)
    return data[header_len:], header_len


def _adb_pull_root(remote: str, local: Path, serial: Optional[str]) -> bool:
    """Pull a /system file via ``su -c cat``. Returns True on success."""
    try:
        adb._pull_with_root(remote, local, serial)
        return True
    except adb.AdbError:
        return False


def _resolve_one(name: str, paths: List[str], serial: Optional[str]) -> Optional[str]:
    """Try each candidate path with `ls`; return the first that exists.

    We could just attempt the pull directly, but probing first lets us
    pick the right path before writing potentially empty files.
    """
    import subprocess
    for p in paths:
        cmd = [shutil.which("adb") or "adb"]
        if serial:
            cmd += ["-s", serial]
        cmd += ["shell", f"su -c 'ls {p} 2>/dev/null'"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and proc.stdout.strip() == p:
            return p
    return None


def _carve_bytes(so_bytes: bytes, offset: int, size: int, dst: Path) -> None:
    """Slice ``size`` bytes starting at ``offset`` and write them to ``dst``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    data = so_bytes[offset : offset + size]
    if len(data) != size:
        raise RuntimeError(
            f"Short read at offset {hex(offset)}: requested {size} bytes, "
            f"got {len(data)}. The .so may be truncated or the embedded "
            f"model layout differs from the reference."
        )
    dst.write_bytes(data)


def run(
    *,
    output_dir: Path,
    serial: Optional[str],
    embed_pairs: Optional[Tuple[SoEmbeddedModel, ...]] = None,
    console: Optional[Console] = None,
) -> int:
    """Execute the extract-models command. Returns a process exit code."""
    console = console or Console()
    embed_pairs = embed_pairs or DEFAULT_EMBED_PAIRS

    devices = adb.list_devices()
    if not devices:
        console.print(
            "[red]No adb devices found.[/red] Connect a rooted Samsung "
            "Galaxy via USB and run `adb start-server` first."
        )
        return 1
    if serial and serial not in devices:
        console.print(
            f"[red]Requested serial '{serial}' not connected.[/red] "
            f"Visible devices: {', '.join(devices)}"
        )
        return 1
    if not serial and len(devices) > 1:
        console.print(
            f"[red]Multiple devices connected; specify --serial.[/red] "
            f"Visible: {', '.join(devices)}"
        )
        return 1
    serial = serial or devices[0]
    console.print(f"Using device: [cyan]{serial}[/cyan]")

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "lib").mkdir(exist_ok=True)

    # Step 1 -- pull the top-level files (MobileFace + GCN tflite + .so)
    results: List[Tuple[str, str, bool, str]] = []
    pulled_files: Dict[str, Path] = {}

    for name, candidates in _DEVICE_PATHS.items():
        console.print(f"\n[bold]Pulling[/bold] {name} ...")
        chosen = _resolve_one(name, candidates, serial)
        if chosen is None:
            results.append((name, " | ".join(candidates), False,
                            "not found at any candidate path"))
            continue
        local = output_dir / name
        ok = _adb_pull_root(chosen, local, serial)
        if not ok:
            results.append((name, chosen, False, "pull failed"))
            continue
        size = local.stat().st_size
        pulled_files[name] = local
        results.append((name, chosen, True, f"{size:,} bytes"))

    # Step 2 -- carve embedded ncnn models out of the landmark engine .so.
    # The .param.bin start offsets are found by scanning for the ncnn
    # magic, and each .bin extends from the end of its .param.bin to the
    # next magic (or end of the .so for the last pair). ncnn reads only
    # what the architecture spec demands and ignores any trailing bytes,
    # so over-carving is safe.
    so_path = pulled_files.get("libFace_Landmark_Engine.camera.samsung.so")
    if so_path is not None:
        console.print(
            f"\n[bold]Locating embedded ncnn models[/bold] in "
            f"libFace_Landmark_Engine.camera.samsung.so ..."
        )
        so_bytes = so_path.read_bytes()
        param_offsets = _scan_param_offsets(so_bytes)

        if len(param_offsets) != len(embed_pairs):
            console.print(
                f"[yellow]Expected {len(embed_pairs)} ncnn .param.bin "
                f"signatures in the .so, found {len(param_offsets)} at "
                f"{[hex(o) for o in param_offsets]}.[/yellow] "
                f"Carving will probably fail."
            )

        # Compute the upper bound for each .bin: until the next .param.bin
        # magic, or end of the .so for the final pair.
        bin_end_bounds: List[int] = []
        for i in range(len(param_offsets)):
            if i + 1 < len(param_offsets):
                bin_end_bounds.append(param_offsets[i + 1])
            else:
                bin_end_bounds.append(len(so_bytes))

        for embed, param_off, end_off in zip(embed_pairs, param_offsets, bin_end_bounds):
            bin_off = param_off + embed.param_size
            param_dst = output_dir / f"lib/{embed.pair_name}.param.bin"
            bin_dst = output_dir / f"lib/{embed.pair_name}.bin"
            try:
                _carve_bytes(so_bytes, param_off, embed.param_size, param_dst)
                results.append((
                    f"lib/{embed.pair_name}.param.bin",
                    f"{so_path.name} @ {hex(param_off)} ({embed.param_size:,} B)",
                    True,
                    f"{embed.param_size:,} bytes",
                ))

                bin_raw = so_bytes[bin_off:end_off]
                bin_stripped, header_len = _strip_text_header(bin_raw)
                bin_trimmed = _trim_trailing_zeros(bin_stripped)
                bin_dst.parent.mkdir(parents=True, exist_ok=True)
                bin_dst.write_bytes(bin_trimmed)

                detail = f"{len(bin_trimmed):,} bytes"
                if header_len:
                    detail += f" (skipped {header_len}-B text header)"
                results.append((
                    f"lib/{embed.pair_name}.bin",
                    f"{so_path.name} @ {hex(bin_off)}..{hex(end_off)}",
                    True,
                    detail,
                ))
            except RuntimeError as e:
                results.append((
                    f"lib/{embed.pair_name}.*",
                    f"{so_path.name} @ {hex(param_off)}",
                    False, str(e),
                ))
    else:
        console.print(
            "\n[yellow]Skipping embedded-model carving:[/yellow] "
            "libFace_Landmark_Engine.camera.samsung.so was not pulled."
        )

    # Step 3 -- summary
    table = Table(title="Extraction summary", title_style="bold")
    table.add_column("file")
    table.add_column("source")
    table.add_column("status")
    table.add_column("size / detail")
    for name, src, ok, detail in results:
        marker = "[green]OK[/green]" if ok else "[red]FAIL[/red]"
        table.add_row(name, src, marker, detail)
    console.print()
    console.print(table)

    all_ok = all(ok for _, _, ok, _ in results)
    if all_ok:
        from samsung_face_trace.core.embedding import user_models_dir
        default_loc = user_models_dir()
        console.print(
            f"\n[green]All seven model files written to[/green] "
            f"[bold]{output_dir}[/bold]"
        )
        if output_dir == default_loc:
            # User accepted the default; match/query will auto-discover it.
            console.print(
                "This is the default location, so subsequent commands "
                "do not need [cyan]--models-dir[/cyan]:\n"
                "  [cyan]samsung-face-trace match <photo.jpg> "
                "--db <cmh.db> --face-data <face_data>[/cyan]"
            )
        else:
            console.print(
                f"Use it directly:\n"
                f"  [cyan]samsung-face-trace match <photo.jpg> "
                f"--models-dir {output_dir} ...[/cyan]\n"
                f"or make it the default:\n"
                f"  [cyan]export SAMSUNG_FACE_TRACE_MODELS_DIR={output_dir}[/cyan]"
            )
        return 0
    else:
        n_fail = sum(1 for _, _, ok, _ in results if not ok)
        console.print(
            f"\n[red]{n_fail} file(s) failed.[/red] If your device is a "
            f"different Samsung model, the .so offsets may differ; pass "
            f"--so-offsets or document new offsets with Ghidra."
        )
        return 2
