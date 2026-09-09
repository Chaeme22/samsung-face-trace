"""Regression tests for ``samsung_face_trace.commands.extract``.

The unit under test is the ``_strip_text_header`` helper that adapts
extracted ncnn ``.bin`` files to the format PC ncnn expects.

Three on-device formats have been observed in the wild:

* **No header** (A23 One UI 5.1 / 6, REF) -- the segment begins with the
  standard ncnn float32 flag ``00 00 00 00`` followed immediately by
  weight bytes.
* **Header + 8-byte zero pad** (S21 One UI 6.1 -- BoxRefine, S21 One UI 7
  -- BoxRefine) -- ASCII format string then 8 zero bytes, then weights.
  Our extractor must keep 4 of those zeros as the FP32 flag and discard
  the rest.
* **Header + 7-byte zero pad** (S21 One UI 6.1 -- Landmark, S21 One UI 7
  -- Landmark) -- one fewer zero in the padding. Same outcome: keep 4
  zeros as the flag, discard the rest.

Each test below feeds a synthetic byte stream that mimics one of these
shapes and checks the stripped output starts with exactly four zero
bytes followed by the expected first weight byte.
"""

from __future__ import annotations

import pytest

from samsung_face_trace.commands.extract import (
    _scan_param_offsets,
    _strip_text_header,
    _trim_trailing_zeros,
    NCNN_PARAM_MAGIC,
)


# A non-zero placeholder for the first weight byte. Choosing a single
# byte makes the assertions easy to read.
WEIGHT_MARKER = 0xD6


def _weights(n: int) -> bytes:
    """Synthetic weight stream: WEIGHT_MARKER followed by n-1 zeros."""
    return bytes([WEIGHT_MARKER] + [0] * (n - 1))


# ---------------------------------------------------------------------------
# _strip_text_header
# ---------------------------------------------------------------------------


def test_strip_header_passthrough_when_no_header():
    """REF/A23 OneUI5.1 -- segment starts directly with FP32 flag."""
    stream = b"\x00\x00\x00\x00" + _weights(100)
    stripped, header_len = _strip_text_header(stream)
    assert header_len == 0
    assert stripped == stream
    assert stripped[:4] == b"\x00\x00\x00\x00"
    assert stripped[4] == WEIGHT_MARKER


def test_strip_header_handles_8_byte_padding():
    """S21 One UI 6.1 BoxRefine -- 8 zero bytes between text and weights."""
    text = b"CFaceBoxRefinementCls load_param bytes %d, failed!\n"
    pad = b"\x00" * 8
    stream = text + pad + _weights(100)
    stripped, header_len = _strip_text_header(stream)
    # We must drop the text plus 4 of the 8 zero bytes, leaving 4 zeros
    # (the FP32 flag) immediately before the first weight byte.
    assert header_len == len(text) + 4
    assert stripped[:4] == b"\x00\x00\x00\x00"
    assert stripped[4] == WEIGHT_MARKER


def test_strip_header_handles_7_byte_padding():
    """S21 One UI 6.1 Landmark -- 7 zero bytes between text and weights."""
    text = b"Face landmark load_param bytes %d , failed !\n"
    pad = b"\x00" * 7
    stream = text + pad + _weights(100)
    stripped, header_len = _strip_text_header(stream)
    assert header_len == len(text) + 3
    assert stripped[:4] == b"\x00\x00\x00\x00"
    assert stripped[4] == WEIGHT_MARKER


def test_strip_header_handles_minimum_4_byte_padding():
    """Lower bound: exactly 4 zero bytes form the FP32 flag itself."""
    text = b"Header\n"
    pad = b"\x00" * 4
    stream = text + pad + _weights(100)
    stripped, header_len = _strip_text_header(stream)
    assert header_len == len(text)
    assert stripped[:4] == b"\x00\x00\x00\x00"
    assert stripped[4] == WEIGHT_MARKER


def test_strip_header_ignores_short_zero_runs_inside_text():
    """A null byte that ends one printf string before the next must NOT
    trigger early termination of the header search."""
    # Two C strings joined by a single null byte -- exactly the shape of
    # the on-device header where format strings are stored back-to-back.
    text = b"load_param bytes %d, failed!\x00load_model bytes %d, failed!\n"
    pad = b"\x00" * 8
    stream = text + pad + _weights(100)
    stripped, _ = _strip_text_header(stream)
    assert stripped[:4] == b"\x00\x00\x00\x00"
    assert stripped[4] == WEIGHT_MARKER


def test_strip_header_no_op_when_first_byte_is_not_ascii():
    """If the segment does not begin with an ASCII letter, we treat it
    as a standard ncnn stream and leave it alone."""
    stream = b"\xff\xfe\xfd\x00" + _weights(100)
    stripped, header_len = _strip_text_header(stream)
    assert header_len == 0
    assert stripped == stream


def test_strip_header_empty_input():
    stripped, header_len = _strip_text_header(b"")
    assert stripped == b""
    assert header_len == 0


# ---------------------------------------------------------------------------
# _scan_param_offsets
# ---------------------------------------------------------------------------


def test_scan_finds_every_magic():
    blob = b"AAAA" + NCNN_PARAM_MAGIC + b"BB" + NCNN_PARAM_MAGIC + b"CCCC"
    assert _scan_param_offsets(blob) == [4, 4 + 4 + 2]


def test_scan_returns_empty_when_no_magic():
    assert _scan_param_offsets(b"") == []
    assert _scan_param_offsets(b"abcdef" * 100) == []


# ---------------------------------------------------------------------------
# _trim_trailing_zeros
# ---------------------------------------------------------------------------


def test_trim_trailing_zeros_keeps_alignment_boundary():
    """The trimmer should keep enough trailing zeros to stay on a 16-byte
    boundary so that the last weight is not accidentally cropped."""
    data = b"\x01\x02\x03" + b"\x00" * 200
    trimmed = _trim_trailing_zeros(data, alignment=16)
    # First three non-zero bytes preserved; final length is a multiple of 16.
    assert trimmed[:3] == b"\x01\x02\x03"
    assert len(trimmed) % 16 == 0
    assert len(trimmed) >= 3
    assert len(trimmed) <= len(data)


def test_trim_trailing_zeros_noop_when_no_trailing_zeros():
    data = b"\x01" * 32
    assert _trim_trailing_zeros(data) == data
