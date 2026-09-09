"""Quram-equivalent JPEG decoder and Samsung face-alignment warpers.

Samsung Gallery decodes JPEGs through Quram's libqjpeg library; the inverse
DCT, YUV->BGR conversion, and the bilinear warps used during face alignment
are all replicated here so that PC-side embeddings agree with on-device
embeddings down to the bit.

Two distinct decode paths exist inside Samsung's stack:

* ``WINKJ_DoIdct``        -- IFAST (AAN) inverse DCT.
* ``WINKJ_DoIdct_islow``  -- ISLOW inverse DCT.

Experiment on 2026-04-17 shows the production JPEG path is ISLOW, so the
module defaults to ISLOW (``QURAM_DEFAULT_FLAGS = 0`` in libjpeg-turbo).

YUV->BGR uses Samsung's ``FR_yuv420_to_bgr24`` coefficients (recovered
from ``libHpr_RecFace_dl_v1.0.so``):

* ``B = Y + 1.7324460 * (Cb - 128)``
* ``G = Y - 0.3376330 * (Cb - 128) - 0.6980010 * (Cr - 128)``
* ``R = Y + 1.3707050 * (Cr - 128)``

Use::

    from samsung_face_trace.backends import quram_decoder as qd
    bgr = qd.decode(jpeg_path)              # BGR numpy array
    Y, Cb, Cr = qd.decode_yuv420(jpeg_path) # raw planes

The module loads ``libturbojpeg`` lazily through ctypes. On Windows the
shared library is typically named ``turbojpeg.dll``; on Linux/macOS the
fallback names are ``libturbojpeg.so.0`` / ``libturbojpeg.dylib``. If the
library cannot be found, :func:`decode` raises a clear ImportError; in
that case fall back to ``cv2.imdecode`` -- the cosine drift versus the
on-device path is ~1e-3, acceptable for non-forensic comparisons but not
for bit-exact reproduction.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from ctypes import POINTER, c_int, c_ubyte, c_ulong, c_void_p
from pathlib import Path
from typing import Optional, Union

import numpy as np

try:
    from numba import njit
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

    def njit(*args, **kwargs):  # pragma: no cover - trivial fallback
        if len(args) == 1 and callable(args[0]):
            return args[0]

        def deco(f):
            return f

        return deco


# Samsung FR_yuv420_to_bgr24 coefficients (Ghidra confirmed).
SAMSUNG_C_B_Cb = 1.7324460
SAMSUNG_C_G_Cb = -0.3376330
SAMSUNG_C_G_Cr = -0.6980010
SAMSUNG_C_R_Cr = 1.3707050


# libjpeg-turbo flag values.
TJFLAG_FASTDCT = 2048
TJFLAG_ACCURATEDCT = 4096

# Samsung Quram's actual decode path is ISLOW (verified 2026-04-17).
# libjpeg-turbo's default (flags=0) is also ISLOW, so we use 0.
QURAM_DEFAULT_FLAGS = 0


def _candidate_dll_paths() -> list[str]:
    """Return a list of paths to try when loading libturbojpeg.

    The order is: explicit env var, common per-platform locations, the
    system loader (via ``ctypes.util.find_library``), and finally the
    plain library name (relying on ``$PATH``).
    """
    candidates: list[str] = []

    env = os.environ.get("SAMSUNG_FACE_TRACE_TURBOJPEG")
    if env:
        candidates.append(env)

    if sys.platform.startswith("win"):
        for env_var in ("ProgramFiles", "ProgramFiles(x86)"):
            base = os.environ.get(env_var)
            if base:
                candidates.append(str(Path(base) / "libjpeg-turbo64" / "bin" / "turbojpeg.dll"))
                candidates.append(str(Path(base) / "libjpeg-turbo" / "bin" / "turbojpeg.dll"))
        candidates.append("turbojpeg.dll")
    elif sys.platform == "darwin":
        candidates += [
            "/opt/homebrew/lib/libturbojpeg.dylib",
            "/usr/local/lib/libturbojpeg.dylib",
            "libturbojpeg.dylib",
        ]
    else:
        candidates += [
            "/usr/lib/x86_64-linux-gnu/libturbojpeg.so.0",
            "/usr/lib/libturbojpeg.so.0",
            "libturbojpeg.so.0",
        ]

    found = ctypes.util.find_library("turbojpeg")
    if found:
        candidates.append(found)
    return candidates


_tj: Optional[ctypes.CDLL] = None
_load_error: Optional[str] = None


def _load_tj() -> ctypes.CDLL:
    """Lazily load libturbojpeg and configure ctypes prototypes."""
    global _tj, _load_error
    if _tj is not None:
        return _tj
    if _load_error is not None:
        raise ImportError(_load_error)

    last_err = None
    for path in _candidate_dll_paths():
        try:
            tj = ctypes.CDLL(path)
            break
        except OSError as e:
            last_err = e
            continue
    else:
        _load_error = (
            "libturbojpeg not found. Install libjpeg-turbo "
            "(https://libjpeg-turbo.org/) or set "
            "SAMSUNG_FACE_TRACE_TURBOJPEG to the absolute path of "
            f"turbojpeg.{'dll' if sys.platform.startswith('win') else 'so'/'dylib'}.\n"
            f"Last loader error: {last_err}"
        )
        raise ImportError(_load_error)

    tj.tjInitDecompress.restype = c_void_p
    tj.tjDestroy.argtypes = [c_void_p]
    tj.tjDecompressHeader3.argtypes = [
        c_void_p, POINTER(c_ubyte), c_ulong,
        POINTER(c_int), POINTER(c_int), POINTER(c_int), POINTER(c_int),
    ]
    tj.tjDecompressHeader3.restype = c_int
    tj.tjDecompressToYUVPlanes.argtypes = [
        c_void_p, POINTER(c_ubyte), c_ulong,
        POINTER(POINTER(c_ubyte)), c_int, POINTER(c_int), c_int, c_int,
    ]
    tj.tjDecompressToYUVPlanes.restype = c_int
    tj.tjPlaneWidth.argtypes = [c_int, c_int, c_int]
    tj.tjPlaneWidth.restype = c_int
    tj.tjPlaneHeight.argtypes = [c_int, c_int, c_int]
    tj.tjPlaneHeight.restype = c_int

    _tj = tj
    return tj


def set_turbojpeg_library(path: Union[str, Path]) -> None:
    """Override the libturbojpeg location and force a reload on next call."""
    global _tj, _load_error
    os.environ["SAMSUNG_FACE_TRACE_TURBOJPEG"] = str(path)
    _tj = None
    _load_error = None


def is_turbojpeg_available() -> bool:
    """Return True if libturbojpeg can be loaded on this system.

    Probes the loader once and caches the result implicitly via the
    module-level ``_tj`` / ``_load_error`` state. Use this to decide
    between the bit-exact Quram path and an OpenCV fallback.
    """
    try:
        _load_tj()
        return True
    except ImportError:
        return False


def decode_yuv420(
    jpeg: Union[str, Path, bytes, bytearray],
    flags: int = QURAM_DEFAULT_FLAGS,
):
    """Decode a JPEG into YUV420 planar arrays.

    ``flags`` selects the IDCT path; the default (0 / ISLOW) matches the
    on-device Quram pipeline. ``TJFLAG_FASTDCT`` (2048) uses libjpeg's
    IFAST -- visually similar but **not** bit-exact to Samsung.
    """
    tj = _load_tj()

    if isinstance(jpeg, (bytes, bytearray)):
        jpeg_bytes = bytes(jpeg)
    else:
        with open(jpeg, "rb") as f:
            jpeg_bytes = f.read()

    buf = (c_ubyte * len(jpeg_bytes)).from_buffer_copy(jpeg_bytes)
    h = tj.tjInitDecompress()
    try:
        w = c_int(); ht = c_int(); sub = c_int(); cs = c_int()
        rc = tj.tjDecompressHeader3(
            h, buf, len(jpeg_bytes),
            ctypes.byref(w), ctypes.byref(ht),
            ctypes.byref(sub), ctypes.byref(cs),
        )
        if rc != 0:
            raise RuntimeError("tjDecompressHeader3 failed")
        width, height, subsamp = w.value, ht.value, sub.value

        pw = [tj.tjPlaneWidth(i, width, subsamp) for i in range(3)]
        ph = [tj.tjPlaneHeight(i, height, subsamp) for i in range(3)]

        planes = []
        dest = (POINTER(c_ubyte) * 3)()
        strides = (c_int * 3)(0, 0, 0)
        for i in range(3):
            arr = np.zeros((ph[i], pw[i]), dtype=np.uint8)
            planes.append(arr)
            dest[i] = arr.ctypes.data_as(POINTER(c_ubyte))

        rc = tj.tjDecompressToYUVPlanes(
            h, buf, len(jpeg_bytes), dest, width, strides, height, flags
        )
        if rc != 0:
            raise RuntimeError("tjDecompressToYUVPlanes failed")
        return planes[0], planes[1], planes[2]
    finally:
        tj.tjDestroy(h)


def yuv420_to_bgr_samsung(Y: np.ndarray, Cb: np.ndarray, Cr: np.ndarray) -> np.ndarray:
    """Apply Samsung's ``FR_yuv420_to_bgr24`` coefficients.

    Chroma planes are upsampled with nearest-neighbour replication, matching
    Quram's behaviour.
    """
    h, w = Y.shape
    Y_f = Y.astype(np.float64)
    Cb_up = np.repeat(np.repeat(Cb.astype(np.float64) - 128.0, 2, axis=1), 2, axis=0)[:h, :w]
    Cr_up = np.repeat(np.repeat(Cr.astype(np.float64) - 128.0, 2, axis=1), 2, axis=0)[:h, :w]

    B = np.clip(Y_f + SAMSUNG_C_B_Cb * Cb_up, 0, 255).astype(np.uint8)
    G = np.clip(Y_f + SAMSUNG_C_G_Cb * Cb_up + SAMSUNG_C_G_Cr * Cr_up, 0, 255).astype(np.uint8)
    R = np.clip(Y_f + SAMSUNG_C_R_Cr * Cr_up, 0, 255).astype(np.uint8)
    return np.stack([B, G, R], axis=2)


def decode(jpeg: Union[str, Path, bytes, bytearray],
           flags: int = QURAM_DEFAULT_FLAGS) -> np.ndarray:
    """Decode a JPEG into a BGR uint8 array using the Samsung pipeline."""
    Y, Cb, Cr = decode_yuv420(jpeg, flags=flags)
    return yuv420_to_bgr_samsung(Y, Cb, Cr)


# ---------------------------------------------------------------------------
# Samsung 96x112 face alignment (FCFR affine warp) -- bit-exact replica.
#
# Reference points come from ``DAT_001f0d30`` in
# ``libHpr_RecFace_dl_v1.0.so`` (Ghidra). The destination 13 points are
# obtained by scaling the references by ``FCFR_SCALE = 1.4`` and
# centering them in a 96x112 canvas.
# ---------------------------------------------------------------------------

FCFR_REF_13PT = np.array(
    [
        (23.2805, 16.4193), (8.7196, 15.5807), (40.7197, 16.4193), (55.2803, 15.5807),
        (31.9995, 15.8093), (31.9991, 32.6848), (31.9993, 24.2158), (31.9992, 39.9930),
        (23.1633, 38.0771), (40.8351, 38.0774), (18.8363, 51.6956), (45.1621, 51.6962),
        (31.9992, 46.9566),
    ],
    dtype=np.float64,
)
FCFR_SCALE = 1.4
FCFR_REF_SIZE = 64.0
FCFR_DST_W = 96
FCFR_DST_H = 112


def fcfr_compute_dst_13pt(dst_w: int = FCFR_DST_W, dst_h: int = FCFR_DST_H) -> np.ndarray:
    """Replicate ``FR_KeyPoint_CropBGRAlignFace``'s destination layout."""
    ox = (dst_w - FCFR_SCALE * FCFR_REF_SIZE) * 0.5
    oy = (dst_h - FCFR_SCALE * FCFR_REF_SIZE) * 0.5
    return np.column_stack(
        [ox + FCFR_SCALE * FCFR_REF_13PT[:, 0],
         oy + FCFR_SCALE * FCFR_REF_13PT[:, 1]]
    )


def fcfr_cal_affine(src_x, src_y, dst_x, dst_y, n: int):
    """Replicate ``FCFR_CalAffineTransformData_float``.

    Returns the dst->src similarity transform parameters::

        src_x = a * dst_x - b * dst_y + tx
        src_y = b * dst_x + a * dst_y + ty
    """
    dst_x = np.asarray(dst_x, dtype=np.float64)
    dst_y = np.asarray(dst_y, dtype=np.float64)
    src_x = np.asarray(src_x, dtype=np.float64)
    src_y = np.asarray(src_y, dtype=np.float64)

    sum_sqd = np.sum(dst_x * dst_x + dst_y * dst_y)
    sum_dx = np.sum(dst_x)
    sum_dy = np.sum(dst_y)
    ATA = np.array(
        [
            [sum_sqd, 0, sum_dx, sum_dy],
            [0, sum_sqd, -sum_dy, sum_dx],
            [sum_dx, -sum_dy, n, 0],
            [sum_dy, sum_dx, 0, n],
        ],
        dtype=np.float64,
    )
    ATb = np.array(
        [
            np.sum(dst_x * src_x + dst_y * src_y),
            np.sum(dst_x * src_y - dst_y * src_x),
            np.sum(src_x),
            np.sum(src_y),
        ],
        dtype=np.float64,
    )
    p = np.linalg.solve(ATA, ATb)
    return float(p[0]), float(p[1]), float(p[2]), float(p[3])


@njit(cache=True)
def _fcfr_warp_scalar(bgr_src, a, b, tx, ty, W, H):
    """``FCFR_BGR_AffineTransformImage_Sam_Bilinear`` bit-exact replica.

    Numerical ordering is preserved exactly to match Samsung's scalar
    float32 implementation; numpy/SIMD vectorisation is intentionally
    avoided. Numba JIT recovers acceptable performance.
    """
    h_src, w_src, _ = bgr_src.shape
    out = np.zeros((H, W, 3), dtype=np.uint8)

    max_size = H if H > W else W
    ptr = np.zeros(max_size, dtype=np.float32)
    s = np.zeros(max_size, dtype=np.float32)
    for i in range(max_size):
        ptr[i] = np.float32(i) * a
        s[i] = np.float32(i) * b

    for row in range(H):
        s_row = s[row]
        ptr_row = ptr[row]
        for col in range(W):
            src_y = ptr_row + ty + s[col]
            src_x = ptr[col] + (tx - s_row)
            if (src_y >= np.float32(0.0) and src_x >= np.float32(0.0)
                    and src_x < np.float32(w_src - 1)
                    and src_y < np.float32(h_src - 1)):
                x0 = np.int32(src_x)
                y0 = np.int32(src_y)
                fx = src_x - np.float32(x0)
                fy = src_y - np.float32(y0)
                one_minus_fx = np.float32(1.0) - fx
                one_minus_fy = np.float32(1.0) - fy
                for c in range(3):
                    TL = np.float32(bgr_src[y0, x0, c])
                    TR = np.float32(bgr_src[y0, x0 + 1, c])
                    BL = np.float32(bgr_src[y0 + 1, x0, c])
                    BR = np.float32(bgr_src[y0 + 1, x0 + 1, c])
                    top = one_minus_fx * TL + TR * fx
                    bot = one_minus_fx * BL + BR * fx
                    val = top * one_minus_fy + fy * bot + np.float32(0.5)
                    vi = np.int32(val)
                    if vi > 254:
                        out[row, col, c] = 255
                    elif vi < 1:
                        out[row, col, c] = 0
                    else:
                        out[row, col, c] = np.uint8(vi)
    return out


def fcfr_warp_bgr(bgr_src, a, b, tx, ty, W: int = FCFR_DST_W, H: int = FCFR_DST_H):
    """Wrapper around the Numba kernel with float32 casting."""
    return _fcfr_warp_scalar(
        bgr_src,
        np.float32(a), np.float32(b), np.float32(tx), np.float32(ty),
        W, H,
    )


# ---------------------------------------------------------------------------
# Samsung BST13PT 128x128 landmark-input alignment (grayscale).
# Replicates ``BST13PT_GRAY_AffineTransformImage_Sam_Bilinear_align_center``.
# ---------------------------------------------------------------------------


@njit(cache=True)
def _bst13pt_gray_warp_scalar(src_gray, a, b, tx, ty, offset, W, H):
    """Bit-exact replica of the BST13PT grayscale aligner.

    Sample coordinates follow Ghidra's recovered formula::

        src_y = a * row + b * (col - offset) + ty
        src_x = a * (col - offset) - b * row + tx
    """
    h_src, w_src = src_gray.shape
    out = np.zeros((H, W), dtype=np.uint8)
    max_size = H if H > W else W
    ptr = np.zeros(max_size, dtype=np.float32)
    s = np.zeros(max_size, dtype=np.float32)
    for i in range(max_size):
        ptr[i] = np.float32(i) * a
        s[i] = np.float32(i) * b

    for row in range(H):
        s_row = s[row]
        ptr_row = ptr[row]
        for col in range(W):
            col_minus_offset = np.float32(col) - offset
            src_y = ptr_row + ty + b * col_minus_offset
            src_x = (tx - s_row) + a * col_minus_offset
            if (src_y >= np.float32(0.0) and src_x >= np.float32(0.0)
                    and src_x < np.float32(w_src - 1)
                    and src_y < np.float32(h_src - 1)):
                x0 = np.int32(src_x)
                y0 = np.int32(src_y)
                fx = src_x - np.float32(x0)
                fy = src_y - np.float32(y0)
                TL = np.float32(src_gray[y0, x0])
                TR = np.float32(src_gray[y0, x0 + 1])
                BL = np.float32(src_gray[y0 + 1, x0])
                BR = np.float32(src_gray[y0 + 1, x0 + 1])
                one_minus_fx = np.float32(1.0) - fx
                one_minus_fy = np.float32(1.0) - fy
                top = one_minus_fx * TL + TR * fx
                bot = one_minus_fx * BL + BR * fx
                val = top * one_minus_fy + fy * bot + np.float32(0.5)
                vi = np.int32(val)
                if vi < 0:
                    out[row, col] = 0
                elif vi > 255:
                    out[row, col] = 255
                else:
                    out[row, col] = np.uint8(vi)
    return out


def bst13pt_gray_warp(src_gray, a, b, tx, ty, offset, W: int = 128, H: int = 128):
    """Float32-cast wrapper around :func:`_bst13pt_gray_warp_scalar`."""
    return _bst13pt_gray_warp_scalar(
        src_gray,
        np.float32(a), np.float32(b), np.float32(tx), np.float32(ty),
        np.float32(offset), W, H,
    )


# ---------------------------------------------------------------------------
# Samsung BilinearResize_GRAY (libFace_Landmark_Engine.so + 0x3da14).
# Fixed-point Q8 accumulator + two-stage quantisation.
# ---------------------------------------------------------------------------


@njit(cache=True)
def _samsung_bilinear_resize_gray(src, dst_w, dst_h):
    """Bit-exact replica of Samsung's grayscale bilinear resize."""
    src_h, src_w = src.shape
    out = np.zeros((dst_h, dst_w), dtype=np.uint8)
    if dst_w == 0 or dst_h == 0:
        return out
    step_x = (src_w << 8) // dst_w
    step_y = (src_h << 8) // dst_h
    for dy in range(dst_h):
        sy_q = dy * step_y
        y0 = sy_q >> 8
        if y0 > src_h - 2:
            y0 = src_h - 2
        wy = sy_q & 0xff
        inv_wy = 256 - wy
        sx_q = 0
        for dx in range(dst_w):
            x0 = sx_q >> 8
            if x0 > src_w - 2:
                x0 = src_w - 2
            wx = sx_q & 0xff
            inv_wx = 256 - wx
            tl = src[y0, x0]
            tr = src[y0, x0 + 1]
            bl = src[y0 + 1, x0]
            br = src[y0 + 1, x0 + 1]
            v = (((inv_wx * inv_wy) >> 8) * tl
                 + ((wx * inv_wy) >> 8) * tr
                 + ((inv_wx * wy) >> 8) * bl
                 + ((wx * wy) >> 8) * br)
            v = v >> 8
            if v >= 255:
                v = 255
            out[dy, dx] = v
            sx_q += step_x
    return out


def samsung_bilinear_resize_gray(src_gray, dst_w: int, dst_h: int) -> np.ndarray:
    """Public wrapper around the Numba kernel."""
    return _samsung_bilinear_resize_gray(src_gray, int(dst_w), int(dst_h))


def align_face_96x112(bgr_src: np.ndarray, src_13pts: np.ndarray) -> np.ndarray:
    """Align a face to a 96x112 BGR patch using 13 landmark points.

    This is the public entry point used by the embedding pipeline.
    """
    src = np.asarray(src_13pts, dtype=np.float64)
    dst = fcfr_compute_dst_13pt()
    a, b, tx, ty = fcfr_cal_affine(src[:, 0], src[:, 1], dst[:, 0], dst[:, 1], 13)
    return fcfr_warp_bgr(bgr_src, a, b, tx, ty)
