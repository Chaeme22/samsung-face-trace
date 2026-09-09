"""Run the Samsung-equivalent face-embedding pipeline on a single photo.

The bit-exact replicator lives in :mod:`samsung_face_trace.backends.face_match`;
this module is a thin convenience wrapper that handles model-path
resolution and L2 normalisation.

Required model files (extracted from a Samsung Gallery installation):

* ``MobileFace.param`` / ``MobileFace.bin`` -- final embedding extractor
* ``lib/FaceBoxRefine.param.bin`` / ``lib/FaceBoxRefine.bin`` -- detector
* ``lib/FaceLandmark.param.bin`` / ``lib/FaceLandmark.bin`` -- 13-pt
  landmark net

The path of the directory holding these files is provided by the caller
(typically through the CLI's ``--models-dir`` option) or via the
``SAMSUNG_FACE_TRACE_MODELS_DIR`` environment variable.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np

from samsung_face_trace.backends import cluster_match, face_match
from samsung_face_trace.backends.face_match import PipelineConfig


def configure(models_dir: str | Path) -> PipelineConfig:
    """Bind a models directory to the vendored backend.

    Returns the resolved :class:`PipelineConfig`, useful for callers that
    want to inspect or re-use the resolved paths.
    """
    cfg = PipelineConfig.from_dir(models_dir)
    face_match.set_active_config(cfg)
    return cfg


def extract_embedding(
    image_path: str | Path,
    models_dir: str | Path,
) -> Optional[np.ndarray]:
    """Run the Samsung-equivalent pipeline on ``image_path``.

    Parameters
    ----------
    image_path : str | Path
        Photo to embed (JPEG recommended; the on-device pipeline is tuned
        for JPEG and the bundled Quram-equivalent decoder gives bit-exact
        agreement only on JPEGs).
    models_dir : str | Path
        Directory containing the Samsung ncnn models.

    Returns
    -------
    np.ndarray | None
        A 128-dim float32 unit vector, or ``None`` if face detection or
        landmark extraction failed.
    """
    configure(models_dir)
    vec = cluster_match.pc_extract_vector(str(Path(image_path).resolve()))
    if vec is None:
        return None
    vec = np.asarray(vec, dtype=np.float32)
    n = float(np.linalg.norm(vec))
    return vec / n if n > 0 else vec


def user_models_dir() -> Path:
    """Per-user default location for extracted Samsung model files.

    Uses ``~/.samsung-face-trace/models/``. Created on first call when
    ``extract-models`` writes here; persists across shells and working
    directories so subsequent ``match`` / ``query`` calls find the
    models without needing ``--models-dir``.
    """
    return (Path.home() / ".samsung-face-trace" / "models").resolve()


def models_dir_is_populated(models_dir: Path) -> bool:
    """Quick check: does ``models_dir`` contain the minimum model set?"""
    return (models_dir / "MobileFace.bin").is_file()


def default_models_dir() -> Path:
    """Resolve the default models directory.

    Resolution order:
        1. ``$SAMSUNG_FACE_TRACE_MODELS_DIR`` environment variable
        2. ``~/.samsung-face-trace/models/`` if it contains a MobileFace
           binary (i.e. extract-models has been run previously)
        3. ``./samsung_models/`` relative to the current working directory
           (legacy fallback)
    """
    env = os.environ.get("SAMSUNG_FACE_TRACE_MODELS_DIR")
    if env:
        return Path(env).resolve()
    user_dir = user_models_dir()
    if (user_dir / "MobileFace.bin").is_file():
        return user_dir
    return (Path.cwd() / "samsung_models").resolve()
