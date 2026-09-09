"""Tests for ``samsung_face_trace.backends.face_match.PipelineConfig`` and
``samsung_face_trace.core.embedding.default_models_dir``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from samsung_face_trace.backends.face_match import PipelineConfig
from samsung_face_trace.core import embedding


def test_pipeline_config_from_dir_derives_paths(tmp_path):
    cfg = PipelineConfig.from_dir(tmp_path)
    assert cfg.models_dir == tmp_path.resolve()
    assert cfg.mobileface_param.name == "MobileFace.param"
    assert cfg.mobileface_bin.name == "MobileFace.bin"
    assert cfg.boxrefine_param.parent.name == "lib"
    assert cfg.landmark_bin.parent.name == "lib"


def test_pipeline_config_validate_fails_on_missing_models(tmp_path):
    cfg = PipelineConfig.from_dir(tmp_path)
    with pytest.raises(FileNotFoundError) as exc:
        cfg.validate()
    assert "Required Samsung model not found" in str(exc.value)


def test_pipeline_config_validate_passes_when_all_present(tmp_path):
    (tmp_path / "lib").mkdir()
    for relpath in [
        "MobileFace.param", "MobileFace.bin",
        "lib/FaceBoxRefine.param.bin", "lib/FaceBoxRefine.bin",
        "lib/FaceLandmark.param.bin", "lib/FaceLandmark.bin",
    ]:
        (tmp_path / relpath).write_bytes(b"dummy")
    PipelineConfig.from_dir(tmp_path).validate()  # must not raise


def test_default_models_dir_uses_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SAMSUNG_FACE_TRACE_MODELS_DIR", str(tmp_path))
    assert embedding.default_models_dir() == tmp_path.resolve()


def test_default_models_dir_uses_user_dir_when_populated(monkeypatch, tmp_path):
    """If ~/.samsung-face-trace/models has a MobileFace.bin, it wins
    over the cwd fallback."""
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    user_models = fake_home / ".samsung-face-trace" / "models"
    user_models.mkdir(parents=True)
    (user_models / "MobileFace.bin").write_bytes(b"x")

    monkeypatch.delenv("SAMSUNG_FACE_TRACE_MODELS_DIR", raising=False)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))  # Windows
    monkeypatch.chdir(tmp_path)

    assert embedding.default_models_dir() == user_models.resolve()


def test_default_models_dir_falls_back_to_cwd(monkeypatch, tmp_path):
    """When no env var and the user dir is empty, fall back to ./samsung_models."""
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.delenv("SAMSUNG_FACE_TRACE_MODELS_DIR", raising=False)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.chdir(tmp_path)
    assert embedding.default_models_dir() == (tmp_path / "samsung_models").resolve()


def test_user_models_dir_points_into_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    p = embedding.user_models_dir()
    assert ".samsung-face-trace" in p.parts
    assert p.name == "models"
