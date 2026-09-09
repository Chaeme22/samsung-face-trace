# -*- coding: utf-8 -*-
"""Samsung Galaxy face-recognition pipeline replicator.

This module reproduces, on PC, the on-device pipeline that produces the
128-d face embeddings stored in ``face_data``. The replication is
bit-exact when the Quram-equivalent decoder is available (see
:mod:`samsung_face_trace.backends.quram_decoder`).

Pipeline:
    1. Image decode + Samsung-style downscale (``DecoderHelper.g``).
    2. Face detection -- Samsung ``CFaceBoxRefinementCls::DetectFace``
       (RetinaFace ncnn, 138 layers) or YuNet fallback.
    3. Landmark detection -- Samsung ``CFaceLandmarkCls`` (128x128 input,
       182 raw points reduced to 13 via ``select_13pt``).
    4. 96x112 BGR alignment -- Samsung FCFR (``FCFR_BGR_AffineTransform_
       Image_Sam_Bilinear``).
    5. MobileFace inference (ncnn) -> 128-d float32 + L2 normalisation.

All numerical constants and the call structure are recovered from
Ghidra + Frida reverse engineering of Samsung Gallery's native libraries.
Mid-level reference (Korean) comments are preserved inline as a research
record; user-visible docstrings and error messages are English.

Model files (``MobileFace.bin/.param``, ``FaceBoxRefine.*``,
``FaceLandmark.*``) are NOT bundled with the package. They are loaded
from a user-supplied directory via :class:`PipelineConfig`.
"""

from __future__ import annotations

import os
import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import cv2
import ncnn
import numpy as np

from . import quram_decoder as quram


def _quram_runtime_available() -> bool:
    """True iff libturbojpeg can be loaded (the Quram path actually works)."""
    return quram.is_turbojpeg_available()


# The module is always importable, but the IFAST decode path needs
# libturbojpeg. Use :func:`_quram_runtime_available` at call sites that
# matter for bit-exactness.
_QURAM_AVAILABLE = True


@dataclass(frozen=True)
class PipelineConfig:
    """Paths to the Samsung ncnn models required by the embedding pipeline.

    All four ``.param``/``.bin`` files plus the MobileFace pair must live
    on disk; the user supplies the parent directory once and the
    dataclass derives the per-model paths.
    """

    models_dir: Path
    mobileface_param: Path
    mobileface_bin: Path
    boxrefine_param: Path
    boxrefine_bin: Path
    landmark_param: Path
    landmark_bin: Path

    @classmethod
    def from_dir(cls, models_dir: Union[str, Path]) -> "PipelineConfig":
        d = Path(models_dir).resolve()
        return cls(
            models_dir=d,
            mobileface_param=d / "MobileFace.param",
            mobileface_bin=d / "MobileFace.bin",
            boxrefine_param=d / "lib" / "FaceBoxRefine.param.bin",
            boxrefine_bin=d / "lib" / "FaceBoxRefine.bin",
            landmark_param=d / "lib" / "FaceLandmark.param.bin",
            landmark_bin=d / "lib" / "FaceLandmark.bin",
        )

    def validate(self) -> None:
        """Raise FileNotFoundError if any required model file is missing."""
        for attr in (
            "mobileface_param", "mobileface_bin",
            "boxrefine_param", "boxrefine_bin",
            "landmark_param", "landmark_bin",
        ):
            p = getattr(self, attr)
            if not p.is_file():
                raise FileNotFoundError(
                    f"Required Samsung model not found: {p}. "
                    f"See README.md for extraction instructions."
                )


# Legacy module-level path constants. ``set_active_config`` populates them.
SCRIPT_DIR: Optional[str] = None
MODEL_PARAM: Optional[str] = None
MODEL_BIN: Optional[str] = None
FACE_DATA_PATH: Optional[str] = None
CMH_DB_PATH: Optional[str] = None
LANDMARK_PARAM: Optional[str] = None
LANDMARK_BIN: Optional[str] = None
BOXREFINE_PARAM: Optional[str] = None
BOXREFINE_BIN: Optional[str] = None


def set_active_config(config: PipelineConfig) -> None:
    """Bind a :class:`PipelineConfig` so legacy globals point to its files.

    Several helper functions (``pc_extract_vector`` in cluster_match /
    gcn_cluster) reference the module-level path constants directly.
    Calling this once at the start of a CLI invocation makes those
    references resolve correctly.
    """
    global SCRIPT_DIR, MODEL_PARAM, MODEL_BIN
    global LANDMARK_PARAM, LANDMARK_BIN, BOXREFINE_PARAM, BOXREFINE_BIN
    config.validate()
    SCRIPT_DIR = str(config.models_dir)
    MODEL_PARAM = str(config.mobileface_param)
    MODEL_BIN = str(config.mobileface_bin)
    LANDMARK_PARAM = str(config.landmark_param)
    LANDMARK_BIN = str(config.landmark_bin)
    BOXREFINE_PARAM = str(config.boxrefine_param)
    BOXREFINE_BIN = str(config.boxrefine_bin)

# ── MobileFace input 스펙 ──────────
MODEL_INPUT_W = 96
MODEL_INPUT_H = 112
VECTOR_DIM = 128
SLOT_SIZE = 512

# ── Samsung 13점 dst coordinates (Ghidra DAT_001f0d30 디코딩, scale=1.4, offset 3.2/11.2) ──
SAMSUNG_DST_13PT = np.array([
    [35.7926, 34.1870], [15.4074, 33.0130], [60.2076, 34.1870], [80.5925, 33.0130],
    [47.9993, 33.3331], [47.9987, 56.9588], [47.9990, 45.1022], [47.9989, 67.1902],
    [35.6287, 64.5079], [60.3692, 64.5084], [29.5708, 83.5739], [66.4270, 83.5747],
    [47.9988, 76.9393],
], dtype=np.float32)

# ── 최적화된 5점 dst (ArcFace + X/Y/Scale 최적화, 5장 통합 최적화) ──
# ArcFace 표준 기반, dx=-1.6, dy=-13.2, scale=1.29
# identical photo 2장 + 새 photo 3장 = 5장 통합 최적화
# identical photo: 0.94~0.99 / 새 photo: 0.75~0.81 / average 0.85
OPTIMIZED_DST_5PT = np.array([
    [23.5524, 32.6370], [69.0084, 32.3856], [46.4249, 58.4890],
    [27.7510, 85.1003], [65.3940, 84.8921],
], dtype=np.float32)

# ── ArcFace 원본 (참고용) ──
ARCFACE_DST_5PT = np.array([
    [30.2946, 51.6963], [65.5318, 51.5014], [48.0252, 71.7366],
    [33.5493, 92.3655], [62.7299, 92.2041],
], dtype=np.float32)

# ── Samsung 182pt → 13pt 선택 ──
# 2026-05-13: Ghidra에서 진짜 mapping 상수 배열 발굴 (libFace_Landmark_Engine.so file 0x6d3110)
#   14-index 배열 [85, 73, 98, 110, 138, 141, 139, 140, 130, 127, 133, 142, 154, 148]
#   k=6 자리는 (dense[139] + dense[140]) / 2 average processing
#   Frida samsung_13pt_0.bin과 every 점 sub-pixel agree (max 1.43px)
DENSE_TO_13PT = [85, 73, 98, 110, 138, 141, -1, 130, 127, 133, 142, 154, 148]
DENSE_PT4_AVG = (139, 140)  # k=6 = AVG(dense[139], dense[140])

# ── Samsung 182점 criterion coordinates (libFace_Landmark_Engine.so .rodata, Ghidra 0x469b38) ──
# select_13pt 인덱스의 criterion coordinates (64x64 normalisation 공간)
SAMSUNG_REF_13PT = {
    85: (22.9229, 20.3702), 73: (9.0771, 19.6298),
    98: (40.9912, 20.3430), 110: (55.0092, 19.6570),
    138: (31.8024, 18.2668), 141: (31.5669, 37.4515),
    139: (31.7264, 24.6871), 140: (31.6510, 31.0958),
    130: (31.7496, 43.8455), 127: (24.3363, 43.0918),
    133: (39.2105, 43.0883), 142: (19.5128, 55.6248),
    154: (44.6179, 55.5478), 148: (31.8564, 51.4770),
}


# ══════════════════════════════════════════════════════════
#  STEP 1: image 로드 + Samsung inSampleSize 축소 replica
# ══════════════════════════════════════════════════════════
def load_and_resize_samsung(image_path, use_quram=True):
    """Samsung DecoderHelper.g() inSampleSize 로직 replica.

    use_quram=True: quram_decoder 모듈로 IFAST IDCT + Samsung YUV→BGR 사용
                    (Samsung 기기와 bit-exact에 가까운 result, cosine 0.9999992)
    use_quram=False: OpenCV BGR 직접 디코딩 (cosine 0.9996 수준)
    """
    if use_quram and _quram_runtime_available():
        try:
            img = quram.decode(image_path)
            pass  # (silenced)
        except Exception as e:
            pass  # (silenced)
            img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    else:
        img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)

    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    h, w = img.shape[:2]
    in_sample_size = max(1, min(w // 1080, h // 360)) if w > h else max(1, min(h // 1080, w // 360))
    if in_sample_size > 1:
        new_w, new_h = round(w / in_sample_size), round(h / in_sample_size)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        pass  # (silenced)
    else:
        pass  # (silenced)
    return img


# ══════════════════════════════════════════════════════════
#  STEP 2: face detection — Samsung identical (CFaceBoxRefinementCls::DetectFace)
#  Ghidra confirmed: CFDFLInterfaceCls::run_FD → DetectFace (all image)
#  identical한 RetinaFace ncnn model을 STEP 2 (all) + STEP 3-1 (크롭)에서 2회 사용
# ══════════════════════════════════════════════════════════
def detect_faces_yunet(img):
    """ArcFace 호환 모드용 YuNet detection (fallback)."""
    h, w = img.shape[:2]
    yunet_path = os.path.join(SCRIPT_DIR, "face_detection_yunet_2023mar.onnx")
    if not os.path.exists(yunet_path):
        pass  # (silenced)
        import urllib.request
        url = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
        urllib.request.urlretrieve(url, yunet_path)
    detector = cv2.FaceDetectorYN.create(yunet_path, "", (w, h),
                                          score_threshold=0.5, nms_threshold=0.3)
    _, faces_raw = detector.detect(img)
    results = []
    if faces_raw is None:
        return results
    for face in faces_raw:
        x, y, fw, fh = int(face[0]), int(face[1]), int(face[2]), int(face[3])
        landmarks_5 = np.array([
            [face[4], face[5]], [face[6], face[7]], [face[8], face[9]],
            [face[10], face[11]], [face[12], face[13]],
        ], dtype=np.float32)
        results.append(((x, y, fw, fh), landmarks_5, face[14]))
        pass  # (silenced)
    return results


def detect_faces_samsung(img_gray, boxrefine_net):
    """Samsung CFDFLInterfaceCls::run_FD identical 구현.
    all image에 CFaceBoxRefinementCls::DetectFace 호출.
    Ghidra confirmed: run_LD()의 bbox 필터 (긴변>47, aspect ratio>0.3) apply.
    """
    h, w = img_gray.shape[:2]
    results = boxrefine_net.detect(img_gray)
    out = []
    for rbbox, rlm5, rconf in results:
        x1, y1, x2, y2 = rbbox
        bw, bh = x2 - x1, y2 - y1
        # Ghidra run_LD 필터: 긴변 > 47, aspect ratio > 0.3
        longer = max(bw, bh)
        shorter = min(bw, bh)
        if longer <= 47 or shorter / (longer + 0.1) < 0.3:
            continue
        # image all를 덮는 false positive 제거
        if bw > w * 0.9 and bh > h * 0.9:
            continue
        out.append(((x1, y1, bw, bh), rlm5, rconf))
        pass  # (silenced)
    return out


# ══════════════════════════════════════════════════════════
#  STEP 3-A-1: bbox precise화 (CFaceBoxRefinementCls)
#  RetinaFace 구조 — Ghidra reverse-engineered confirmed
# ══════════════════════════════════════════════════════════
class SamsungBoxRefineNet:
    """Samsung CFaceBoxRefinementCls::DetectFace + Extractor identical 구현.

    Ghidra confirmed: create_anchor_retinaface, variance=[0.1, 0.2]
    model: libFace_Landmark_Engine.so 내장 ncnn (138 layers)
    output: 보정된 bbox + 5점 초기 랜드마크 (Face_detection_data_struct)
    """

    # RetinaFace anchor 설정 (Ghidra confirmed: create_anchor_retinaface)
    MIN_SIZES = [[10, 20], [32, 64], [128, 256]]
    STEPS = [8, 16, 32]
    VARIANCE = [0.1, 0.2]

    def __init__(self, param_path, bin_path, conf_thresh=0.5, nms_thresh=0.4):
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False
        self.net.opt.num_threads = 4
        if self.net.load_param_bin(param_path) != 0 or self.net.load_model(bin_path) != 0:
            raise RuntimeError("Failed to load Samsung FaceBoxRefine ncnn model")
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        pass  # (silenced)

    def _generate_anchors(self, img_w, img_h):
        """Ghidra: create_anchor_retinaface identical 구현.
        ncnn internal에서 32의 multiple로 올림 padding하므로 anchor도 identical하게 compute."""
        import math
        pad_w = math.ceil(img_w / 32) * 32
        pad_h = math.ceil(img_h / 32) * 32
        anchors = []
        for k, min_sizes in enumerate(self.MIN_SIZES):
            step = self.STEPS[k]
            feat_w = pad_w // step
            feat_h = pad_h // step
            for i in range(feat_h):
                for j in range(feat_w):
                    for min_size in min_sizes:
                        cx = (j + 0.5) * step / img_w
                        cy = (i + 0.5) * step / img_h
                        s_w = min_size / img_w
                        s_h = min_size / img_h
                        anchors.append([cx, cy, s_w, s_h])
        return np.array(anchors, dtype=np.float32)

    def _nms(self, detections):
        """NMS (Ghidra: CFaceBoxRefinementCls::nms)."""
        if len(detections) == 0:
            return []
        # 0-area detection 사전 제거 (divide-by-zero 방지)
        areas_pre = (detections[:, 2] - detections[:, 0]) * (detections[:, 3] - detections[:, 1])
        detections = detections[areas_pre > 0]
        if len(detections) == 0:
            return []
        x1 = detections[:, 0]
        y1 = detections[:, 1]
        x2 = detections[:, 2]
        y2 = detections[:, 3]
        scores = detections[:, 4]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            union = areas[i] + areas[order[1:]] - inter
            iou = np.where(union > 0, inter / np.maximum(union, 1e-10), 0)
            inds = np.where(iou <= self.nms_thresh)[0]
            order = order[inds + 1]
        return detections[keep]

    def detect(self, img_gray, input_size=640):
        """Ghidra: DetectFace → BilinearResize_GRAY → Extractor → decode → NMS.

        Args:
            img_gray: 그레이스케일 image
            input_size: model input size (Ghidra: *(engine+8))

        Returns:
            list of (bbox, landmarks_5, confidence)
            bbox: (x1, y1, x2, y2) 원본 coordinates
            landmarks_5: np.array shape (5, 2) — 양눈, 코, 양입꼬리
        """
        h, w = img_gray.shape[:2]
        scale = input_size / max(h, w)
        nw, nh = int(w * scale), int(h * scale)
        # on-device BoxRefine internal 리사이즈도 identical BilinearResize_GRAY (Frida call#1 confirm됨)
        if _QURAM_AVAILABLE:
            resized = quram.samsung_bilinear_resize_gray(img_gray, nw, nh)
        else:
            resized = cv2.resize(img_gray, (nw, nh), interpolation=cv2.INTER_LINEAR)

        # aspect ratio에 according to padding or 직접 사용
        # Ghidra: aspect < 0.5이면 square padding
        aspect = min(nw, nh) / max(nw, nh)
        if aspect <= 0.5:
            padded = np.zeros((input_size, input_size), dtype=np.uint8)
            padded[:nh, :nw] = resized
            inp_w, inp_h = input_size, input_size
        else:
            padded = resized
            inp_w, inp_h = nw, nh

        # 32 multiple로 zero-padding (ncnn model anchor 정합 — Frida verified: input_size=100에서 score 0 버그 해결).
        # model output feat = ceil(inp/32)*32/step 기반이므로 input도 그 size로 padding 후 inference.
        # anchor/coordinates compute은 padding 전 (inp_w/h) criterion 유지.
        import math as _math
        ncnn_w = _math.ceil(inp_w / 32) * 32
        ncnn_h = _math.ceil(inp_h / 32) * 32
        if ncnn_w != inp_w or ncnn_h != inp_h:
            padded2 = np.zeros((ncnn_h, ncnn_w), dtype=np.uint8)
            padded2[:inp_h, :inp_w] = padded
            padded_for_ncnn = padded2
        else:
            padded_for_ncnn = padded

        # ncnn 추론 (Ghidra: blob 0 input, 0x84/0x99/0x98 output)
        mat_in = ncnn.Mat.from_pixels(padded_for_ncnn, ncnn.Mat.PixelType.PIXEL_GRAY, ncnn_w, ncnn_h)
        ex = self.net.create_extractor()
        ex.input(0, mat_in)

        _, bbox_out = ex.extract(132)    # (4200, 4)
        _, score_out = ex.extract(153)   # (4200, 2)
        _, lm_out = ex.extract(152)      # (4200, 10)

        bbox_delta = np.array(bbox_out).reshape(-1, 4)
        scores = np.array(score_out).reshape(-1, 2)[:, 1]  # face score
        lm_delta = np.array(lm_out).reshape(-1, 10)

        anchors = self._generate_anchors(inp_w, inp_h)

        # 디코딩 (Ghidra confirmed: variance = [0.1, 0.2])
        cx = anchors[:, 0] + bbox_delta[:, 0] * anchors[:, 2] * self.VARIANCE[0]
        cy = anchors[:, 1] + bbox_delta[:, 1] * anchors[:, 3] * self.VARIANCE[0]
        bw = anchors[:, 2] * np.exp(np.clip(bbox_delta[:, 2] * self.VARIANCE[1], -10, 10))
        bh = anchors[:, 3] * np.exp(np.clip(bbox_delta[:, 3] * self.VARIANCE[1], -10, 10))

        x1 = np.clip((cx - bw / 2) * inp_w, 0, inp_w - 1)
        y1 = np.clip((cy - bh / 2) * inp_h, 0, inp_h - 1)
        x2 = np.clip((cx + bw / 2) * inp_w, 0, inp_w - 1)
        y2 = np.clip((cy + bh / 2) * inp_h, 0, inp_h - 1)

        # 랜드마크 디코딩 (Ghidra: (cx + lm_dx * anchor_w * 0.1) * img_size)
        landmarks = np.zeros((len(anchors), 5, 2), dtype=np.float32)
        for k in range(5):
            landmarks[:, k, 0] = (anchors[:, 0] + lm_delta[:, k*2] * anchors[:, 2] * self.VARIANCE[0]) * inp_w
            landmarks[:, k, 1] = (anchors[:, 1] + lm_delta[:, k*2+1] * anchors[:, 3] * self.VARIANCE[0]) * inp_h

        # 신뢰도 필터 + NMS
        mask = scores > self.conf_thresh
        dets = np.column_stack([x1[mask], y1[mask], x2[mask], y2[mask], scores[mask]])
        lms = landmarks[mask]

        if len(dets) == 0:
            return []

        kept = self._nms(dets)
        kept_indices = []
        for det in kept:
            idx = np.where((dets[:, 0] == det[0]) & (dets[:, 1] == det[1]))[0]
            if len(idx) > 0:
                kept_indices.append(idx[0])

        # 원본 coordinates로 역변환 (1/scale)
        inv_scale = 1.0 / scale
        results = []
        for i in kept_indices:
            det = kept[len(results)] if len(results) < len(kept) else dets[i]
            bx1, by1, bx2, by2, conf = det[0]*inv_scale, det[1]*inv_scale, det[2]*inv_scale, det[3]*inv_scale, det[4]
            # NaN/inf 필터 + min size
            if not (np.isfinite(bx1) and np.isfinite(by1) and np.isfinite(bx2) and np.isfinite(by2)):
                continue
            if bx2 - bx1 < 5 or by2 - by1 < 5:
                continue
            lm = lms[i] * inv_scale
            results.append((
                (int(bx1), int(by1), int(bx2), int(by2)),
                lm,
                float(conf)
            ))
        return results


# ══════════════════════════════════════════════════════════
#  STEP 3-A-2: Samsung 랜드마크 model (CFaceLandmarkCls)
#  extractFaceKeyPoints reverse-engineered replica (Ghidra confirmed, ArcSoft 미사용)
# ══════════════════════════════════════════════════════════
class SamsungLandmarkNet:
    """Samsung CFaceLandmarkCls replica (libFace_Landmark_Engine.so).

    Ghidra reverse-engineered confirmed 호출 체인:
      CFaceRefineAndLandmarkDetEngineCls::run_LD()
        → CFDFLInterfaceCls::run_LD_with_facerect_refine()
          → CFaceBoxRefinementCls::DetectFace()     ← ncnn bbox precise화
          → CFLInterface::extractFaceKeyPoints()    ← ncnn 182점 랜드마크
            → BST13PT_CalAffineTransformData_float
            → BST13PT_GRAY_AffineTransformImage(128x128)
            → CFaceLandmarkCls::Extractor_FaceKeypt(ncnn::Mat)
            → 182pt → select_13pt → 13pt

    ArcSoft ARC_FL 미사용 confirmed (Ghidra + Frida 이중 verified, 2026-04-12):
      libface_landmark.arcsoft.so는 메모리에 로드되지만,
      ARC_FL_Process()는 분석 중 0회 호출됨.
    """
    def __init__(self, param_path, bin_path):
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False
        self.net.opt.num_threads = 4
        if self.net.load_param_bin(param_path) != 0 or self.net.load_model(bin_path) != 0:
            raise RuntimeError("Failed to load Samsung FaceLandmark ncnn model")
        pass  # (silenced)

    @staticmethod
    def _bst13pt_calc_affine(src_x, src_y, dst_x, dst_y, n):
        """Samsung BST13PT_CalAffineTransformData_float identical 구현.
        Ghidra reverse-engineered confirmed: 유사변환(similarity transform) min자승법.

        N개 점 쌍으로from 4파라미터 (a, b, tx, ty) compute:
          dst_x = a * src_x - b * src_y + tx
          dst_y = b * src_x + a * src_y + ty

        Returns: (a, b, tx, ty)
        """
        sx = np.sum(src_x)
        sy = np.sum(src_y)
        dx = np.sum(dst_x)
        dy = np.sum(dst_y)
        sxx_syy = np.sum(src_x ** 2 + src_y ** 2)
        sxdx_sydy = np.sum(src_x * dst_x + src_y * dst_y)
        sxdy_sydx = np.sum(src_x * dst_y - src_y * dst_x)

        # 정규 방정식: A^T A x = A^T b
        # |S    0   sx   sy| |a |   |sxdx_sydy|
        # |0    S  -sy   sx| |b | = |sxdy_sydx|
        # |sx  -sy  n    0 | |tx|   |dx       |
        # |sy   sx  0    n | |ty|   |dy       |
        A = np.array([
            [sxx_syy, 0,   sx,   sy],
            [0,   sxx_syy, -sy,  sx],
            [sx,  -sy,     n,    0 ],
            [sy,  sx,      0,    n ],
        ], dtype=np.float64)
        b = np.array([sxdx_sydy, sxdy_sydx, dx, dy], dtype=np.float64)
        params = np.linalg.solve(A, b)
        return float(params[0]), float(params[1]), float(params[2]), float(params[3])

    @staticmethod
    def _bst13pt_calc_affine_inv(a, b, tx, ty):
        """Samsung BST13PT_CalAffineTransInv identical 구현.
        유사변환의 역변환 파라미터 compute.

        순방향: u = a*x - b*y + tx,  v = b*x + a*y + ty
        역방향: x = a'*u - b'*v + tx', y = b'*u + a'*v + ty'

        Returns: (a_inv, b_inv, tx_inv, ty_inv)
        """
        det = a * a + b * b
        a_inv = a / det
        b_inv = -b / det
        tx_inv = -(a * tx + b * ty) / det
        ty_inv = (b * tx - a * ty) / det
        return a_inv, b_inv, tx_inv, ty_inv

    @staticmethod
    def _bst13pt_gray_affine_warp(a, b, tx, ty, offset, src_gray, src_h, src_w, out_size=128):
        """Samsung BST13PT_GRAY_AffineTransformImage_Sam_Bilinear_align_center identical 구현.
        유사변환 파라미터로 그레이스케일 image를 out_size×out_size로 warp.

        각 output pixel (u, v)에 대해:
          x = a * (u - offset) - b * v + tx
          y = b * (u - offset) + a * v + ty
        원본에서 bilinear 샘플링.
        """
        dst = np.zeros((out_size, out_size), dtype=np.uint8)
        for v in range(out_size):
            for u in range(out_size):
                uu = float(u) - offset
                vv = float(v)
                sx = a * uu - b * vv + tx
                sy = b * uu + a * vv + ty
                # bilinear interpolation
                x0 = int(np.floor(sx))
                y0 = int(np.floor(sy))
                x1 = x0 + 1
                y1 = y0 + 1
                fx = sx - x0
                fy = sy - y0
                if 0 <= x0 < src_w and 0 <= y0 < src_h and x1 < src_w and y1 < src_h:
                    val = ((1 - fx) * (1 - fy) * float(src_gray[y0, x0]) +
                           fx * (1 - fy) * float(src_gray[y0, x1]) +
                           (1 - fx) * fy * float(src_gray[y1, x0]) +
                           fx * fy * float(src_gray[y1, x1]))
                    dst[v, u] = int(np.clip(val + 0.5, 0, 255))
        return dst

    def _build_ref_5pt(self):
        """Samsung select_13pt criterioncoordinates에서 참조 5점 생성 (64×64 공간 + 32 오프셋)."""
        ref_eye_L = np.array([(SAMSUNG_REF_13PT[85][0] + SAMSUNG_REF_13PT[73][0]) / 2 + 32,
                               (SAMSUNG_REF_13PT[85][1] + SAMSUNG_REF_13PT[73][1]) / 2 + 32])
        ref_eye_R = np.array([(SAMSUNG_REF_13PT[98][0] + SAMSUNG_REF_13PT[110][0]) / 2 + 32,
                               (SAMSUNG_REF_13PT[98][1] + SAMSUNG_REF_13PT[110][1]) / 2 + 32])
        # 코 dst = SAMSUNG_REF_13PT[141] (Frida measured 2026-05-12: BST13PT input의 dst[2]=(63.567,69.452))
        ref_nose = np.array([SAMSUNG_REF_13PT[141][0] + 32, SAMSUNG_REF_13PT[141][1] + 32])
        ref_mouth_L = np.array([SAMSUNG_REF_13PT[142][0] + 32, SAMSUNG_REF_13PT[142][1] + 32])
        ref_mouth_R = np.array([SAMSUNG_REF_13PT[154][0] + 32, SAMSUNG_REF_13PT[154][1] + 32])
        return ref_eye_L, ref_eye_R, ref_nose, ref_mouth_L, ref_mouth_R

    def detect_landmarks_13(self, img_gray, bbox, initial_5pt=None):
        """Samsung extractFaceKeyPoints identical 구현.

        Ghidra confirmed 호출 체인 (libFace_Landmark_Engine.so):
          CFLInterface::extractFaceKeyPoints()
            1. 초기 5점 decide (DetectFace result or bbox 수식)
            2. BST13PT_CalAffineTransformData_float → (a, b, tx, ty)
            3. BST13PT_CalAffineTransInv → 역변환 파라미터
            4. offset = 64 - tx_inv + (b_inv * cy - a_inv * cx)
            5. BST13PT_GRAY_AffineTransformImage → 128×128 그레이스케일
            6. CFaceLandmarkCls::Extractor_FaceKeypt (ncnn) → 182점
            7. 역변환: x = a*(pt*128 - offset) - b*(pt*128) + tx
            8. select_13pt → 13점

        Args:
            img_gray: 그레이스케일 image
            bbox: (x, y, w, h) bounding box
            initial_5pt: 5점 초기 랜드마크 [right_eye, left_eye, nose, right_mouth, left_mouth]
        """
        h, w = img_gray.shape[:2]
        bx, by, bw, bh = bbox
        # Ghidra: iVar1 = (left + right) / 2, iVar2 = (top + bottom) / 2
        left, top, right, bottom = bx, by, bx + bw, by + bh
        cx = (left + right) // 2  # 정수 나눗셈 (삼성 동일: iVar1 >> 1 after add)
        cy = (top + bottom) // 2

        ref_eye_L, ref_eye_R, ref_nose, ref_mouth_L, ref_mouth_R = self._build_ref_5pt()

        # dst 5점: Samsung 참조 coordinates (128×128 공간, 고정value)
        dst_5x = np.array([ref_eye_L[0], ref_eye_R[0], ref_nose[0],
                           ref_mouth_L[0], ref_mouth_R[0]], dtype=np.float64)
        dst_5y = np.array([ref_eye_L[1], ref_eye_R[1], ref_nose[1],
                           ref_mouth_L[1], ref_mouth_R[1]], dtype=np.float64)

        if initial_5pt is not None:
            # Samsung BoxRefine(RetinaFace) output 순서 = [L_eye, R_eye, nose, L_mouth, R_mouth]
            # dst_5x 순서 = [L_eye, R_eye, nose, L_mouth, R_mouth] → 순서 identical, swap 불required.
            # (디버그 2026-04-17: debug_5pt.py로 Samsung RetinaFace 순서 confirmed)
            src_5x = np.array([initial_5pt[0][0], initial_5pt[1][0], initial_5pt[2][0],
                               initial_5pt[3][0], initial_5pt[4][0]], dtype=np.float64)
            src_5y = np.array([initial_5pt[0][1], initial_5pt[1][1], initial_5pt[2][1],
                               initial_5pt[3][1], initial_5pt[4][1]], dtype=np.float64)
            pass  # (silenced)
        else:
            # Ghidra confirmed: point = center + (ref - 64) * bbox_size * 0.0109375
            sf = 0.0109375
            src_5x = np.array([
                cx + (ref_eye_L[0] - 64) * bw * sf,
                cx + (ref_eye_R[0] - 64) * bw * sf,
                cx + (ref_nose[0] - 64) * bw * sf,
                cx + (ref_mouth_L[0] - 64) * bw * sf,
                cx + (ref_mouth_R[0] - 64) * bw * sf,
            ], dtype=np.float64)
            src_5y = np.array([
                cy + (ref_eye_L[1] - 64) * bh * sf,
                cy + (ref_eye_R[1] - 64) * bh * sf,
                cy + (ref_nose[1] - 64) * bh * sf,
                cy + (ref_mouth_L[1] - 64) * bh * sf,
                cy + (ref_mouth_R[1] - 64) * bh * sf,
            ], dtype=np.float64)
            pass  # (silenced)

        # 2. Samsung BST13PT_CalAffineTransformData_float (유사변환 min자승)
        # 방향: dst(128×128 참조) → src(원본 image) mapping
        a, b, tx, ty = self._bst13pt_calc_affine(dst_5x, dst_5y, src_5x, src_5y, 5)

        # 3. 역변환 파라미터
        a_inv, b_inv, tx_inv, ty_inv = self._bst13pt_calc_affine_inv(a, b, tx, ty)

        # 4. warp 오프셋 (Ghidra confirmed: 64 - tx_inv + b_inv*cy - a_inv*cx)
        offset = 64.0 - tx_inv + (b_inv * float(cy) - a_inv * float(cx))

        # 5. 128×128 그레이스케일 warp (Samsung BST13PT_GRAY_AffineTransformImage_Sam_Bilinear_align_center)
        # Ghidra bit-exact replica (float32 스칼라, numba JIT)
        if _QURAM_AVAILABLE:
            aligned_128 = quram.bst13pt_gray_warp(img_gray, a, b, tx, ty, offset, 128, 128)
        else:
            aligned_128 = self._bst13pt_gray_affine_warp(
                a, b, tx, ty, offset,
                img_gray, h, w, 128)

        # 6. ncnn 추론 (Extractor_FaceKeypt, blob 0→219)
        mat_in = ncnn.Mat.from_pixels(aligned_128, ncnn.Mat.PixelType.PIXEL_GRAY, 128, 128)
        mat_in.substract_mean_normalize([127.5], [1/128.0])  # 삼성 동일 전처리
        ex = self.net.create_extractor()
        ex.input(0, mat_in)
        ret, mat_out = ex.extract(219)
        if ret != 0:
            return None
        pts_norm = np.array(mat_out).flatten().reshape(-1, 2)  # (N, 2), 0~1 정규화

        # 7. 역변환: 128×128 normalisation coordinates → 원본 image coordinates
        # Ghidra confirmed: x_orig = a * (pt_x * 128 - offset) - b * (pt_y * 128) + tx
        #              y_orig = b * (pt_x * 128 - offset) + a * (pt_y * 128) + ty
        num_pts = pts_norm.shape[0]
        pts_orig = np.zeros_like(pts_norm)
        for i in range(num_pts):
            px = pts_norm[i, 0] * 128.0 - offset
            py = pts_norm[i, 1] * 128.0
            pts_orig[i, 0] = np.clip(a * px - b * py + tx, 0, w - 1)
            pts_orig[i, 1] = np.clip(b * px + a * py + ty, 0, h - 1)

        # 8. 182pt → 13pt 선택 (select_13pt, Ghidra confirmed)
        landmarks_13 = []
        for i, idx in enumerate(DENSE_TO_13PT):
            if idx == -1:
                if DENSE_PT4_AVG is None:
                    return None
                ia, ib = DENSE_PT4_AVG
                landmarks_13.append((pts_orig[ia] + pts_orig[ib]) / 2.0)
            else:
                landmarks_13.append(pts_orig[idx])
        return np.array(landmarks_13, dtype=np.float32)


# ══════════════════════════════════════════════════════════
#  STEP 3-B/4: face alignment + 크롭 (96x112)
# ══════════════════════════════════════════════════════════
def align_face(img, landmarks, num_points, mode="arcface"):
    src = landmarks.astype(np.float32)
    if mode == "samsung" and num_points == 13:
        # Ghidra 완전 재공학 FCFR (bit-exact with Samsung).
        # quram_decoder.align_face_96x112가 FCFR_CalAffineTransformData_float +
        # FCFR_BGR_AffineTransformImage_Sam_Bilinear 를 float32 스칼라로 replica.
        if _QURAM_AVAILABLE:
            aligned = quram.align_face_96x112(img, src.astype(np.float64))
            pass  # (silenced)
            return aligned
        # fallback (numba/quram_decoder 없을 when)
        dst = SAMSUNG_DST_13PT
        a, b, tx, ty = SamsungLandmarkNet._bst13pt_calc_affine(
            src[:, 0].astype(np.float64), src[:, 1].astype(np.float64),
            dst[:, 0].astype(np.float64), dst[:, 1].astype(np.float64), 13)
        M = np.array([[a, -b, tx], [b, a, ty]], dtype=np.float64)
        label = "삼성 FCFR 13pt (fallback cv2.warpAffine)"
    elif mode == "optimized":
        dst = OPTIMIZED_DST_5PT
        M = cv2.estimateAffinePartial2D(src, dst)[0]
        label = "최적화 5pt dst (Y-22)"
    else:
        dst = ARCFACE_DST_5PT
        M = cv2.estimateAffinePartial2D(src, dst)[0]
        label = "ArcFace 5pt dst"

    if M is None:
        M = cv2.getAffineTransform(src[:3], dst[:3])
    aligned = cv2.warpAffine(img, M, (MODEL_INPUT_W, MODEL_INPUT_H),
                              flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    pass  # (silenced)
    return aligned


# ══════════════════════════════════════════════════════════
#  STEP 5: MobileFace 추론 (ncnn — Samsung identical model)
# ══════════════════════════════════════════════════════════
class MobileFaceNet:
    def __init__(self, param_path, bin_path):
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False
        self.net.opt.num_threads = 4
        self.net.opt.use_fp16_packed = False
        self.net.opt.use_fp16_storage = False
        self.net.opt.use_fp16_arithmetic = False
        if self.net.load_param(param_path) != 0 or self.net.load_model(bin_path) != 0:
            raise RuntimeError("Failed to load MobileFace ncnn model")
        pass  # (silenced)

    def extract(self, aligned_face_bgr):
        """96x112 BGR → 128차원 float32 vector (L2 normalisation).
        Ghidra confirmed: pixel_type=2(BGR), 전processing (pixel-127.5)/128.0
        """
        mat_in = ncnn.Mat.from_pixels(aligned_face_bgr, ncnn.Mat.PixelType.PIXEL_BGR,
                                       MODEL_INPUT_W, MODEL_INPUT_H)
        mat_in.substract_mean_normalize([127.5, 127.5, 127.5], [1/128.0, 1/128.0, 1/128.0])
        ex = self.net.create_extractor()
        ex.input("data", mat_in)
        ret, mat_out = ex.extract("fc5")
        if ret != 0:
            raise RuntimeError("MobileFace inference failed")
        vec = np.array(mat_out).flatten()
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        pass  # (silenced)
        return vec


# ══════════════════════════════════════════════════════════
#  face_data / DB 로드
# ══════════════════════════════════════════════════════════
def load_face_data(path):
    with open(path, "rb") as f:
        data = f.read()
    total = len(data) // SLOT_SIZE
    vectors = {}
    for i in range(1, total):
        slot = data[i * SLOT_SIZE:(i + 1) * SLOT_SIZE]
        if slot == b'\x00' * SLOT_SIZE:
            continue
        vectors[i] = np.array(struct.unpack(f'{VECTOR_DIM}f', slot), dtype=np.float32)
    pass  # (silenced)
    return vectors


def load_faces_mapping(db_path):
    mapping = {}
    try:
        conn = sqlite3.connect(db_path)
        for row in conn.execute("SELECT _id, face_data, recommended_id, data FROM faces"):
            face_id, slot, rec_id, file_path = row
            mapping[slot] = {'face_id': face_id, 'recommended_id': rec_id,
                             'file_path': file_path or '(unknown)'}
        conn.close()
        pass  # (silenced)
    except Exception as e:
        pass  # (silenced)
    return mapping


def cosine_similarity(v1, v2):
    d = np.dot(v1, v2)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    return float(d / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0


# ══════════════════════════════════════════════════════════
#  메인
# ══════════════════════════════════════════════════════════
