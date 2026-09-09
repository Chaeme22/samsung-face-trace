# -*- coding: utf-8 -*-
"""Samsung Gallery clusteringFaceSuggestionGCN replicator (Stage B).

This module reproduces the on-device cosine-rule classifier from
``libsaiv_HprFace_cmh_support_jni.so::clusteringFaceSuggestionGCN``:

* compareFeature  -> ``score = clip((cos + 1)/2, 0, 0.99)``
* neighbour rule  -> count pairs with ``score > 0.70``; require
                     ``count / total >= 0.65`` for a candidate
* confirm rule    -> any single ``score > 0.99`` (cos > 0.98) seals it

The values 0.70, 0.65, 0.99 are reverse-engineered constants from the
native library; do not change them without re-deriving from Ghidra.

The PC-side query embedding is obtained via the vendored face_match
pipeline (:func:`pc_extract_vector`). Set the active model directory by
calling ``face_match.set_active_config(...)`` before invoking
``pc_extract_vector``.
"""
import os
import sys
import struct
import sqlite3
import numpy as np

from . import face_match
# Path constants (MODEL_PARAM, BOXREFINE_PARAM, ...) live on the
# face_match module and are populated by ``face_match.set_active_config``.
# Accessing them as attributes (face_match.MODEL_PARAM) always yields the
# current value; do NOT re-import them at module scope.

SLOT_SIZE = 512
VEC_DIM = 128

# on-device 코드 threshold (정적 분석 confirmed)
SCORE_NEIGHBOR  = 0.7    # clusteringFaceSuggestionGCN: 0.7 < pvVar12[k][m]
RATIO_THRESHOLD = 0.65   # clusteringFaceSuggestionGCN: 0.65 < count/total
SCORE_CONFIRM   = 0.99   # DAT_0011dd40: 양방향 확정 임계값
RATIO_MAX       = 0.6    # mergeClusters: fVar38 < 0.6 → 새 클러스터
RATIO_MIN       = 0.2    # mergeClusters: DAT_0011dd38 = 0.2


def load_face_data():
    with open(FACE_DATA, "rb") as f:
        data = f.read()
    total = len(data) // SLOT_SIZE
    vecs = {}
    for i in range(1, total):
        slot = data[i*SLOT_SIZE:(i+1)*SLOT_SIZE]
        if slot == b"\x00" * SLOT_SIZE:
            continue
        v = np.array(struct.unpack(f"{VEC_DIM}f", slot), dtype=np.float32)
        n = np.linalg.norm(v)
        if n > 0:
            vecs[i] = v / n
    return vecs


def load_clusters():
    """{rid: [(slot, file_path), ...]} — recommended_id로 묶인 클러스터."""
    conn = sqlite3.connect(CMH_DB)
    by_person = {}
    for slot, rid, fp in conn.execute(
        "SELECT face_data, recommended_id, data FROM faces"):
        by_person.setdefault(rid, []).append((slot, fp or ""))
    conn.close()
    return by_person


def cos_to_score(c):
    """on-device compareFeature 변환: cos → score."""
    s = (c + 1.0) * 0.5
    if s > 0.99: s = 0.99
    if s < 0.0:  s = 0.0
    return s


def pc_extract_vector(jpg_path):
    """face_match.py의 samsung 파이프라인으로 query vector 추출."""
    import cv2, ncnn
    from . import quram_decoder as quram
    from .face_match import (SamsungBoxRefineNet, SamsungLandmarkNet, MobileFaceNet,
                            BOXREFINE_PARAM, BOXREFINE_BIN,
                            LANDMARK_PARAM, LANDMARK_BIN,
                            MODEL_PARAM, MODEL_BIN, align_face)

    have_quram = quram.is_turbojpeg_available()
    if have_quram:
        img = quram.decode(jpg_path)
    else:
        img = cv2.imdecode(np.fromfile(jpg_path, dtype=np.uint8),
                           cv2.IMREAD_COLOR)
        if img is None:
            return None
    h, w = img.shape[:2]
    if have_quram:
        try:
            Y, _, _ = quram.decode_yuv420(jpg_path)
            gray = (Y if Y.shape == (h, w)
                    else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        except Exception:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    LM_SCALE = 1.0
    gray_lm = gray
    if max(h, w) >= 1081:
        LM_SCALE = 1080.0 / max(h, w)
        new_w = int(round(w * LM_SCALE))
        new_h = int(round(h * LM_SCALE))
        gray_lm = quram.samsung_bilinear_resize_gray(gray, new_w, new_h)

    box_net = SamsungBoxRefineNet(BOXREFINE_PARAM, BOXREFINE_BIN)
    lm_net  = SamsungLandmarkNet(LANDMARK_PARAM, LANDMARK_BIN)
    mf      = MobileFaceNet(MODEL_PARAM, MODEL_BIN)

    # Adaptive detector input_size: don't upscale beyond the native long
    # side. The fixed 640px input was upscaling small thumbnails by 3-6×
    # and shifting the anchor selection, which is what made PC pass-1
    # diverge from the on-device detector on those photos.
    h_lm, w_lm = gray_lm.shape
    box_input_size = min(640, max(h_lm, w_lm))

    dets = box_net.detect(gray_lm, input_size=box_input_size)
    if not dets:
        return None
    bbox1, lm5_1, _ = dets[0]
    bx, by, bx2, by2 = bbox1
    bw_, bh_ = bx2-bx, by2-by
    ox = max(0, int(bx - bw_*0.2))
    oy = max(0, int(by - bh_*0.2))
    crop_w = min(int(bw_*1.4), w_lm-ox)
    crop_h = min(int(bh_*1.4), h_lm-oy)
    crop = gray_lm[oy:oy+crop_h, ox:ox+crop_w]
    crop_input_size = min(640, max(crop.shape)) if crop.size else 640
    rdets = box_net.detect(crop, input_size=crop_input_size)
    pass1_area = max(1, bw_ * bh_)
    use_pass1 = True
    if rdets:
        rbb, rlm5, _ = rdets[0]
        pass2_area = max(0, rbb[2]-rbb[0]) * max(0, rbb[3]-rbb[1])
        if pass2_area >= 0.5 * pass1_area:
            refined_bbox = (rbb[0]+ox, rbb[1]+oy, rbb[2]-rbb[0], rbb[3]-rbb[1])
            refined_5pt  = rlm5 + np.array([ox, oy], dtype=np.float32)
            use_pass1 = False
    if use_pass1:
        # Small-image guard: pass-2 detector picked a sub-feature (eye, nose)
        # because re-detecting a near-full-image crop at 640px input upscales
        # by 3-6× and amplifies texture noise. Fall back to pass-1 box.
        refined_bbox = (int(bx), int(by), int(bw_), int(bh_))
        refined_5pt  = lm5_1
    # Use a bbox derived from the inter-ocular distance and the 5-pt
    # centroid. This matches the on-device landmark net's box semantics
    # better than RetinaFace's tight box, and avoids feeding pass-1 5-pt
    # (which can be off by a sub-feature when the detector mis-anchored).
    el, er = refined_5pt[0], refined_5pt[1]
    eye_dist = float(np.hypot(er[0]-el[0], er[1]-el[1]))
    if eye_dist > 0:
        lm5_cx = float(refined_5pt[:, 0].mean())
        lm5_cy = float(refined_5pt[:, 1].mean())
        side = 2.72 * eye_dist
        cx = lm5_cx
        cy = lm5_cy - 0.08 * eye_dist
        x1 = max(0, int(round(cx - side*0.5)))
        y1 = max(0, int(round(cy - side*0.5)))
        x2 = min(w_lm, int(round(cx + side*0.5)))
        y2 = min(h_lm, int(round(cy + side*0.5)))
        refined_bbox = (x1, y1, x2-x1, y2-y1)
        refined_5pt = None  # let LM net derive 5pt from this stable bbox
    lm13 = lm_net.detect_landmarks_13(gray_lm, refined_bbox, initial_5pt=refined_5pt)
    if lm13 is None:
        return None
    if LM_SCALE != 1.0:
        lm13 = (lm13.astype(np.float64) / LM_SCALE).astype(np.float32)
    aligned = align_face(img, lm13, 13, "samsung")
    return mf.extract(aligned)


# ══════════════════════════════════════════════════════════
#  모드 A: 1:1 cosine match
# ══════════════════════════════════════════════════════════
def mode_1to1(query_vec, face_vecs, slot_meta, top_n=10):
    pairs = []
    for slot, vec in face_vecs.items():
        c = float(np.dot(query_vec, vec))
        pairs.append((slot, c))
    pairs.sort(key=lambda x: -x[1])
    pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)
    deleted_hits = []
    for rank, (slot, c) in enumerate(pairs[:top_n], 1):
        meta = slot_meta.get(slot)
        is_deleted = meta is None
        rid, fp = meta if meta else (0, "")
        score = cos_to_score(c)
        note = "※ 삭제된 사진의 얼굴" if is_deleted else ""
        pass  # (silenced)
        if is_deleted:
            deleted_hits.append((slot, c))

    if deleted_hits:
        pass  # (silenced)
        for slot, c in deleted_hits:
            pass  # (silenced)


# ══════════════════════════════════════════════════════════
#  모드 B: on-device graph 클러스터링 방식
# ══════════════════════════════════════════════════════════
def mode_graph_cluster(query_vec, face_vecs, by_person, slot_meta):
    pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)

    # 1단계: 각 블록의 score compute
    slot_score = {}
    for slot, vec in face_vecs.items():
        c = float(np.dot(query_vec, vec))
        slot_score[slot] = (c, cos_to_score(c))

    # mapping된 블록 집합
    mapped_slots = set()
    for rid, items in by_person.items():
        for slot, _ in items:
            mapped_slots.add(slot)

    # 2단계: 클러스터별 match 통계
    results = []
    for rid, items in by_person.items():
        if rid == 0:        # 미분류 블록 제외
            continue
        # face_data에 존재하는 블록만
        slots = [s for s, _ in items if s in slot_score]
        if len(slots) == 0:
            continue

        # neighbor 카운트 (score > 0.7)
        scores = [slot_score[s][1] for s in slots]
        cos_list = [slot_score[s][0] for s in slots]
        n_neighbor = sum(1 for s in scores if s > SCORE_NEIGHBOR)
        ratio = n_neighbor / len(slots)
        max_score = max(scores) if scores else 0
        max_cos = max(cos_list) if cos_list else 0

        # verdict
        if ratio < RATIO_THRESHOLD:
            verdict = "미매칭"     # 65% 미만
        elif max_score > SCORE_CONFIRM:
            verdict = "★확정★"     # cos > 0.98 페어 1개 이상
        else:
            verdict = "후보"       # 65% 통과 but cos < 0.98

        results.append((rid, len(slots), n_neighbor, ratio,
                        max_cos, max_score, verdict))

    # 비율 criterion alignment
    results.sort(key=lambda x: (-x[3], -x[4]))

    pass  # (silenced)
    pass  # (silenced)
    for rid, total, count, ratio, mc, ms, verdict in results:
        marker = "  ✓" if ratio >= RATIO_THRESHOLD else ""
        pass  # (silenced)

    # 3단계: 미mapping 블록(=DB 미mapping, 삭제된 photo의 face trace candidate) 직접 match
    deleted_hits = []
    for slot, (cos, score) in slot_score.items():
        if slot in mapped_slots:
            continue
        if score > SCORE_NEIGHBOR:
            deleted_hits.append((slot, cos, score))
    deleted_hits.sort(key=lambda x: -x[1])

    if deleted_hits:
        pass  # (silenced)
        pass  # (silenced)
        for slot, cos, score in deleted_hits[:10]:
            pass  # (silenced)

    # 요약
    pass  # (silenced)
    confirmed = [r for r in results if r[6] == "★확정★"]
    candidate = [r for r in results if r[6] == "후보"]
    if confirmed:
        pass  # (silenced)
        for r in confirmed:
            pass  # (silenced)
    elif candidate:
        pass  # (silenced)
        for r in candidate:
            pass  # (silenced)
    elif deleted_hits:
        pass  # (silenced)
    else:
        pass  # (silenced)


