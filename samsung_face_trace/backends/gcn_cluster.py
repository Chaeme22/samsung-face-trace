# -*- coding: utf-8 -*-
"""Samsung Gallery process_data + graph_propagation replicator (Stage C).

This module reproduces ``libsaiv_HprFace_cmh_support_jni.so::process_data``
+ ``graph_propagation`` using the TFLite GCN model
``/system/saiv/face/cluster_pb/model_gcn_128_1_10n.tflite``.

GCN inputs / outputs (Ghidra confirmed):
    input_fe   [1, 41, 128] -- 41 node feature vectors (differences from
                               the query)
    input_aj   [1, 41, 41]  -- adjacency matrix (row-normalised)
    input_h1id [1, 10]      -- node indices of the top-10 neighbours
    output     [10, 2]      -- per neighbour [diff-cluster, same-cluster]
                               softmax

41-node mini-graph layout (per ``process_data``):
    [0]       query itself
    [1..10]   top-10 cosine neighbours of the query in face_data
    [11..40]  each neighbour's top-3 neighbours (deduplicated, zero-padded)

graph_propagation: any neighbour with ``output[i, 1] > GCN_THRESHOLD``
(PC-calibrated equivalent of the on-device 0.995) is treated as the same
cluster as the query.
"""
import os
import sys
import struct
import sqlite3
import numpy as np

from pathlib import Path as _Path
from . import face_match


def _gcn_tflite_path():
    """Resolve the GCN tflite path lazily from the active PipelineConfig."""
    base = face_match.SCRIPT_DIR
    return str(_Path(base) / "model_gcn_128_1_10n.tflite") if base else None


SLOT_SIZE  = 512
VEC_DIM    = 128

K_NEIGHBORS = 10            # top-K neighbors (mini-graph)
NODE_COUNT  = 41            # 0=self, 1..10=top-K, 11..40=hop-2 neighbors
GCN_THRESHOLD = 0.98        # PC 환산 임계값 (calibrate_gcn_threshold.py 통계 도출)
                            # on-device 정적 threshold 0.995 ↔ PC 0.98
                            # (cmh.db ground truth 기반: diff-person 0% 통과, same recall 88%)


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
    conn = sqlite3.connect(CMH_DB)
    rid_map = {}
    for slot, rid, fp in conn.execute(
        "SELECT face_data, recommended_id, data FROM faces"):
        rid_map[slot] = (rid, fp or "")
    conn.close()
    return rid_map


def cos_to_score(c):
    """compareFeature: (cos+1)/2, cap 0.99"""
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
    img = quram.decode(jpg_path)
    h, w = img.shape[:2]
    try:
        Y, _, _ = quram.decode_yuv420(jpg_path)
        gray = Y if Y.shape == (h, w) else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    except Exception:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    LM_SCALE = 1.0
    gray_lm = gray
    if max(h, w) >= 1081:
        LM_SCALE = 1080.0 / max(h, w)
        gray_lm = quram.samsung_bilinear_resize_gray(gray,
            int(round(w*LM_SCALE)), int(round(h*LM_SCALE)))
    box_net = SamsungBoxRefineNet(BOXREFINE_PARAM, BOXREFINE_BIN)
    lm_net  = SamsungLandmarkNet(LANDMARK_PARAM, LANDMARK_BIN)
    mf      = MobileFaceNet(MODEL_PARAM, MODEL_BIN)
    dets = box_net.detect(gray_lm)
    if not dets: return None
    bbox1, _, _ = dets[0]
    bx, by, bx2, by2 = bbox1
    bw_, bh_ = bx2-bx, by2-by
    h_lm, w_lm = gray_lm.shape
    ox = max(0, int(bx - bw_*0.2))
    oy = max(0, int(by - bh_*0.2))
    crop_w = min(int(bw_*1.4), w_lm-ox)
    crop_h = min(int(bh_*1.4), h_lm-oy)
    rdets = box_net.detect(gray_lm[oy:oy+crop_h, ox:ox+crop_w])
    if not rdets: return None
    rbb, rlm5, _ = rdets[0]
    refined_bbox = (rbb[0]+ox, rbb[1]+oy, rbb[2]-rbb[0], rbb[3]-rbb[1])
    refined_5pt  = rlm5 + np.array([ox, oy], dtype=np.float32)
    lm13 = lm_net.detect_landmarks_13(gray_lm, refined_bbox, initial_5pt=refined_5pt)
    if lm13 is None: return None
    if LM_SCALE != 1.0:
        lm13 = (lm13.astype(np.float64) / LM_SCALE).astype(np.float32)
    aligned = align_face(img, lm13, 13, "samsung")
    return mf.extract(aligned)


# ══════════════════════════════════════════════════════════
#  GCN 클러스터링
# ══════════════════════════════════════════════════════════
def precompute_top10(face_vecs):
    """on-device clusteringFace의 piVar14[1..10] replica:
    각 블록의 face_data all criterion top-10 neighbour 블록 리스트.
    return: {slot: [neighbor_slot_1, ..., neighbor_slot_10]}  (cos descending order)
    """
    slot_list = list(face_vecs.keys())
    top10 = {}
    for s_i in slot_list:
        cos_list = []
        for s_j in slot_list:
            if s_j == s_i: continue
            c = float(np.dot(face_vecs[s_i], face_vecs[s_j]))
            cos_list.append((s_j, c))
        cos_list.sort(key=lambda x: -x[1])
        top10[s_i] = [s for s, _ in cos_list[:K_NEIGHBORS]]
    return top10


def build_mini_graph(query_vec, face_vecs, top10_table):
    """on-device process_data 알고리즘 verbatim mini-graph 41 노드 구성.

    노드 0: query (self)
    노드 1~10: query의 top-10 neighbour (cos criterion)
    노드 11~40: 각 neighbour의 top-3 neighbour (중복 제거 + zero padding)
    """
    slot_list = list(face_vecs.keys())
    # Step A: query top-10 neighbour
    cos_list = [(s, float(np.dot(query_vec, face_vecs[s]))) for s in slot_list]
    cos_list.sort(key=lambda x: -x[1])
    top10_slots = [s for s, _ in cos_list[:K_NEIGHBORS]]

    # Step B: 각 neighbour의 top-3 neighbour (on-device: all face_data criterion 미리 compute된 top-10 중 top-3)
    hop2_slots = []
    seen = set(top10_slots)
    for s_i in top10_slots:
        for s_j in top10_table[s_i][:3]:   # 이 이웃의 전체 face_data 기준 top-3
            if s_j not in seen and len(hop2_slots) < (NODE_COUNT - 1 - K_NEIGHBORS):
                hop2_slots.append(s_j)
                seen.add(s_j)

    node_slots = [None] + top10_slots + hop2_slots
    while len(node_slots) < NODE_COUNT:
        node_slots.append(None)
    return node_slots, top10_slots


def make_features_adjacency(query_vec, face_vecs, node_slots, top10_table, query_top10):
    """41 노드 features + adjacency matrix 생성 (on-device process_data 코드 verbatim).

    핵심 (on-device 코드 confirm):
      - features = (node_vec - self_vec)  ← difference, raw vector 아님!
      - self-loop 없음 (on-device 코드에 self == j 케이스 없음)
      - adjacency: 노드 i의 (all face_data criterion) top-3 neighbour이 mini-graph에 있으면 1.0
    """
    self_vec = query_vec   # node 0가 self
    fe = np.zeros((NODE_COUNT, VEC_DIM), dtype=np.float32)
    for i, s in enumerate(node_slots):
        if i == 0:
            # self - self = 0
            fe[0] = np.zeros(VEC_DIM, dtype=np.float32)
        elif s is not None:
            fe[i] = face_vecs[s] - self_vec   # ★ 차분 ★
        # else: zero padding (already 0)

    # 각 노드의 "top-3 neighbour 블록 ID"
    node_top3 = {}
    for i, s in enumerate(node_slots):
        if i == 0:
            node_top3[i] = query_top10[:3]   # query의 top-3
        elif s is not None:
            node_top3[i] = top10_table[s][:3]

    # adjacency
    aj = np.zeros((NODE_COUNT, NODE_COUNT), dtype=np.float32)
    slot_to_node = {}
    for j, s in enumerate(node_slots):
        if s is not None:
            slot_to_node[s] = j
    # query는 블록이 None이지만 node 0
    for i, neighbors in node_top3.items():
        for n_slot in neighbors:
            if n_slot in slot_to_node:
                j = slot_to_node[n_slot]
                aj[i, j] = 1.0
                aj[j, i] = 1.0
    # ★ self-loop 제거: on-device 코드에 없음 ★

    # 행 normalisation
    deg = aj.sum(axis=1, keepdims=True)
    deg = np.where(deg > 0, deg, 1.0)
    aj_norm = aj / deg
    return fe, aj_norm


def run_gcn(interp, fe, aj, h1id):
    """TFLite GCN 추론 → 10 neighbour 각각의 [same-cluster, diff-cluster] softmax."""
    input_details  = interp.get_input_details()
    output_details = interp.get_output_details()
    by_name = {d['name']: d for d in input_details}

    interp.set_tensor(by_name['input_fe']['index'],  fe[np.newaxis, ...])
    interp.set_tensor(by_name['input_aj']['index'],  aj[np.newaxis, ...])
    interp.set_tensor(by_name['input_h1id']['index'],
                      np.array(h1id, dtype=np.int32)[np.newaxis, ...])
    interp.invoke()
    out = interp.get_tensor(output_details[0]['index'])  # [10, 2]
    return out


