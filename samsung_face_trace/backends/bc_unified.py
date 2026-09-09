# -*- coding: utf-8 -*-
"""B + C unified matching for Samsung Gallery (FaceClusteringSystem replay).

Replicates ``libsaiv_HprFace_cmh_support_jni.so::FaceClusteringSystem::
clusteringFace`` end-to-end:

* compareFeature  (cosine) + Stage B rules (0.70 / 0.65 / 0.99)
* process_data    (GCN TFLite, 41-node mini-graph)
* graph_propagation + mergeClusters

Given a query embedding, this returns one of the following final verdicts
together with all intermediate evidence:

* ``MATCH_CONFIRMED``         - Stage B and Stage C agree on the same rid.
* ``MATCHED_TO_PHOTO``              - Stage B confirms; Stage C silent.
* ``MATCHED_TO_GROUP``              - Stage C confirms; Stage B below ratio.
* ``POSSIBLE_MATCH``         - Stage B passes the ratio rule only.
* ``AMBIGUOUS``               - Stage B and Stage C point to different rids.
* ``DELETED_PHOTO_TRACE``    - no live rid, but orphan blocks match.
* ``DELETED_PERSON_GROUP`` - the strongest match is a virtual cluster
                               built from orphan blocks (deleted-photo
                               person group).
* ``NO_MATCH``               - no evidence.

Virtual clusters are this module's forensic extension: the on-device
``clusteringFace`` operates over ``cmh.db.faces`` rows, so blocks in
``face_data`` whose ``faces`` row has been deleted are invisible to it.
:func:`build_virtual_clusters` reapplies the same k-NN + 65% rule + GCN +
mergeClusters pipeline to those orphan slots so deleted-photo embeddings
can be re-grouped into person-level fragments.
"""
import os
import struct
import sqlite3
from pathlib import Path as _Path
import numpy as np

from . import face_match
from . import cluster_match as B
from . import gcn_cluster as C


def _gcn_tflite_path():
    """Resolve the GCN tflite path lazily from the active PipelineConfig."""
    base = face_match.SCRIPT_DIR
    return str(_Path(base) / "model_gcn_128_1_10n.tflite") if base else None


SLOT_SIZE = 512
VEC_DIM   = 128

# virtual cluster링 파라미터 (on-device clusteringFace 알고리즘과 동etc.)
#   on-device은 faces 테이블 all에 대해 클러스터링을 수행하므로 orphan slot
#   (faces 행 없는 face_data 블록) itself를 processing하지 않는다. 본 함수는 on-device
#   알고리즘을 orphan slot 도메인에 verbatim apply하는 포렌식 확장이며, on-device
#   디스어셈블에서 confirm된 identical한 threshold과 k-NN graph 구조를 사용한다.
VCLUSTER_KNN           = 10     # k-NN graph K (휴대폰 clusteringFace 동일)
VCLUSTER_NEIGHBOR_COS  = 0.4    # cos > 0.4 (휴대폰 score > 0.7 환산)
VCLUSTER_RATIO         = 0.65   # 65% 룰 (휴대폰 RATIO_THRESHOLD)
VCLUSTER_CONFIRM_COS   = 0.98   # 양방향 강한 연결 (휴대폰 score > 0.99 환산)
VCLUSTER_MIN_SIZE      = 2      # 휴대폰 implicit min (페어 ≥ 1쌍)
VCLUSTER_GCN_THRESHOLD = 0.98   # GCN same-cluster prob 임계 (PC 환산)
VCLUSTER_MERGE_MAX     = 0.6    # mergeClusters max_ratio 임계 (휴대폰 정적 분석)
VCLUSTER_MERGE_MIN     = 0.2    # mergeClusters min_ratio 임계 (휴대폰 정적 분석)


def build_virtual_clusters(face_vecs, mapped_slots,
                           k=VCLUSTER_KNN,
                           neighbor_cos=VCLUSTER_NEIGHBOR_COS,
                           ratio=VCLUSTER_RATIO,
                           confirm_cos=VCLUSTER_CONFIRM_COS,
                           min_size=VCLUSTER_MIN_SIZE,
                           gcn_interp=None,
                           gcn_threshold=VCLUSTER_GCN_THRESHOLD,
                           merge_max=VCLUSTER_MERGE_MAX,
                           merge_min=VCLUSTER_MERGE_MIN):
    """on-device clusteringFace 알고리즘을 orphan slot 도메인에 apply한 virtual cluster링.

    포렌식 확장: on-device은 cmh.db.faces 테이블 all를 대상으로 클러스터링하므로
    faces 행이 삭제된 orphan slot은 on-device이 processing하지 않는다. 본 함수는
    on-device의 k-NN graph + 65% 룰 + 양방향 0.99 strong link + GCN 추론 +
    mergeClusters를 identical threshold으로 orphan slot에 apply한다.

    알고리즘 (on-device clusteringFace + mergeClusters 완전 동etc.):
      1) orphan slot 각각의 top-k neighbour을 face_data all에서 찾음 (on-device k=10)
      2) 양방향 mutual top-k pair → edge form (on-device graph_propagation 정신)
      3) 양방향 cos > 0.98 pair → 무조건 edge form (on-device SCORE_CONFIRM)
      4) connected components로 candidate 그룹 form
      5) 각 candidate 그룹에 65% ratio 룰 verified (on-device RATIO_THRESHOLD)
      6) GCN 추론으로 internal cohesion verified (on-device process_data tflite)
         - 각 member를 query로 GCN 실행, same cluster member들이 prob > 0.98 통과 비율 confirm
         - 65% member or more이 GCN verified 통과해야 클러스터 인정
      7) mergeClusters apply (on-device mergeClusters 0.6/0.2 threshold)
         - 두 클러스터 간 max_ratio > 0.6 AND min_ratio > 0.2 → 병합

    return: {virtual_rid: [(slot, ""), ...]}   virtual_rid는 음수 (-1, -2, ...)
    """
    unmapped = sorted([s for s in face_vecs if s not in mapped_slots])
    if len(unmapped) < min_size:
        return {}

    # 1) 각 orphan slot의 top-k neighbour을 all face_data에서 compute
    all_slots = list(face_vecs.keys())
    top_k_neighbors = {}
    for s_i in unmapped:
        v_i = face_vecs[s_i]
        cos_list = []
        for s_j in all_slots:
            if s_j == s_i: continue
            c = float(np.dot(v_i, face_vecs[s_j]))
            if c > neighbor_cos:
                cos_list.append((s_j, c))
        cos_list.sort(key=lambda x: -x[1])
        top_k_neighbors[s_i] = [(s, c) for s, c in cos_list[:k]]

    # 2) 양방향 mutual top-k pair → edge
    edges = set()
    for s_i in unmapped:
        for s_j, c in top_k_neighbors[s_i]:
            if s_j not in unmapped:
                continue
            top_set_j = {s for s, _ in top_k_neighbors.get(s_j, [])}
            if s_i in top_set_j:
                edges.add(tuple(sorted([s_i, s_j])))

    # 3) 양방향 strong link (cos > 0.98) → 무조건 edge (on-device SCORE_CONFIRM)
    for i in range(len(unmapped)):
        v_i = face_vecs[unmapped[i]]
        for j in range(i + 1, len(unmapped)):
            c = float(np.dot(v_i, face_vecs[unmapped[j]]))
            if c > confirm_cos:
                edges.add(tuple(sorted([unmapped[i], unmapped[j]])))

    # 4) Union-find connected components
    parent = {s: s for s in unmapped}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[ra] = rb
    for a, b in edges:
        union(a, b)

    from collections import defaultdict
    groups_initial = defaultdict(list)
    for s in unmapped:
        groups_initial[find(s)].append(s)

    # 5) 각 candidate 그룹에 65% ratio 룰 verified
    candidates = []
    for root, members in groups_initial.items():
        if len(members) < min_size:
            continue
        n_pass = 0
        for m in members:
            v_m = face_vecs[m]
            n_neighbor = sum(1 for n in members
                             if n != m and float(np.dot(v_m, face_vecs[n])) > neighbor_cos)
            denom = max(len(members) - 1, 1)
            if n_neighbor / denom >= ratio:
                n_pass += 1
        if n_pass / len(members) >= ratio:
            candidates.append(list(members))

    # 6) GCN 추론으로 internal cohesion verified (interp 주어지면)
    if gcn_interp is not None and candidates:
        try:
            import gcn_cluster as C
            # face_data all의 top-10 사전 compute (GCN minigraph 구성용)
            top10_table = C.precompute_top10(face_vecs)
            confirmed = []
            for members in candidates:
                if len(members) < 2:
                    confirmed.append(members)
                    continue
                member_set = set(members)
                n_member_pass = 0
                for m in members:
                    v_m = face_vecs[m]
                    # m을 query로 41-node minigraph 구성
                    node_slots, top10_slots = C.build_mini_graph(v_m, face_vecs, top10_table)
                    fe, aj = C.make_features_adjacency(v_m, face_vecs, node_slots,
                                                       top10_table, top10_slots)
                    h1id = list(range(1, C.K_NEIGHBORS + 1))
                    out = C.run_gcn(gcn_interp, fe, aj, h1id)  # [10, 2]
                    # same cluster member인 neighbour 중 GCN prob > threshold 통과 비율
                    same_cluster_neighbors = sum(1 for i in range(C.K_NEIGHBORS)
                                                  if top10_slots[i] in member_set
                                                  and float(out[i, 1]) > gcn_threshold)
                    n_same_in_top10 = sum(1 for s in top10_slots if s in member_set)
                    if n_same_in_top10 > 0 and same_cluster_neighbors / n_same_in_top10 >= ratio:
                        n_member_pass += 1
                # member 65% or more이 GCN verified 통과해야 클러스터 confirmed
                if n_member_pass / len(members) >= ratio:
                    confirmed.append(members)
            candidates = confirmed
        except Exception:
            # GCN verified 실패 시 candidate verbatim 사용 (graceful degradation)
            pass

    # 7) mergeClusters: 클러스터 간 0.6/0.2 룰로 병합
    if len(candidates) >= 2:
        merged = True
        while merged and len(candidates) >= 2:
            merged = False
            for i in range(len(candidates)):
                if merged: break
                for j in range(i + 1, len(candidates)):
                    A, B = candidates[i], candidates[j]
                    # A의 각 member a에 대해, B에서 cos > 0.4 통과하는 비율
                    a_ratios = []
                    for a in A:
                        v_a = face_vecs[a]
                        cnt = sum(1 for b in B
                                  if float(np.dot(v_a, face_vecs[b])) > neighbor_cos)
                        a_ratios.append(cnt / len(B))
                    if not a_ratios:
                        continue
                    max_ratio = max(a_ratios)
                    min_ratio = min(a_ratios)
                    # on-device mergeClusters: max_ratio > 0.6 AND min_ratio > 0.2 → 병합
                    if max_ratio > merge_max and min_ratio > merge_min:
                        candidates[i] = A + B
                        del candidates[j]
                        merged = True
                        break

    # 8) final virtual cluster 할당
    virtual = {}
    next_vrid = -1
    for members in candidates:
        virtual[next_vrid] = [(s, "") for s in members]
        next_vrid -= 1
    return virtual


# ────────────────────────────────────────────────────────────
# Stage 1: B 영역 (cos 룰 기반 클러스터 match)
# ────────────────────────────────────────────────────────────
def stage_b(query_vec, face_vecs, by_person, virtual_clusters=None,
            extra_mapped_slots=None):
    """phone clusteringFace 안의 compareFeature + 0.7/0.65/0.99 룰 replica.

    virtual_clusters가 주어지면 (on-device의 신규 인물 클러스터링과 동etc. 방식으로
    미mapping 블록을 그룹화한 virtual cluster들), 이들도 함께 룰 verified한다.

    return: (
      results: [(rid, total, neighbor, ratio, max_cos, max_score, verdict, is_virtual), ...]
        verdict: '★confirmed★' | 'candidate' | '미match'
        is_virtual: True if rid는 virtual cluster(삭제된 photo들의 virtual group)
      deleted_trace_hits: [(slot, cos, score), ...]
        virtual cluster에 묶이지 못한 singleton 미mapping 블록 중 score > 0.7
    )
    """
    # 각 블록 score
    slot_score = {}
    for slot, vec in face_vecs.items():
        c = float(np.dot(query_vec, vec))
        slot_score[slot] = (c, B.cos_to_score(c))

    # mapping된 블록 집합 (faces 테이블 etc.록)
    # extra_mapped_slots: faces 외의 테이블이 참조하는 슬롯(예: contacts 프로필
    # 사진). 이들은 orphan(삭제 흔적)이 아니므로 deleted_trace 후보에서 제외.
    mapped_slots = set()
    for rid, items in by_person.items():
        for slot, _ in items:
            mapped_slots.add(slot)
    if extra_mapped_slots:
        mapped_slots.update(extra_mapped_slots)

    # virtual cluster에 묶인 블록도 "어떤 그룹에 속함" 으로 processing
    vcluster_slots = set()
    if virtual_clusters:
        for vrid, items in virtual_clusters.items():
            for slot, _ in items:
                vcluster_slots.add(slot)

    # rid별 룰 기반 match (actual rid + 가상 rid 합쳐서 검사)
    results = []
    combined = dict(by_person)
    if virtual_clusters:
        combined.update(virtual_clusters)

    for rid, items in combined.items():
        if rid == 0:
            continue
        slots = [s for s, _ in items if s in slot_score]
        if not slots:
            continue
        scores = [slot_score[s][1] for s in slots]
        cos_list = [slot_score[s][0] for s in slots]
        n_neighbor = sum(1 for s in scores if s > B.SCORE_NEIGHBOR)
        ratio = n_neighbor / len(slots)
        # 최고 cos 블록 식별 (파일 경로 output용)
        best_idx = int(np.argmax(cos_list))
        best_slot = slots[best_idx]
        max_score = scores[best_idx]
        max_cos = cos_list[best_idx]

        if ratio < B.RATIO_THRESHOLD:
            verdict = "미매칭"
        elif max_score > B.SCORE_CONFIRM:
            verdict = "★확정★"
        else:
            verdict = "후보"
        is_virtual = (rid < 0)
        results.append((rid, len(slots), n_neighbor, ratio, max_cos, max_score,
                        verdict, is_virtual, best_slot))
    results.sort(key=lambda x: (-x[3], -x[4]))

    # virtual cluster에도 못 묶인 singleton 미mapping 블록들의 직접 match
    deleted_trace_hits = []
    for slot, (cos, score) in slot_score.items():
        if slot in mapped_slots or slot in vcluster_slots:
            continue
        if score > B.SCORE_NEIGHBOR:
            deleted_trace_hits.append((slot, cos, score))
    deleted_trace_hits.sort(key=lambda x: -x[1])

    return results, deleted_trace_hits


# ────────────────────────────────────────────────────────────
# Stage 2: C 영역 (GCN tflite + graph_propagation)
# ────────────────────────────────────────────────────────────
def _collect_gcn_deleted_hits(same_cluster_neighbors, extra_mapped_slots=None):
    """Keep only GCN hits whose slots have no live DB reference."""
    extra_mapped_slots = set(extra_mapped_slots or ())
    return [
        (slot, prob)
        for slot, rid, prob in same_cluster_neighbors
        if rid == 0 and slot not in extra_mapped_slots
    ]


def stage_c(query_vec, face_vecs, rid_map, threshold,
            extra_mapped_slots=None):
    """phone process_data + RunTensorflowLiteModel + graph_propagation replica.

    ``extra_mapped_slots`` contains live blocks referenced outside ``faces``
    (``key_faces``, ``contacts``, or ``faces_backup``).  They have no person
    rid for majority voting, but must never be reported as deletion traces.

    return: (gcn_outputs: [(slot, rid, cos, gcn_diff, gcn_same), ...],
             same_cluster_neighbors: [(slot, rid, prob), ...],
             top_rid: int or None,  # 다수결 result
             top_count: int)
    """
    extra_mapped_slots = set(extra_mapped_slots or ())
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_path=_gcn_tflite_path())
    interp.allocate_tensors()

    # 1) all 블록 top-10 사전 compute (on-device clusteringFace의 piVar14[1..10] replica)
    top10_table = C.precompute_top10(face_vecs)
    # 2) mini-graph 구성
    node_slots, top10_slots = C.build_mini_graph(query_vec, face_vecs, top10_table)
    # 3) features + adjacency
    fe, aj = C.make_features_adjacency(query_vec, face_vecs, node_slots,
                                        top10_table, top10_slots)
    # 4) h1id: top-10 인덱스 (1..10)
    h1id = list(range(1, C.K_NEIGHBORS + 1))
    # 5) GCN 추론
    out = C.run_gcn(interp, fe, aj, h1id)   # [10, 2]
    probs_same = out[:, 1]

    gcn_outputs = []
    for i in range(C.K_NEIGHBORS):
        slot = top10_slots[i]
        rid, fp = rid_map.get(slot, (0, ""))
        cos = float(np.dot(query_vec, face_vecs[slot]))
        gcn_outputs.append((slot, rid, cos, float(out[i, 0]), float(out[i, 1])))

    # graph_propagation: GCN same-cluster prob > threshold 통과 neighbour들
    same_cluster_neighbors = []
    for slot, rid, cos, _, prob in gcn_outputs:
        if prob > threshold:
            same_cluster_neighbors.append((slot, rid, prob))

    # 다수결 — mapping(rid != 0) 클러스터
    top_rid, top_count = None, 0
    # 미mapping(rid == 0) = 삭제된 photo trace candidate
    deleted_trace_in_c = []
    if same_cluster_neighbors:
        from collections import Counter
        cnt = Counter(rid for _, rid, _ in same_cluster_neighbors if rid != 0)
        if cnt:
            top_rid, top_count = cnt.most_common(1)[0]
        deleted_trace_in_c = _collect_gcn_deleted_hits(
            same_cluster_neighbors, extra_mapped_slots
        )

    return gcn_outputs, same_cluster_neighbors, top_rid, top_count, deleted_trace_in_c


# ────────────────────────────────────────────────────────────
# Stage 3: 통합 verdict (mergeClusters의 분기/병합 룰 some 반영)
# ────────────────────────────────────────────────────────────
def unified_verdict(b_results, c_top_rid, c_top_count, c_neighbors,
                    b_deleted_hits=None, c_deleted_hits=None):
    """B와 C result 통합 후 final verdict.

    b_deleted_hits, c_deleted_hits: DB 미mapping 블록 match (삭제된 photo의 face trace candidate)
      b_deleted_hits: [(slot, cos, score), ...]
      c_deleted_hits: [(slot, gcn_prob), ...]

    return: dict with keys:
      'final_verdict': 'MATCH_CONFIRMED' | 'MATCHED_TO_PHOTO' | 'MATCHED_TO_GROUP'
                     | 'POSSIBLE_MATCH' | 'AMBIGUOUS' | 'NO_MATCH'
                     | 'DELETED_PHOTO_TRACE'   ← 신규: 미mapping 블록 match
      'final_rid': int or None
      'explanation': str
      'b_top_rid', 'b_top_verdict', 'c_top_rid', 'c_top_count'
      'b_deleted_hits', 'c_deleted_hits'   ← 신규
    """
    b_deleted_hits = b_deleted_hits or []
    c_deleted_hits = c_deleted_hits or []

    # B의 최강 match rid
    b_confirm = [r for r in b_results if r[6] == "★확정★"]
    b_candidate = [r for r in b_results if r[6] == "후보"]
    b_top_rid = b_confirm[0][0] if b_confirm else (b_candidate[0][0] if b_candidate else None)
    b_top_verdict = b_confirm[0][6] if b_confirm else (b_candidate[0][6] if b_candidate else "미매칭")

    # 삭제 trace match 여부 (B or C 어느 쪽이라도 미mapping 블록 hit)
    has_deleted_trace = bool(b_deleted_hits) or bool(c_deleted_hits)

    # B top이 virtual cluster(=삭제된 photo들의 그룹)에 match됐는지
    b_top_is_virtual = False
    if b_top_rid is not None and b_top_rid < 0:
        b_top_is_virtual = True

    def _wrap(d):
        d["b_deleted_hits"] = b_deleted_hits
        d["c_deleted_hits"] = c_deleted_hits
        d["b_top_is_virtual"] = b_top_is_virtual
        return d

    # B가 virtual cluster에 강한 match(★confirmed★ or candidate) → 삭제된 인물 그룹 발견
    if b_top_is_virtual and b_top_verdict in ("★확정★", "후보"):
        expl = (f"휴대폰의 등록된 인물 그룹이 아니라, 현재 cmh.db에서 사라진 미매핑 "
                f"얼굴들로 구성된 그룹(가상 클러스터 vrid={b_top_rid})에 일관되게 매칭됩니다. "
                f"이는 같은 인물의 사진 여러 장이 삭제되어 흔적만 남아 있고, 비교 대상 "
                f"인물이 그 흔적과 동일 인물일 가능성이 매우 높다는 의미입니다. "
                f"→ 해당 인물의 사진이 휴대폰에 존재했으나 삭제된 정황으로 검토 권장.")
        return _wrap({"final_verdict": "DELETED_PERSON_GROUP", "final_rid": b_top_rid,
                "b_top_rid": b_top_rid, "b_top_verdict": b_top_verdict,
                "c_top_rid": c_top_rid, "c_top_count": c_top_count,
                "explanation": expl})

    # 통합 분기
    if b_top_rid and c_top_rid and b_top_rid == c_top_rid:
        if b_top_verdict == "★확정★":
            final = "MATCH_CONFIRMED"
            expl = (f"인물 그룹 일치도 검사와 그래프 기반 추론이 모두 같은 인물 그룹"
                    f"(rid={b_top_rid})을 가리킵니다. 그룹 내 양방향 강한 연결(cos>0.98)이 "
                    f"확인되었고, 그래프 이웃 {c_top_count}/{len(c_neighbors)}명도 같은 "
                    f"그룹에 속해 있어 비교 대상 인물이 해당 그룹의 동일 인물일 가능성이 "
                    f"매우 높습니다. → 휴대폰에 해당 인물의 사진이 존재하는 것으로 판단됩니다.")
        else:
            final = "MATCH_CONFIRMED"
            expl = (f"인물 그룹 일치도 검사에서는 후보 수준(65% 기준 통과)이지만, "
                    f"그래프 기반 추론이 같은 인물 그룹(rid={b_top_rid})을 강하게 지지합니다. "
                    f"두 검사 결과가 일치하므로 동일 인물일 가능성이 높습니다.")
        if has_deleted_trace:
            expl += (f"\n  ※ 추가로 cmh.db에 매핑되지 않은 블록 {len(b_deleted_hits)}개에서도 "
                     f"유사도가 높게 나타났습니다. 같은 인물의 다른 사진이 삭제되어 흔적만 "
                     f"남아 있을 가능성이 있습니다.")
        return _wrap({"final_verdict": final, "final_rid": b_top_rid,
                "b_top_rid": b_top_rid, "b_top_verdict": b_top_verdict,
                "c_top_rid": c_top_rid, "c_top_count": c_top_count,
                "explanation": expl})

    if b_top_rid and c_top_rid and b_top_rid != c_top_rid:
        expl = (f"두 검사 결과가 서로 다른 인물 그룹을 가리킵니다. "
                f"인물 그룹 일치도 검사는 rid={b_top_rid}, 그래프 기반 추론은 "
                f"rid={c_top_rid}을 매칭으로 산출했습니다. 외형이 유사한 인물이 "
                f"여러 그룹에 분포할 때 발생할 수 있어 자동 판정은 보류합니다. "
                f"→ 두 그룹의 대표 사진을 직접 확인해 수동 검토가 필요합니다.")
        if has_deleted_trace:
            expl += (f"\n  ※ 또한 cmh.db에 매핑되지 않은 블록 {len(b_deleted_hits)}개에서도 "
                     f"유사도가 높게 나타났습니다. 삭제 사진 흔적도 함께 검토하세요.")
        return _wrap({"final_verdict": "AMBIGUOUS", "final_rid": None,
                "b_top_rid": b_top_rid, "b_top_verdict": b_top_verdict,
                "c_top_rid": c_top_rid, "c_top_count": c_top_count,
                "explanation": expl})

    if b_top_rid and not c_top_rid:
        if b_top_verdict == "★확정★":
            expl = (f"인물 그룹 일치도 검사가 rid={b_top_rid}을 강하게 확정"
                    f"(cos>0.98 양방향 강한 연결 존재)했지만, 그래프 기반 추론에서는 같은 "
                    f"그룹의 이웃이 다수에 못 미쳤습니다. 강한 직접 유사도가 있으므로 동일 "
                    f"인물일 가능성이 높지만, 휴대폰의 자동 클러스터링 결과에 따라 그룹이 "
                    f"세분화되어 있을 수 있습니다.")
            if has_deleted_trace:
                expl += (f"\n  ※ cmh.db에 매핑되지 않은 블록 {len(b_deleted_hits)}개에서도 "
                         f"유사도가 높게 나타나, 삭제 사진 흔적도 함께 검토 권장.")
            return _wrap({"final_verdict": "MATCHED_TO_PHOTO", "final_rid": b_top_rid,
                    "b_top_rid": b_top_rid, "b_top_verdict": b_top_verdict,
                    "c_top_rid": None, "c_top_count": 0, "explanation": expl})
        expl = (f"인물 그룹 일치도 검사에서 rid={b_top_rid}이 후보로 통과했지만 "
                f"그래프 기반 추론은 매칭을 확정하지 못했습니다. 동일 인물 가능성이 "
                f"존재하지만 근거가 약합니다. → 해당 그룹의 대표 사진을 확인해 수동 "
                f"검토하시는 것을 권장합니다.")
        if has_deleted_trace:
            expl += (f"\n  ※ cmh.db에 매핑되지 않은 블록 {len(b_deleted_hits)}개에서도 "
                     f"유사도가 높게 나타나, 삭제 사진 흔적도 함께 검토 권장.")
        return _wrap({"final_verdict": "POSSIBLE_MATCH", "final_rid": b_top_rid,
                "b_top_rid": b_top_rid, "b_top_verdict": b_top_verdict,
                "c_top_rid": None, "c_top_count": 0, "explanation": expl})

    if c_top_rid and not b_top_rid:
        expl = (f"인물 그룹 일치도 검사는 어떤 그룹도 기준(65%)을 통과하지 못했지만, "
                f"그래프 기반 추론은 rid={c_top_rid}을 매칭으로 확정"
                f"({c_top_count}/{len(c_neighbors)}명)했습니다. 외형이 유사한 다른 인물 "
                f"그룹의 영향을 받았을 수 있으므로, 해당 그룹의 사진과 비교 대상 인물 "
                f"사진을 직접 확인해 동일 인물 여부를 검증하세요.")
        if has_deleted_trace:
            expl += (f"\n  ※ cmh.db에 매핑되지 않은 블록 {len(b_deleted_hits)}개에서도 "
                     f"유사도가 높게 나타나, 삭제 사진 흔적도 함께 검토 권장.")
        return _wrap({"final_verdict": "MATCHED_TO_GROUP", "final_rid": c_top_rid,
                "b_top_rid": None, "b_top_verdict": "미매칭",
                "c_top_rid": c_top_rid, "c_top_count": c_top_count,
                "explanation": expl})

    # mapping 클러스터 match 없음 — 미mapping 블록 match만 존재하면 삭제 trace candidate
    if has_deleted_trace:
        return _wrap({"final_verdict": "DELETED_PHOTO_TRACE", "final_rid": None,
                "b_top_rid": None, "b_top_verdict": "미매칭",
                "c_top_rid": None, "c_top_count": 0,
                "explanation": (f"휴대폰의 등록된 어떤 인물 그룹과도 매칭되지 않았지만, "
                               f"cmh.db에 매핑되지 않은 얼굴 블록 {len(b_deleted_hits)}개에서 "
                               f"유사도가 높게 나타났습니다. 비교 대상 인물의 사진이 "
                               f"휴대폰에 존재했으나 현재 삭제되어 흔적만 남아 있을 "
                               f"가능성이 있습니다.")})

    return _wrap({"final_verdict": "NO_MATCH", "final_rid": None,
            "b_top_rid": None, "b_top_verdict": "미매칭",
            "c_top_rid": None, "c_top_count": 0,
            "explanation": ("두 검사 모두 매칭을 확인하지 못했습니다. 비교 대상 인물의 "
                           "사진이 휴대폰에 등록되어 있지 않거나, 삭제된 흔적도 남아 있지 "
                           "않은 것으로 판단됩니다.")})


# ────────────────────────────────────────────────────────────
# output 포맷
# ────────────────────────────────────────────────────────────
def print_b_results(b_results, b_deleted_hits, rid_map, top=8):
    pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)
    for r in b_results[:top]:
        rid, total, count, ratio, mc, ms, verdict, is_virtual, best_slot = r
        marker = "  ✓" if ratio >= B.RATIO_THRESHOLD else ""
        note = "※ 삭제된 사진 그룹" if is_virtual else ""
        pass  # (silenced)
        # mapping 클러스터(rid>0)의 최고 cos 블록 파일 경로 display
        if not is_virtual and best_slot is not None:
            _, fp = rid_map.get(best_slot, (0, ""))
            if fp:
                pass  # (silenced)

    # virtual cluster에도 못 묶인 singleton 미mapping 블록
    if b_deleted_hits:
        pass  # (silenced)
        pass  # (silenced)
        for slot, cos, score in b_deleted_hits[:top]:
            pass  # (silenced)


def print_c_results(gcn_outputs, neighbors, top_rid, top_count,
                    deleted_trace_in_c, threshold, rid_map):
    pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)
    for i, (slot, rid, cos, d, s) in enumerate(gcn_outputs, 1):
        passed = "★" if s > threshold else " "
        if rid == 0:
            note = "※ 삭제된 사진의 얼굴 (DB 미매핑)"
        else:
            _, fp = rid_map.get(slot, (0, ""))
            note = fp if fp else f"rid={rid} (파일 경로 없음)"
        pass  # (silenced)
    pass  # (silenced)
    if top_rid:
        pass  # (silenced)
    else:
        pass  # (silenced)
    if deleted_trace_in_c:
        pass  # (silenced)
        for slot, prob in deleted_trace_in_c:
            pass  # (silenced)


VERDICT_LABEL = {
    "MATCH_CONFIRMED":         "강한 확정 — 휴대폰에 존재",
    "MATCHED_TO_PHOTO":              "확정 — 그룹 일치도 검사 기준",
    "MATCHED_TO_GROUP":              "확정 — 그래프 추론 기준",
    "POSSIBLE_MATCH":         "약한 후보 — 추가 검토 필요",
    "AMBIGUOUS":               "충돌 — 두 검사 결과 불일치, 수동 검토 필요",
    "NO_MATCH":               "미매칭 — 휴대폰에 흔적 없음",
    "DELETED_PHOTO_TRACE":    "삭제 흔적 매칭 — 삭제된 사진에 존재했을 가능성",
    "DELETED_PERSON_GROUP": "삭제 인물 그룹 매칭 — 삭제된 사진들이 같은 인물로 잔존",
}


def print_unified(verdict_dict, by_person, rid_map):
    pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)
    sym = {"MATCH_CONFIRMED": "🟢", "MATCHED_TO_PHOTO": "🟢",
           "MATCHED_TO_GROUP": "🟡", "POSSIBLE_MATCH": "🟡",
           "AMBIGUOUS": "🔴", "NO_MATCH": "⚪",
           "DELETED_PHOTO_TRACE": "🟠",
           "DELETED_PERSON_GROUP": "🟠"}.get(verdict_dict['final_verdict'], "?")
    label = VERDICT_LABEL.get(verdict_dict['final_verdict'], verdict_dict['final_verdict'])
    pass  # (silenced)
    pass  # (silenced)
    if verdict_dict['final_rid']:
        pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)

    # mapping 클러스터(rid > 0)에 match된 경우 → 기기에 존재하는 photo 파일 경로 output
    final_rid = verdict_dict.get('final_rid')
    if final_rid is not None and final_rid > 0:
        items = by_person.get(final_rid, [])
        files = [fp for _, fp in items if fp]
        pass  # (silenced)
        for slot, fp in items:
            if fp:
                pass  # (silenced)
            else:
                pass  # (silenced)
    elif final_rid is not None and final_rid < 0:
        pass  # (silenced)
        pass  # (silenced)
        pass  # (silenced)

    b_del = verdict_dict.get('b_deleted_hits') or []
    c_del = verdict_dict.get('c_deleted_hits') or []
    if b_del or c_del:
        pass  # (silenced)
        pass  # (silenced)
        pass  # (silenced)
        pass  # (silenced)
        pass  # (silenced)
    pass  # (silenced)
    pass  # (silenced)


# ────────────────────────────────────────────────────────────
# 메인
# ────────────────────────────────────────────────────────────
