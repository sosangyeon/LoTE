"""(12-06) ours_v1 적대적 검증: 덤프 전제·명제 1/2·칸 채움·중복. test 덤프."""
import sys, json, numpy as np
sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr/ours_v1_scripts"); from msel import fuse_m
R = "/media/user/서도현7/TB_SCI/s300/runs/tutr/"; EPS = 1e-4
out = {}
for ds, m in (("lis_multi", 2), ("lis_ny", 4), ("ind_dyn", 2)):
    z = np.load(R + ds + "/vanilla/test_dump/theta0_test_traj.npz", allow_pickle=True); q = np.load(R + ds + "/ours_cx_lr3e4_r4/test_dump/cx_lr3e4_r4_test_traj.npz", allow_pickle=True)
    P, Q, y, dyn = z["wp"].astype(np.float64), q["wp"].astype(np.float64), z["gt"].astype(np.float64), z["dyn"].astype(bool); N = len(y); o = {"N": N}
    for nm, zz in (("theta0", z), ("expert", q)):
        s = zz["score"].astype(np.float64); o[f"{nm}_score_shape"] = list(s.shape); o[f"{nm}_score_sorted_desc_frac"] = float((np.diff(s, axis=1) <= 1e-7).all(1).mean())
        o[f"{nm}_keys"] = [k for k in zz.files]
    ade = lambda U: np.linalg.norm(U - y[:, None], axis=-1).mean(-1)
    F = fuse_m(P, Q, m); aP = ade(P); aF = ade(F)
    a = aP[:, :5 - m].min(1); c = aP[:, 5 - m:5].min(1); slot = aF[:, 5 - m:5].min(1); r = aF.min(1); e0 = aP[:, :5].min(1)
    G = np.clip(e0 - slot, 0, None); L = np.clip(r - e0, 0, None)
    o["P1_identity_maxdiff"] = float(np.abs(r - (e0 - G + L)).max())
    o["r_eq_min(a,slot)_maxdiff"] = float(np.abs(r - np.minimum(a, slot)).max())
    Lp = L > 1e-12; o["L>0_frac_dyn"] = float(Lp[dyn].mean()); o["P2_violations(L>0 but not c<min(a,slot))"] = int((Lp & ~(c < np.minimum(a, slot))).sum())
    o["P2_bound_violations(L>(slot-c)+)"] = int((L > np.clip(slot - c, 0, None) + 1e-9).sum())
    o["P3_meanGain_vs_meanLoss_dyn"] = [float(G[dyn].mean()), float(L[dyn].mean()), float((e0 - r)[dyn].mean())]
    # 칸 채움: 어느 칸이 전문가로 바뀌었나 (θ0 후보와 다르면 채움)
    filled = np.stack([np.abs(F[:, 5 - m + i] - P[:, 5 - m + i]).max((1, 2)) > 1e-9 for i in range(m)], 1)
    o["n_filled_slots_hist"] = np.bincount(filled.sum(1), minlength=m + 1).tolist()
    # 전문가 칸끼리 끝점 중복 (채운 칸이 2개 이상인 표본)
    if m >= 2:
        E = F[:, 5 - m:5, -1]; dd = np.linalg.norm(E[:, :, None] - E[:, None], axis=-1); iu = np.triu_indices(m, 1); md = dd[:, iu[0], iu[1]].min(1)
        two = filled.sum(1) >= 2; o["slot_pair_min_end_dist_lt_0.5m_frac(of>=2 filled)"] = float((md[two] < 0.5).mean()) if two.any() else None
        o["slot_pair_min_end_dist_median"] = float(np.median(md[two])) if two.any() else None
    # 새로움 문턱 d0 = 0 인 표본(조건이 무력)
    kp = P[:, :5 - m, -1]; d0 = np.linalg.norm(P[:, 5 - m, -1][:, None] - kp, axis=-1).min(1); o["d0_lt_1e-3_frac"] = float((d0 < 1e-3).mean())
    # 끝점 대 궤적 평균 거리 기준의 새로움 일치율 (명제 4 는 궤적 거리)
    dE = np.stack([np.linalg.norm(Q[:, j, -1][:, None] - kp, axis=-1).min(1) for j in range(6)], 1) >= d0[:, None] * (1 - EPS)
    kpT = P[:, :5 - m]; d0T = np.linalg.norm(P[:, 5 - m][:, None] - kpT, axis=-1).mean(-1).min(1)
    dT = np.stack([np.linalg.norm(Q[:, j][:, None] - kpT, axis=-1).mean(-1).min(1) for j in range(6)], 1) >= d0T[:, None] * (1 - EPS)
    o["novelty_end_vs_traj_agree_frac"] = float((dE == dT).mean())
    # 학습 r(칸 1개, rho 1) 과 추론 r(칸 m) 의 순위 일치 — 채굴 신호 불일치 정도
    F1 = fuse_m(P, Q, 1); r1 = ade(F1).min(1); k = max(1, int(np.ceil(dyn.sum() * .01))); t1 = set(np.argsort(-r1[dyn])[:k]); tm = set(np.argsort(-r[dyn])[:k])
    o["top1pct_overlap_r_m1_vs_r_m"] = len(t1 & tm) / k
    out[ds] = o; print(ds, json.dumps(o, ensure_ascii=False), flush=True)
json.dump(out, open("/media/user/서도현7/TB_SCI/s300/analysis_20261206/adv_ours_v1_20261206.json", "w"), ensure_ascii=False, indent=1)
