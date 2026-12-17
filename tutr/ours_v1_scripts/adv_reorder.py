"""(12-06) 재정렬 적대적 검증: 차량 단위로 '원래 안 겹치던 차량이 겹치게 되는가', GT 겹침 제외 쌍 때문에 생긴 불필요 교체 수."""
import sys, os, json, numpy as np
sys.path.insert(0, "/media/user/서도현7/TB_SCI"); sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr/ours_v1_scripts")
from collision_rate import corners, overlap
from msel import fuse_m
R = "/media/user/서도현7/TB_SCI/s300/runs/tutr/"
def boxes(xy):
    h = np.arctan2(np.gradient(xy[..., 1], axis=-1), np.gradient(xy[..., 0], axis=-1)); return corners(xy[..., 0], xy[..., 1], h), h
hit = lambda ca, ha, cb, hb: bool(overlap(ca, cb, ha, hb).any())
ds, m = sys.argv[1], int(sys.argv[2])
z = np.load(R + ds + "/vanilla/test_dump/theta0_test_traj.npz", allow_pickle=True); keys = np.asarray(z["keys"]).astype(str); P = z["wp"].astype(np.float64); y = z["gt"].astype(np.float64); N = len(y); ar = np.arange(N); dyn = z["dyn"].astype(bool)
F = fuse_m(P, np.load(R + ds + "/ours_cx_lr3e4_r4/test_dump/cx_lr3e4_r4_test_traj.npz", allow_pickle=True)["wp"].astype(np.float64), m)
scn = np.array([k.split("|")[0] for k in keys]); uq, inv = np.unique(scn, return_inverse=True); order = np.argsort(inv, kind="stable"); bd = np.searchsorted(inv[order], np.arange(len(uq) + 1)); groups = [order[bd[g]:bd[g + 1]] for g in range(len(uq))]
cg, hg = boxes(y); gg = set()
for idx in groups:
    for i in idx:
        for j in idx:
            if i < j and hit(cg[i], hg[i], cg[j], hg[j]): gg.add((i, j)); gg.add((j, i))
def col1(t1):
    cp, hp = boxes(t1); c1 = np.zeros(N, bool)
    for idx in groups:
        for i in idx:
            for j in idx:
                if i != j and (i, j) not in gg and hit(cp[i], hp[i], cp[j], hp[j]): c1[i] = True; break
    return c1
cb, hb = boxes(F); cur = np.zeros(N, int); swap_gg_only = 0; nsw = 0
c_before = col1(F[:, 0])
for idx in groups:
    if len(idx) < 2: continue
    for i in idx:
        free = lambda k: not any(hit(cb[i, k], hb[i, k], cb[j, cur[j]], hb[j, cur[j]]) for j in idx if j != i and (os.environ.get("REORDER_GG","1")=="0" or (i, j) not in gg))
        if free(0): continue
        only_gg = all(((i, j) in gg) or not hit(cb[i, 0], hb[i, 0], cb[j, cur[j]], hb[j, cur[j]]) for j in idx if j != i)
        for k in range(1, F.shape[1]):
            if free(k): cur[i] = k; nsw += 1; swap_gg_only += int(only_gg); break
c_after = col1(F[ar, cur])
ade1 = lambda t: np.linalg.norm(t - y, axis=-1).mean(-1)
sw = cur > 0
o = {"ds": ds, "m": m, "ColI_before": int(c_before.sum()), "ColI_after": int(c_after.sum()), "new_colliders(before_no→after_yes)": int((~c_before & c_after).sum()),
     "swaps": int(nsw), "swaps_due_only_to_GT-excluded_pairs": int(swap_gg_only), "swapped_rank_hist": np.bincount(cur, minlength=5).tolist(),
     "ADE1_before_dyn": float(ade1(F[:, 0])[dyn].mean()), "ADE1_after_dyn": float(ade1(F[ar, cur])[dyn].mean()),
     "ADE1_change_on_swapped(mean,max)": [float((ade1(F[ar, cur]) - ade1(F[:, 0]))[sw].mean()), float((ade1(F[ar, cur]) - ade1(F[:, 0]))[sw].max())],
     "swapped_to_expert_slot_frac": float((cur[sw] >= 5 - m).mean())}
print(json.dumps(o, ensure_ascii=False), flush=True)
