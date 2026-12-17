"""(12-06) 최종 4지표 test 표: Vanilla·FEND·GAL·ours(전문가 칸 m개 융합) × {원본, +집합 보존 재정렬}. usage: final4.py out.json ds=expert_test_traj=m ..."""
import sys, os, json, numpy as np
sys.path.insert(0, "/media/user/서도현7/TB_SCI"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collision_rate import corners, overlap
from msel import fuse_m, fuse_seq
FUSE = fuse_seq if os.environ.get("FUSE_RULE", "m") == "seq" else fuse_m           # (12-06) FUSE_RULE=seq → 칸별 순차 융합
R = "/media/user/서도현7/TB_SCI/s300/runs/tutr/"
top = lambda x: float(np.sort(x)[::-1][:max(1, int(np.ceil(len(x) * .01)))].mean())
def boxes(xy):
    h = np.arctan2(np.gradient(xy[..., 1], axis=-1), np.gradient(xy[..., 0], axis=-1)); return corners(xy[..., 0], xy[..., 1], h), h
hit = lambda ca, ha, cb, hb: bool(overlap(ca, cb, ha, hb).any())
out = {}
for spec in sys.argv[2:]:
    ds, pq, m = spec.split("="); m = int(m); L = lambda p: np.load(R + ds + "/" + p, allow_pickle=True)
    z0 = L("vanilla/test_dump/theta0_test_traj.npz"); keys = np.asarray(z0["keys"]).astype(str); dyn = z0["dyn"].astype(bool); P = z0["wp"].astype(np.float64); y = z0["gt"].astype(np.float64); N = len(y); ar = np.arange(N)
    q = np.load(pq, allow_pickle=True); assert (np.asarray(q["keys"]).astype(str) == keys).all(); Q = q["wp"].astype(np.float64)
    ade = lambda u: np.linalg.norm(u - y[:, None], axis=-1).mean(-1)
    sets = {"Vanilla": P[:, :5]}
    for n, lab in (("fend", "FEND"), ("gal", "GAL")):
        p = R + ds + f"/{'fend_s2024_dmax' if n == 'fend' else n}/test_dump/{n}_test_traj.npz"
        if os.path.isfile(p): sets[lab] = np.load(p, allow_pickle=True)["wp"].astype(np.float64)[:, :5]
        elif n == "fend": sets[lab] = P[:, :5]                                # LIS-NY: FEND 최종 = θ0 (selection.json)
    sets[f"ours (m={m})"] = FUSE(P, Q, m)
    scn = np.array([k.split("|")[0] for k in keys]); uq, inv = np.unique(scn, return_inverse=True); order = np.argsort(inv, kind="stable"); bd = np.searchsorted(inv[order], np.arange(len(uq) + 1))
    groups = [order[bd[g]:bd[g + 1]] for g in range(len(uq))]; cg, hg = boxes(y); gg = set()
    for idx in groups:
        for i in idx:
            for j in idx:
                if i < j and hit(cg[i], hg[i], cg[j], hg[j]): gg.add((i, j)); gg.add((j, i))
    def col(t1):
        cp, hp = boxes(t1); c1 = np.zeros(N, bool); c2 = np.zeros(N, bool)
        for idx in groups:
            for i in idx:
                for j in idx:
                    if i == j or (i, j) in gg: continue
                    if not c1[i] and hit(cp[i], hp[i], cp[j], hp[j]): c1[i] = True
                    if not c2[i] and hit(cp[i], hp[i], cg[j], hg[j]): c2[i] = True
        return int(c1.sum()), int(c2.sum())
    def reorder(F):
        cb, hb = boxes(F); cur = np.zeros(N, int); nsw = noalt = 0
        for idx in groups:
            if len(idx) < 2: continue
            for i in idx:
                free = lambda k: not any(hit(cb[i, k], hb[i, k], cb[j, cur[j]], hb[j, cur[j]]) for j in idx if j != i and (i, j) not in gg)   # (12-06 ④) 지표 col() 과 같은 쌍 제외
                if free(0): continue
                for k in range(1, F.shape[1]):
                    if free(k): cur[i] = k; nsw += 1; break
                else: noalt += 1
        return F[ar, cur], nsw, noalt
    res = {}
    for n, F in sets.items():
        e = ade(F).min(1)[dyn]; b1, b2 = col(F[:, 0]); t1, nsw, noalt = reorder(F); a1, a2 = col(t1)
        res[n] = {"N": N, "n_dyn": int(dyn.sum()), "minADE5": float(e.mean()), "Top1%": top(e), "ColI": b1, "ColII": b2, "ADE1": float(ade(F[:, :1])[:, 0][dyn].mean()),
                  "ColI_reorder": a1, "ColII_reorder": a2, "ADE1_reorder": float(ade(t1[:, None])[:, 0][dyn].mean()), "swapped": nsw, "no_alt": noalt}
        print(ds, f"{n:12s} minADE@5 %.4f Top1%% %.3f | Col-I %d (%.2f%%) Col-II %d (%.2f%%) ADE@1 %.4f | +재정렬 Col-I %d (%.2f%%) Col-II %d (%.2f%%) ADE@1 %.4f" % (res[n]["minADE5"], res[n]["Top1%"], b1, b1 / N * 100, b2, b2 / N * 100, res[n]["ADE1"], a1, a1 / N * 100, a2, a2 / N * 100, res[n]["ADE1_reorder"]), flush=True)
    out[ds] = {"expert": pq, "m": m, "rows": res}
json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
