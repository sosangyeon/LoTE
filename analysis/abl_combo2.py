"""(2026-12-10) Contribution-wise ablation on the stored candidate dumps (TUTR, test split). No training.
Rows per dataset: frozen predictor / expert alone / expert + fusion, for the plain expert (ours_expert_1r100: minADE-driven, 1 round x 100 epochs, same learning rate as the registered cell; 2026-12-11)
and the r-driven expert (registered ours cell), each without and with the set-preserving reordering.
usage: abl_combo.py out.json"""
import sys, os, json, glob, numpy as np
S = "/media/user/서도현7/TB_SCI/s300/tutr/ours_v1_scripts"; sys.path.insert(0, "/media/user/서도현7/TB_SCI"); sys.path.insert(0, S)
from collision_rate import corners, overlap
from msel import fuse_seq
R = "/media/user/서도현7/TB_SCI/s300/runs/tutr/"
REG = json.load(open("/media/user/서도현7/TB_SCI/OURS_V1_registry.json"))["ours_cells"]["cells"]["tutr"]
top = lambda x: float(np.sort(x)[::-1][:max(1, int(np.ceil(len(x) * .01)))].mean())
def boxes(xy):
    h = np.arctan2(np.gradient(xy[..., 1], axis=-1), np.gradient(xy[..., 0], axis=-1)); return corners(xy[..., 0], xy[..., 1], h), h
hit = lambda ca, ha, cb, hb: bool(overlap(ca, cb, ha, hb).any())
def one(pat):
    f = sorted(glob.glob(pat)); assert len(f) == 1, (pat, f); return f[0]
def load(p, keys=None):
    z = np.load(p, allow_pickle=True)
    if keys is not None: assert (np.asarray(z["keys"]).astype(str) == keys).all(), p
    return z
out = {}
for ds, cell in REG.items():
    z0 = load(R + ds + "/vanilla/test_dump/theta0_test_traj.npz"); keys = np.asarray(z0["keys"]).astype(str); dyn = z0["dyn"].astype(bool)
    P = z0["wp"].astype(np.float64); y = z0["gt"].astype(np.float64); N = len(y); ar = np.arange(N)
    v0 = load(R + ds + "/vanilla/val_theta0/theta0_val_traj.npz"); vk = np.asarray(v0["keys"]).astype(str); Pv = v0["wp"].astype(np.float64); yv = v0["gt"].astype(np.float64); dv = v0["dyn"].astype(bool)
    ade = lambda u, g=y: np.linalg.norm(u - g[:, None], axis=-1).mean(-1)
    def pick_m(Qv):                                                           # m from 1..5 by val minADE5 of the fused set (same rule as the paper)
        r = {m: float(ade(fuse_seq(Pv, Qv, m), yv).min(1)[dv].mean()) for m in range(1, 6)}; return min(r, key=lambda m: (r[m], m)), r
    Qr = load(cell["test_traj"], keys)["wp"].astype(np.float64); Qrv = load(cell["val_traj"], vk)["wp"].astype(np.float64)
    pe_t = one(R + ds + "/ours_expert_1r100/test_dump/ex1r_test_traj.npz"); pe_v = one(R + ds + "/ours_expert_1r100/val_dump2/ex1r_val_traj.npz")
    Qp = load(pe_t, keys)["wp"].astype(np.float64); Qpv = load(pe_v, vk)["wp"].astype(np.float64)
    m_r, val_r = pick_m(Qrv); m_p, val_p = pick_m(Qpv)
    sets = {"1 frozen predictor": P[:, :5],
            "2 plain expert alone": Qp[:, :5], f"3 plain expert + fusion (m={m_p})": fuse_seq(P, Qp, m_p),
            "4 r-driven expert alone": Qr[:, :5], f"5 r-driven expert + fusion (m={m_r})": fuse_seq(P, Qr, m_r)}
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
        cb, hb = boxes(F); cur = np.zeros(N, int)
        for idx in groups:
            if len(idx) < 2: continue
            for i in idx:
                free = lambda k: not any(hit(cb[i, k], hb[i, k], cb[j, cur[j]], hb[j, cur[j]]) for j in idx if j != i and (i, j) not in gg)
                if free(0): continue
                for k in range(1, F.shape[1]):
                    if free(k): cur[i] = k; break
        return F[ar, cur]
    res = {}
    for n, F in sets.items():
        e = ade(F).min(1)[dyn]; b1, b2 = col(F[:, 0]); a1, a2 = col(reorder(F))
        res[n] = {"minADE5": float(e.mean()), "Top1%": top(e), "ColI": b1, "ColII": b2, "ColI_reorder": a1, "ColII_reorder": a2}
        print(ds, f"{n:38s} minADE5 {res[n]['minADE5']:.3f} Top1% {res[n]['Top1%']:.3f} | Col-I {b1} Col-II {b2} | +reorder Col-I {a1} Col-II {a2}", flush=True)
    out[ds] = {"N": N, "n_dyn": int(dyn.sum()), "ours_arm": cell["arm"], "m_registered": cell["m"], "m_val_r": m_r, "m_val_plain": m_p, "val_minADE5_by_m_r": val_r, "val_minADE5_by_m_plain": val_p,
               "plain_expert_test": pe_t, "r_expert_test": cell["test_traj"], "rows": res}
json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
