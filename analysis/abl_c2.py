"""(2026-12-11) Contribution 2 check on all backbones: plain expert (1 round x 100 epochs, same lr / LoRA parts) vs r-driven expert (registered cell),
both fused with the frozen predictor (fuse_seq), m picked on Val by minADE5. Test: minADE5, Top1%, harm H = (r - e0)+, harm fraction, net gain, Col-I/II before and after reordering.
usage: abl_c2.py out.json [backbone ...]"""
import sys, os, json, numpy as np
sys.path.insert(0, "/media/user/서도현7/TB_SCI"); sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr/ours_v1_scripts")
from collision_rate import corners, overlap
from msel import fuse_seq
R = "/media/user/서도현7/TB_SCI/s300/runs/"
REG = json.load(open("/media/user/서도현7/TB_SCI/OURS_V1_registry.json"))["ours_cells"]["cells"]
QN = {"ind_dyn": "ours_ex1r_lr3e3", "lis_multi": "ours_ex1r_lr3e3", "lis_ny": "ours_ex1r_lr1e3dec"}
RN = {"ind_dyn": "ex1rlr3e3gda", "lis_multi": "ex1r", "lis_ny": "ex1r"}
def paths(bb, ds):
    if bb == "tutr": b = R + f"tutr/{ds}/"; return b + "vanilla/val_theta0/theta0_val_traj.npz", b + "vanilla/test_dump/theta0_test_traj.npz", b + "ours_expert_1r100/val_dump2/ex1r_val_traj.npz", b + "ours_expert_1r100/test_dump/ex1r_test_traj.npz"
    if bb == "qcnet": b = R + f"qcnet/{ds}/"; return b + "theta0_eval/dumps/theta0_val.npz", b + "test/theta0_test_traj.npz", b + f"val/{QN[ds]}_val_traj.npz", b + f"test/{QN[ds]}_test_traj.npz"
    b = R + f"rhp/{ds}/"; return b + "val/theta0_val_traj.npz", b + "test/theta0_test_traj.npz", b + f"val/{RN[ds]}_val_traj.npz", b + f"test/{RN[ds]}_test_traj.npz"
top = lambda x: float(np.sort(x)[::-1][:max(1, int(np.ceil(len(x) * .01)))].mean())
def boxes(xy):
    h = np.arctan2(np.gradient(xy[..., 1], axis=-1), np.gradient(xy[..., 0], axis=-1)); return corners(xy[..., 0], xy[..., 1], h), h
hit = lambda ca, ha, cb, hb: bool(overlap(ca, cb, ha, hb).any())
L = lambda p: np.load(p, allow_pickle=True)
K = lambda z: np.asarray(z["keys"]).astype(str)
out = {}
for bb in (sys.argv[2:] or ["tutr", "qcnet", "rhp"]):
    for ds, cell in REG[bb].items():
        t0v, t0t, pv, pt = paths(bb, ds)
        miss = [p for p in (t0v, t0t, pv, pt, cell["val_traj"], cell["test_traj"]) if not os.path.isfile(p)]
        if miss: print(bb, ds, "MISSING", miss, flush=True); continue
        zv, zt = L(t0v), L(t0t); keys = K(zt); dyn = zt["dyn"].astype(bool); P = zt["wp"].astype(np.float64); y = zt["gt"].astype(np.float64); N = len(y); ar = np.arange(N)
        Pv, yv, dv = zv["wp"].astype(np.float64), zv["gt"].astype(np.float64), zv["dyn"].astype(bool)
        ade = lambda u, g: np.linalg.norm(u - g[:, None], axis=-1).mean(-1)
        e0 = ade(P[:, :5], y).min(1)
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
        res = {"frozen": {"minADE5": float(e0[dyn].mean()), "Top1%": top(e0[dyn])}}
        for n, (av, at) in {"plain": (pv, pt), "r-driven": (cell["val_traj"], cell["test_traj"])}.items():
            qv, qt = L(av), L(at); assert (K(qv) == K(zv)).all() and (K(qt) == keys).all(), (bb, ds, n)
            Qv, Q = qv["wp"].astype(np.float64), qt["wp"].astype(np.float64)
            vm = {m: float(ade(fuse_seq(Pv, Qv, m), yv).min(1)[dv].mean()) for m in range(1, 6)}; ms = min(vm, key=lambda k: (vm[k], k))
            bym = {}
            for m in range(1, 6):
                r = ade(fuse_seq(P, Q, m), y).min(1)[dyn]; H = np.maximum(r - e0[dyn], 0); G = np.maximum(e0[dyn] - r, 0)
                bym[m] = {"minADE5": float(r.mean()), "Top1%": top(r), "H_mean": float(H.mean()), "harm_frac": float((H > 1e-9).mean()), "net_gain_mean": float(G.mean())}
            F = fuse_seq(P, Q, ms); b1, b2 = col(F[:, 0]); a1, a2 = col(reorder(F)); ea = ade(Q[:, :5], y).min(1)[dyn]
            res[n] = {"m": ms, "val_by_m": vm, "test_by_m": bym, "alone": {"minADE5": float(ea.mean()), "Top1%": top(ea)}, **bym[ms], "ColI": b1, "ColII": b2, "ColI_reorder": a1, "ColII_reorder": a2}
            print(bb, ds, f"{n:9s} m={ms} alone {ea.mean():.3f}/{top(ea):.3f} fused {bym[ms]['minADE5']:.3f}/{bym[ms]['Top1%']:.3f} H {bym[ms]['H_mean']:.4f} harm_frac {bym[ms]['harm_frac']:.3f} gain {bym[ms]['net_gain_mean']:.4f} Col-I {b1}->{a1} Col-II {b2}->{a2}", flush=True)
        out[f"{bb}/{ds}"] = res
json.dump(out, open(sys.argv[1], "w"), indent=1)
