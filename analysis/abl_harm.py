"""(2026-12-11) Gain / harm of the fusion (paper Eq. 5-6): plain expert (ours_expert_1r100) vs r-driven expert (registered cell). TUTR, test.
e0 = min ADE of the top-5 of theta0, r = min ADE of the fused set, H = (r - e0)+, net gain = (e0 - r)+. usage: abl_harm.py out.json"""
import sys, json, numpy as np
sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr/ours_v1_scripts")
from msel import fuse_seq
R = "/media/user/서도현7/TB_SCI/s300/runs/tutr/"
REG = json.load(open("/media/user/서도현7/TB_SCI/OURS_V1_registry.json"))["ours_cells"]["cells"]["tutr"]
MSEL = json.load(open("abl_combo2_tutr.json"))
top = lambda x: float(np.sort(x)[::-1][:max(1, int(np.ceil(len(x) * .01)))].mean())
out = {}
for ds, cell in REG.items():
    z0 = np.load(R + ds + "/vanilla/test_dump/theta0_test_traj.npz", allow_pickle=True); P, y, dyn = z0["wp"].astype(np.float64), z0["gt"].astype(np.float64), z0["dyn"].astype(bool)
    ade = lambda u: np.linalg.norm(u - y[:, None], axis=-1).mean(-1)
    eP = ade(P[:, :5]); e0 = eP.min(1); tail = e0 >= np.quantile(e0[dyn], .99)
    arms = {"plain": (R + ds + "/ours_expert_1r100/test_dump/ex1r_test_traj.npz", MSEL[ds]["m_val_plain"]), "r-driven": (cell["test_traj"], MSEL[ds]["m_val_r"])}
    res = {}
    for n, (p, msel) in arms.items():
        Q = np.load(p, allow_pickle=True)["wp"].astype(np.float64)
        for m in range(1, 6):
            r = ade(fuse_seq(P, Q, m)).min(1); a = eP[:, :5 - m].min(1) if m < 5 else np.full(len(r), np.inf); c = eP[:, 5 - m:].min(1)
            H = np.maximum(r - e0, 0); G = np.maximum(e0 - r, 0); d = dyn; hh = H[d] > 1e-9
            res[f"{n}_m{m}"] = {"selected": bool(m == msel), "minADE5": float(r[d].mean()), "Top1%": top(r[d]), "H_mean": float(H[d].mean()), "harm_frac": float(hh.mean()), "H_mean_harmed": float(H[d][hh].mean()) if hh.any() else 0.0,
                                "H_max": float(H[d].max()), "net_gain_mean": float(G[d].mean()), "gain_frac": float((G[d] > 1e-9).mean()), "at_risk_frac(c<a)": float((c < a)[d].mean()), "tail_net_gain": float(G[d & tail].mean()), "tail_H": float(H[d & tail].mean())}
            if m == msel or m == 1: print(ds, f"{n:9s} m{m}", "SEL" if m == msel else "   ", {k: round(v, 4) for k, v in res[f"{n}_m{m}"].items() if k != "selected"}, flush=True)
    out[ds] = res
json.dump(out, open(sys.argv[1], "w"), indent=1)
