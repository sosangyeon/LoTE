"""(2026-12-11) Slot number m sensitivity of the registered r-driven expert (TUTR). Val and Test, fuse_seq, m = 0 (frozen predictor) .. 5. usage: abl_m.py out.json"""
import sys, json, numpy as np
sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr/ours_v1_scripts")
from msel import fuse_seq
R = "/media/user/서도현7/TB_SCI/s300/runs/tutr/"
REG = json.load(open("/media/user/서도현7/TB_SCI/OURS_V1_registry.json"))["ours_cells"]["cells"]["tutr"]
top = lambda x: float(np.sort(x)[::-1][:max(1, int(np.ceil(len(x) * .01)))].mean())
out = {}
for ds, cell in REG.items():
    res = {}
    for sp, p0, pq in (("val", R + ds + "/vanilla/val_theta0/theta0_val_traj.npz", cell["val_traj"]), ("test", R + ds + "/vanilla/test_dump/theta0_test_traj.npz", cell["test_traj"])):
        z0 = np.load(p0, allow_pickle=True); zq = np.load(pq, allow_pickle=True); assert (np.asarray(z0["keys"]).astype(str) == np.asarray(zq["keys"]).astype(str)).all()
        P = z0["wp"].astype(np.float64); Q = zq["wp"].astype(np.float64); y = z0["gt"].astype(np.float64); dyn = z0["dyn"].astype(bool)
        ade = lambda u: np.linalg.norm(u - y[:, None], axis=-1).mean(-1)
        e0 = ade(P[:, :5]).min(1)[dyn]
        for m in range(0, 6):
            e = e0 if m == 0 else ade(fuse_seq(P, Q, m)).min(1)[dyn]
            res[f"{sp}_m{m}"] = {"minADE5": float(e.mean()), "Top1%": top(e), "G": float(np.maximum(e0 - e, 0).mean()), "H": float(np.maximum(e - e0, 0).mean()), "harm_frac": float((e > e0 + 1e-12).mean())}
            print(ds, sp, m, {k: round(v, 4) for k, v in res[f"{sp}_m{m}"].items()}, flush=True)
    out[ds] = {"m_registered": cell["m"], "arm": cell["arm"], "rows": res}
json.dump(out, open(sys.argv[1], "w"), indent=1)
