"""(2026-12-11) slot number m sensitivity for the nine registered cells: Val minADE5 by m (selection), Test minADE5 / Top1% / harm mean by m (m = 0..5)"""
import sys, json, numpy as np
sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr/ours_v1_scripts")
from msel import fuse_seq
R = "/media/user/서도현7/TB_SCI/s300/runs/"
REG = json.load(open("/media/user/서도현7/TB_SCI/OURS_V1_registry.json"))["ours_cells"]["cells"]
T0 = {"tutr": ("tutr/{}/vanilla/val_theta0/theta0_val_traj.npz", "tutr/{}/vanilla/test_dump/theta0_test_traj.npz"), "qcnet": ("qcnet/{}/theta0_eval/dumps/theta0_val.npz", "qcnet/{}/test/theta0_test_traj.npz"), "rhp": ("rhp/{}/val/theta0_val_traj.npz", "rhp/{}/test/theta0_test_traj.npz")}
L = lambda p: np.load(p, allow_pickle=True); ade = lambda u, g: np.linalg.norm(u - g[:, None], axis=-1).mean(-1)
top = lambda x: float(np.sort(x)[::-1][:max(1, int(np.ceil(len(x) * .01)))].mean()); out = {}
def load(a, b):
    z, q = L(a), L(b); assert (np.asarray(z["keys"]).astype(str) == np.asarray(q["keys"]).astype(str)).all(); d = z["dyn"].astype(bool)
    return z["wp"].astype(np.float64)[d], q["wp"].astype(np.float64)[d], z["gt"].astype(np.float64)[d]
for bb in ("tutr", "qcnet", "rhp"):
    for ds, c in REG[bb].items():
        Pv, Qv, yv = load(R + T0[bb][0].format(ds), c["val_traj"]); P, Q, y = load(R + T0[bb][1].format(ds), c["test_traj"]); e0 = ade(P[:, :5], y).min(1)
        val = {m: float(ade(fuse_seq(Pv, Qv, m), yv).min(1).mean()) for m in range(6)}; ms = min(range(1, 6), key=lambda m: (val[m], m)); te = {}
        for m in range(6):
            r = ade(fuse_seq(P, Q, m), y).min(1); te[m] = {"minADE5": float(r.mean()), "Top1%": top(r), "H_mean": float(np.maximum(r - e0, 0).mean()), "gain_mean": float(np.maximum(e0 - r, 0).mean())}
        ba, bt = min(range(1, 6), key=lambda m: te[m]["minADE5"]), min(range(1, 6), key=lambda m: te[m]["Top1%"])
        out[f"{bb}/{ds}"] = {"m_val": ms, "m_registry": int(c["m"]), "m_best_test_minADE5": ba, "m_best_test_Top1%": bt, "val_minADE5": val, "test": te}
        print(f"{bb:5s} {ds:9s} val-m={ms} reg-m={c['m']} test-best(ADE)={ba} test-best(Top1)={bt} | " + " ".join(f"m{m}:{te[m]['minADE5']:.3f}/{te[m]['Top1%']:.3f}/H{te[m]['H_mean']:.3f}" for m in range(6)), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
