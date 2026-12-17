"""(2026-12-11) rows frozen / expert alone / fused for the nine registered cells (Test, dyn): minADE5 / Top1%"""
import sys, json, numpy as np
sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr/ours_v1_scripts")
from msel import fuse_seq
R = "/media/user/서도현7/TB_SCI/s300/runs/"
REG = json.load(open("/media/user/서도현7/TB_SCI/OURS_V1_registry.json"))["ours_cells"]["cells"]
T0 = {"tutr": "tutr/{}/vanilla/test_dump/theta0_test_traj.npz", "qcnet": "qcnet/{}/test/theta0_test_traj.npz", "rhp": "rhp/{}/test/theta0_test_traj.npz"}
L = lambda p: np.load(p, allow_pickle=True); ade = lambda u, g: np.linalg.norm(u - g[:, None], axis=-1).mean(-1)
top = lambda x: float(np.sort(x)[::-1][:max(1, int(np.ceil(len(x) * .01)))].mean()); out = {}
for bb in ("tutr", "qcnet", "rhp"):
    for ds, c in REG[bb].items():
        z, q = L(R + T0[bb].format(ds)), L(c["test_traj"]); m = int(c["m"]); d = z["dyn"].astype(bool); P, Q, y = z["wp"].astype(np.float64)[d], q["wp"].astype(np.float64)[d], z["gt"].astype(np.float64)[d]
        a, b, f = ade(P[:, :5], y).min(1), ade(Q[:, :5], y).min(1), ade(fuse_seq(P, Q, m), y).min(1)
        out[f"{bb}/{ds}"] = {"m": m, "frozen": [float(a.mean()), top(a)], "alone": [float(b.mean()), top(b)], "fused": [float(f.mean()), top(f)]}
        print(f"{bb:5s} {ds:9s} m={m} frozen {a.mean():.3f}/{top(a):.3f} alone {b.mean():.3f}/{top(b):.3f} fused {f.mean():.3f}/{top(f):.3f}", flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
