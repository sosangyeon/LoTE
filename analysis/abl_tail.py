"""(2026-12-11) Does the expert fix the tail of the frozen predictor? Fixed tail set T = Test samples in the top 1% of e0 (frozen predictor minADE5).
On T: mean e0, mean r (fused, registered cell and m), fraction improved / harmed / unchanged, fraction whose best fused candidate is an expert candidate,
and how many of T are still in the top 1% of r. All nine registered cells. usage: abl_tail.py out.json"""
import sys, json, numpy as np
sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr/ours_v1_scripts")
from msel import fuse_seq
R = "/media/user/서도현7/TB_SCI/s300/runs/"
REG = json.load(open("/media/user/서도현7/TB_SCI/OURS_V1_registry.json"))["ours_cells"]["cells"]
T0 = {"tutr": "tutr/{}/vanilla/test_dump/theta0_test_traj.npz", "qcnet": "qcnet/{}/test/theta0_test_traj.npz", "rhp": "rhp/{}/test/theta0_test_traj.npz"}
L = lambda p: np.load(p, allow_pickle=True)
ade = lambda u, g: np.linalg.norm(u - g[:, None], axis=-1).mean(-1)
out = {}
for bb in ("tutr", "qcnet", "rhp"):
    for ds, c in REG[bb].items():
        z, q = L(R + T0[bb].format(ds)), L(c["test_traj"]); assert (np.asarray(z["keys"]).astype(str) == np.asarray(q["keys"]).astype(str)).all()
        m = int(c["m"]); dyn = z["dyn"].astype(bool); P, Q, y = z["wp"].astype(np.float64)[dyn], q["wp"].astype(np.float64)[dyn], z["gt"].astype(np.float64)[dyn]
        F = fuse_seq(P, Q, m); aP, aF = ade(P[:, :5], y), ade(F, y); e0, r = aP.min(1), aF.min(1); n = len(e0); k = max(1, int(np.ceil(n * .01)))
        T = np.argsort(-e0)[:k]; Tr = set(np.argsort(-r)[:k].tolist())
        isx = np.zeros((n, 5), bool)
        if m == 5: isx[:] = True
        else: isx[:, 5 - m:] = np.abs(F[:, 5 - m:] - P[:, 5 - m:5]).reshape(n, m, -1).max(-1) > 1e-9
        best_x = isx[np.arange(n), aF.argmin(1)]
        d = {"m": m, "n": n, "n_tail": k, "e0_tail": float(e0[T].mean()), "r_tail": float(r[T].mean()), "rel_drop_%": float(100 * (1 - r[T].mean() / e0[T].mean())),
             "improved": float((r[T] < e0[T] - 1e-9).mean()), "harmed": float((r[T] > e0[T] + 1e-9).mean()), "unchanged": float((np.abs(r[T] - e0[T]) <= 1e-9).mean()),
             "best_is_expert": float(best_x[T].mean()), "still_in_top1%_of_r": float(np.mean([t in Tr for t in T.tolist()])),
             "all_e0": float(e0.mean()), "all_r": float(r.mean()), "all_rel_drop_%": float(100 * (1 - r.mean() / e0.mean())), "expert_slots_filled_mean": float(isx.sum(1).mean())}
        out[f"{bb}/{ds}"] = d
        print(f"{bb:5s} {ds:9s} m={m} n={n} tail={k} | tail e0 {d['e0_tail']:.3f} -> r {d['r_tail']:.3f} ({d['rel_drop_%']:.1f}%) | improved {d['improved']:.2f} harmed {d['harmed']:.2f} same {d['unchanged']:.2f} | best=expert {d['best_is_expert']:.2f} | still tail {d['still_in_top1%_of_r']:.2f} | all {d['all_e0']:.3f} -> {d['all_r']:.3f} ({d['all_rel_drop_%']:.1f}%)", flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
