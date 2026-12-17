"""(2026-12-11) Do the expert candidates themselves cover the tail samples? T = Test samples in the top 1% of e0 (frozen predictor minADE5), cut = smallest e0 in T.
Expert alone (all its candidates, and its top 5): best ADE on T, fraction better than e0, fraction below cut (covered), and whether fusion (registered m) kept the expert's best candidate.
usage: abl_tail2.py out.json"""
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
        z, q = L(R + T0[bb].format(ds)), L(c["test_traj"]); m = int(c["m"]); dyn = z["dyn"].astype(bool)
        P, Q, y = z["wp"].astype(np.float64)[dyn], q["wp"].astype(np.float64)[dyn], z["gt"].astype(np.float64)[dyn]
        e0 = ade(P[:, :5], y).min(1); aQ = ade(Q, y); x6, x5 = aQ.min(1), aQ[:, :5].min(1); r = ade(fuse_seq(P, Q, m), y).min(1)
        n = len(e0); k = max(1, int(np.ceil(n * .01))); T = np.argsort(-e0)[:k]; cut = float(e0[T].min())
        better = x6[T] < e0[T] - 1e-9; cov = x6[T] < cut
        kept = np.abs(r[T] - x6[T]) <= 1e-9                                   # fused best equals the expert's best candidate
        d = {"m": m, "n_tail": k, "cut": cut, "e0_tail": float(e0[T].mean()), "expert_best_all": float(x6[T].mean()), "expert_best_top5": float(x5[T].mean()), "fused_r": float(r[T].mean()),
             "oracle_min(e0,expert)": float(np.minimum(e0[T], x6[T]).mean()), "expert_better_than_e0": float(better.mean()), "covered(<cut)": float(cov.mean()),
             "covered_and_fused_keeps_it": float((cov & (r[T] < cut)).mean()), "fused_best_is_expert_best": float(kept.mean()), "fused_covered(<cut)": float((r[T] < cut).mean())}
        out[f"{bb}/{ds}"] = d
        print(f"{bb:5s} {ds:9s} m={m} tail={k} cut={cut:.2f} | e0 {d['e0_tail']:.3f} | expert best {d['expert_best_all']:.3f} (top5 {d['expert_best_top5']:.3f}) | better {d['expert_better_than_e0']:.2f} covered {d['covered(<cut)']:.2f} | fused r {d['fused_r']:.3f} covered {d['fused_covered(<cut)']:.2f} | oracle {d['oracle_min(e0,expert)']:.3f}", flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
