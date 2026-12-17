"""(2026-12-14) C2 component ablation, nine cells: registered r-driven expert (full) vs one component removed at a time.
nh = no harm term (lambda_H 0), ns = no score-target mixing (beta 0), nr = resampling by the expert's own error instead of r, ck = registered run with the checkpoint picked by Val expert minADE5 instead of Val r.
plain = expert trained without any r-driven component. Every expert is fused with the frozen predictor (fuse_seq), m picked on Val by minADE5 of the fused set (1..5).
Test: dynamic samples, K = 5; metric formulas = amend_compose.met. Missing dumps are reported and skipped.
usage: abl_c2comp.py out.json [backbone ...]"""
import sys, os, json, numpy as np
sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr/ours_v1_scripts")
from msel import fuse_seq
R = "/media/user/서도현7/TB_SCI/s300/runs/"
REG = json.load(open("/media/user/서도현7/TB_SCI/OURS_V1_registry.json"))["ours_cells"]["cells"]
QN = {"ind_dyn": "ours_ex1r_lr3e3", "lis_multi": "ours_ex1r_lr3e3", "lis_ny": "ours_ex1r_lr1e3dec"}
RN = {"ind_dyn": "ex1rlr3e3gda", "lis_multi": "ex1r", "lis_ny": "ex1r"}
def paths(bb, ds):
    if bb == "tutr":
        b = R + f"tutr/{ds}/"; arm = lambda t: (b + f"ours_cx_c2{t}/val_dump2/cx_c2{t}_val_traj.npz", b + f"ours_cx_c2{t}/test_dump/cx_c2{t}_test_traj.npz")
        return b + "vanilla/val_theta0/theta0_val_traj.npz", b + "vanilla/test_dump/theta0_test_traj.npz", (b + "ours_expert_1r100/val_dump2/ex1r_val_traj.npz", b + "ours_expert_1r100/test_dump/ex1r_test_traj.npz"), arm
    if bb == "qcnet":
        b = R + f"qcnet/{ds}/"; arm = lambda t: (b + f"val/ours_cx1r_c2{t}_val_traj.npz", b + f"test/ours_cx1r_c2{t}_test_traj.npz")
        return b + "theta0_eval/dumps/theta0_val.npz", b + "test/theta0_test_traj.npz", (b + f"val/{QN[ds]}_val_traj.npz", b + f"test/{QN[ds]}_test_traj.npz"), arm
    b = R + f"rhp/{ds}/"; arm = lambda t: (b + f"val/ours_cx1r_c2{t}_val_traj.npz", b + f"test/ours_cx1r_c2{t}_test_traj.npz")
    return b + "val/theta0_val_traj.npz", b + "test/theta0_test_traj.npz", (b + f"val/{RN[ds]}_val_traj.npz", b + f"test/{RN[ds]}_test_traj.npz"), arm
top = lambda x: float(np.sort(x)[::-1][:max(1, int(np.ceil(len(x) * .01)))].mean())
L = lambda p: np.load(p, allow_pickle=True); K = lambda z: np.asarray(z["keys"]).astype(str)
def met(wp, y, d):
    e = np.linalg.norm(wp[:, :5] - y[:, None], axis=-1); a = e.mean(-1).min(1)[d]; f = e[..., -1].min(1)[d]
    return a, {"minADE5": float(a.mean()), "Top1%": top(a), "VaR99.9": float(np.percentile(a, 99.9)), "FPR5": float((f > 5).mean() * 100)}
out = {}
for bb in (sys.argv[2:] or ["tutr", "qcnet", "rhp"]):
    for ds, cell in REG[bb].items():
        t0v, t0t, plain, arm = paths(bb, ds); zv, zt = L(t0v), L(t0t); kv, kt = K(zv), K(zt)
        P, y, d = zt["wp"].astype(np.float64), zt["gt"].astype(np.float64), zt["dyn"].astype(bool); Pv, yv, dv = zv["wp"].astype(np.float64), zv["gt"].astype(np.float64), zv["dyn"].astype(bool)
        e0, m0 = met(P, y, d); res = {"theta0": {"n_dyn": int(d.sum()), **m0}}
        rows = {"plain": plain, "full": (cell["val_traj"], cell["test_traj"]), **{t: arm(t) for t in ("nh", "ns", "nr", "ck")}}
        for n, (av, at) in rows.items():
            if not (os.path.isfile(av) and os.path.isfile(at)): print(bb, ds, n, "MISSING", flush=True); continue
            qv, qt = L(av), L(at); assert (K(qv) == kv).all() and (K(qt) == kt).all(), (bb, ds, n)
            Qv, Q = qv["wp"].astype(np.float64), qt["wp"].astype(np.float64)
            vm = {m: met(fuse_seq(Pv, Qv, m), yv, dv)[1]["minADE5"] for m in range(1, 6)}; ms = min(vm, key=lambda k: (vm[k], k))
            r, mf = met(fuse_seq(P, Q, ms), y, d); H = np.maximum(r - e0, 0)
            res[n] = {"m": ms, "val_by_m": vm, **mf, "H_mean": float(H.mean()), "harm_frac": float((H > 1e-9).mean() * 100), "alone": met(Q, y, d)[1]}
            if n == "full": assert ms == cell["m"] and abs(mf["minADE5"] - cell["test"]["minADE5"]) < 6e-5, (bb, ds, ms, cell["m"], mf["minADE5"], cell["test"]["minADE5"])
        out[f"{bb}/{ds}"] = res
        for k, v in res.items(): print(f"{bb:6s} {ds:9s} {k:6s} m {v.get('m', '-')}  minADE5 {v['minADE5']:.3f}  Top1% {v['Top1%']:.3f}  VaR99.9 {v['VaR99.9']:.3f}  FPR5 {v['FPR5']:.3f}" + (f"  harm {v['H_mean']:.4f} ({v['harm_frac']:.1f}%)  alone {v['alone']['minADE5']:.3f}" if "m" in v else ""), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
