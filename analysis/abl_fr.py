"""(2026-12-14) Factorial ablation on inD: low-rank (C1) x r-driven training (C2) x fusion (C3).
C1 off = full-rank update (rank 128 >= every layer's smaller dimension, same layers, same scale 0.5, same learning rate); the predictor stays frozen in every arm.
Low-rank arms are read from abl_c2_all.json (same formulas). m is picked on Val by minADE5 of the fused set (1..5), as in the paper. Test: dynamic samples, K = 5.
usage: abl_fr.py out.json [backbone ...]"""
import sys, os, json, numpy as np
sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr/ours_v1_scripts")
from msel import fuse_seq
R = "/media/user/서도현7/TB_SCI/s300/runs/"; A = "/media/user/서도현7/TB_SCI/s300/analysis_ablation_20261210/"; DS = "ind_dyn"
C2 = json.load(open(A + "abl_c2_all.json"))
def paths(bb):
    if bb == "tutr": b = R + f"tutr/{DS}/"; return b + "vanilla/val_theta0/theta0_val_traj.npz", b + "vanilla/test_dump/theta0_test_traj.npz", {"plain": (b + "ours_expert_1r100_fr128/val_dump2/ex1rfr_val_traj.npz", b + "ours_expert_1r100_fr128/test_dump/ex1rfr_test_traj.npz"), "r-driven": (b + "ours_cx_ablfr128_m4/val_dump2/cx_ablfr128_m4_val_traj.npz", b + "ours_cx_ablfr128_m4/test_dump/cx_ablfr128_m4_test_traj.npz")}
    if bb == "qcnet": b = R + f"qcnet/{DS}/"; return b + "theta0_eval/dumps/theta0_val.npz", b + "test/theta0_test_traj.npz", {"plain": (b + "val/ours_ex1r_lr3e3fr_val_traj.npz", b + "test/ours_ex1r_lr3e3fr_test_traj.npz"), "r-driven": (b + "val/ours_cx1r_lr3e3fr_val_traj.npz", b + "test/ours_cx1r_lr3e3fr_test_traj.npz")}
    b = R + f"rhp/{DS}/"; return b + "val/theta0_val_traj.npz", b + "test/theta0_test_traj.npz", {"plain": (b + "val/ex1rlr3e3gdafr_val_traj.npz", b + "test/ex1rlr3e3gdafr_test_traj.npz"), "r-driven": (b + "val/cx1rlr3e3gdafr_val_traj.npz", b + "test/cx1rlr3e3gdafr_test_traj.npz")}
top = lambda x: float(np.sort(x)[::-1][:max(1, int(np.ceil(len(x) * .01)))].mean())
L = lambda p: np.load(p, allow_pickle=True); K = lambda z: np.asarray(z["keys"]).astype(str)
ade = lambda u, g: np.linalg.norm(u - g[:, None], axis=-1).mean(-1)
def met(r): return {"minADE5": float(r.mean()), "Top1%": top(r)}
out = {}
for bb in (sys.argv[2:] or ["tutr", "qcnet", "rhp"]):
    t0v, t0t, ex = paths(bb); zv, zt = L(t0v), L(t0t); keys = K(zt); dyn = zt["dyn"].astype(bool); P = zt["wp"].astype(np.float64); y = zt["gt"].astype(np.float64)
    Pv, yv, dv = zv["wp"].astype(np.float64), zv["gt"].astype(np.float64), zv["dyn"].astype(bool)
    e0 = ade(P[:, :5], y).min(1)[dyn]; lo = C2[f"{bb}/{DS}"]; f0 = met(e0); assert abs(f0["minADE5"] - lo["frozen"]["minADE5"]) < 1e-9, (bb, f0, lo["frozen"])
    pk = lambda d: {"minADE5": d["minADE5"], "Top1%": d["Top1%"]}
    rows = {"theta0": {"C1": 0, "C2": 0, "C3": 0, **f0},
            "C1": {"C1": 1, "C2": 0, "C3": 0, **pk(lo["plain"]["alone"])}, "C1+C3": {"C1": 1, "C2": 0, "C3": 1, "m": lo["plain"]["m"], **pk(lo["plain"])},
            "C1+C2": {"C1": 1, "C2": 1, "C3": 0, **pk(lo["r-driven"]["alone"])}, "C1+C2+C3": {"C1": 1, "C2": 1, "C3": 1, "m": lo["r-driven"]["m"], **pk(lo["r-driven"])}}
    for n, (av, at) in ex.items():
        if not (os.path.isfile(av) and os.path.isfile(at)): print(bb, n, "MISSING", av, at, flush=True); continue
        qv, qt = L(av), L(at); assert (K(qv) == K(zv)).all() and (K(qt) == keys).all(), (bb, n)
        Qv, Q = qv["wp"].astype(np.float64), qt["wp"].astype(np.float64)
        vm = {m: float(ade(fuse_seq(Pv, Qv, m), yv).min(1)[dv].mean()) for m in range(1, 6)}; ms = min(vm, key=lambda k: (vm[k], k))
        c2 = int(n == "r-driven"); nm = "C2" if c2 else "none(full-rank plain)"
        rows[nm] = {"C1": 0, "C2": c2, "C3": 0, **met(ade(Q[:, :5], y).min(1)[dyn])}
        rows["C2+C3" if c2 else "C3"] = {"C1": 0, "C2": c2, "C3": 1, "m": ms, "val_by_m": vm, **met(ade(fuse_seq(P, Q, ms), y).min(1)[dyn])}
    out[bb] = rows
    for k, v in rows.items(): print(f"{bb:6s} {k:22s} LoRA {v['C1']} r {v['C2']} fuse {v['C3']} m {v.get('m', '-')}  minADE5 {v['minADE5']:.3f}  Top1% {v['Top1%']:.3f}", flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
