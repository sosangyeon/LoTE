"""(2026-12-14) QCNet inD: the eight component rows of abl_fr_ind.json with four metrics (minADE5, Top1%, VaR99.9, FPR5), all from the candidate dumps.
m of every fused row is the one stored in abl_fr_ind.json (picked on Val). minADE5 / Top1% must equal abl_fr_ind.json. Metric formulas = amend_compose.met (Tables 2-4).
usage: abl_fr4.py out.json"""
import sys, json, numpy as np
sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr/ours_v1_scripts")
from msel import fuse_seq
A = "/media/user/서도현7/TB_SCI/s300/analysis_ablation_20261210/"; T = "/media/user/서도현7/TB_SCI/s300/runs/qcnet/ind_dyn/test/"
REF = json.load(open(A + "abl_fr_ind.json"))["qcnet"]
L = lambda p: np.load(p, allow_pickle=True); K = lambda z: np.asarray(z["keys"]).astype(str)
top = lambda x: float(np.sort(x)[::-1][:max(1, int(np.ceil(len(x) * .01)))].mean())
def met(wp, y, d):
    e = np.linalg.norm(wp[:, :5] - y[:, None], axis=-1); a = e.mean(-1).min(1)[d]; f = e[..., -1].min(1)[d]
    return {"n_dyn": int(d.sum()), "minADE5": float(a.mean()), "Top1%": top(a), "VaR99.9": float(np.percentile(a, 99.9)), "FPR5": float((f > 5).mean() * 100)}
z = L(T + "theta0_test_traj.npz"); keys = K(z); d = z["dyn"].astype(bool); P = z["wp"].astype(np.float64); y = z["gt"].astype(np.float64)
EX = {(1, 0): "ours_ex1r_lr3e3", (1, 1): "ours_cx1r_lr3e3", (0, 0): "ours_ex1r_lr3e3fr", (0, 1): "ours_cx1r_lr3e3fr"}      # (C1, C2) -> expert dump
NAME = {(0, 0, 0): "none(full-rank plain)", (0, 1, 0): "C2", (0, 0, 1): "C3", (0, 1, 1): "C2+C3", (1, 0, 0): "C1", (1, 1, 0): "C1+C2", (1, 0, 1): "C1+C3", (1, 1, 1): "C1+C2+C3"}
out = {"theta0": {"C1": 0, "C2": 0, "C3": 0, **met(P, y, d)}}
for (c1, c2), n in EX.items():
    q = L(T + n + "_test_traj.npz"); assert (K(q) == keys).all(), n; Q = q["wp"].astype(np.float64)
    out[NAME[(c1, c2, 0)]] = {"C1": c1, "C2": c2, "C3": 0, "dump": n, **met(Q, y, d)}
    m = REF[NAME[(c1, c2, 1)]]["m"]
    out[NAME[(c1, c2, 1)]] = {"C1": c1, "C2": c2, "C3": 1, "m": m, "dump": n, **met(fuse_seq(P, Q, m), y, d)}
for k, v in out.items():
    for mm in ("minADE5", "Top1%"): assert abs(v[mm] - REF[k][mm]) < 1e-6, (k, mm, v[mm], REF[k][mm])
    print(f"{k:22s} C1 {v['C1']} C2 {v['C2']} C3 {v['C3']} m {v.get('m', '-')}  minADE5 {v['minADE5']:.3f}  Top1% {v['Top1%']:.3f}  VaR99.9 {v['VaR99.9']:.3f}  FPR5 {v['FPR5']:.3f}")
json.dump({"qcnet": out}, open(sys.argv[1], "w"), indent=1)
