"""(2026-12-18) Do the stored runs reproduce the LoCE and Vanilla rows of Table 2 of the paper (draft v5)? CPU, read-only. Reads Val (to select m by Val Top1%, ties -> smaller m) and Test dumps.
Runs: TUTR = registry ours_cells; QCNet and RHP = the runs used since draft v11/v15 (RUN below). Fusion = msel.fuse_seq. usage: paper_v5_table2_check.py out.json"""
import sys, json, os, numpy as np
sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr/ours_v1_scripts")
from msel import fuse_seq
R = "/media/user/서도현7/TB_SCI/s300/runs/"; REG = json.load(open("/media/user/서도현7/TB_SCI/OURS_V1_registry.json"))["ours_cells"]["cells"]
T0 = {"tutr": ("tutr/%s/vanilla/val_theta0/theta0_val_traj.npz", "tutr/%s/vanilla/test_dump/theta0_test_traj.npz"), "qcnet": ("qcnet/%s/theta0_eval/dumps/theta0_val.npz", "qcnet/%s/test/theta0_test_traj.npz"), "rhp": ("rhp/%s/val/theta0_val_traj.npz", "rhp/%s/test/theta0_test_traj.npz")}
RUN = {"qcnet/ind_dyn": "ours_cx1r_lr3e3", "qcnet/lis_multi": "ours_cx1r_lr1e3", "qcnet/lis_ny": "ours_cx1r_lr1e3dec", "rhp/ind_dyn": "ours_cx1r_lr3e3gdar1l05", "rhp/lis_multi": "ours_cx1r", "rhp/lis_ny": "ours_cx1r"}
PAPER = {"tutr": {"ind_dyn": ((12.346, 38.010, 13.892, 2.239), (9.822, 34.505, 11.655, 1.898)), "lis_multi": ((5.002, 7.598, 6.276, 0.833), (4.160, 6.090, 5.072, 0.792)), "lis_ny": ((6.479, 26.843, 7.557, 1.372), (3.720, 4.979, 4.527, 1.002))},
         "qcnet": {"ind_dyn": ((8.361, 21.912, 10.741, 1.307), (7.465, 19.789, 9.957, 1.266)), "lis_multi": ((2.982, 1.207, 3.898, 0.457), (2.754, 0.885, 3.574, 0.456)), "lis_ny": ((3.393, 1.245, 5.130, 0.552), (2.572, 0.862, 3.366, 0.528))},
         "rhp": {"ind_dyn": ((7.393, 20.243, 9.295, 1.368), (6.904, 20.530, 9.049, 1.359)), "lis_multi": ((3.499, 2.624, 4.576, 0.647), (3.380, 2.377, 4.410, 0.636)), "lis_ny": ((3.564, 4.373, 4.678, 0.787), (3.523, 4.054, 4.642, 0.789))}}
MSEL = {"tutr": (4, 2, 4), "qcnet": (2, 3, 1), "rhp": (2, 4, 1)}
L = lambda p: np.load(p, allow_pickle=True); F = lambda a: a.astype(np.float64); K = lambda z: np.asarray(z["keys"]).astype(str)
def met(W, y, d):
    e = np.linalg.norm(W[:, :5] - y[:, None], axis=-1); a = e.mean(-1).min(1)[d]; f = e[:, :, -1].min(1)[d]; k = max(1, int(np.ceil(len(a) * .01)))
    return (float(np.sort(a)[::-1][:k].mean()), float(100 * (f > 5).mean()), float(np.percentile(a, 99.9)), float(a.mean()))
out = []; bad = 0
for bb in ("tutr", "qcnet", "rhp"):
    for j, ds in enumerate(("ind_dyn", "lis_multi", "lis_ny")):
        cell = f"{bb}/{ds}"; vp, tp = (REG[bb][ds]["val_traj"], REG[bb][ds]["test_traj"]) if bb == "tutr" else (R + f"{bb}/{ds}/val/{RUN[cell]}_val_traj.npz", R + f"{bb}/{ds}/test/{RUN[cell]}_test_traj.npz")
        zv, zt, qv, qt = L(R + T0[bb][0] % ds), L(R + T0[bb][1] % ds), L(vp), L(tp); assert (K(zv) == K(qv)).all() and (K(zt) == K(qt)).all(), cell
        Pv, yv, dv, P, y, d = F(zv["wp"]), F(zv["gt"]), zv["dyn"].astype(bool), F(zt["wp"]), F(zt["gt"]), zt["dyn"].astype(bool)
        vt = {m: met(fuse_seq(Pv, F(qv["wp"]), m), yv, dv)[0] for m in range(1, 6)}; m = min(vt, key=lambda q: (vt[q], q))
        van, ours = met(P, y, d), met(fuse_seq(P, F(qt["wp"]), m), y, d); pv, po = PAPER[bb][ds]
        okv = all(abs(round(a, 3) - b) < 5e-4 for a, b in zip(van, pv)); oko = all(abs(round(a, 3) - b) < 5e-4 for a, b in zip(ours, po)); okm = m == MSEL[bb][j]; bad += (not okv) + (not oko) + (not okm)
        out.append({"cell": cell, "test_dump": tp, "val_dump": vp, "m_val": m, "m_paper": MSEL[bb][j], "vanilla": van, "vanilla_paper": pv, "loce": ours, "loce_paper": po, "vanilla_match": okv, "loce_match": oko, "m_match": okm,
                    "registry_test": REG[bb][ds]["test"], "registry_m": REG[bb][ds]["m"], "registry_run": REG[bb][ds]["run_dir"], "registry_is_paper_run": os.path.basename(REG[bb][ds]["test_traj"]) == os.path.basename(tp) and REG[bb][ds]["m"] == m})
        print("%-16s m %d (paper %d) %s | Vanilla %s %s | LoCE %s %s | paper LoCE %s | registry entry = paper run: %s" % (cell, m, MSEL[bb][j], "OK" if okm else "DIFF", " ".join("%.3f" % v for v in van), "OK" if okv else "DIFF", " ".join("%.3f" % v for v in ours), "OK" if oko else "DIFF", po, out[-1]["registry_is_paper_run"]), flush=True)
print("mismatches", bad); json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
