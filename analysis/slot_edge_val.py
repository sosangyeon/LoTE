"""(2026-12-18) How often do the two edge cases of the fusion rule occur on real data? Val split only, CPU, read-only.
(1) threshold tau_i = 0 for a slot (a displaced candidate of theta0 whose endpoint coincides with the current set),
(2) the first slot stays empty while a later slot is filled, and the share of these among the samples with g = 1 (the score target then points at expert candidate 0).
Runs = Ours_run of abl_cost_params.json. m = 1..4 and the m selected by Val Top1% (ties -> smaller m). usage: slot_edge_val.py out.json"""
import sys, json, os, numpy as np
sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr/ours_v1_scripts")
from msel import fuse_seq, EPS
R = "/media/user/서도현7/TB_SCI/s300/runs/"; G = json.load(open("/media/user/서도현7/TB_SCI/OURS_V1_registry.json")); REG = G["ours_cells"]["cells"]
T0 = {"tutr": "tutr/%s/vanilla/val_theta0/theta0_val_traj.npz", "qcnet": "qcnet/%s/theta0_eval/dumps/theta0_val.npz", "rhp": "rhp/%s/val/theta0_val_traj.npz"}
RUN = {"qcnet/ind_dyn": "ours_cx1r_lr3e3", "qcnet/lis_multi": "ours_cx1r_lr1e3", "qcnet/lis_ny": "ours_cx1r_lr1e3dec", "rhp/ind_dyn": "ours_cx1r_lr3e3gdar1l05", "rhp/lis_multi": "ours_cx1r", "rhp/lis_ny": "ours_cx1r"}
L = lambda p: np.load(p, allow_pickle=True); F = lambda a: a.astype(np.float64)
top = lambda x, q=.01: float(np.sort(x)[::-1][:max(1, int(np.ceil(len(x) * q)))].mean())
def seq(P, Q, y, m):
    N = len(P); ar = np.arange(N); S = [P[:, k] for k in range(5 - m)]; used = np.zeros((N, Q.shape[1]), bool); sel = []; th_all = []; ok0 = None
    for i in range(m):
        E = np.stack([x[:, -1] for x in S], 1); pi = P[:, 5 - m + i]; th = np.linalg.norm(pi[:, -1][:, None] - E, axis=-1).min(1)
        dq = np.stack([np.linalg.norm(Q[:, j, -1][:, None] - E, axis=-1).min(1) for j in range(Q.shape[1])], 1)
        ok = (dq >= th[:, None] * (1 - EPS)) & ~used; has = ok.any(1); j = ok.argmax(1)
        if i == 0: ok0 = ok; D = np.linalg.norm(y[:, -1][:, None] - E, axis=-1).min(1); U = D >= th
        used[ar[has], j[has]] = True; S.append(np.where(has[:, None, None], Q[ar, j], pi)); sel.append(np.where(has, j, -1)); th_all.append(th)
    return np.stack(S, 1), np.stack(sel, 1), np.stack(th_all, 1), U
out = []
for bb in ("tutr", "qcnet", "rhp"):
    for ds in ("ind_dyn", "lis_multi", "lis_ny"):
        cell = f"{bb}/{ds}"; vp = REG[bb][ds]["val_traj"] if bb == "tutr" else R + f"{bb}/{ds}/val/{RUN[cell]}_val_traj.npz"
        if not os.path.exists(vp): print("SKIP", cell, vp); continue
        z, q = L(R + T0[bb] % ds), L(vp); assert (np.asarray(z["keys"]).astype(str) == np.asarray(q["keys"]).astype(str)).all(), cell
        P, Q, y, d = F(z["wp"]), F(q["wp"]), F(z["gt"]), z["dyn"].astype(bool); ade = lambda w: np.linalg.norm(w[:, :5] - y[:, None], axis=-1).mean(-1)
        vt = {m: top(ade(fuse_seq(P, Q, m)).min(1)[d]) for m in range(1, 6)}; msel = min(vt, key=lambda j: (vt[j], j)); res = {"cell": cell, "val_dump": os.path.basename(vp), "n": int(d.sum()), "n_expert_candidates": int(Q.shape[1]), "m_selected_val_top1": msel, "by_m": {}}
        for m in range(1, 5):
            Fs, sel, th, U = seq(P, Q, y, m); assert np.array_equal(Fs, fuse_seq(P, Q, m)), (cell, m)
            sel, th, U = sel[d], th[d], U[d]; has = (sel >= 0).any(1); g = U & has; fe = (sel[:, 0] < 0) & has
            res["by_m"][m] = {"tau_zero_any_slot_%": float(100 * (th == 0).any(1).mean()), "tau_below_1mm_any_slot_%": float(100 * (th < 1e-3).any(1).mean()), "tau_below_1cm_any_slot_%": float(100 * (th < 1e-2).any(1).mean()), "tau_min_m": float(th.min()),
                              "any_slot_filled_%": float(100 * has.mean()), "slots_filled_mean": float((sel >= 0).sum(1).mean()), "first_empty_later_filled_%": float(100 * fe.mean()),
                              "g1_%": float(100 * g.mean()), "g1_and_first_empty_%": float(100 * (g & fe).mean()), "share_of_g1_with_first_empty_%": float(100 * (g & fe).sum() / max(int(g.sum()), 1)), "n_g1_and_first_empty": int((g & fe).sum())}
        out.append(res); print(f"\n## {cell}  {os.path.basename(vp)}  n {int(d.sum())}  expert candidates {Q.shape[1]}  m selected on Val {msel}")
        for m in range(1, 5):
            v = res["by_m"][m]; print("   m%d%s tau=0 %.3f%%  tau<1mm %.3f%%  tau<1cm %.3f%%  (min tau %.4f m) | filled any %.1f%% mean %.2f | first empty, later filled %.2f%% | g=1 %.1f%% | g=1 and first empty %.2f%% (n %d, %.1f%% of g=1)" % (m, "*" if m == msel else " ", v["tau_zero_any_slot_%"], v["tau_below_1mm_any_slot_%"], v["tau_below_1cm_any_slot_%"], v["tau_min_m"], v["any_slot_filled_%"], v["slots_filled_mean"], v["first_empty_later_filled_%"], v["g1_%"], v["g1_and_first_empty_%"], v["n_g1_and_first_empty"], v["share_of_g1_with_first_empty_%"]), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
