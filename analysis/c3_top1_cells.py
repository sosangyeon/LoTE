"""(2026-12-17) Does C3 raise Top1%? Full method (C1 C2 C3) against the plain expert with fusion (C1 C2 -) in every cell. CPU, read-only.
m by Val Top1% for each run (ties -> smaller m), fusion fuse_seq. usage: c3_top1_cells.py out.json"""
import sys, json, os, numpy as np
sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr/ours_v1_scripts")
from msel import fuse_seq
R = "/media/user/서도현7/TB_SCI/s300/runs/"; G = json.load(open("/media/user/서도현7/TB_SCI/OURS_V1_registry.json")); REG = G["ours_cells"]["cells"]; AR = G["ablation_runs"]["runs"]
T0 = {"tutr": ("tutr/%s/vanilla/val_theta0/theta0_val_traj.npz", "tutr/%s/vanilla/test_dump/theta0_test_traj.npz"),
      "qcnet": ("qcnet/%s/theta0_eval/dumps/theta0_val.npz", "qcnet/%s/test/theta0_test_traj.npz"), "rhp": ("rhp/%s/val/theta0_val_traj.npz", "rhp/%s/test/theta0_test_traj.npz")}
L = lambda p: np.load(p, allow_pickle=True); F = lambda a: a.astype(np.float64); K = lambda z: np.asarray(z["keys"]).astype(str)
pq = lambda bb, ds, n: (R + f"{bb}/{ds}/val/{n}_val_traj.npz", R + f"{bb}/{ds}/test/{n}_test_traj.npz"); reg = lambda bb, ds: (REG[bb][ds]["val_traj"], REG[bb][ds]["test_traj"]); ar = lambda k: (AR[k]["val_traj"], AR[k]["test_traj"])
PAIRS = []
for bb in ("tutr", "qcnet", "rhp"):
    for ds in ("ind_dyn", "lis_multi", "lis_ny"): PAIRS.append((f"{bb}/{ds}", "registry pair", reg(bb, ds), ar(f"{bb}/{ds}/plain_1r")))
PAIRS += [("qcnet/lis_multi", "paper v15 Ours (lr 1e-3) vs plain lr 3e-3", pq("qcnet", "lis_multi", "ours_cx1r_lr1e3"), ar("qcnet/lis_multi/plain_1r")),
          ("qcnet/lis_multi", "lr 1e-3 pair", pq("qcnet", "lis_multi", "ours_cx1r_lr1e3"), pq("qcnet", "lis_multi", "ours_ex1r_lr1e3")),
          ("qcnet/lis_ny", "lr 3e-3 pair (2026-12-17 runs)", pq("qcnet", "lis_ny", "ours_cx1r_lr3e3dec"), pq("qcnet", "lis_ny", "ours_ex1r_lr3e3dec")),
          ("rhp/ind_dyn", "paper v15 Ours (lr3e3gdar1l05) vs plain lr3e3gda", pq("rhp", "ind_dyn", "ours_cx1r_lr3e3gdar1l05"), ar("rhp/ind_dyn/plain_1r")),
          ("qcnet/ind_dyn", "lr 3e-4 pair", pq("qcnet", "ind_dyn", "ours_cx1r_lr3e4"), pq("qcnet", "ind_dyn", "ours_ex1r_lr3e4"))]
ade = lambda wp, y: np.linalg.norm(wp[:, :5] - y[:, None], axis=-1).mean(-1)
top = lambda x, q=.01: float(np.sort(x)[::-1][:max(1, int(np.ceil(len(x) * q)))].mean())
out = []; cache = {}
for cell, lab, O, Pl in PAIRS:
    if not all(os.path.exists(p) for p in O + Pl): print("SKIP (missing dump)", cell, lab, [os.path.basename(p) for p in O + Pl if not os.path.exists(p)]); continue
    bb, ds = cell.split("/")
    if cell not in cache: cache[cell] = (L(R + T0[bb][0] % ds), L(R + T0[bb][1] % ds))
    zv, zt = cache[cell]; Pv, yv, dv, P, y, d = F(zv["wp"]), F(zv["gt"]), zv["dyn"].astype(bool), F(zt["wp"]), F(zt["gt"]), zt["dyn"].astype(bool); e0 = ade(P, y).min(1)[d]; n = len(e0); k = int(np.ceil(n * .01))
    res = {"cell": cell, "pair": lab, "ours_dump": os.path.basename(O[1]), "plain_dump": os.path.basename(Pl[1]), "n": n, "theta0_top1": top(e0)}; rr = {}
    for nm, (vp, tp) in (("ours", O), ("plain", Pl)):
        qv, qt = L(vp), L(tp); assert (K(qv) == K(zv)).all() and (K(qt) == K(zt)).all(), (cell, nm); Qv, Q = F(qv["wp"]), F(qt["wp"])
        vt = {m: top(ade(fuse_seq(Pv, Qv, m), yv).min(1)[dv]) for m in range(1, 6)}; m = min(vt, key=lambda j: (vt[j], j)); r = ade(fuse_seq(P, Q, m), y).min(1)[d]; rr[nm] = r
        o = np.argsort(e0); hard, easy, tail = o[int(n * .9):], o[:int(n * .9)], o[n - k:]; g, h = np.maximum(e0 - r, 0), np.maximum(r - e0, 0)
        res[nm] = {"m": m, "val_top1": vt[m], "top1": top(r), "minADE5": float(r.mean()), "fixed_tail": float(r[tail].mean()), "worse_%": float(100 * (r > e0 + 1e-9).mean()),
                   "gain_hard10": float(g[hard].mean()), "harm_hard10": float(h[hard].mean()), "gain_easy90": float(g[easy].mean()), "harm_easy90": float(h[easy].mean())}
    rng = np.random.default_rng(0); D = np.array([top(rr["ours"][j]) - top(rr["plain"][j]) for j in (rng.integers(0, n, n) for _ in range(2000))])
    res["top1_diff"] = res["ours"]["top1"] - res["plain"]["top1"]; res["boot95"] = [float(np.percentile(D, 2.5)), float(np.percentile(D, 97.5))]; out.append(res); a, b = res["ours"], res["plain"]
    print(f"\n## {cell} [{lab}] n {n}  ours {res['ours_dump']}  plain {res['plain_dump']}")
    for nm, v in (("C1 C2 C3", a), ("C1 C2 - ", b)): print("   %s m%d  Top1%% %.3f  minADE5 %.3f  fixed tail %.3f  worse %.1f%% | hardest 10%%: G %.3f H %.3f | easiest 90%%: G %.3f H %.3f | Val Top1%% %.3f" % (nm, v["m"], v["top1"], v["minADE5"], v["fixed_tail"], v["worse_%"], v["gain_hard10"], v["harm_hard10"], v["gain_easy90"], v["harm_easy90"], v["val_top1"]))
    print("   Top1%% diff (with C3 - without) %+.3f  95%% [%+.3f, %+.3f]" % (res["top1_diff"], *res["boot95"]), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
