"""(12-06) inD: 새 전문가(m4seq) 대 ours_v1 전문가(r4), 둘 다 fuse_seq m=4. val·test 분해."""
import sys, json, numpy as np
sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr/ours_v1_scripts"); from msel import fuse_seq
R = "/media/user/서도현7/TB_SCI/s300/runs/tutr/"; ds = sys.argv[1]; m = int(sys.argv[2]); new = sys.argv[3]
top = lambda x: float(np.sort(x)[::-1][:max(1, int(np.ceil(len(x) * .01)))].mean())
out = {}
for sp, tp, vp in (("val", "/vanilla/val_theta0/theta0_val_traj.npz", "val_dump2/cx_lr3e4_{v}_val_traj.npz"), ("test", "/vanilla/test_dump/theta0_test_traj.npz", "test_dump/cx_lr3e4_{v}_test_traj.npz")):
    z = np.load(R + ds + tp, allow_pickle=True); P, y, dyn = z["wp"].astype(np.float64), z["gt"].astype(np.float64), z["dyn"].astype(bool)
    ade = lambda U: np.linalg.norm(U - y[:, None], axis=-1).mean(-1)
    aP = ade(P); a = aP[:, :5 - m].min(1); c = aP[:, 5 - m:5].min(1); e0 = aP[:, :5].min(1)
    for v in ("r4", new):
        Q = np.load(R + ds + f"/ours_cx_lr3e4_{v}/" + vp.format(v=v), allow_pickle=True)["wp"].astype(np.float64)
        F = fuse_seq(P, Q, m); aF = ade(F); r = aF.min(1); slot = aF[:, 5 - m:5].min(1)
        G = np.clip(e0 - slot, 0, None); L = np.clip(r - e0, 0, None)
        filled = (np.abs(F[:, 5 - m:] - P[:, 5 - m:5]).max((2, 3)) > 1e-9).sum(1)
        aQ = ade(Q); k = max(1, int(np.ceil(dyn.sum() * .01))); tail = np.argsort(-e0[dyn])[:k]
        o = {"r": r[dyn].mean(), "Top1%": top(r[dyn]), "G": G[dyn].mean(), "L": L[dyn].mean(), "L>0%": (L[dyn] > 1e-9).mean() * 100, "G>0%": (G[dyn] > 1e-9).mean() * 100,
             "filled_mean": filled[dyn].mean(), "expert_alone_minADE5": aQ[:, :5].min(1)[dyn].mean(), "expert_top1_ADE": aQ[:, 0][dyn].mean(),
             "r_on_theta0_tail1%": r[dyn][tail].mean(), "e0_on_tail": e0[dyn][tail].mean(), "slot_best_on_tail": slot[dyn][tail].mean(),
             "c<a%": (c[dyn] < a[dyn]).mean() * 100}
        out[f"{sp}/{v}"] = {kk: round(float(vv), 4) for kk, vv in o.items()}
        print(sp, f"{v:6s}", " ".join(f"{kk} {vv:.4f}" for kk, vv in out[f"{sp}/{v}"].items()), flush=True)
json.dump(out, open(f"/media/user/서도현7/TB_SCI/s300/analysis_20261206/diag_{ds}_{new}_20261206.json", "w"), indent=1)
