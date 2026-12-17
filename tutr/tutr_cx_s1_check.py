"""S1 관문: (1) TUTR 기존 덤프로 torch 구현 = 독립 numpy 구현 (2) B=0(Q=P) 이면 r=e0, L=0 (3) 항등식 r-e0 = L-G."""
import json, sys
import numpy as np, torch
sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr")
from tutr_cx_lib import cx_terms_traj, EPS_REL
R = "/media/user/서도현7/TB_SCI/s300/runs/tutr"
def load(p):
    x = np.load(p, allow_pickle=True); wp = x["wp"].astype(np.float64); o = np.argsort(-x["score"], 1, kind="stable")
    return np.asarray(x["keys"]).astype(str), np.take_along_axis(wp, o[:, :, None, None], 1), x["gt"].astype(np.float64), x["dyn"].astype(bool)
def ref_np(P, Q, y):                                              # v2_precheck.py 와 같은 식(독립 구현, numpy float64)
    N = len(y); ade = lambda u: np.linalg.norm(u - y[:, None], axis=-1).mean(-1); aP, aQ = ade(P), ade(Q)
    a = aP[:, :4].min(1); c = aP[:, 4]; e0 = np.minimum(a, c); top4 = P[:, :4, -1]
    dn = lambda uT: np.linalg.norm(uT[:, None] - top4, axis=-1).min(1)
    d5 = dn(P[:, 4, -1]); dq = np.stack([dn(Q[:, j, -1]) for j in range(Q.shape[1])], 1); ok = dq >= d5[:, None] * (1 - EPS_REL); has = ok.any(1); s = ok.argmax(1)
    b = np.where(has, aQ[np.arange(N), s], c); r = np.minimum(a, b); return {"r": r, "e0": e0, "b": b, "G": np.clip(e0 - b, 0, None), "L": np.clip(r - e0, 0, None), "s": s, "has": has}
out = {}; worst = 0.0
for ds in ("lis_ny", "lis_multi", "ind_dyn"):
    k0, P, y, dyn = load(f"{R}/{ds}/vanilla/val_theta0/theta0_val_traj.npz"); kE, Q, yE, dE = load(f"{R}/{ds}/ours_expert/val_dump/expert_r3_best_val_traj.npz")
    assert (k0 == kE).all() and (dyn == dE).all() and np.abs(y - yE).max() < 1e-4
    P, Q, y = P[dyn], Q[dyn], y[dyn]; ref = ref_np(P, Q, y); t = cx_terms_traj(torch.tensor(P), torch.tensor(Q), torch.tensor(y)); res = {"N": len(y)}
    for k in ("r", "e0", "b", "G", "L"): res[f"maxdiff_{k}"] = float(np.abs(t[k].double().numpy() - ref[k]).max())
    res["s_equal"] = bool((t["s"].numpy() == ref["s"]).all()); res["has_equal"] = bool((t["has"].numpy() == ref["has"]).all())
    t0 = cx_terms_traj(torch.tensor(P), torch.tensor(P), torch.tensor(y)); res["B0_max_abs_r_minus_e0"] = float((t0["r"] - t0["e0"]).abs().max()); res["B0_max_L"] = float(t0["L"].max()); res["B0_s_all_4"] = bool((t0["s"][t0["has"]] == 4).all())
    res["identity_maxdiff"] = float(((t["r"] - t["e0"]) - (t["L"] - t["G"])).abs().max()); res["e0_mean"] = float(t["e0"].mean()); res["r_mean"] = float(t["r"].mean()); out[ds] = res; print(ds, json.dumps(res))
    worst = max(worst, *(res[k] for k in res if k.startswith("maxdiff_")), res["B0_max_abs_r_minus_e0"], res["B0_max_L"], res["identity_maxdiff"] * 1.0)
ok = worst <= 1e-5 and all(v["s_equal"] and v["has_equal"] and v["B0_s_all_4"] for v in out.values())
out["worst_abs_diff"] = worst; out["pass"] = bool(ok); json.dump(out, open("/media/user/서도현7/TB_SCI/s300/tutr/s1_check.json", "w"), indent=1); print("PASS" if ok else "FAIL", worst)
