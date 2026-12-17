"""(12-07) RHP tx_dump npz + 평가기 eval_sel.npz → final4 형식(keys·wp(점수 내림차순)·gt·dyn·score). 평가기 minADE@5(dyn) 재현을 assert."""
import sys, json, numpy as np
dump, sel, ev, out = sys.argv[1:5]
z = np.load(dump, allow_pickle=True); s = np.load(sel, allow_pickle=True); assert (z["keys"] == s["sid"]).all()
o = np.argsort(-z["pi"], axis=1, kind="stable"); W = np.take_along_axis(z["wp"], o[:, :, None, None], 1); P = np.take_along_axis(z["pi"], o, 1); d = s["dyn"].astype(bool)
m5 = float(np.linalg.norm(W[:, :5] - z["gt"][:, None], axis=-1).mean(-1).min(1)[d].mean())
ref = [r for r in json.load(open(ev))["rows"] if abs(r["lam"]) < 1e-12][0]["minADE@5"]; assert abs(m5 - ref) < 1e-4, (m5, ref)
np.savez(out, keys=z["keys"], wp=W, gt=z["gt"], dyn=d, score=P); print(f"{out} N {len(d)} dyn {d.sum()} minADE@5 {m5:.4f} = 평가기 {ref:.4f}")
