"""(2026-12-14) Merge the three per-backbone full-rank ablation files into abl_fr_ind.json and register the runs in mk_index.py.
Run once in s300/analysis_ablation_20261210 (mk_index.py is backed up before by hand)."""
import json, os
d = {}
for b in ("tutr", "qcnet", "rhp"):
    d.update(json.load(open(f"abl_fr_ind_{b}.json")))
assert list(d) == ["tutr", "qcnet", "rhp"], list(d)
json.dump(d, open("abl_fr_ind.json", "w"), indent=1)
for b in ("tutr", "qcnet", "rhp"):                       # keep the parts, but outside the abl_*.json glob of mk_index.py
    os.rename(f"abl_fr_ind_{b}.json", f"part_abl_fr_ind_{b}.json")
s = open("mk_index.py", encoding="utf-8").read()
a = "am = {}; amv = {}"
add = '''for bb, pl, cx, pv, cv, st in (("tutr", "ours_expert_1r100_fr128", "ours_cx_ablfr128_m4", "/val_dump2/*val_traj.npz", "/test_dump/*test_traj.npz", "all linear, lr 3e-3"),
                               ("qcnet", "ours_ex1r_lr3e3fr", "ours_cx1r_lr3e3fr", None, None, "encoder + decoder, lr 3e-3"), ("rhp", "ex1rlr3e3gdafr", "cx1rlr3e3gdafr", None, None, "gda only, lr 3e-3")):   # (2026-12-14) full-rank arms, inD
    for tag, n, kd in (("fullrank_plain", pl, "plain expert"), ("fullrank_r", cx, "r-driven expert")):
        d = R + f"{bb}/ind_dyn/{n}"
        v, t = (one(d + pv), one(d + cv)) if pv else (one(R + f"{bb}/ind_dyn/val/{n}_val_traj.npz"), one(R + f"{bb}/ind_dyn/test/{n}_test_traj.npz"))
        runs[f"{bb}/ind_dyn/{tag}"] = entry(bb, "ind_dyn", kd + ", full-rank update (LoRA form, rank 128, alpha 64; same layers and lr as the registered cell), 1 round x 100 epochs", d, st, v, t)
'''
assert s.count(a) == 1
s = s.replace(a, add + a)
b = '"abl_m_all.json":'
desc = ('"abl_fr_ind.json": "Test, inD, three backbones: 2^3 ablation of low-rank (C1) / r-driven training (C2) / fusion (C3). C1 off = full-rank update '
        '(LoRA form with rank 128, alpha 64, same layers and lr, predictor frozen). m of fused rows chosen on Val. QCNet full-rank r-driven run diverged '
        '(Val best = epoch 0 = theta0), so its C2 and C2+C3 rows equal theta0. From abl_fr.py",\n        ')
assert s.count(b) == 1
s = s.replace(b, desc + b)
open("mk_index.py", "w", encoding="utf-8").write(s)
print("merged", {k: len(v) for k, v in d.items()})
