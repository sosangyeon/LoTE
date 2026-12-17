import shutil
p = "/media/user/서도현7/TB_SCI/s300/analysis_ablation_20261210/mk_index.py"; shutil.copy2(p, p + ".bak_20261214b"); s = open(p, encoding="utf8").read()
a = 'am = {}; amv = {}'
new = '''C2K = {"nh": "harm term off (lambda_H 0)", "ns": "score-target mixing off (beta 0)", "nr": "resampling by the expert's own error instead of r", "ck": "registered run, checkpoint = lowest Val expert minADE5 instead of Val r (dump only, no training)"}   # (2026-12-14) C2 component arms, nine cells
C2D = {"tutr": lambda ds, t: R + f"tutr/{ds}/ours_cx_c2{t}", "qcnet": lambda ds, t: R + f"qcnet/{ds}/" + ("ours_cx1r_c2ck" if t == "ck" else ("ours_cx1r_lr1e3dec" if ds == "lis_ny" else "ours_cx1r_lr3e3") + t),
       "rhp": lambda ds, t: (one(R + f"rhp/{ds}/c2ck_ep0??") or R + f"rhp/{ds}/c2ck") if t == "ck" else R + f"rhp/{ds}/" + ("cx1rlr3e3gda" if ds == "ind_dyn" else "cx1rlr1e4all") + t}
for bb in ("tutr", "qcnet", "rhp"):
    for ds in ("ind_dyn", "lis_multi", "lis_ny"):
        for t, kd in C2K.items():
            d = C2D[bb](ds, t); v, te = (one(d + f"/val_dump2/cx_c2{t}_val_traj.npz"), one(d + f"/test_dump/cx_c2{t}_test_traj.npz")) if bb == "tutr" else (one(R + f"{bb}/{ds}/val/ours_cx1r_c2{t}_val_traj.npz"), one(R + f"{bb}/{ds}/test/ours_cx1r_c2{t}_test_traj.npz"))
            runs[f"{bb}/{ds}/c2_{t}"] = entry(bb, ds, "r-driven expert, one component removed: " + kd, d, "same as the registered cell except this component", v, te)
'''
assert s.count(a) == 1; s = s.replace(a, new + a)
b = '"abl_fr4_qcnet_ind.json":'
d = '"abl_c2comp_all.json": "Test, nine cells: C2 component ablation. full = registered r-driven expert; nh / ns / nr = harm term / score-target mixing / resampling by r removed (retrained, same settings otherwise); ck = registered run with the checkpoint picked by Val expert minADE5 instead of Val r; plain = no r-driven component. All fused with the frozen predictor, m picked on Val. minADE5 Top1% VaR99.9 FPR5, harm mean and harm fraction (%), expert alone. From abl_c2comp.py",\n        '
assert s.count(b) == 1; s = s.replace(b, d + b); open(p, "w", encoding="utf8").write(s)
