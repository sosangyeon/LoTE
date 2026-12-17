"""(2026-12-11) LoRA rank 4 (registered cell) vs rank 16 (same settings, alpha/r = 0.5). TUTR. m picked on Val by minADE5 of the fused set (1..5). usage: abl_rank.py out.json"""
import sys, json, numpy as np, torch
sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr/ours_v1_scripts")
from msel import fuse_seq
R = "/media/user/서도현7/TB_SCI/s300/runs/tutr/"
REG = json.load(open("/media/user/서도현7/TB_SCI/OURS_V1_registry.json"))["ours_cells"]["cells"]["tutr"]
R16 = {"ind_dyn": "lr3e3_m4seq_1r100_r16", "lis_multi": "lr3e4_1r100_r16", "lis_ny": "lr3e3_m4seq_1r100_r16"}
top = lambda x: float(np.sort(x)[::-1][:max(1, int(np.ceil(len(x) * .01)))].mean())
L = lambda p: np.load(p, allow_pickle=True)
npar = lambda p: int(sum(v.numel() for v in torch.load(p, map_location="cpu").values() if hasattr(v, "numel")))
out = {}
for ds, cell in REG.items():
    z0, v0 = L(R + ds + "/vanilla/test_dump/theta0_test_traj.npz"), L(R + ds + "/vanilla/val_theta0/theta0_val_traj.npz")
    P, y, dyn = z0["wp"].astype(np.float64), z0["gt"].astype(np.float64), z0["dyn"].astype(bool); Pv, yv, dv = v0["wp"].astype(np.float64), v0["gt"].astype(np.float64), v0["dyn"].astype(bool)
    ade = lambda u, g: np.linalg.norm(u - g[:, None], axis=-1).mean(-1)
    d16 = R + ds + "/ours_cx_" + R16[ds]
    arms = {"rank4": (cell["test_traj"], cell["val_traj"], cell["run_dir"] + "/r1/ckpt/best_lora.pt", cell["run_dir"]), "rank16": (d16 + f"/test_dump/cx_{R16[ds]}_test_traj.npz", d16 + f"/val_dump2/cx_{R16[ds]}_val_traj.npz", d16 + "/r1/ckpt/best_lora.pt", d16)}
    res = {}
    for n, (pt, pv, pl, rd) in arms.items():
        zt, zv = L(pt), L(pv); assert (zt["keys"].astype(str) == z0["keys"].astype(str)).all() and (zv["keys"].astype(str) == v0["keys"].astype(str)).all()
        Q, Qv = zt["wp"].astype(np.float64), zv["wp"].astype(np.float64)
        vm = {m: float(ade(fuse_seq(Pv, Qv, m), yv).min(1)[dv].mean()) for m in range(1, 6)}; m = min(vm, key=lambda k: (vm[k], k))
        ea, ef = ade(Q[:, :5], y).min(1)[dyn], ade(fuse_seq(P, Q, m), y).min(1)[dyn]
        res[n] = {"m": m, "val_by_m": vm, "alone": [float(ea.mean()), top(ea)], "fused": [float(ef.mean()), top(ef)], "lora_params": npar(pl), "best_epoch": json.load(open(rd + "/r1/best.json"))["epoch"]}
        print(ds, n, "m", m, "alone %.3f / %.3f" % tuple(res[n]["alone"]), "fused %.3f / %.3f" % tuple(res[n]["fused"]), "params", res[n]["lora_params"], "epoch", res[n]["best_epoch"], flush=True)
    out[ds] = res
json.dump(out, open(sys.argv[1], "w"), indent=1)
