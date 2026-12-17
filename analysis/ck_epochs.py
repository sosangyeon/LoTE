"""(2026-12-14) For each registered cell: epoch picked by Val r (registered) vs epoch with the lowest Val expert minADE5 (dynamic samples). Read-only."""
import json, os
REG = json.load(open("/media/user/서도현7/TB_SCI/OURS_V1_registry.json"))["ours_cells"]["cells"]
F = {"tutr": ("r1/val_cx.jsonl", "val_minADE5_expert"), "qcnet": ("r1/train/val.jsonl", None), "rhp": ("r1/val.jsonl", "val_minADE5_dyn")}
for bb, cells in REG.items():
    for ds, c in cells.items():
        p = os.path.join(c["run_dir"], F[bb][0]); rows = [json.loads(l) for l in open(p) if l.strip()]
        if F[bb][1] is None: print(bb, ds, "keys", sorted(rows[-1].keys())[:40]); k = "val_minADE5"
        else: k = F[bb][1]
        rr = [r for r in rows if k in r and "val_cx_r" in r and r["epoch"] > 0]
        a = min(rr, key=lambda r: r[k]); b = min(rr, key=lambda r: r["val_cx_r"])
        print(f"{bb} {ds} n {len(rr)} | by r: ep {b['epoch']} r {b['val_cx_r']:.4f} exp {b[k]:.4f} (registry ep {c['best_epoch_val_r']}) | by expert minADE5: ep {a['epoch']} r {a['val_cx_r']:.4f} exp {a[k]:.4f}")
