"""(2026-12-14) Which per-epoch file equals the registered best checkpoint? (file index vs Val record epoch) Read-only."""
import torch, json
S = "/media/user/서도현7/TB_SCI/s300/runs/"
def same(a, b):
    a, b = torch.load(a, map_location="cpu", weights_only=False), torch.load(b, map_location="cpu", weights_only=False)
    def flat(d, p=""):
        o = {}
        for k, v in d.items():
            if isinstance(v, dict): o.update(flat(v, p + str(k) + "."))
            elif torch.is_tensor(v): o[p + str(k)] = v
        return o
    a, b = flat(a), flat(b); return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
for run, best, pat, e in ((S + "tutr/lis_ny/ours_cx_lr3e3_m4seq_1r100/r1/ckpt/", "best_lora.pt", "ep%03d_lora.pt", 73), (S + "tutr/ind_dyn/ours_cx_lr3e3_m4seq_1r100/r1/ckpt/", "best_lora.pt", "ep%03d_lora.pt", 81),
                           (S + "rhp/lis_multi/cx1r/r1/ckpt/", "best_lora.pt", "ep%03d_lora.pt", 2), (S + "rhp/ind_dyn/cx1rlr3e3gda/r1/ckpt/", "best_lora.pt", "ep%03d_lora.pt", 37)):
    print(run.split("runs/")[1], "registered best epoch", e, "| equal files:", [i for i in (e - 1, e, e + 1) if same(run + best, run + pat % i)])
print(open(S + "tutr/lis_ny/ours_cx_lr3e3_m4seq_1r100/r1/ckpt/best_ckpt.txt").read()[:300])
