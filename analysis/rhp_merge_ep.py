"""(2026-12-14) RHP: theta0 + per-epoch LoRA state (ckpt/epNNN_lora.pt) -> merged weights best_{g,f,gda}.tar in a new run folder (original keys, read by the evaluator as is).
W = W0 + (alpha/r) B A (rhp_lora.py). First reproduces the run's own best_{g,f,gda}.tar from best_lora.pt (max abs diff <= 1e-5), then writes the requested epoch.
usage: rhp_merge_ep.py <run>/r1 <theta0 ckpt dir> <epoch> <out>/r1"""
import sys, json, shutil, torch
from pathlib import Path
run, t0d, ep, out = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
meta = json.load(open(run / "lora_meta.json")); scale = float(meta["alpha"]) / float(meta["r"])
def merge(lst):
    res = {}
    for s in ("g", "f", "gda"):
        sd = {k: v.clone() for k, v in torch.load(t0d / f"best_{s}.tar", map_location="cpu").items()}; st = lst.get(s, {}); n = 0; qkv = {}
        for k in sorted(x for x in st if x.endswith(".A")):
            base = k[:-2]; d = scale * (st[base + ".B"].float() @ st[k].float()); n += 1
            if base.endswith(".parametrizations.weight.0"): wk = base.replace(".parametrizations.weight.0", ".weight"); sd[wk] = (sd[wk].float() + d).to(sd[wk].dtype)
            else:
                assert ".parametrizations.in_proj_weight.0." in base, k; h, p = base.rsplit(".", 1); qkv.setdefault(h.replace(".parametrizations.in_proj_weight.0", ".in_proj_weight"), {})[p] = d
        for wk, dd in qkv.items(): sd[wk] = (sd[wk].float() + torch.cat([dd["q"], dd["k"], dd["v"]], 0)).to(sd[wk].dtype)
        assert 2 * n == len(st), (s, n, len(st)); res[s] = sd
    return res
chk = merge(torch.load(run / "ckpt/best_lora.pt", map_location="cpu")); mx = 0.0
for s, sd in chk.items():
    ref = torch.load(run / f"ckpt/best_{s}.tar", map_location="cpu"); assert list(ref.keys()) == list(sd.keys()), s
    mx = max([mx] + [float((sd[k].float() - ref[k].float()).abs().max()) for k in sd if sd[k].numel()])
assert mx <= 1e-5, mx
(out / "ckpt").mkdir(parents=True, exist_ok=False)
for s, sd in merge(torch.load(run / f"ckpt/ep{ep:03d}_lora.pt", map_location="cpu")).items(): torch.save(sd, out / f"ckpt/best_{s}.tar")
for f in ("v7.json", "data.json", "lora_meta.json"):
    if (run / f).is_file(): shutil.copy(run / f, out / f)
(out / "merge_ep.json").write_text(json.dumps({"run": str(run), "theta0": str(t0d), "epoch": ep, "scale": scale, "reproduce_best_max_abs_diff": mx}, indent=1))
print(f"[rhp_merge_ep] {run} epoch {ep} -> {out} (best reproduce max diff {mx:.3g})")
