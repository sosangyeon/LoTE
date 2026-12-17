"""(2026-12-04, QCNet 보완 전문가) θ0 + LoRA 상태(lora_states/epNNN.pt) → 병합 체크포인트(원래 키, 평가기·채굴이 그대로 읽음).
보완 전문가는 라운드 best 를 val_cx_r 로 고르므로 Lightning 이 저장한 best(val_minADE5 기준)와 다른 epoch 일 수 있다 → 그 epoch 의 병합 가중치를 여기서 만든다.
W = W0 + (α/r)·B·A (float32, CPU). 틀 = 같은 실행의 Lightning 저장본(last.ckpt 등; hyper_parameters·키 순서 유지).
사용: cx_merge.py <run_dir> <epoch> <out.ckpt> [--check <같은 epoch 의 Lightning 병합 저장본>]   (--check: 최대 절대차 ≤ 1e-5 아니면 실패)
"""
import json
import sys
from pathlib import Path

import torch


def main():
    run = Path(sys.argv[1]); ep = int(sys.argv[2]); out = Path(sys.argv[3]); chk = sys.argv[sys.argv.index("--check") + 1] if "--check" in sys.argv else ""
    meta = json.load(open(run / "lora_meta.json")); scale = float(meta["scale"])
    argv = json.load(open(run / "argv.json")); ra = argv["rest_argv"]; t0p = ra[ra.index("--init_ckpt") + 1]
    lst = torch.load(run / "lora_states" / f"ep{ep:03d}.pt", map_location="cpu", weights_only=False)
    tmpl = sorted((run / "lightning_logs/version_0/checkpoints").glob("*.ckpt"))[0]
    ck = torch.load(tmpl, map_location="cpu", weights_only=False); t0 = torch.load(t0p, map_location="cpu", weights_only=False)["state_dict"]
    assert list(ck["state_dict"].keys()) == list(t0.keys()), "틀과 θ0 의 키 순서가 다름"
    sd = {k: v.clone() for k, v in t0.items()}; n = 0
    for k in sorted(x for x in lst if x.endswith(".A")):
        base = k[: -len(".A")]; assert ".parametrizations.weight.0" in base, k
        wk = base.replace(".parametrizations.weight.0", ".weight"); assert wk in sd, wk
        A, B = lst[k].float(), lst[base + ".B"].float()
        sd[wk] = (t0[wk].float() + scale * (B @ A)).to(t0[wk].dtype); n += 1
    assert 2 * n == len(lst), ("LoRA 키 수", n, len(lst))
    ck["state_dict"] = sd; ck["o13_lora_state"] = lst; ck["cx_merge"] = {"run": str(run), "epoch": ep, "theta0": t0p, "scale": scale, "template": str(tmpl), "n_lora_pairs": n}
    rec = dict(ck["cx_merge"])
    if chk:
        ref = torch.load(chk, map_location="cpu", weights_only=False)["state_dict"]; assert list(ref.keys()) == list(sd.keys())
        mx = max(float((sd[k].float() - ref[k].float()).abs().max()) for k in sd if sd[k].numel())
        if "--tf32_check" in sys.argv:
            # (12-05, 기본 꺼짐) Lightning 저장본의 병합 가중치는 GPU 에서 TF32 행렬곱(set_float32_matmul_precision("high"))으로 계산됨 → 대조만 TF32 반올림 흉내 병합과 한다.
            # 출력 병합본은 그대로 fp32. LIS-multi r1 ep33: fp32 대조 1.85e-5, TF32 흉내 대조 1.5e-8.
            def tf32(x):
                i = x.float().contiguous().view(torch.int32); return ((i + 0x1000) & ~0x1FFF).view(torch.float32)
            sdt = {k: v.clone() for k, v in t0.items()}
            for k in sorted(x for x in lst if x.endswith(".A")):
                base = k[: -len(".A")]; wk = base.replace(".parametrizations.weight.0", ".weight")
                sdt[wk] = (t0[wk].float() + scale * (tf32(lst[base + ".B"]) @ tf32(lst[k]))).to(t0[wk].dtype)
            # (12-07 ISSUES 27) GPU 는 작은 행렬(예: to_pi 1×1·1×128)에서 TF32 를 안 쓴다 → 키별로 fp32·TF32 흉내 중 작은 차를 쓴다.
            mt = max(min(float((sdt[k].float() - ref[k].float()).abs().max()), float((sd[k].float() - ref[k].float()).abs().max())) for k in sdt if sdt[k].numel())
            rec.update({"check": chk, "max_abs_diff_fp32": mx, "max_abs_diff": mt, "check_mode": "per_key_min(tf32_emulated,fp32)", "pass": bool(mt <= 1e-5)})
            print(f"[cx_merge] 대조 {Path(chk).name}: TF32 흉내 최대차 {mt:.3g} (fp32 병합 최대차 {mx:.3g})"); assert rec["pass"], mt
        else:
            rec.update({"check": chk, "max_abs_diff": mx, "pass": bool(mx <= 1e-5)})
            print(f"[cx_merge] 대조 {Path(chk).name}: 최대차 {mx:.3g}"); assert rec["pass"], mx
    out.parent.mkdir(parents=True, exist_ok=True); torch.save(ck, out); out.with_suffix(".json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    print(f"[cx_merge] epoch {ep} → {out} (LoRA 쌍 {n})")


if __name__ == "__main__":
    main()
