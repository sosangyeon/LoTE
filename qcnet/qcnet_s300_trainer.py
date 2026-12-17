"""(2026-12-04 s300, QCNet) 기존 학습기 qcnet_vanilla_const_trainer.py 를 **고치지 않고** import 해서 아래 옵션만 덧붙이는 래퍼.
옵션은 전부 기본 꺼짐. 하나도 주지 않으면 원 학습기 main() 을 그대로 부른다(기본 경로 불변).
  --s3_lora_states 1        : epoch 0(학습 전)과 매 epoch 끝의 LoRA A·B 상태를 <기록 폴더>/lora_states/ep<epoch:03d>.pt 로 저장(epoch = val.jsonl 의 epoch).
                              병합 가중치는 best·last 만 남기고(--vc_save_all 0) LoRA 상태만 매 epoch 남기기 위한 것. θ0 + LoRA 상태로 어느 epoch 든 병합 가중치를 다시 만들 수 있다.
  --s3_lora_init <파일.pt>  : LoRA 를 붙인 직후(같은 θ0 위) 이 파일의 A·B 를 적재해 이어서 학습(SPEC 3절 라운드 r ≥ 2). 키 집합이 정확히 같아야 한다.
  --s3_lora_check <ckpt>    : 적재 직후의 병합 가중치(W0 + ΔW, 원래 키)를 이 체크포인트(직전 라운드 best 의 병합 저장)의 state_dict 와 비교해
                              최대 절대차를 lora_init.json 에 기록. --s3_lora_check_tol(기본 1e-6) 을 넘으면 중단.
사용: python qcnet_s300_trainer.py <qcnet_vanilla_const_trainer.py 인자 그대로> [--s3_*]
"""
import hashlib
import json
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import torch

QM = "/media/user/서도현7/QCNet_ours_v7/FEND_GALTraj/experiments/_code/qcnet_machine"
sys.path.insert(0, QM)
import qcnet_vanilla_const_trainer as W                                                      # noqa: E402  (무수정 import)

assert str(Path(W.__file__).resolve()).startswith(QM), W.__file__


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()


def _is_lora(n):
    return ".parametrizations." in n and not n.endswith(".original")


def lora_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if _is_lora(n)}


def main():
    ap = ArgumentParser(add_help=False)
    ap.add_argument("--s3_lora_states", type=int, default=0)
    ap.add_argument("--s3_lora_init", default="")
    ap.add_argument("--s3_lora_check", default="")
    ap.add_argument("--s3_lora_check_tol", type=float, default=1e-6)
    s3, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    on = int(s3.s3_lora_states) or bool(s3.s3_lora_init) or bool(s3.s3_lora_check)
    if not on:
        return W.main()
    assert "--vc_lora_r" in rest and int(rest[rest.index("--vc_lora_r") + 1]) > 0 and "--vc_o13" in rest and int(rest[rest.index("--vc_o13") + 1]) == 1, "--s3_lora_* 는 --vc_lora_r > 0 · --vc_o13 1 전제"
    assert not s3.s3_lora_check or s3.s3_lora_init, "--s3_lora_check 는 --s3_lora_init 과 함께"

    _post = W._van_post_load

    def post_load(model, ckpt, orig_load):
        _post(model, ckpt, orig_load)                                                        # 원 절차: θ0 적재 → 전부 고정 → LoRA 부착(B = 0)
        D = Path(model.vc_dir)
        if s3.s3_lora_init:
            st = torch.load(s3.s3_lora_init, map_location="cpu", weights_only=False)
            cur = {n: p for n, p in model.named_parameters() if _is_lora(n)}
            assert set(st) == set(cur), ("LoRA 키 집합 불일치", sorted(set(st) ^ set(cur))[:6])
            with torch.no_grad():
                for n, p in cur.items():
                    assert tuple(p.shape) == tuple(st[n].shape), (n, p.shape, st[n].shape)
                    p.copy_(st[n].to(p.device, p.dtype))
            rec = {"lora_init": s3.s3_lora_init, "lora_init_sha256": _sha(s3.s3_lora_init), "n_keys": len(st), "init_ckpt(θ0)": str(ckpt),
                   "B_fro_norm": float(sum(float(v.float().norm() ** 2) for k, v in st.items() if k.endswith(".B")) ** 0.5),
                   "B_all_zero": bool(all(float(v.abs().max()) == 0.0 for k, v in st.items() if k.endswith(".B"))), "at": time.strftime("%F %T")}
            if s3.s3_lora_check:
                ref = torch.load(s3.s3_lora_check, map_location="cpu", weights_only=False)["state_dict"]
                merged, _ = W._V7MOD._o13_merged_state(model, model.state_dict())
                assert list(merged.keys()) == list(ref.keys()), "병합 키 순서가 기준 체크포인트와 다름"
                mx = max(float((merged[k].detach().cpu().float() - ref[k].float()).abs().max()) for k in ref if ref[k].numel())
                rec.update({"check_ckpt": s3.s3_lora_check, "check_ckpt_sha256": _sha(s3.s3_lora_check), "merged_vs_check_max_abs": mx, "tol": s3.s3_lora_check_tol,
                            "pass": bool(mx <= s3.s3_lora_check_tol)})
                print(f"[s300] ★ LoRA 적재 뒤 병합 가중치 vs 직전 라운드 best 병합 저장: 최대차 {mx:.3g} (허용 {s3.s3_lora_check_tol:g})", flush=True)
                (D / "lora_init.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
                if not rec["pass"]:
                    raise SystemExit(f"[s300] ★ 적재한 LoRA 의 병합 가중치가 직전 라운드 best 와 다르다: {mx}")
            (D / "lora_init.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
            print(f"[s300] ★ LoRA A·B 적재 ← {s3.s3_lora_init} (키 {len(st)}, B 노름 {rec['B_fro_norm']:.4g})", flush=True)

    W._van_post_load = post_load

    if int(s3.s3_lora_states):
        C = W.QCNetVanillaConst
        _ots, _osc = C.on_train_start, C.on_save_checkpoint

        def _save(self, ep, state):
            if not self.trainer.is_global_zero:
                return
            d = Path(self.vc_dir) / "lora_states"; d.mkdir(parents=True, exist_ok=True)
            torch.save(state, d / f"ep{ep:03d}.pt")

        def on_train_start(self):
            _ots(self)
            if not getattr(self, "_s3_ep0", False):
                self._s3_ep0 = True; _save(self, 0, lora_state(self))

        def on_save_checkpoint(self, checkpoint):
            _osc(self, checkpoint)                                                           # 원: state_dict → 병합(원래 키) + o13_lora_state
            _save(self, int(self.current_epoch) + 1, {k: v.detach().cpu().clone() for k, v in checkpoint["o13_lora_state"].items()})

        C.on_train_start, C.on_save_checkpoint = on_train_start, on_save_checkpoint
    print(f"[s300] 래퍼 옵션: lora_states {s3.s3_lora_states} · lora_init {s3.s3_lora_init or '(없음)'} · lora_check {s3.s3_lora_check or '(없음)'}", flush=True)
    W.main()


if __name__ == "__main__":
    main()
