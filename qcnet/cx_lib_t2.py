"""(2026-12-05, QCNet 보완 전문가 ours_cx) 라운드 준비·best·기록. s300_qc_lib.py 를 무수정 import 해서 쓴다(stage·_van13·argv diff·record_round).
PLAN_complement_expert_20261204.md 6절:
  학습  = ours_ex 와 같은 기준 argv(10-22 @van 전문가) + 학습기 qcnet_cx_trainer.py + `--cx_val 1 --cx_signal r --cx_slot_loss 1 --cx_check 1`.
  채굴  = cx_run_cycle.py (step1 만 r 점수, 가중치 = 직전 라운드 best 병합, 라운드 1 은 θ0).
  best  = val.jsonl 전체(epoch 0 포함) 최소 (val_cx_r, val_cx_r_top1, epoch)  (A4). 병합 체크포인트 = cx_merge.py 로 그 epoch 의 W0 + (α/r)BA.
사용: python cx_lib.py <prep|best|record|final> ...
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s300_qc_lib as L                                                                       # noqa: E402

import os
L.ARM_SUFFIX["ours_cx"] = "_s300cx"                                                            # record_round·arm_name 용(실행 중 사전에만 추가, 파일 무수정)
METHOD = os.environ.get("CX_METHOD", "ours_cx")                                                # (12-07) ours_v1 이식판 = ours_cx1r (arm 접미사 CX_ARM_SUFFIX)
if METHOD != "ours_cx": L.ARM_SUFFIX[METHOD] = os.environ["CX_ARM_SUFFIX"]
CX_LR = os.environ.get("CX_LR", "")                                                             # (12-07) 학습률 sweep
CX_EXTRA = [x.split("=", 1) for x in os.environ.get("CX_EXTRA", "").split()]                  # (12-07) 예: "--cx_reg=closest --cx_beta=0.5 --cx_lamL=1.0 --cx_rho=0.95"
TRAINER_CX = str(HERE / "qcnet_cx_trainer_col.py")                                             # (12-15) 충돌 항 사본 학습기
CX_FLAGS = [["--cx_val", "1"]] + ([] if os.environ.get("CX_NOSIGNAL") else [["--cx_signal", "r"]]) + [["--cx_slot_loss", "1"], ["--cx_check", "1"]]   # (12-14 C2 ablation: nr arm = 재표집을 전문가 단독 오차로)
PY = "/home/user/anaconda3/envs/QCNet/bin/python"


def prep(ds, k, out, ep, lora_init="", lora_check="", smoke=""):
    arm = L.arm_name(ds, METHOD, smoke)
    f, sha, head, ref = L._van13(ds, "EX"); p = [list(x) for x in ref]
    st = L.stage(ds, arm, k)
    for key, v in (("--root", st["train_root"]), ("--train_raw_dir", st["train_raw"]), ("--default_root_dir", out), ("--max_epochs", ep), ("--T_max", ep),
                   ("--init_ckpt", L.theta0(ds)), ("--vc_save_all", "0")):
        L.setp(p, key, v)
    if CX_LR: L.setp(p, "--lr", CX_LR)
    for _k, _e in (("--vc_lora_r", "CX_RANK"), ("--vc_lora_alpha", "CX_ALPHA")):          # (12-15 tune2) rank / scale from env
        if os.environ.get(_e): L.setp(p, _k, os.environ[_e])
    #                                                            # (12-07 lr sweep) 기본 빈 값 = 기준 argv 의 lr 그대로
    add = [["--vc_reuse_only", "0"], ["--s3_lora_states", "1"]]
    if int(k) >= 2:
        assert lora_init and lora_check, "라운드 ≥ 2 는 직전 라운드 best 의 LoRA 상태·병합 체크포인트 필요"
        add += [["--s3_lora_init", lora_init], ["--s3_lora_check", lora_check], ["--s3_lora_check_tol", "1e-5"]]
    else:
        assert not lora_init and not lora_check
    p += add + [list(x) for x in CX_FLAGS] + [list(x) for x in CX_EXTRA]
    assert head[-1].endswith("qcnet_vanilla_const_trainer.py"); head2 = head[:-1] + [TRAINER_CX]
    df = L.diff(ref, p, ref_launch=str(f), ref_launch_sha256=sha, trainer=[head[-1], TRAINER_CX],
                note="기준 = 10-22 @van 전문가(ours_ex 와 같은 기준). 다른 점 = 학습기 qcnet_cx_trainer.py(qcnet_s300_trainer 무수정 import) + --cx_* 4개")
    L.check_diff(df, ("--root", "--train_raw_dir", "--default_root_dir", "--max_epochs", "--T_max", "--init_ckpt", "--vc_save_all", "--vc_lora_r", "--vc_lora_alpha") + (("--lr",) if CX_LR else ()),
                 ("--vc_reuse_only", "--s3_lora_states", "--s3_lora_init", "--s3_lora_check", "--s3_lora_check_tol") + tuple(x[0] for x in CX_FLAGS) + tuple(x[0] for x in CX_EXTRA))
    cmd = L.quote_cmd(head2, L.flat(p))
    return L._write(out, cmd, df, {"ds": ds, "method": METHOD, "cx_extra": CX_EXTRA, "cx_lr": CX_LR, "round": int(k), "theta0": L.theta0(ds), "epochs": int(ep), "lora_init": lora_init,
                                   "lora_check": lora_check, **st, "argv": L.flat(p)})


def best(run, init_merged):
    """val.jsonl 최소 (val_cx_r, val_cx_r_top1, epoch). epoch 0 이면 병합 = init_merged(직전 라운드 best, 라운드 1 은 θ0), 아니면 cx_merge."""
    run = Path(run); vl = [json.loads(l) for l in open(run / "val.jsonl") if l.strip()]
    eps = [r["epoch"] for r in vl]; assert eps == list(range(len(eps))) and len(eps) >= 2, eps[:5]
    for r in vl:
        assert abs(r["val_cx_e0"] - vl[0]["val_cx_e0"]) < 1e-4, ("val_cx_e0 가 epoch 마다 다름(θ0 경로 이상)", r["epoch"], r["val_cx_e0"], vl[0]["val_cx_e0"])
    key = lambda r: (r["val_cx_r"], r["val_cx_r_top1"], r["epoch"])
    b = min(vl, key=key); e = int(b["epoch"])
    ls = run / "lora_states" / f"ep{e:03d}.pt"; assert ls.is_file(), ls
    n = len(list((run / "lora_states").glob("ep*.pt"))); assert n == len(eps), ("LoRA 상태 파일 수", n, len(eps))
    keys = ("epoch", "val_cx_r", "val_cx_r_top1", "val_cx_e0", "val_cx_e0_top1", "val_cx_G", "val_cx_L", "val_cx_U_frac", "val_cx_used_frac", "val_cx_g_frac",
            "val_cx_rank_mean", "val_minADE5", "val_top1at5", "n_dyn")
    out = {"rule": "val.jsonl 전체(epoch 0 포함) 최소 (val_cx_r, val_cx_r_top1, epoch) — PLAN 6절 A4", "n_epochs": len(eps) - 1,
           "epoch0": {q: vl[0].get(q) for q in keys}, "best": {q: b.get(q) for q in keys}, "best_lora_state": str(ls), "init_merged_ckpt": str(init_merged)}
    if e == 0:
        out["best_merged_ckpt"] = str(init_merged); out["merge"] = "epoch 0 = 시작 가중치 그대로"
    else:
        ck = run / "merged" / f"best_ep{e:03d}.ckpt"
        cdir = run / "lightning_logs/version_0/checkpoints"
        cks = sorted(cdir.glob(f"best-epoch{e - 1:03d}-*.ckpt"))
        if not cks and e == len(eps) - 1:
            cks = [cdir / "last.ckpt"]                                                         # 마지막 epoch 이면 last.ckpt 와 대조
        if cks:
            cmd = [PY, str(HERE / "cx_merge.py"), str(run), str(e), str(ck), "--check", str(cks[0]), "--tf32_check"]
            r = subprocess.run(cmd, capture_output=True, text=True); print(r.stdout + r.stderr, file=sys.stderr)
            assert r.returncode == 0, ("cx_merge 실패", r.returncode)
            out["merge_check"] = "같은 epoch 의 Lightning 저장본과 직접 대조"
        else:
            # (12-05 본 학습) Lightning 은 val_minADE5 기준 best 1개 + last 만 저장 → val r best epoch 의 저장본이 없음.
            # 대신 같은 실행에서 저장본이 있는 epoch 들(best-epochNNN = epoch NNN+1, last = 마지막 epoch)로 병합 절차를 대조하고(전부 통과 필수), 그다음 epoch e 를 병합한다.
            prox = []
            for c in sorted(cdir.glob("best-epoch*.ckpt")) + [cdir / "last.ckpt"]:
                ep_c = len(eps) - 1 if c.name == "last.ckpt" else int(c.name[len("best-epoch"):len("best-epoch") + 3]) + 1
                tmp = run / "merged" / f"proxycheck_ep{ep_c:03d}.ckpt"
                r = subprocess.run([PY, str(HERE / "cx_merge.py"), str(run), str(ep_c), str(tmp), "--check", str(c), "--tf32_check"], capture_output=True, text=True)
                print(r.stdout + r.stderr, file=sys.stderr)
                assert r.returncode == 0, ("cx_merge 대리 대조 실패", c.name, r.returncode)
                prox.append({"epoch": ep_c, "ckpt": c.name, "merge": json.load(open(tmp.with_suffix(".json")))})
                tmp.unlink(); tmp.with_suffix(".json").unlink()                                     # 대조용 임시 병합본(수백 MB)은 지운다 — 기록은 round_best.json
            assert prox, "대리 대조할 Lightning 저장본이 하나도 없음"
            r = subprocess.run([PY, str(HERE / "cx_merge.py"), str(run), str(e), str(ck)], capture_output=True, text=True)
            print(r.stdout + r.stderr, file=sys.stderr); assert r.returncode == 0, ("cx_merge 실패", r.returncode)
            out["merge_check"] = {"rule": "epoch e 저장본 없음 → 같은 실행의 다른 저장본 epoch 들로 병합 절차 대조(전부 통과)", "proxy": prox}
        out["best_merged_ckpt"] = str(ck); out["merge"] = json.load(open(ck.with_suffix(".json")))
    (run / "round_best.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def final(run_root):
    R = Path(run_root); per = {}
    ks = sorted(int(d.name[1:]) for d in R.glob("r[0-9]") if (d / "train/round_best.json").is_file()); assert ks == list(range(1, len(ks) + 1)) and ks, ks   # (12-07) 라운드 수 일반화(1라운드판)
    for k in ks:
        rb = json.load(open(R / f"r{k}/train/round_best.json")); per[f"c{k}"] = {"best": rb["best"], "epoch0": rb["epoch0"], "eval_ckpt": rb["best_merged_ckpt"], "lora_state": rb["best_lora_state"]}
    c = f"c{ks[-1]}"
    out = {"rule": f"보완 전문가 최종 = 마지막 라운드({c}) 의 best (라운드 best 는 val r)", "per_cycle": per, "chosen_cycle": c,
           "eval_ckpt": per[c]["eval_ckpt"], "val_cx_r": per[c]["best"]["val_cx_r"], "val_cx_r_top1": per[c]["best"]["val_cx_r_top1"],
           "val_cx_e0": per[c]["best"]["val_cx_e0"]}
    (R / "final.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); return out


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if c == "prep": print(prep(a[0], int(a[1]), a[2], int(a[3]), a[4], a[5], a[6] if len(a) > 6 else ""))
    elif c == "best":
        r = best(a[0], a[1]); print(json.dumps({"best": r["best"]}, ensure_ascii=False))
    elif c == "record":
        r = L.record_round(a[0], METHOD, int(a[1]), a[2] if len(a) > 2 else "")
        print(json.dumps({"pass": r["pass"], "n_tail": r["n_tail_scenes"], "overlap": r["overlap_with_prev_rounds"], "checks": {q: v for q, v in r["checks"].items() if isinstance(v, bool)}}, ensure_ascii=False))
        sys.exit(0 if r["pass"] else 1)
    elif c == "final":
        r = final(a[0]); print(r["chosen_cycle"], r["val_cx_r"], r["eval_ckpt"])
    else: raise SystemExit(c)
