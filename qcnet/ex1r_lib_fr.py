"""(2026-12-11 ablation) QCNet 일반 전문가 1라운드판(ours_ex1r_lr<tag>[dec]) 준비·best·기록. s300_qc_lib.py 를 무수정 import.
ours_ex(prep_ex) 와 다른 점 = 방법·arm 이름, --lr(CX_LR), CX_EXTRA(--vc_lora_parts). 학습기 = qcnet_s300_trainer.py (ours_ex 와 같음, --cx_* 없음). best = val minADE5 (L.round_best)."""
import json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import s300_qc_lib as L                                                                       # noqa: E402
METHOD = os.environ["CX_METHOD"]; assert METHOD.startswith("ours_ex1r"), METHOD
L.ARM_SUFFIX[METHOD] = os.environ["CX_ARM_SUFFIX"]
LR = os.environ.get("CX_LR", ""); EXTRA = [x.split("=", 1) for x in os.environ.get("CX_EXTRA", "").split()]


def prep(ds, k, out, ep, smoke=""):
    assert int(k) == 1, "1라운드 전용"
    arm = L.arm_name(ds, METHOD, smoke); f, sha, head, ref = L._van13(ds, "EX"); p = [list(x) for x in ref]; st = L.stage(ds, arm, k)
    for key, v in (("--root", st["train_root"]), ("--train_raw_dir", st["train_raw"]), ("--default_root_dir", out), ("--max_epochs", ep), ("--T_max", ep), ("--init_ckpt", L.theta0(ds)), ("--vc_save_all", "0")):
        L.setp(p, key, v)
    if LR: L.setp(p, "--lr", LR); L.setp(p, "--vc_lora_r", os.environ["CX_RANK"]); L.setp(p, "--vc_lora_alpha", str(int(os.environ["CX_RANK"]) / 2))   # (12-14 전체 랭크 arm: 배율 α/r = 0.5 유지)
    p += [["--vc_reuse_only", "0"], ["--s3_lora_states", "1"]] + [list(x) for x in EXTRA]
    assert head[-1].endswith("qcnet_vanilla_const_trainer.py"); head2 = head[:-1] + [L.TRAINER_S3]
    df = L.diff(ref, p, ref_launch=str(f), ref_launch_sha256=sha, trainer=[head[-1], L.TRAINER_S3], note="기준 = 10-22 @van 전문가(ours_ex 와 같은 기준·같은 학습기). 다른 점 = 1라운드 100 epoch, --lr, LoRA 부분")
    L.check_diff(df, ("--root", "--train_raw_dir", "--default_root_dir", "--max_epochs", "--T_max", "--init_ckpt", "--vc_save_all", "--vc_lora_r", "--vc_lora_alpha") + (("--lr",) if LR else ()), ("--vc_reuse_only", "--s3_lora_states") + tuple(x[0] for x in EXTRA))
    return L._write(out, L.quote_cmd(head2, L.flat(p)), df, {"ds": ds, "method": METHOD, "extra": EXTRA, "lr": LR, "round": 1, "theta0": L.theta0(ds), "epochs": int(ep), **st, "argv": L.flat(p)})


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if c == "prep": print(prep(a[0], int(a[1]), a[2], int(a[3]), a[6] if len(a) > 6 else ""))
    elif c == "best":
        r = L.round_best(a[0], a[1], "lora"); print(json.dumps({"best": r["best"]}, ensure_ascii=False))
    elif c == "record":
        r = L.record_round(a[0], METHOD, int(a[1]), a[2] if len(a) > 2 else "")
        print(json.dumps({"pass": r["pass"], "n_tail": r["n_tail_scenes"], "checks": {q: v for q, v in r["checks"].items() if isinstance(v, bool)}}, ensure_ascii=False)); sys.exit(0 if r["pass"] else 1)
    elif c == "final":
        R = Path(a[0]); rb = json.load(open(R / "r1/train/round_best.json"))
        out = {"rule": "일반 전문가 1라운드판 최종 = 라운드 1 best (val minADE5, epoch 0 포함)", "chosen_cycle": "c1", "eval_ckpt": rb["best_merged_ckpt"], "lora_state": rb["best_lora_state"], "best": rb["best"], "epoch0": rb["epoch0"]}
        (R / "final.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print("c1", rb["best"]["val_minADE5"], out["eval_ckpt"])
    else: raise SystemExit(c)
