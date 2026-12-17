"""(2026-12-11 ablation) QCNet plain expert, 1 round x 100 epochs, same learning rate / LoRA parts as the registered ours_cx1r cell.
Writes (new files only, nothing existing is modified):
  qcnet/ex1r_lib.py            prep / best / record / final for method ours_ex1r_lr<tag>[dec]
  qcnet/s300_ex1r_chain.sh     copy of s300_cx1r_lrpt_chain.sh: mining = original run_cycle.py, trainer = qcnet_s300_trainer.py (no --cx_*), best = val minADE5
  qcnet/spec/overrides_s300ex1rlr<tag>[dec].yaml"""
import re
from pathlib import Path
H = Path("/media/user/서도현7/TB_SCI/s300/qcnet")
LIB = '''"""(2026-12-11 ablation) QCNet 일반 전문가 1라운드판(ours_ex1r_lr<tag>[dec]) 준비·best·기록. s300_qc_lib.py 를 무수정 import.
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
    if LR: L.setp(p, "--lr", LR)
    p += [["--vc_reuse_only", "0"], ["--s3_lora_states", "1"]] + [list(x) for x in EXTRA]
    assert head[-1].endswith("qcnet_vanilla_const_trainer.py"); head2 = head[:-1] + [L.TRAINER_S3]
    df = L.diff(ref, p, ref_launch=str(f), ref_launch_sha256=sha, trainer=[head[-1], L.TRAINER_S3], note="기준 = 10-22 @van 전문가(ours_ex 와 같은 기준·같은 학습기). 다른 점 = 1라운드 100 epoch, --lr, LoRA 부분")
    L.check_diff(df, ("--root", "--train_raw_dir", "--default_root_dir", "--max_epochs", "--T_max", "--init_ckpt", "--vc_save_all") + (("--lr",) if LR else ()), ("--vc_reuse_only", "--s3_lora_states") + tuple(x[0] for x in EXTRA))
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
'''
def rep(s, a, b):
    assert s.count(a) == 1, (s.count(a), a); return s.replace(a, b)
s = (H / "s300_cx1r_lrpt_chain.sh").read_text()
s = rep(s, "#!/bin/bash\n", "#!/bin/bash\n# (2026-12-11 ablation 사본: 일반 전문가 1라운드판 ours_ex1r — 채굴 = 원 run_cycle.py, 학습 = ex1r_lib.py prep(qcnet_s300_trainer, --cx_* 없음), best = val minADE5. 인자 <ds> <lr태그> [dec])\n")
s = rep(s, 'PT=$3; MODE=${4:-}; case $PT in dec) PARTS=decoder;; *) echo "부분 태그 dec"; exit 2;; esac;', 'PT=${3:-}; MODE=${4:-}; case "$PT" in "") PARTS=;; dec) PARTS=decoder;; *) echo "부분 태그 dec"; exit 2;; esac;')
s = rep(s, 'CX_EXTRA="--cx_reg=closest --cx_beta=0.5 --cx_lamL=1.0 --cx_rho=0.95 --vc_lora_parts=$PARTS"', 'CX_EXTRA="${PARTS:+--vc_lora_parts=$PARTS}"')
s = rep(s, 'cx(){ $PY $H/cx_lib.py "$@"; }', 'cx(){ $PY $H/ex1r_lib.py "$@"; }')
s = rep(s, "$PY $H/cx_run_cycle.py --dataset", "$PY experiments/_code/qcnet_machine/run_cycle.py --dataset")
s, n = re.subn(r"    CM=\$ARMD/outputs/\$VER/predict/cx_mine\.json\n.*?\nPYE\n", "", s, flags=re.S); assert n == 1, n
s, n = re.subn(r"[^\n]*cx_check\.json[^\n]*\n", "", s); assert n == 1, n
s = s.replace("cx1r", "ex1r")
dst = H / "s300_ex1r_chain.sh"; assert not dst.exists() and not (H / "ex1r_lib.py").exists()
dst.write_text(s); (H / "ex1r_lib.py").write_text(LIB)
for t in ("lr3e3", "lr1e3dec"):
    y = H / f"spec/overrides_s300ex1r{t}.yaml"; assert not y.exists(); y.write_text(f"# (2026-12-11 ablation, QCNet 일반 전문가 1라운드판) method.yaml 값 그대로. 바꾼 줄 = arm_suffix 하나.\narm_suffix: _s300ex1r{t}\n")
print("written")
