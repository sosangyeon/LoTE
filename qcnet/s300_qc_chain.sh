#!/bin/bash
# (2026-12-04 s300, QCNet) 한 칸 × 한 방법 체인. SPEC = /media/user/서도현7/TB_SCI/s300/SPEC.md. test 는 어떤 단계에서도 평가하지 않는다.
#   fend      : 라벨 1회 → c1(워밍업 = 전 epoch) · c2(λ 1) · c3(λ 0.2), 33·33·34 epoch, 시작 θ0 → 직전 사이클 best. 최종 = 사이클 best 중 val minADE@5 최소.
#   gal       : 사이클 k: 채굴(Remain 상위 1 %, 가중치 = θ0/직전 best) → LCSim 생성(galtraj) → 속도 보정 A·AH2 → init + 누적 생성분으로 전체 가중치 학습(+재표집). 33·33·34.
#   ours_ex   : gal 과 같은 채굴·생성·속도 보정. 학습만 "θ0 고정 + LoRA r4 α2", 라운드 r ≥ 2 는 직전 라운드 best 의 LoRA A·B 를 적재해 이어서 학습.
#   ours_base : θ0 고정 + LoRA r4 α2, init 데이터, 100 epoch(라운드·생성 없음).
#   best 기준(모든 방법) = val.jsonl(평가기 식·dyn) 전체 최소, epoch 0(학습 전) 포함 — s300_qc_lib.py best.
# 완료 표지 <RUN>/marks/*.done (있으면 건너뜀). 실패하면 그 자리에서 멈춘다(지우지 않음).
# 사용: s300_qc_chain.sh <ds> <fend|gal|ours_ex|ours_base> [smoke]      (smoke = 라운드당 2 epoch, 폴더·arm 이름에 _smoke)
set -u
DS=$1; M=$2; MODE=${3:-}
S3=/media/user/서도현7/TB_SCI/s300; H=$S3/qcnet; RQ=/media/user/서도현7/QCNet_ours_v7; FG=$RQ/FEND_GALTraj
PY=/home/user/anaconda3/envs/QCNet/bin/python; L=/media/user/서도현7/FEND_GALTraj/experiments/_code/run_with_ledger.sh
QENG=$RQ/ijat/gal/models/predictors/qcnet/gal_qcnet/highD/_qcnet_patched
if [ "$MODE" = smoke ]; then SMK=_smoke; EPS=(2 2 2); BEP=2; else SMK=; EPS=(33 33 34); BEP=100; fi
case $DS in ind_dyn) GIB=${GIB:-64};; lis_multi|lis_ny) GIB=${GIB:-20};; *) echo "DS $DS 없음"; exit 2;; esac
RUN=$S3/runs/qcnet/$DS/$M$SMK; mkdir -p $RUN/logs $RUN/marks; LN=s3qc${SMK}_${M}_$DS
say(){ echo "[$(date '+%F %T')] $DS $M$SMK $*" | tee -a $RUN/chain.log; }
done_(){ test -f $RUN/marks/$1.done; }
mark(){ date '+%F %T' > $RUN/marks/$1.done; }
lib(){ $PY $H/s300_qc_lib.py "$@"; }
jget(){ $PY -c "import json,sys;o=json.load(open(sys.argv[1]));[o:=o[k] for k in sys.argv[2:]];print(o)" "$@"; }
T0=$(lib theta0 $DS) || { say "θ0 없음"; exit 2; }
say "시작 (θ0 $T0 · epoch ${EPS[*]} · 원장 ${GIB}GiB)"

# train <이름> <launch.sh> <출력 폴더> : 원장 경유 학습 1회
train(){ local N=$1 LS=$2 OUT=$3
  [ -e $OUT/lightning_logs ] && { say "$N 출력 폴더에 이전 학습 흔적(덮어쓰기 금지): $OUT"; return 9; }
  say "$N 학습 시작 → $OUT"
  bash $L ${LN}_$N $GIB -- bash $LS > $OUT/logs/train.log 2>&1; local rc=$?
  say "$N 학습 rc=$rc"; return $rc; }

case $M in
ours_base)
  OUT=$RUN/run
  if ! done_ train; then
    LS=$(lib base $DS $OUT $BEP 2>$RUN/logs/prep.err) || { say "준비 실패 $(tail -2 $RUN/logs/prep.err)"; exit 4; }
    train base $LS $OUT || exit 5
    test -f $OUT/done.json || { say "done.json 없음"; exit 5; }
    mark train
  fi
  B=$(lib best $OUT $T0 lora) || { say "best 판정 실패"; exit 6; }; say "best $B"
  cp $OUT/round_best.json $RUN/final.json;;

fend)
  LAB=$RUN/labels.pt
  if ! done_ labels; then
    say "라벨 빌드 시작"
    python3 $RQ/run/fend_qc_lib.py labels $DS $LAB > $RUN/logs/labels_cmd.sh || exit 3
    ( cd $QENG && export PYTHONPATH="$RQ/run/topo_site:$FG:$QENG" PV7_TOPO=1 PV7_TOPO_LOG=$RUN/logs/topo_patch.jsonl && bash $L ${LN}_labels 8 -- bash $RUN/logs/labels_cmd.sh > $RUN/logs/labels.log 2>&1 )
    rc=$?; say "라벨 rc=$rc"; [ $rc = 0 ] && [ -f $LAB ] || exit 3
    mark labels
  fi
  INIT=$T0; INIT_EVAL=$T0
  for K in 1 2 3; do
    EP=${EPS[$((K-1))]}; OUT=$RUN/c$K
    if [ $K = 1 ]; then WARM=$EP; LAM=1.0; elif [ $K = 2 ]; then WARM=0; LAM=1.0; else WARM=0; LAM=0.2; fi
    if ! done_ c$K; then
      test -f "$INIT" || { say "c$K 시작 가중치 없음 $INIT"; exit 3; }
      LS=$(lib fend $DS $K "$INIT" $OUT $EP $WARM $LAM $LAB 2>$RUN/logs/c$K.prep.err) || { say "c$K 준비 실패 $(tail -2 $RUN/logs/c$K.prep.err)"; exit 4; }
      say "c$K ($EP epoch, warm-up $WARM, λ $LAM, 시작 $INIT)"
      ( cd $QENG && export PYTHONPATH="$RQ/run/topo_site:$FG:$QENG" PV7_TOPO=1 PV7_TOPO_LOG=$RUN/logs/topo_patch.jsonl && train c$K $LS $OUT ) || exit 5
      test -f $OUT/best_ckpt.txt || { say "c$K best_ckpt.txt 없음"; exit 5; }
      mark c$K
    fi
    B=$(lib best $OUT "$INIT" fend) || { say "c$K best 판정 실패"; exit 6; }; say "c$K best $B"
    E=$(jget $OUT/round_best.json best epoch)
    if [ "$E" != 0 ]; then INIT=$(jget $OUT/round_best.json lightning_best_ckpt); INIT_EVAL=$(jget $OUT/round_best.json lightning_best_clean); fi
    echo "{\"cycle\": $K, \"train_ckpt\": \"$INIT\", \"eval_ckpt\": \"$INIT_EVAL\"}" > $OUT/cycle_best_ckpt.json
  done;;

gal|ours_ex)
  ARM=$(lib arm $DS $M $SMK); ARMD=$FG/experiments/$ARM
  OVF=$H/spec/overrides_${ARM#${DS}_qcnet_galtraj_}.yaml
  test -f $OVF || { say "오버라이드 없음 $OVF"; exit 2; }
  if [ ! -e $ARMD ]; then mkdir -p $RUN/arm && ln -s $RUN/arm $ARMD || { say "arm 링크 실패"; exit 2; }; fi
  [ "$(readlink -f $ARMD)" = "$(readlink -f $RUN/arm)" ] || { say "arm 폴더가 이 실행 것이 아님: $ARMD"; exit 2; }
  export GAL_ARM=${ARM#${DS}_qcnet_}; export FEND_SPEC_OVERRIDES=$OVF
  export PYTHONPATH="$RQ/run/topo_site:$FG:$QENG"; export PV7_TOPO=1; export PV7_TOPO_LOG=$RUN/logs/topo_patch.jsonl
  cd $FG
  INIT=$T0; LORA=; KIND=full; [ $M = ours_ex ] && KIND=lora
  for K in 1 2 3; do
    EP=${EPS[$((K-1))]}; VER=E_gal_v$K; A=$ARMD/outputs; OUT=$RUN/r$K/train
    if ! done_ c$K.aug; then
      test -f "$INIT" || { say "r$K 채굴 가중치 없음 $INIT"; exit 3; }
      say "r$K 채굴·생성 시작 (가중치 $INIT)"
      bash $L ${LN}_aug_c$K 18 -- $PY experiments/_code/qcnet_machine/run_cycle.py --dataset $DS --method galtraj --version $VER --qcnet_ckpt "$INIT" --skip_retrain > $RUN/logs/c$K.aug.log 2>&1
      rc=$?; say "r$K 채굴·생성 rc=$rc"; [ $rc = 0 ] || exit 3
      mark c$K.aug
    fi
    if ! done_ c$K.vel; then
      for V in A AH2; do $PY $RQ/run/gal_qc_velfix_$V.py $DS $VER > $RUN/logs/c$K.vel$V.log 2>&1 || { say "r$K 속도 보정 $V 실패"; exit 3; }; done
      say "r$K 속도 보정 끝 $(tail -1 $RUN/logs/c$K.velAH2.log | cut -c1-200)"; mark c$K.vel
    fi
    if ! done_ c$K.rec; then
      R=$(lib record $DS $M $K $SMK 2>$RUN/logs/c$K.rec.err); rc=$?; say "r$K 채굴·생성 기록 rc=$rc $(echo "$R" | cut -c1-900)"
      [ $rc = 0 ] || { say "r$K 채굴·생성 관문 실패 $(tail -2 $RUN/logs/c$K.rec.err)"; exit 3; }
      mark c$K.rec
    fi
    if ! done_ c$K.train; then
      if [ $M = gal ]; then LS=$(lib gal $DS $K "$INIT" $OUT $EP $SMK 2>$RUN/logs/c$K.prep.err)
      else LS=$(lib ex $DS $K $OUT $EP "$LORA" "$([ -n "$LORA" ] && echo "$INIT")" $SMK 2>$RUN/logs/c$K.prep.err); fi
      [ $? = 0 ] || { say "r$K 학습 준비 실패 $(tail -2 $RUN/logs/c$K.prep.err)"; exit 4; }
      train r$K $LS $OUT || exit 5
      test -f $OUT/done.json || { say "r$K done.json 없음"; exit 5; }
      mark c$K.train
    fi
    B=$(lib best $OUT "$INIT" $KIND) || { say "r$K best 판정 실패"; exit 6; }; say "r$K best $B"
    cp $OUT/round_best.json $RUN/r$K/round_best.json
    INIT=$(jget $OUT/round_best.json best_merged_ckpt)
    [ $M = ours_ex ] && LORA=$(jget $OUT/round_best.json best_lora_state)
  done;;
*) echo "방법 $M 없음"; exit 2;;
esac

# ── 최종 선택 기록 ──
if [ $M != ours_base ]; then
$PY - $RUN $M <<'PYE' || { say "최종 선택 실패"; exit 7; }
import json, sys
from pathlib import Path
R, M = Path(sys.argv[1]), sys.argv[2]; per = {}
for k in (1, 2, 3):
    d = R / (f"c{k}" if M == "fend" else f"r{k}/train"); rb = json.load(open(d / "round_best.json"))
    per[f"c{k}"] = {"best": rb["best"], "best_excl0": rb["best_excl0"], "epoch0": rb["epoch0"], "train_ckpt": rb["best_merged_ckpt"], "lightning_best_ckpt": rb["lightning_best_ckpt"],
                    "lightning_best_eval_ckpt": rb.get("lightning_best_clean", rb["lightning_best_ckpt"])}
    if M == "fend": per[f"c{k}"]["eval_ckpt"] = json.load(open(d / "cycle_best_ckpt.json"))["eval_ckpt"]
    else: per[f"c{k}"]["eval_ckpt"] = rb["best_merged_ckpt"]
    if "best_lora_state" in rb: per[f"c{k}"]["lora_state"] = rb["best_lora_state"]
if M == "ours_ex":
    ch, rule = "c3", "전문가 최종 = 라운드 3 의 best (SPEC 3절)"
else:
    ch = min(per, key=lambda c: (per[c]["best"]["val_minADE5"], c)); rule = "사이클별 best 중 val minADE@5 최소, 동률 이른 사이클 (SPEC 1·2절)"
x0 = min(per, key=lambda c: (per[c]["best_excl0"]["val_minADE5"], c))
out = {"rule": rule, "per_cycle": per, "chosen_cycle": ch, "eval_ckpt": per[ch]["eval_ckpt"], "val_minADE5": per[ch]["best"]["val_minADE5"], "val_top1at5": per[ch]["best"]["val_top1at5"],
       "참고_epoch0_제외(옛 규칙: epoch≥1 만)": {"chosen_cycle": x0, "eval_ckpt": per[x0]["lightning_best_eval_ckpt"], "val_minADE5": per[x0]["best_excl0"]["val_minADE5"], "val_top1at5": per[x0]["best_excl0"]["val_top1at5"]}}
(R / "final.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(ch, out["val_minADE5"], out["eval_ckpt"])
PYE
fi
say "최종 $(jget $RUN/final.json $([ $M = ours_base ] && echo best || echo chosen_cycle))"; say "S300_DONE"
