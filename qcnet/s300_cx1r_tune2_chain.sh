#!/bin/bash
# (2026-12-15 second tuning copy: T2TAG appended to the names, T2X = extra trainer arguments placed last)
: ${T2TAG:?T2TAG}
# (2026-12-15 tuning copy of s300_cx1r_col_chain.sh: tags r1 = rho 1.0, dc = decoder-only LoRA; collision term off)
# (2026-12-14 C2 ablation 사본: r 학습의 요소 하나를 끈 arm — 원본과 다른 점 = 태그 nh|ns|nr 에 따른 CX_EXTRA / CX_NOSIGNAL, 방법·arm 이름 끝에 태그)
# (2026-12-14 ablation 사본: 전체 랭크 arm — 원본과 다른 점 = CX_EXTRA 에 --vc_lora_r=128 --vc_lora_alpha=64, 방법·arm 이름 끝에 fr)
# (2026-12-07 사본: ours_v1 1라운드 이식판 ours_cx1r — 원본 s300_cx_chain.sh 와 다른 점 = 방법 이름·arm·1라운드 100 epoch·CX_EXTRA(regC·β·λL·ρ)) (2026-12-05, QCNet 보완 전문가 ours_cx) 한 칸 체인. PLAN_complement_expert_20261204.md 6절. test 는 어떤 단계에서도 평가하지 않는다.
#   s300_qc_chain.sh 의 gal|ours_ex 갈래와 같은 순서(채굴 → 생성 → 속도 보정 A·AH2 → 기록 → 학습 → best). 다른 점:
#     채굴 = cx_run_cycle.py (step1 점수 = r, 가중치 = 직전 라운드 best 병합 / 라운드 1 θ0, CX_THETA0 = θ0)
#     학습 = cx_lib.py prep (qcnet_cx_trainer.py + --cx_* 4개), 라운드 ≥ 2 는 직전 best 의 LoRA 상태·병합 체크포인트로 이어서
#     best = cx_lib.py best (val r 최소, epoch 0 포함) → cx_merge 로 병합 체크포인트
# 완료 표지 <RUN>/marks/*.done. 실패하면 그 자리에서 멈춘다(지우지 않음).
# 사용: s300_cx_chain.sh <ds> [smoke]      (smoke = 라운드당 2 epoch, 폴더·arm 이름에 _smoke)
set -u
DS=$1; LT=$2; TG=$3; MODE=${4:-}; case $TG in nh) C2X="--cx_reg=closest --cx_beta=0.5 --cx_lamL=0.0 --cx_rho=0.95";; ns) C2X="--cx_reg=closest --cx_beta=0.0 --cx_lamL=1.0 --cx_rho=0.95";; nr) C2X="--cx_reg=closest --cx_beta=0.5 --cx_lamL=1.0 --cx_rho=0.95"; export CX_NOSIGNAL=1;; r1) C2X="--cx_reg=closest --cx_beta=0.5 --cx_lamL=1.0 --cx_rho=1.0";; dc) C2X="--cx_reg=closest --cx_beta=0.5 --cx_lamL=1.0 --cx_rho=0.95 --vc_lora_parts=decoder";; *) echo "tag nh|ns|nr"; exit 2;; esac; case $LT in 3e4) export CX_LR=3e-4;; 1e3) export CX_LR=1e-3;; 3e3) export CX_LR=3e-3;; *) echo "lr 태그 3e4|1e3|3e3"; exit 2;; esac; M=ours_cx1r_lr${LT}${TG}${T2TAG}   # (12-07 lr sweep 사본)
export CX_METHOD=ours_cx1r_lr${LT}${TG}${T2TAG} CX_ARM_SUFFIX=_s300cx1rlr${LT}${TG}${T2TAG} CX_EXTRA="$(echo "$C2X" | sed "${T2SED:-s/^//}")"
S3=/media/user/서도현7/TB_SCI/s300; H=$S3/qcnet; RQ=/media/user/서도현7/QCNet_ours_v7; FG=$RQ/FEND_GALTraj
PY=/home/user/anaconda3/envs/QCNet/bin/python; L=/media/user/서도현7/FEND_GALTraj/experiments/_code/run_with_ledger.sh
QENG=$RQ/ijat/gal/models/predictors/qcnet/gal_qcnet/highD/_qcnet_patched
if [ "$MODE" = smoke ]; then SMK=_smoke; EPS=(2); else SMK=; EPS=(100); fi
case $DS in ind_dyn) GIB=${GIB:-64};; lis_multi|lis_ny) GIB=${GIB:-20};; *) echo "DS $DS 없음"; exit 2;; esac
RUN=$S3/runs/qcnet/$DS/$M$SMK; mkdir -p $RUN/logs $RUN/marks; LN=s3cx1rlr${LT}${TG}${T2TAG}${SMK}_$DS
say(){ echo "[$(date '+%F %T')] $DS $M$SMK $*" | tee -a $RUN/chain.log; }
done_(){ test -f $RUN/marks/$1.done; }
mark(){ date '+%F %T' > $RUN/marks/$1.done; }
cx(){ $PY $H/cx_lib_t2.py "$@"; }
jget(){ $PY -c "import json,sys;o=json.load(open(sys.argv[1]));[o:=o[k] for k in sys.argv[2:]];print(o)" "$@"; }
T0=$($PY $H/s300_qc_lib.py theta0 $DS) || { say "θ0 없음"; exit 2; }
say "시작 (CX_EXTRA $CX_EXTRA · θ0 $T0 · epoch ${EPS[*]} · 원장 ${GIB}GiB)"

ARM=${DS}_qcnet_galtraj_s300cx1rlr${LT}${TG}${T2TAG}${SMK//_/}; [ -n "$SMK" ] && export CX_ARM_SUFFIX=_s300cx1rlr${LT}${TG}${T2TAG}; ARMD=$FG/experiments/$ARM
OVF=$H/spec/overrides_${ARM#${DS}_qcnet_galtraj_}.yaml
test -f $OVF || { say "오버라이드 없음 $OVF"; exit 2; }
if [ ! -e $ARMD ]; then mkdir -p $RUN/arm && ln -s $RUN/arm $ARMD || { say "arm 링크 실패"; exit 2; }; fi
[ "$(readlink -f $ARMD)" = "$(readlink -f $RUN/arm)" ] || { say "arm 폴더가 이 실행 것이 아님: $ARMD"; exit 2; }
export GAL_ARM=${ARM#${DS}_qcnet_}; export FEND_SPEC_OVERRIDES=$OVF; export CX_THETA0=$T0
export PYTHONPATH="$RQ/run/topo_site:$FG:$QENG"; export PV7_TOPO=1; export PV7_TOPO_LOG=$RUN/logs/topo_patch.jsonl
cd $FG
INIT=$T0; LORA=
for K in $(seq 1 ${#EPS[@]}); do
  EP=${EPS[$((K-1))]}; VER=E_gal_v$K; OUT=$RUN/r$K/train
  if ! done_ c$K.aug; then
    test -f "$INIT" || { say "r$K 채굴 가중치 없음 $INIT"; exit 3; }
    say "r$K 채굴(r)·생성 시작 (전문가 $INIT)"
    bash $L ${LN}_aug_c$K 18 -- $PY $H/cx_run_cycle.py --dataset $DS --method galtraj --version $VER --qcnet_ckpt "$INIT" --skip_retrain > $RUN/logs/c$K.aug.log 2>&1
    rc=$?; say "r$K 채굴·생성 rc=$rc"; [ $rc = 0 ] || exit 3
    CM=$ARMD/outputs/$VER/predict/cx_mine.json
    $PY - "$CM" "$INIT" "$T0" <<'PYE' || { say "r$K cx 채굴 기록 불일치"; exit 3; }
import json, sys
from pathlib import Path
o = json.load(open(sys.argv[1])); E, T = Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
assert Path(o["ckpt_expert"]).resolve() == E and Path(o["ckpt_theta0"]).resolve() == T, (o["ckpt_expert"], o["ckpt_theta0"])
assert o["check_expert_is_theta0_r_eq_e0"] in (True, None), o
print("cx 채굴", {k: o[k] for k in ("n_scenarios", "agent_mean_r", "agent_mean_e0", "expert_slot_used_frac", "U_frac", "expert_is_theta0")})
PYE
    mark c$K.aug
  fi
  if ! done_ c$K.vel; then
    for V in A AH2; do $PY $RQ/run/gal_qc_velfix_$V.py $DS $VER > $RUN/logs/c$K.vel$V.log 2>&1 || { say "r$K 속도 보정 $V 실패"; exit 3; }; done
    say "r$K 속도 보정 끝 $(tail -1 $RUN/logs/c$K.velAH2.log | cut -c1-200)"; mark c$K.vel
  fi
  if ! done_ c$K.rec; then
    R=$(cx record $DS $K $SMK 2>$RUN/logs/c$K.rec.err); rc=$?; say "r$K 채굴·생성 기록 rc=$rc $(echo "$R" | cut -c1-700)"
    [ $rc = 0 ] || { say "r$K 채굴·생성 관문 실패 $(tail -2 $RUN/logs/c$K.rec.err)"; exit 3; }
    mark c$K.rec
  fi
  if ! done_ c$K.train; then
    LS=$(cx prep $DS $K $OUT $EP "$LORA" "$([ -n "$LORA" ] && echo "$INIT")" $SMK 2>$RUN/logs/c$K.prep.err) || { say "r$K 학습 준비 실패 $(tail -2 $RUN/logs/c$K.prep.err)"; exit 4; }
    [ -e $OUT/lightning_logs ] && { say "r$K 출력 폴더에 이전 학습 흔적: $OUT"; exit 5; }
    say "r$K 학습 시작 → $OUT ($EP epoch)"
    bash $L ${LN}_r$K $GIB -- bash $LS > $OUT/logs/train.log 2>&1; rc=$?; say "r$K 학습 rc=$rc"; [ $rc = 0 ] || exit 5
    test -f $OUT/done.json || { say "r$K done.json 없음"; exit 5; }
    test -f $OUT/cx_check.json && [ "$(jget $OUT/cx_check.json pass)" = True ] || { say "r$K cx_check 실패/없음"; exit 5; }
    mark c$K.train
  fi
  B=$(cx best $OUT "$INIT" 2>$RUN/logs/c$K.best.err) || { say "r$K best 판정 실패 $(tail -2 $RUN/logs/c$K.best.err)"; exit 6; }; say "r$K best $B"
  cp $OUT/round_best.json $RUN/r$K/round_best.json
  INIT=$(jget $OUT/round_best.json best_merged_ckpt); LORA=$(jget $OUT/round_best.json best_lora_state)
done
F=$(cx final $RUN) || { say "최종 선택 실패"; exit 7; }; say "최종 $F"; say "S300_DONE"
