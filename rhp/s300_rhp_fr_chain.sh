#!/bin/bash
# (2026-12-14 ablation 사본: 전체 랭크 arm — s300_rhp_ex1r_chain.sh 와 다른 점 = LoRA 랭크 128·α 64(배율 0.5 동일), 출력·arm 태그 끝에 fr)
# (2026-12-11 ablation 사본: 단계 ex1r 추가 = 일반 전문가 1라운드 x 100 epoch. RHP_LT(빈 값 = 1e-4)·RHP_PT(빈 값 = g,f,gda). 채굴 = port_step1_mine.py, 학습 = rhp_v7_train_cx.py --cx 0)
# (2026-12-08 사본: LoRA 부분 시험 — RHP_LT 와 RHP_PT(gda = gda 에만 LoRA) 필요)
# (2026-12-07 사본: ours_v1 1라운드 이식 단계 cx1r 추가 — 채굴 = port_step1_mine_cx.py(θ0 π 상위 5 minADE = r), 학습 = rhp_v7_train_cx.py --cx 1(β 0.5·λL 1.0·ρ 0.95, best = val r), 1라운드 × 100 epoch. 나머지 단계는 원본과 같음)
# (2026-12-04 s300, RHP) SPEC.md 1~4절 체인 — FEND · GAL · ours 꼬리 전문가(LoRA 방식 B) · ours 기본 판 · val 평가/덤프. test 단계 없음(이 파일은 test 를 부르지 않는다).
#   시작 = θ0 (runs/rhp/<ds>/vanilla/ckpt/best200_* → theta0 보기 폴더) · 사이클/라운드 길이 33·33·34 · best = val minADE@5 (평가기와 같은 dyn 표본, epoch 0 포함)
#   기존 단계 스크립트 그대로 사용: port_step1_mine.py · gal_aug.sh(step3·4·5·필터·속도 보정) · gal_build_train.py · train_rhp_gal.py · train_rhp_fend.py · rhp_v7_train.py · rhp_van_run.py(+rhp_plugin_eval.py·tx_dump.py)
#   생성 산출물은 gal_aug.sh 규약대로 $RQ/FEND_GALTraj/experiments/<ds>_rhp_<GAL_ARM>/outputs (GAL_ARM = galtraj_galrhp_s300gal / galtraj_galrhp_s300ex, 스모크는 뒤에 smoke)
# 사용: bash s300_rhp_chain.sh <ds> <단계...>     단계 = theta0 | fend | gal | expert | base | eval | plan
#   스모크: S300_SMOKE=1 (라운드당 2 epoch, 출력 runs/rhp/_smoke/<ds>, θ0 는 정식 보기 폴더 그대로)
set -u
DS=${1:?ds}; shift; STAGES="$*"
RLT=${RHP_LT:-}; case "$RLT" in "") RLR=1e-4;; 3e4) RLR=3e-4;; 1e3) RLR=1e-3;; 3e3) RLR=3e-3;; *) exit 2;; esac; RPT=${RHP_PT:-}; case "$RPT" in "") RPARTS=g,f,gda;; gda) RPARTS=gda;; *) exit 2;; esac; LTS=${RLT:+lr$RLT}${RPT}fr   # (12-07 lr sweep 사본: cx1r 단계만, 출력 cx1rlr<tag>, arm s300cx1rlr<tag>) (12-08 부분 사본: 태그 뒤에 부분 태그, --v7_lora_parts)
case $DS in ind_dyn|lis_multi|lis_ny) ;; *) echo "DS $DS 없음"; exit 2;; esac
ROOT=/media/user/서도현7; RQ=$ROOT/RHP_ours_v7; FG=$RQ/FEND_GALTraj; OFG=$ROOT/FEND_GALTraj
PY=/home/user/anaconda3/envs/QCNet/bin/python; L=$OFG/experiments/_code/run_with_ledger.sh
S=$ROOT/TB_SCI/s300; HERE=$S/rhp; TOOLS=$HERE/s300_tools.py; SMOKE=${S300_SMOKE:-0}
if [ "$SMOKE" = 1 ]; then R=$S/runs/rhp/_smoke/$DS; SFX=smoke; EPS=(2 2 2); EPB=2; else R=$S/runs/rhp/$DS; SFX=""; EPS=(33 33 34); EPB=100; fi
if [ "$SMOKE" = 1 ]; then EPS1=(2); else EPS1=(100); fi                                     # (12-07) cx1r = 1라운드
T0=$S/runs/rhp/$DS/theta0; VAN=$S/runs/rhp/$DS/vanilla
export OMP_NUM_THREADS=8 IJAT_ROOT=$ROOT/ijat
mkdir -p $R; say(){ echo "[$(date '+%F %T')] rhp $DS${SFX:+ ($SFX)} $*" | tee -a $R/chain.log; }
# 명령 기록 + 실행: X <log> <명령...>  (argv 를 cmds.log 에 한 줄로 남김)
X(){ local LOG=$1; shift; echo "[$(date '+%F %T')] $*" >> $R/cmds.log; "$@" > $LOG 2>&1; }
need_t0(){ for s in g f gda; do test -f $T0/ckpt/best_$s.tar || { say "θ0 없음 $T0/ckpt/best_$s.tar (먼저 theta0 단계)"; exit 3; }; done; }
LORA_ARGS="--seed 2024 --rhp_lr 1e-4 --ego_bs 128 --item_cache 1 --threads 8 --v7_resamp 1 --v7_lora_r 128 --v7_lora_alpha 64 --v7_best_dyn 1 --v7_best_e0 1 --v7_save_lora_all 1"

# ── FEND (SPEC 1): 라벨 = 기존 실행과 같은 파일 · c1 워밍업(사이클 전체) · c2 λ 1.0 · c3 λ 0.2 ──
do_fend(){
  local M=$R/fend LAB INIT SIN i C EP WARM LAM OUT rc; mkdir -p $M; LAB=$M/labels.pt; need_t0
  if [ ! -f $M/labels.done ]; then
    cp -p $RQ/runs/fendrhp_p50/$DS/labels.pt $LAB && $PY $TOOLS fendlabel $DS $LAB > $M/labels.log 2>&1 || { say "fend 라벨 확인 실패"; return 2; }; date > $M/labels.done
  fi
  INIT=$T0/ckpt; SIN=""
  for i in 1 2 3; do C=c$i; EP=${EPS[$((i-1))]}; OUT=$M/$C
    case $i in 1) WARM=$EP; LAM=1.0;; 2) WARM=0; LAM=1.0;; 3) WARM=0; LAM=0.2;; esac
    if [ ! -f $M/$C.done ]; then
      for f in best_g best_f best_gda; do test -f $INIT/$f.tar || { say "fend $C 시작 가중치 없음 $INIT/$f.tar"; return 3; }; done
      [ -e $OUT ] && { say "fend $C 출력 폴더 이미 있음 $OUT — 중단"; return 4; }
      say "fend $C 시작 ($EP epoch, warm-up $WARM, λ $LAM, 시작 $INIT, con_head ${SIN:-새로})"
      ( cd $RQ/run && X $M/$C.log env RHP_DATA=data_p50 RHP_BEST=minade5dyn RHP_E0=1 RHP_KEEP=bestlast RHP_LR=1e-4 RHP_LR_GAMMA=1.0 RHP_INIT=$INIT FEND_LABELS=$LAB FEND_LAM=$LAM FEND_WARMUP=$WARM FEND_STATE_IN=$SIN \
          bash $L s300_rhp_fend${SFX}_${C}_$DS 6 -- $PY $RQ/run/train_rhp_fend.py $DS $OUT $EP ); rc=$?
      say "fend $C rc=$rc $($PY -c "import json;b=json.load(open('$OUT/best.json'));print(b['best_key'],round(b[b['best_key']],4),'epoch',b['epoch'])" 2>/dev/null)"; [ $rc = 0 ] || return $rc
      $PY $TOOLS argvdiff wrap $RQ/runs/fendrhp_p50/$C/$DS $OUT $OUT/argv_diff.json > $M/$C.argvdiff.log 2>&1 || say "fend $C argv_diff 에 예상 밖 차이 — $OUT/argv_diff.json 확인"
      date > $M/$C.done
    fi
    INIT=$OUT/ckpt; SIN=$OUT/ckpt/best_fend.pt
  done
  $PY $TOOLS select $M c1,c2,c3 > $M/select.log 2>&1 || { say "fend 선택 실패"; return 6; }
  say "fend 선택 $($PY -c "import json;j=json.load(open('$M/selected.json'));print(j['chosen_cycle'],{c:(round(v['val'],4),v['epoch']) for c,v in j['per_cycle'].items()})")"
}

# ── GAL (SPEC 2) · 전문가 (SPEC 3): 같은 채굴·생성·표본화, 3단계만 다름 ──
do_cycle(){   # $1 = gal | expert | cx1r
  local MODE=$1 M=$R/$1$LTS ARM TAG E K EP VER O INIT RUN PREV rc GIB NK=3 MINE=port_step1_mine.py; need_t0
  if [ $MODE = gal ]; then ARM=galtraj_galrhp_s300gal$SFX; TAG=_s300gal$SFX; elif [ $MODE = cx1r ]; then ARM=galtraj_galrhp_s300cx1r$LTS$SFX; TAG=_s300cx1r$LTS$SFX; NK=${#EPS1[@]}; MINE=port_step1_mine_cx.py; elif [ $MODE = ex1r ]; then ARM=galtraj_galrhp_s300ex1r$LTS$SFX; TAG=_s300ex1r$LTS$SFX; NK=${#EPS1[@]}; else ARM=galtraj_galrhp_s300ex$SFX; TAG=_s300ex$SFX; fi
  E=$FG/experiments/${DS}_rhp_$ARM/outputs; mkdir -p $M/data; echo "$E" > $M/aug_outputs.path
  for K in $(seq 1 $NK); do EP=${EPS[$((K-1))]}; { [ $MODE = cx1r ] || [ $MODE = ex1r ]; } && EP=${EPS1[$((K-1))]}; VER=E_gal_v$K; O=$E/$VER
    if [ $MODE = gal ]; then RUN=$M/c$K; PREV=$M/c$((K-1)); else RUN=$M/r$K; PREV=$M/r$((K-1)); fi
    if [ $K = 1 ]; then INIT=$T0/ckpt; else INIT=$PREV/ckpt; fi
    for f in best_g best_f best_gda; do test -f $INIT/$f.tar || { say "$MODE $K 채굴 가중치 없음 $INIT/$f.tar"; return 2; }; done
    if [ ! -f $M/c$K.mine.done ]; then
      say "$MODE $K mine 시작 (가중치 $INIT)"
      X $M/c$K.mine.log env RHP_DATA=data_p50 bash $L s300_rhp_${MODE}$LTS${SFX}_mine_${DS}_c$K 6 -- $PY $RQ/run/$MINE $DS $INIT $O/predict; rc=$?
      say "$MODE $K mine rc=$rc"; [ $rc = 0 ] || return $rc
      $PY -c "
import json,pickle
m=json.load(open('$O/predict/mine_meta.json')); n=len(pickle.load(open('$RQ/data_p50/$DS/remain.pkl','rb'))['keys'])
assert m['n_samples']==n,(m['n_samples'],n); print('mine 관문 통과: remain 표본',n)" >> $M/c$K.mine.log 2>&1 || { say "$MODE $K mine 관문 실패"; return 3; }
      date > $M/c$K.mine.done
    fi
    if [ ! -f $M/c$K.aug.done ]; then
      say "$MODE $K aug 시작 (GAL_ARM=$ARM)"
      X $M/c$K.aug.log env GAL_ARM=$ARM RHP_DATA=data_p50 bash $L s300_rhp_${MODE}$LTS${SFX}_aug_${DS}_c$K 18 -- bash $RQ/run/gal_aug.sh $DS $K; rc=$?
      say "$MODE $K aug rc=$rc"; [ $rc = 0 ] || return $rc
      $PY -c "
import json,glob
d='$O/../${VER}_velAH2'; f=json.load(open('$O/gal_aug_filter.json')); h=json.load(open(d+'/velfix_AH2.json'))
n=len(glob.glob(d+'/aug_av2/scenario_*.csv')); assert n>0 and n==f['kept'],(n,f); print('aug 관문 통과: 생성',f['generated'],'필터 뒤',f['kept'],'AH2 파일',h['files'])" >> $M/c$K.aug.log 2>&1 || { say "$MODE $K aug 관문 실패"; return 3; }
      S300_GEN_LINE="$(grep -a -m1 '^\$ \[gen\]' $M/c$K.aug.log | sed 's/^\$ \[gen\] //; s/   (cwd=.*//')" $PY $TOOLS minecheck $DS $E $K $M/c$K.minecheck.json >> $M/c$K.aug.log 2>&1 || { say "$MODE $K 채굴·생성 검사 실패 — $M/c$K.minecheck.json"; return 3; }
      say "$MODE $K $($PY -c "import json;j=json.load(open('$M/c$K.minecheck.json'));print('꼬리 장면',j['n_top'],'생성',j['generated'],'필터 뒤',j['kept_after_filter'])")"
      date > $M/c$K.aug.done
    fi
    if [ ! -f $M/c$K.build.done ]; then
      say "$MODE $K build 시작"
      if [ $K = 1 ]; then X $M/c$K.build.log env GAL_ARM=$ARM GAL_TAG=$TAG RHP_DATA=data_p50 $PY $RQ/run/gal_build_train.py $DS $K --out $M/data/train_c$K.pkl; rc=$?
      else X $M/c$K.build.log env GAL_ARM=$ARM GAL_TAG=$TAG RHP_DATA=data_p50 $PY $RQ/run/gal_build_train.py $DS $K --out $M/data/train_c$K.pkl --prev $M/data/train_c$((K-1)).pkl; rc=$?; fi
      say "$MODE $K build rc=$rc"; [ $rc = 0 ] || return $rc
      if [ $MODE != gal ]; then
        X $M/c$K.scene.log env RHP_DATA=data_p50 $PY $TOOLS scene $DS $K $E $M/data/train_c$K.pkl $M/data_r$K; rc=$?
        say "$MODE $K scene rc=$rc $($PY -c "import json;j=json.load(open('$M/data_r$K/$DS/scene_train.json'));print('ego',j['n_ego'],'= init',j['n_init_ego'],'+ 누적 생성',j['n_aug_ego_cumulative'],j['aug_ego_per_round'])" 2>/dev/null)"; [ $rc = 0 ] || return $rc
      fi
      date > $M/c$K.build.done
    fi
    if [ ! -f $M/c$K.train.done ]; then
      [ -e $RUN ] && { say "$MODE $K 출력 폴더 이미 있음 $RUN — 중단"; return 4; }
      say "$MODE $K train 시작 ($EP epoch, 시작 $( [ $MODE = gal ] && echo $INIT || echo "θ0 + LoRA $( [ $K = 1 ] && echo '새로(B=0)' || echo $PREV/ckpt/best_lora.pt)"))"
      if [ $MODE = gal ]; then
        X $M/c$K.train.log env RHP_DATA=data_p50 RHP_BEST=minade5dyn RHP_E0=1 RHP_LR=1e-4 RHP_LR_GAMMA=1.0 RHP_KEEP=bestlast RHP_INIT=$INIT GAL_RESAMP=1 RHP_TRAIN_PKL=$M/data/train_c$K.pkl \
          bash $L s300_rhp_gal${SFX}_train_${DS}_c$K 6 -- $PY $RQ/run/train_rhp_gal.py $DS $RUN $EP; rc=$?
        [ $rc = 0 ] && { $PY $TOOLS argvdiff wrap $RQ/runs/galrhp_p50_c$K/$DS $RUN $RUN/argv_diff.json > $M/c$K.argvdiff.log 2>&1 || say "gal $K argv_diff 에 예상 밖 차이 — $RUN/argv_diff.json 확인"; }
      elif [ $MODE = cx1r ]; then
        [ $K = 1 ] || { say "cx1r 는 1라운드 전용"; return 9; }
        X $M/c$K.train.log env RHP_DATA=$M/data_r$K RHP_BEST=minade5 bash $L s300_rhp_cx1r$LTS${SFX}_train_${DS}_r$K 14 -- $PY $RQ/run/rhp_v7_train_cx.py --ds $DS --arm Van --v7_van 1 --out $RUN --epochs $EP --init_dir $T0/ckpt $LORA_ARGS --rhp_lr $RLR --cx 1 --cx_beta 0.5 --cx_lamL 1.0 --cx_rho 0.95 --v7_lora_parts $RPARTS; rc=$?
      elif [ $MODE = ex1r ]; then
        [ $K = 1 ] || { say "ex1r 는 1라운드 전용"; return 9; }
        X $M/c$K.train.log env RHP_DATA=$M/data_r$K RHP_BEST=minade5 bash $L s300_rhp_ex1r$LTS${SFX}_train_${DS}_r$K 14 -- $PY $RQ/run/rhp_v7_train_cx.py --ds $DS --arm Van --v7_van 1 --out $RUN --epochs $EP --init_dir $T0/ckpt $LORA_ARGS --rhp_lr $RLR --cx 0 --v7_lora_parts $RPARTS; rc=$?
      else
        if [ $K = 1 ]; then X $M/c$K.train.log env RHP_DATA=$M/data_r$K RHP_BEST=minade5 bash $L s300_rhp_ex${SFX}_train_${DS}_r$K 12 -- $PY $RQ/run/rhp_v7_train.py --ds $DS --arm Van --v7_van 1 --out $RUN --epochs $EP --init_dir $T0/ckpt $LORA_ARGS; rc=$?
        else X $M/c$K.train.log env RHP_DATA=$M/data_r$K RHP_BEST=minade5 bash $L s300_rhp_ex${SFX}_train_${DS}_r$K 12 -- $PY $RQ/run/rhp_v7_train.py --ds $DS --arm Van --v7_van 1 --out $RUN --epochs $EP --init_dir $T0/ckpt $LORA_ARGS --v7_lora_init $PREV/ckpt/best_lora.pt; rc=$?; fi
        [ $rc = 0 ] && { $PY $TOOLS argvdiff lora $RQ/runs/van13/${DS}_EX $RUN $RUN/argv_diff.json > $M/c$K.argvdiff.log 2>&1 || say "expert $K argv_diff 에 예상 밖 차이 — $RUN/argv_diff.json 확인"; }
      fi
      say "$MODE $K train rc=$rc $($PY -c "import json;b=json.load(open('$RUN/best.json'));print(b['best_key'],round(b[b['best_key']],4),'epoch',b['epoch'],'top1',round(b['val_top1at5_dyn'],4))" 2>/dev/null)"; [ $rc = 0 ] || return $rc
      date > $M/c$K.train.done
    fi
  done
  if [ $MODE = gal ]; then
    $PY $TOOLS select $M c1,c2,c3 > $M/select.log 2>&1 || { say "gal 선택 실패"; return 6; }
    say "gal 선택 $($PY -c "import json;j=json.load(open('$M/selected.json'));print(j['chosen_cycle'],{c:(round(v['val'],4),v['epoch']) for c,v in j['per_cycle'].items()})")"
  fi
  say "$MODE 완료"
}

# ── 기본 판 (SPEC 4): van13 B1 과 같은 설정, 시작 θ0 ──
do_base(){
  local M=$R/base rc; need_t0
  if [ ! -f $R/base.train.done ]; then
    [ -e $M ] && { say "base 출력 폴더 이미 있음 $M — 중단"; return 4; }
    say "base train 시작 ($EPB epoch, 시작 θ0 + LoRA 새로)"
    X $R/base.train.log env RHP_DATA=data_p50 RHP_BEST=minade5 bash $L s300_rhp_base${SFX}_train_$DS 12 -- $PY $RQ/run/rhp_v7_train.py --ds $DS --arm Van --v7_van 1 --out $M --epochs $EPB --init_dir $T0/ckpt $LORA_ARGS; rc=$?
    say "base train rc=$rc $($PY -c "import json;b=json.load(open('$M/best.json'));print(b['best_key'],round(b[b['best_key']],4),'epoch',b['epoch'],'top1',round(b['val_top1at5_dyn'],4))" 2>/dev/null)"; [ $rc = 0 ] || return $rc
    $PY $TOOLS argvdiff lora $RQ/runs/van13/${DS}_B1 $M $M/argv_diff.json > $R/base.argvdiff.log 2>&1 || say "base argv_diff 에 예상 밖 차이 — $M/argv_diff.json 확인"
    date > $R/base.train.done
  fi
}

# ── val 평가(평가기 식, dyn)·val 덤프 (SPEC 5). split 은 val 고정 ──
ev(){   # <run 폴더(v7.json·ckpt/best_*)> <출력 폴더> <이름>
  local RUN=$1 D=$2 N=$3 TH VROOT; mkdir -p $D; [ -f $D/eval_sel.npz ] && return 0
  TH=$($PY -c "import json;print(json.load(open('$OFG/experiments/_gate_maps/results/mr_ref/${DS}_init_q0999_cpcanon_v2_p50.json'))['mrcp_threshold'])")
  VROOT=$($PY -c "import sys;sys.path.insert(0,'$RQ/run');import rhp_data as D;print(D.DS_CFG['$DS']['root'])" 2>/dev/null | tail -1)
  X $D/eval.log env RHP_DATA=data_p50 bash $L s300_rhp_ev${SFX}_${N}_$DS 12 -- $PY $RQ/run/rhp_van_run.py $RQ/run/rhp_plugin_eval.py --dataset $DS --backbone qcnet --ckpt $RUN/ckpt/best_g.tar --qc_score logprob --gate none --eta 0 --theta_mr $TH --av2 $VROOT/val/AV2 --scene_mod5 -1 --lams 0 --mr_all 1 --name s300_rhp_${DS}_${N}_val --out $D/eval.json --dump_sel $D/eval_sel.npz
}
dump(){ # <run 폴더> <출력 npz>
  local RUN=$1 F=$2; [ -f $F ] && return 0
  X ${F%.npz}.log env RHP_DATA=data_p50 bash $L s300_rhp_dump${SFX}_$DS 8 -- $PY $RQ/run/rhp_van_run.py $RQ/run/tx_dump.py --run $RUN --prefix best --split val --out $F
}
do_eval(){
  local N RUN D rc bad=0; need_t0
  # θ0 · 기본 판 best · 전문가 라운드 3 best: 평가 + 덤프 + 재현 검사
  for N in theta0 base expert; do
    case $N in theta0) RUN=$T0;; base) RUN=$R/base;; expert) RUN=$R/expert/r3;; esac; D=$R/$N/val
    [ -f $RUN/ckpt/best_g.tar ] || { say "eval $N 건너뜀(체크포인트 없음 $RUN)"; continue; }
    [ -f $D/check.done ] && continue
    ev $RUN $D $N || { say "eval $N 평가 실패"; bad=1; continue; }
    dump $RUN $D/dump_best_val.npz || { say "eval $N 덤프 실패"; bad=1; continue; }
    if [ $N = theta0 ]; then $PY $RQ/run/rhp_van13_check.py --traj $D/dump_best_val.npz --sel $D/eval_sel.npz --eval $D/eval.json --out $D/check.json > $D/check.log 2>&1; rc=$?
    else $PY $RQ/run/rhp_van13_check.py --traj $D/dump_best_val.npz --sel $D/eval_sel.npz --eval $D/eval.json --run $RUN --epoch best --out $D/check.json > $D/check.log 2>&1; rc=$?
      [ $rc = 0 ] && { $PY $TOOLS valcheck $D/eval.json $RUN/best.json $D/valcheck.json 1e-5 >> $D/check.log 2>&1; rc=$?; }; fi
    [ $rc = 0 ] && date > $D/check.done || { say "eval $N 재현 검사 FAIL — $D/check.json·valcheck.json"; bad=1; }
    say "eval $N $($PY -c "import json;r=[x for x in json.load(open('$D/eval.json'))['rows'] if abs(x['lam'])<1e-12][0];print('val minADE5',round(r['minADE@5'],4),'Top1%',round(r['top1@5'],4),'ADE@1',round(r['minADE@1'],4))" 2>/dev/null) 검사 rc=$rc"
  done
  # FEND·GAL 최종 체크포인트: 평가만
  for N in fend gal; do
    [ -f $R/$N/selected.json ] || { say "eval $N 건너뜀(선택 없음)"; continue; }; D=$R/$N/val; [ -f $D/check.done ] && continue
    RUN=$($PY -c "import json;print(json.load(open('$R/$N/selected.json'))['run'])")
    $PY $TOOLS view $DS $RUN/ckpt $R/$N/final_view > /dev/null || { bad=1; continue; }
    ev $R/$N/final_view $D $N || { say "eval $N 평가 실패"; bad=1; continue; }
    $PY $TOOLS valcheck $D/eval.json $RUN/best.json $D/valcheck.json 1e-4 > $D/check.log 2>&1; rc=$?
    [ $rc = 0 ] && date > $D/check.done || { say "eval $N 학습 중 val ≠ 평가기 val — $D/valcheck.json"; bad=1; }
    say "eval $N($(basename $RUN)) $($PY -c "import json;r=[x for x in json.load(open('$D/eval.json'))['rows'] if abs(x['lam'])<1e-12][0];print('val minADE5',round(r['minADE@5'],4),'Top1%',round(r['top1@5'],4),'ADE@1',round(r['minADE@1'],4))" 2>/dev/null) 검사 rc=$rc"
  done
  return $bad
}

for ST in $STAGES; do say ">>> $ST"
  case $ST in
  theta0) $PY $TOOLS theta0 $DS $VAN $T0 > $S/runs/rhp/$DS/theta0.log 2>&1; rc=$?;;
  fend) do_fend; rc=$?;;
  gal) do_cycle gal; rc=$?;;
  expert) do_cycle expert; rc=$?;;
  cx1r) do_cycle cx1r; rc=$?;;
  ex1r) do_cycle ex1r; rc=$?;;
  base) do_base; rc=$?;;
  eval) do_eval; rc=$?;;
  plan) echo "EPS=${EPS[*]} EPB=$EPB R=$R T0=$T0 LORA_ARGS=$LORA_ARGS"; rc=0;;
  *) say "모르는 단계 $ST"; exit 2;;
  esac
  say "<<< $ST rc=$rc"; [ $rc = 0 ] || exit $rc
done
