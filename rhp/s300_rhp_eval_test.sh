#!/bin/bash
# (12-07) RHP test 평가·덤프: s300_rhp_chain.sh ev()/dump() 와 같은 평가기·인자, 분할만 test. 대상 = θ0 · fend/final_view · gal/final_view (+ 인자 "이름 run폴더")
# 출력 runs/rhp/<ds>/test/<이름>/{eval.json,eval_sel.npz,dump.npz} · runs/rhp/<ds>/test/<이름>_test_traj.npz
set -u
DS=$1; shift; ROOT=/media/user/서도현7; RQ=$ROOT/RHP_ours_v7; OFG=$ROOT/FEND_GALTraj; PY=/home/user/anaconda3/envs/QCNet/bin/python; L=$OFG/experiments/_code/run_with_ledger.sh
SP=${SPLIT:-test}; case $SP in test|val) ;; *) exit 2;; esac   # (12-07) SPLIT=val 이면 인자로 준 것만
S=$ROOT/TB_SCI/s300; R=$S/runs/rhp/$DS; D0=$R/$SP; mkdir -p $D0; export OMP_NUM_THREADS=8 IJAT_ROOT=$ROOT/ijat
say(){ echo "[$(date '+%F %T')] rhp $DS $SP $*" | tee -a $D0/eval_$SP.log; }
TH=$($PY -c "import json;print(json.load(open('$OFG/experiments/_gate_maps/results/mr_ref/${DS}_init_q0999_cpcanon_v2_p50.json'))['mrcp_threshold'])")
VROOT=$($PY -c "import sys;sys.path.insert(0,'$RQ/run');import rhp_data as D;print(D.DS_CFG['$DS']['root'])" 2>/dev/null | tail -1)
L2=; [ $SP = test ] && L2="theta0 $R/theta0"$'\n'"fend $R/fend/final_view"$'\n'"gal $R/gal/final_view"; while [ $# -ge 2 ]; do L2="$L2"$'\n'"$1 $2"; shift 2; done
FAIL=0
while read -r N RUN; do
  [ -z "$N" ] && continue                                                                     # (12-07) SPLIT=val 일 때 첫 빈 줄 건너뜀
  D=$D0/$N; mkdir -p $D; [ -f $D0/${N}_${SP}_traj.npz ] && { say "있음 $N"; continue; }
  [ -f $RUN/ckpt/best_g.tar ] || { say "체크포인트 없음 $N $RUN"; FAIL=1; continue; }
  say "평가 $N ← $RUN"
  ( cd $RQ/run && env RHP_DATA=data_p50 bash $L s300_rhp_${SP}_ev_${N}_$DS 12 -- $PY $RQ/run/rhp_van_run.py $RQ/run/rhp_plugin_eval.py --dataset $DS --backbone qcnet --ckpt $RUN/ckpt/best_g.tar --qc_score logprob \
      --gate none --eta 0 --theta_mr $TH --av2 $VROOT/$SP/AV2 --scene_mod5 -1 --lams 0 --mr_all 1 --name s300_rhp_${DS}_${N}_$SP --out $D/eval.json --dump_sel $D/eval_sel.npz > $D/eval.log 2>&1 \
    && env RHP_DATA=data_p50 bash $L s300_rhp_${SP}_dump_${N}_$DS 8 -- $PY $RQ/run/rhp_van_run.py $RQ/run/tx_dump.py --run $RUN --prefix best --split $SP --out $D/dump.npz > $D/dump.log 2>&1 \
    && $PY $S/rhp/rhp_to_traj.py $D/dump.npz $D/eval_sel.npz $D/eval.json $D0/${N}_${SP}_traj.npz >> $D0/eval_$SP.log 2>&1 ); rc=$?
  say "평가 $N rc=$rc"; [ $rc = 0 ] || FAIL=1
done <<< "$L2"
exit $FAIL
