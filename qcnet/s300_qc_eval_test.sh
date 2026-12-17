#!/bin/bash
# (12-07) test 평가·덤프: s300_qc_eval.sh 와 같은 평가기·인자, 분할만 test. 대상 = eval_list.txt 의 theta0·fend_final*·gal_final* (+ 인자로 준 "이름 ckpt").
# 사용: s300_qc_eval_test.sh <ds> [이름 ckpt ...]    출력: runs/qcnet/<ds>/test/<이름>_test.json · _test_sel.npz · <이름>_test_traj.npz
set -u
DS=$1; shift; S3=/media/user/서도현7/TB_SCI/s300; RQ=/media/user/서도현7/QCNet_ours_v7; FG=$RQ/FEND_GALTraj; PY=/home/user/anaconda3/envs/QCNet/bin/python
QENG=$RQ/ijat/gal/models/predictors/qcnet/gal_qcnet/highD/_qcnet_patched; LED=/media/user/서도현7/FEND_GALTraj/experiments/_code/run_with_ledger.sh; EVQ=$RQ/run/van13/cp_select_eval_topo_o13.py
SP=${SPLIT:-test}; case $SP in test|val) ;; *) exit 2;; esac                                   # (12-07) SPLIT=val 이면 인자로 준 것만 val 덤프
case $DS in
  ind_dyn) AV2=/media/user/서도현7/FEND_GALTraj/ind/data/splits/$SP/AV2;; lis_multi) AV2=/media/user/서도현7/ijat/data/splits/LIS_multi/$SP/AV2;; lis_ny) AV2=/media/user/서도현7/ijat/data/splits/LIS_ny/$SP/AV2;; *) exit 2;;
esac
TH=$($PY -c "import json;print(json.load(open('/media/user/서도현7/FEND_GALTraj/experiments/_gate_maps/results/mr_ref/${DS}_init_q0999_cpcanon_v2_p50.json'))['mrcp_threshold'])") || exit 2
D=$S3/runs/qcnet/$DS/$SP; mkdir -p $D; LOG=$D/eval_$SP.log; say(){ echo "[$(date '+%F %T')] $DS $SP $*" | tee -a $LOG; }
L=; [ $SP = test ] && L=$(awk '$1=="theta0"||$1~/^fend_final/||$1~/^gal_final/{print $1, $2}' $S3/runs/qcnet/$DS/eval_list.txt); while [ $# -ge 2 ]; do L="$L"$'\n'"$1 $2"; shift 2; done
FAIL=0
while read -r N CK; do
  [ -n "$N" ] || continue; N=${N%_excl0}; [ -f $D/${N}_$SP.json ] && { say "있음 $N"; continue; }; test -f "$CK" || { say "체크포인트 없음 $N"; FAIL=1; continue; }
  say "평가 $N ← $CK"
  ( cd $FG && bash $LED s3qc_${SP}_${N}_$DS 20 -- env PYTHONPATH=$FG:$QENG $PY $EVQ --dataset $DS --backbone qcnet --ckpt "$CK" --qc_score logprob --gate none --eta 0 --theta_mr $TH --av2 $AV2 \
      --scene_mod5 -1 --lams 0 --mr_all 1 --name s300_${N}_$SP --out $D/${N}_$SP.json --dump_sel $D/${N}_${SP}_sel.npz --dump_traj $D/${N}_${SP}_traj.npz > $D/${N}_$SP.log 2>&1 < /dev/null )
  rc=$?; say "평가 $N rc=$rc"; [ $rc = 0 ] && [ -f $D/${N}_${SP}_traj.npz ] || FAIL=1
done <<< "$L"
exit $FAIL
