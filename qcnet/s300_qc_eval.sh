#!/bin/bash
# (2026-12-04 s300, QCNet) val 평가(평가기 식, dyn)와 val 후보 덤프. **val 분할만** — test 경로는 이 파일에 없다.
#   평가기·인자 = 10-22 van13 체인(run/qcnet_van13_chain.sh ev)과 같음: cp_select_eval_topo_o13.py --qc_score logprob --gate none --eta 0 --lams 0 --mr_all 1 (+ --dump_sel · --dump_traj).
#   대상 = s300_qc_lib.py evalplan: θ0 · 기본 판 best · 전문가 라운드별 best(덤프는 라운드 3) · FEND·GAL 최종(+ epoch 0 제외 참고판). 같은 체크포인트는 한 번만.
#   출력: <방법 폴더>/eval/<이름>_val.json · _val_sel.npz · <방법 폴더>/dumps/<이름>_val.npz  (θ0 는 runs/qcnet/<ds>/theta0_eval/)
# 사용: s300_qc_eval.sh <ds> [smoke]
set -u
DS=$1; MODE=${2:-}; SMK=; [ "$MODE" = smoke ] && SMK=_smoke
S3=/media/user/서도현7/TB_SCI/s300; H=$S3/qcnet; RQ=/media/user/서도현7/QCNet_ours_v7; FG=$RQ/FEND_GALTraj; PY=/home/user/anaconda3/envs/QCNet/bin/python
QENG=$RQ/ijat/gal/models/predictors/qcnet/gal_qcnet/highD/_qcnet_patched; LED=/media/user/서도현7/FEND_GALTraj/experiments/_code/run_with_ledger.sh
EVQ=$RQ/run/van13/cp_select_eval_topo_o13.py
case $DS in
  ind_dyn) VAV2=/media/user/서도현7/FEND_GALTraj/ind/data/splits/val/AV2;;
  lis_multi) VAV2=/media/user/서도현7/ijat/data/splits/LIS_multi/val/AV2;;
  lis_ny) VAV2=/media/user/서도현7/ijat/data/splits/LIS_ny/val/AV2;;
  *) echo "DS $DS 없음"; exit 2;;
esac
case $VAV2 in */val/AV2) ;; *) echo "val 경로가 아님"; exit 2;; esac
TH=$($PY -c "import json;print(json.load(open('/media/user/서도현7/FEND_GALTraj/experiments/_gate_maps/results/mr_ref/${DS}_init_q0999_cpcanon_v2_p50.json'))['mrcp_threshold'])") || exit 2
LOG=$S3/runs/qcnet/$DS/eval$SMK.log; say(){ echo "[$(date '+%F %T')] $DS eval$SMK $*" | tee -a $LOG; }
$PY $H/s300_qc_lib.py evalplan $DS $SMK > $S3/runs/qcnet/$DS/eval_list$SMK.txt || { say "평가 계획 실패"; exit 3; }
FAIL=0
while read -r N CK D DUMP; do
  mkdir -p $D/eval $D/dumps
  [ -f $D/eval/${N}_val.json ] && { say "있음(건너뜀) $N"; continue; }
  test -f "$CK" || { say "체크포인트 없음 $N $CK"; FAIL=1; continue; }
  X="--dump_sel $D/eval/${N}_val_sel.npz"; [ "$DUMP" = 1 ] && X="$X --dump_traj $D/dumps/${N}_val.npz"
  say "평가 $N ← $CK"
  ( cd $FG && TOPO_REC=$D/eval/${N}_val.topo_rec.json bash $LED s3qc${SMK}_ev_${N}_$DS 20 -- env PYTHONPATH=$FG:$QENG $PY $EVQ --dataset $DS --backbone qcnet --ckpt "$CK" --qc_score logprob \
      --gate none --eta 0 --theta_mr $TH --av2 $VAV2 --scene_mod5 -1 --lams 0 --mr_all 1 --name s300${SMK}_${N}_val --out $D/eval/${N}_val.json $X > $D/eval/${N}_val.log 2>&1 < /dev/null )
  rc=$?; say "평가 $N rc=$rc"; [ $rc = 0 ] && [ -f $D/eval/${N}_val.json ] || FAIL=1
done < $S3/runs/qcnet/$DS/eval_list$SMK.txt
[ $FAIL = 0 ] || { say "평가 실패 있음"; exit 4; }
$PY $H/s300_qc_verify.py $DS $SMK 2>&1 | tee -a $LOG; rc=${PIPESTATUS[0]}
say "검증 rc=$rc"; exit $rc
