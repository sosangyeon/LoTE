#!/bin/bash
# (2026-12-06) 보완 전문가(ours_cx) 최종 병합 체크포인트의 val 평가 + 궤적 덤프. s300_qc_eval.sh 와 같은 평가기·같은 인자. val 만, test 없음.
# 사용: cx_eval.sh <ds>   출력: runs/qcnet/<ds>/ours_cx/{eval,dumps}/cx_final_val.*
set -u
DS=$1
S3=/media/user/서도현7/TB_SCI/s300; RQ=/media/user/서도현7/QCNet_ours_v7; FG=$RQ/FEND_GALTraj; PY=/home/user/anaconda3/envs/QCNet/bin/python
QENG=$RQ/ijat/gal/models/predictors/qcnet/gal_qcnet/highD/_qcnet_patched; LED=/media/user/서도현7/FEND_GALTraj/experiments/_code/run_with_ledger.sh
EVQ=$RQ/run/van13/cp_select_eval_topo_o13.py
case $DS in
  ind_dyn) VAV2=/media/user/서도현7/FEND_GALTraj/ind/data/splits/val/AV2;;
  lis_multi) VAV2=/media/user/서도현7/ijat/data/splits/LIS_multi/val/AV2;;
  lis_ny) VAV2=/media/user/서도현7/ijat/data/splits/LIS_ny/val/AV2;;
  *) echo "DS $DS 없음"; exit 2;;
esac
case $VAV2 in */val/AV2) ;; *) echo "val 경로가 아님"; exit 2;; esac
D=$S3/runs/qcnet/$DS/ours_cx; N=cx_final
test -f $D/final.json || { echo "final.json 없음(체인 미완료)"; exit 3; }
CK=$($PY -c "import json;print(json.load(open('$D/final.json'))['eval_ckpt'])"); test -f "$CK" || { echo "체크포인트 없음 $CK"; exit 3; }
TH=$($PY -c "import json;print(json.load(open('/media/user/서도현7/FEND_GALTraj/experiments/_gate_maps/results/mr_ref/${DS}_init_q0999_cpcanon_v2_p50.json'))['mrcp_threshold'])") || exit 2
mkdir -p $D/eval $D/dumps
[ -f $D/eval/${N}_val.json ] && { echo "있음(건너뜀)"; exit 0; }
echo "[$(date '+%F %T')] $DS 평가 $N ← $CK"
cd $FG && TOPO_REC=$D/eval/${N}_val.topo_rec.json bash $LED s3cx_ev_$DS 20 -- env PYTHONPATH=$FG:$QENG $PY $EVQ --dataset $DS --backbone qcnet --ckpt "$CK" --qc_score logprob \
  --gate none --eta 0 --theta_mr $TH --av2 $VAV2 --scene_mod5 -1 --lams 0 --mr_all 1 --name s300_${N}_val --out $D/eval/${N}_val.json \
  --dump_sel $D/eval/${N}_val_sel.npz --dump_traj $D/dumps/${N}_val.npz > $D/eval/${N}_val.log 2>&1 < /dev/null
rc=$?; echo "[$(date '+%F %T')] $DS 평가 rc=$rc"; exit $rc
