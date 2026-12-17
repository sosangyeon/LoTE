#!/bin/bash
# (2026-12-11 ablation) QCNet 일반 전문가 1라운드 x 100 epoch (최종 판과 같은 학습률·LoRA 부분) + test/val 덤프
H=/media/user/서도현7/TB_SCI/s300/qcnet; B=/media/user/서도현7/TB_SCI/s300/runs/qcnet; PY=/home/user/anaconda3/envs/QCNet/bin/python
one(){ local ds=$1 lt=$2 pt=$3 n ck; n=ours_ex1r_lr$lt$pt
  bash $H/s300_ex1r_chain.sh $ds $lt $pt || { echo "TRAINFAIL $ds"; return; }
  ck=$($PY -c "import json;print(json.load(open(\"$B/$ds/$n/final.json\"))[\"eval_ckpt\"])") || { echo "NOFINAL $ds"; return; }
  bash $H/s300_qc_eval_test.sh $ds $n "$ck"; SPLIT=val bash $H/s300_qc_eval_test.sh $ds $n "$ck"; echo "RUN_DONE $ds $n $ck"; }
one lis_ny 1e3 dec; one lis_multi 3e3 ""; one ind_dyn 3e3 ""
echo ALL_DONE_QC
