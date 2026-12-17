#!/bin/bash
# (2026-12-14) 전체 랭크 arm 후처리: 학습 체인이 끝나면 val·test 덤프 → abl_fr.py. usage: abl_fr_post.sh rhp|qcnet
S=/media/user/서도현7/TB_SCI/s300; A=$S/analysis_ablation_20261210; PY=/home/user/anaconda3/envs/QCNet/bin/python; BB=$1; DS=ind_dyn
if [ $BB = rhp ]; then
  until grep -q "<<< ex1r rc=" $S/rhp/logs/abl_fr_ind.out || ! pgrep -f "s300_rhp_fr_chain.sh ind_dyn" > /dev/null; do sleep 60; done
  R=$S/runs/rhp/$DS; ARGS="cx1rlr3e3gdafr $R/cx1rlr3e3gdafr/r1 ex1rlr3e3gdafr $R/ex1rlr3e3gdafr/r1"
  SPLIT=val bash $S/rhp/s300_rhp_eval_test.sh $DS $ARGS; echo "val rc=$?"; bash $S/rhp/s300_rhp_eval_test.sh $DS $ARGS; echo "test rc=$?"
else
  until { grep -q "S300_DONE" $S/qcnet/logs/abl_fr_cx_ind.out || ! pgrep -f "s300_cx1r_fr_chain.sh ind_dyn" > /dev/null; } && { grep -q "S300_DONE" $S/qcnet/logs/abl_fr_ex_ind.out || ! pgrep -f "s300_ex1r_fr_chain.sh ind_dyn" > /dev/null; }; do sleep 60; done
  R=$S/runs/qcnet/$DS; ARGS=""
  for M in ours_cx1r_lr3e3fr ours_ex1r_lr3e3fr; do CK=$($PY -c "import json;print(json.load(open(\"$R/$M/final.json\"))[\"eval_ckpt\"])") && ARGS="$ARGS $M $CK"; done
  SPLIT=val bash $S/qcnet/s300_qc_eval_test.sh $DS $ARGS; echo "val rc=$?"; bash $S/qcnet/s300_qc_eval_test.sh $DS $ARGS; echo "test rc=$?"
fi
cd $A && $PY abl_fr.py abl_fr_ind_$BB.json $BB; echo "POST_DONE $BB"
