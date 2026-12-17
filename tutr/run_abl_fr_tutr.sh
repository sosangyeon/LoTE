#!/bin/bash
# (2026-12-14) ablation: 전체 랭크(rank 128, 저랭크 제약 없음) 전문가 2종, TUTR. usage: run_abl_fr_tutr.sh <ds> <lr> <m>
ds=$1; lr=$2; m=$3; S=/media/user/서도현7/TB_SCI/s300; B=$S/runs/tutr/$ds; PY=/home/user/anaconda3/envs/QCNet/bin/python; V=ours_v1_scripts
cd $S/tutr
( bash $V/run_1r.sh $ds ablfr128_m${m} --lr $lr --rho 1.0 --m $m --rank 128 > $B/abl_fr128_cx.log 2>&1 ) &
( $PY s300_tutr_ex1r_fr.py $ds expert --lr $lr --rank 128 > $B/abl_fr128_plain.log 2>&1 || echo TRAINFAIL >> $B/abl_fr128_plain.log
  ck=$B/ours_expert_1r100_fr128/r1/ckpt/best.pth
  [ -f $ck ] && $PY $V/dump_ds3.py $ds ex1rfr=$ck=$B/ours_expert_1r100_fr128/test_dump >> $B/abl_fr128_plain.log 2>&1 && SPLIT=val $PY $V/dump_ds3.py $ds ex1rfr=$ck=$B/ours_expert_1r100_fr128/val_dump2 >> $B/abl_fr128_plain.log 2>&1
  echo RUN_DONE >> $B/abl_fr128_plain.log ) &
wait; echo ALL_DONE
