#!/bin/bash
# (2026-12-11 ablation) 일반 전문가 1라운드 x 100 epoch (최종 판과 같은 학습률) + test/val 덤프
S=/media/user/서도현7/TB_SCI/s300/tutr; PY=/home/user/anaconda3/envs/QCNet/bin/python; cd $S
for it in lis_ny:0.003 lis_multi:0.0003 ind_dyn:0.003; do
  ds=${it%%:*}; lr=${it##*:}; B=/media/user/서도현7/TB_SCI/s300/runs/tutr/$ds/ours_expert_1r100
  $PY s300_tutr_ex1r.py $ds expert --lr $lr || { echo "TRAINFAIL $ds"; continue; }
  ck=$B/r1/ckpt/best.pth
  [ -f $ck ] && $PY $S/ours_v1_scripts/dump_ds3.py $ds ex1r=$ck=$B/test_dump && SPLIT=val $PY $S/ours_v1_scripts/dump_ds3.py $ds ex1r=$ck=$B/val_dump2
  echo "RUN_DONE $ds"
done
echo ALL_DONE
