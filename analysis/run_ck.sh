#!/bin/bash
# (2026-12-14) "ck" row of the C2 component ablation: the registered run of each cell, checkpoint = epoch with the lowest Val expert minADE5 (ck_epochs.py) instead of Val r. Val + Test dumps only (no training).
# (fix) TUTR and RHP per-epoch files are numbered epoch - 1 (ck_idx.py); QCNet lora_states are numbered by epoch. The table holds FILE numbers.
# usage: run_ck.sh tutr|qcnet|rhp
S=/media/user/서도현7/TB_SCI/s300; PY=/home/user/anaconda3/envs/QCNet/bin/python; A=$S/analysis_ablation_20261210; B=$1; say(){ echo "[$(date '+%F %T')] ck $B $*"; }
while read -r _ ds arm ep; do
  if [ $B = tutr ]; then
    R=$S/runs/tutr/$ds; ck=$R/$arm/r1/ckpt/ep$ep.pth; [ -f $ck ] || { say "no ckpt $ds"; continue; }
    ( cd $S/tutr && $PY $S/tutr/ours_v1_scripts/dump_ds3.py $ds cx_c2ck=$ck=$R/ours_cx_c2ck/test_dump && SPLIT=val $PY $S/tutr/ours_v1_scripts/dump_ds3.py $ds cx_c2ck=$ck=$R/ours_cx_c2ck/val_dump2 ) > $A/c2_logs/ck_tutr_$ds.out 2>&1; say "$ds ep$ep rc=$?"
  elif [ $B = qcnet ]; then
    R=$S/runs/qcnet/$ds; ck=$R/ours_cx1r_c2ck/merged_ep$ep.ckpt
    [ -f $ck ] || $PY $S/qcnet/cx_merge.py $R/$arm/r1/train $((10#$ep)) $ck > $A/c2_logs/ck_qcnet_$ds.out 2>&1 || { say "merge fail $ds"; continue; }
    for SP in val test; do SPLIT=$SP bash $S/qcnet/s300_qc_eval_test.sh $ds ours_cx1r_c2ck $ck > /dev/null 2>&1; say "$ds ep$ep $SP rc=$?"; done
  else
    R=$S/runs/rhp/$ds; O=$R/c2ck_ep$ep/r1
    [ -d $O ] || $PY $A/rhp_merge_ep.py $R/$arm/r1 $R/theta0/ckpt $((10#$ep)) $O > $A/c2_logs/ck_rhp_$ds.out 2>&1 || { say "merge fail $ds"; continue; }
    for SP in val test; do SPLIT=$SP bash $S/rhp/s300_rhp_eval_test.sh $ds ours_cx1r_c2ck $O > /dev/null 2>&1; say "$ds ep$ep $SP rc=$?"; done
  fi
done <<< "$(grep "^$B " <<'T'
tutr ind_dyn ours_cx_lr3e3_m4seq_1r100 095
tutr lis_multi ours_cx_lr3e4_r4_1r100 001
tutr lis_ny ours_cx_lr3e3_m4seq_1r100 072
qcnet ind_dyn ours_cx1r_lr3e3 033
qcnet lis_multi ours_cx1r_lr3e3 001
qcnet lis_ny ours_cx1r_lr1e3dec 050
rhp ind_dyn cx1rlr3e3gda 003
rhp lis_multi cx1r 000
rhp lis_ny cx1r 000
T
)"
say CK_DONE
