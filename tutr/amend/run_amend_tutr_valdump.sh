#!/bin/bash
# (2026-12-13) AMEND TUTR: val candidate dumps of the three experts per dataset (existing dump_ds3.py, SPLIT=val). No test.
S=/media/user/서도현7/TB_SCI/s300; PY=/home/user/anaconda3/envs/QCNet/bin/python
for d in lis_ny lis_multi ind_dyn; do O=$S/runs/tutr/$d/amend
  SPLIT=val $PY $S/tutr/ours_v1_scripts/dump_ds3.py $d amend_e0=$O/expert0/best.pth=$O/val_dump amend_e1=$O/expert1/best.pth=$O/val_dump amend_e2=$O/expert2/best.pth=$O/val_dump
done; echo ALL_DONE
