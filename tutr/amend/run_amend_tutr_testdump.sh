#!/bin/bash
# (2026-12-13) AMEND TUTR: test candidate dumps of the three experts per dataset (existing dump_ds3.py) + routed set. Run once, after the user allowed test.
S=/media/user/서도현7/TB_SCI/s300; PY=/home/user/anaconda3/envs/QCNet/bin/python
for d in lis_ny lis_multi ind_dyn; do R=$S/runs/tutr/$d; O=$R/amend; D=$O/test_dump
  SPLIT=test $PY $S/tutr/ours_v1_scripts/dump_ds3.py $d amend_e0=$O/expert0/best.pth=$D amend_e1=$O/expert1/best.pth=$D amend_e2=$O/expert2/best.pth=$D
  $PY $S/amend_compose.py $O/amend_test.json $O/amend_test_traj.npz test $O/router_choice.npz $R/vanilla/test_dump/theta0_test_traj.npz $D/amend_e0_test_traj.npz $D/amend_e1_test_traj.npz $D/amend_e2_test_traj.npz; echo "$d compose rc=$?"
done; echo ALL_DONE
