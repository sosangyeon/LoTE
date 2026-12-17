#!/bin/bash
# (2026-12-13) AMEND RHP test, once, after the user allowed it: router choice on test -> test dumps of the three experts (existing evaluator) -> routed set
S=/media/user/서도현7/TB_SCI/s300; H=$S/rhp/amend; PY=/home/user/anaconda3/envs/QCNet/bin/python; L=/media/user/서도현7/FEND_GALTraj/experiments/_code/run_with_ledger.sh
for d in lis_ny lis_multi ind_dyn; do R=$S/runs/rhp/$d; A=$R/amend; V=$R/test
  ( cd /media/user/서도현7/RHP_ours_v7/run && env RHP_DATA=data_p50 bash $L s300_rhp_amend_routetest_$d 6 -- $PY $H/amend_rhp.py route $d $A test > $A/route_test.log 2>&1 ) || { echo "$d route failed"; continue; }
  bash $S/rhp/s300_rhp_eval_test.sh $d amend_e0 $A/expert0/view amend_e1 $A/expert1/view amend_e2 $A/expert2/view || { echo "$d eval failed"; continue; }
  $PY $S/amend_compose.py $A/amend_test.json $A/amend_test_traj.npz test $A/router_choice_test.npz $V/theta0_test_traj.npz $V/amend_e0_test_traj.npz $V/amend_e1_test_traj.npz $V/amend_e2_test_traj.npz; echo "$d compose rc=$?"
done; echo ALL_DONE
