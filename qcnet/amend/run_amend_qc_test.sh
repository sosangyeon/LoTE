#!/bin/bash
# (2026-12-13) AMEND QCNet test, once, after the user allowed it: router choice on test -> test dumps of the three experts (existing evaluator) -> routed set
S=/media/user/서도현7/TB_SCI/s300; H=$S/qcnet/amend; PY=/home/user/anaconda3/envs/QCNet/bin/python
for d in lis_ny lis_multi ind_dyn; do R=$S/runs/qcnet/$d; A=$R/amend; V=$R/test
  bash $H/run_amend_qc_route.sh $d test || { echo "$d route failed"; continue; }
  CK(){ $PY -c "import json;print(json.load(open(\"$A/expert$1/amend_best.json\"))[\"ckpt\"])"; }
  bash $S/qcnet/s300_qc_eval_test.sh $d amend_e0 "$(CK 0)" amend_e1 "$(CK 1)" amend_e2 "$(CK 2)" || { echo "$d eval failed"; continue; }
  $PY $S/amend_compose.py $A/amend_test.json $A/amend_test_traj.npz test $A/router_choice_test.npz $V/theta0_test_traj.npz $V/amend_e0_test_traj.npz $V/amend_e1_test_traj.npz $V/amend_e2_test_traj.npz; echo "$d compose rc=$?"
done; echo ALL_DONE
