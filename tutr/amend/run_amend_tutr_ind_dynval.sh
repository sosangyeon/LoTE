#!/bin/bash
# (2026-12-13) TUTR ind_dyn again: expert / router checkpoints chosen on the evaluator dyn val rows (--val_dyn), same clusters as the first run (amend_allval_1213)
PY=/home/user/anaconda3/envs/QCNet/bin/python; L=/media/user/서도현7/FEND_GALTraj/experiments/_code/run_with_ledger.sh; cd "$(dirname "$0")"; S=/media/user/서도현7/TB_SCI/s300
VD=$S/runs/tutr/ind_dyn/vanilla/val_theta0/theta0_val_traj.npz
bash $L amend_tutr_ind_dyn_dynval 18 -- bash -c "for c in 0 1 2; do $PY amend_tutr.py ind_dyn expert \$c --val_dyn $VD > $S/logs/amend_tutr_ind_dyn_dynval_e\$c.log 2>&1 & done; wait; $PY amend_tutr.py ind_dyn router --val_dyn $VD" > $S/logs/amend_tutr_ind_dyn_dynval.log 2>&1
echo "[$(date "+%F %T")] amend tutr ind_dyn (dyn val) rc=$?" | tee -a $S/logs/status.txt; echo ALL_DONE
