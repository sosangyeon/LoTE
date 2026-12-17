#!/bin/bash
# (2026-12-13) AMEND re-implementation, TUTR, 3 datasets: cluster -> 3 experts (100 epochs, from theta0) -> router (100 epochs). usage: run_amend_tutr.sh
PY=/home/user/anaconda3/envs/QCNet/bin/python; L=/media/user/서도현7/FEND_GALTraj/experiments/_code/run_with_ledger.sh; cd "$(dirname "$0")"
for ds in lis_ny lis_multi ind_dyn; do
  O=/media/user/서도현7/TB_SCI/s300/runs/tutr/$ds/amend; [ -e $O ] && { echo "$ds: output exists, skip"; continue; }
  bash $L amend_tutr_$ds 18 -- bash -c "$PY amend_tutr.py $ds cluster && for c in 0 1 2; do $PY amend_tutr.py $ds expert \$c || exit 1; done && $PY amend_tutr.py $ds router" > /media/user/서도현7/TB_SCI/s300/logs/amend_tutr_$ds.log 2>&1
  echo "[$(date "+%F %T")] amend tutr $ds rc=$?" | tee -a /media/user/서도현7/TB_SCI/s300/logs/status.txt
done
echo ALL_DONE
