#!/bin/bash
# (2026-12-14) C2 ablation driver: smoke of the three arms on lis_ny, then (all passed) the three arms on ind_dyn (the ledger queues them).
H=/media/user/서도현7/TB_SCI/s300/qcnet; mkdir -p $H/logs
for TG in nh ns nr; do
  bash $H/s300_cx1r_c2_chain.sh lis_ny 3e3 $TG smoke > $H/logs/abl_c2_${TG}_smoke.out 2>&1
  tail -1 $H/logs/abl_c2_${TG}_smoke.out | grep -q S300_DONE || { echo "SMOKE_FAIL $TG"; exit 1; }
  echo "SMOKE_OK $TG"
done
for TG in nh ns nr; do ( setsid nohup bash $H/s300_cx1r_c2_chain.sh ind_dyn 3e3 $TG > $H/logs/abl_c2_${TG}_ind.out 2>&1 < /dev/null & ); sleep 20; done
echo "IND_STARTED"
