#!/bin/bash
# (2026-12-14) C2 component arms: Val + Test candidate dumps for RHP / QCNet (TUTR dumps come from run_1r_c2.sh). Unfinished runs are skipped; existing dumps are skipped by the eval scripts.
# usage: dump_c2.sh rhp|qcnet
S=/media/user/서도현7/TB_SCI/s300; PY=/home/user/anaconda3/envs/QCNet/bin/python; B=$1
for ds in ind_dyn lis_multi lis_ny; do for tg in nh ns nr; do
  if [ $B = rhp ]; then
    case $ds in ind_dyn) R=$S/runs/rhp/$ds/cx1rlr3e3gda$tg;; *) R=$S/runs/rhp/$ds/cx1rlr1e4all$tg;; esac
    [ -f $R/r1/done.json ] || { echo "[$(date '+%F %T')] SKIP rhp $ds $tg"; continue; }
    for SP in val test; do SPLIT=$SP bash $S/rhp/s300_rhp_eval_test.sh $ds ours_cx1r_c2$tg $R/r1 > /dev/null 2>&1; echo "[$(date '+%F %T')] rhp $ds $tg $SP rc=$?"; done
  else
    case $ds in lis_ny) R=$S/runs/qcnet/$ds/ours_cx1r_lr1e3dec$tg;; *) R=$S/runs/qcnet/$ds/ours_cx1r_lr3e3$tg;; esac
    CK=$($PY -c "import json;print(json.load(open('$R/final.json'))['eval_ckpt'])" 2>/dev/null); [ -f "$CK" ] || { echo "[$(date '+%F %T')] SKIP qcnet $ds $tg"; continue; }
    for SP in val test; do SPLIT=$SP bash $S/qcnet/s300_qc_eval_test.sh $ds ours_cx1r_c2$tg $CK > /dev/null 2>&1; echo "[$(date '+%F %T')] qcnet $ds $tg $SP rc=$?"; done
  fi
done; done; echo "[$(date '+%F %T')] DUMP_DONE $B"
