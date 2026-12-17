#!/bin/bash
# (2026-12-14) C2 ablation driver for one backbone: smoke of the nr arm on lis_ny, then the three arms on the cells.
# usage: run_c2_all.sh tutr|rhp|qcnet      (qcnet = lis_multi and lis_ny only; ind_dyn was started by qcnet/run_c2.sh)
S=/media/user/서도현7/TB_SCI/s300; PY=/home/user/anaconda3/envs/QCNet/bin/python; BB=$1; LG=$S/analysis_ablation_20261210/c2_logs; mkdir -p $LG
say(){ echo "[$(date '+%F %T')] $BB $*"; }
case $BB in
tutr)
  cd $S/tutr
  $PY s300_tutr_cx_c2.py lis_ny cx --smoke --variant c2nr --g0 base --beta 0.5 --reg closest --lr 3e-3 --rho 1.0 --m 4 --nosignal > $LG/tutr_smoke_nr.out 2>&1; rc=$?
  [ $rc = 0 ] && [ -f $S/runs/tutr/_smoke/lis_ny/ours_cx_c2nr/r1/best.json ] || { say "SMOKE_FAIL rc=$rc"; exit 1; }; say SMOKE_OK
  for ds in lis_ny lis_multi ind_dyn; do
    case $ds in lis_multi) BA="--lr 3e-4";; *) BA="--lr 3e-3 --rho 1.0 --m 4";; esac
    for TG in nh ns nr; do case $TG in nh) XA="--lamL 0";; ns) XA="--beta 0";; nr) XA="--nosignal";; esac
      ( bash $S/tutr/ours_v1_scripts/run_1r_c2.sh $ds c2$TG $BA $XA > $LG/tutr_${ds}_$TG.out 2>&1 ) & sleep 15; done; wait
    say "DONE $ds $(for TG in nh ns nr; do tail -1 $LG/tutr_${ds}_$TG.out | cut -c1-40; done | tr '\n' ' ')"
  done;;
rhp)
  S300_SMOKE=1 RHP_LT=1e4 RHP_PT=all C2TG=nr bash $S/rhp/s300_rhp_cx1r_c2_chain.sh lis_ny cx1r > $LG/rhp_smoke_nr.out 2>&1
  grep -q "<<< cx1r rc=0" $LG/rhp_smoke_nr.out || { say "SMOKE_FAIL"; exit 1; }; say SMOKE_OK
  for ds in lis_ny lis_multi ind_dyn; do
    case $ds in ind_dyn) LT=3e3; PT=gda;; *) LT=1e4; PT=all;; esac
    for TG in nh ns nr; do ( RHP_LT=$LT RHP_PT=$PT C2TG=$TG bash $S/rhp/s300_rhp_cx1r_c2_chain.sh $ds cx1r > $LG/rhp_${ds}_$TG.out 2>&1 ) & sleep 15; done; wait
    say "DONE $ds $(for TG in nh ns nr; do tail -1 $LG/rhp_${ds}_$TG.out | cut -c1-60; done | tr '\n' ' ')"
  done;;
qcnet)
  bash $S/qcnet/s300_cx1r_c2pt_chain.sh lis_ny 1e3 dec nr smoke > $LG/qcnet_smoke_pt_nr.out 2>&1
  tail -1 $LG/qcnet_smoke_pt_nr.out | grep -q S300_DONE || { say "SMOKE_FAIL"; exit 1; }; say SMOKE_OK
  for TG in nh ns nr; do bash $S/qcnet/s300_cx1r_c2pt_chain.sh lis_ny 1e3 dec $TG > $LG/qcnet_lis_ny_$TG.out 2>&1; say "lis_ny $TG $(tail -1 $LG/qcnet_lis_ny_$TG.out | cut -c1-80)"; done
  for TG in nh ns nr; do bash $S/qcnet/s300_cx1r_c2_chain.sh lis_multi 3e3 $TG > $LG/qcnet_lis_multi_$TG.out 2>&1; say "lis_multi $TG $(tail -1 $LG/qcnet_lis_multi_$TG.out | cut -c1-80)"; done;;
esac
say ALL_DONE
