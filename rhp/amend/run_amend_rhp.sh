#!/bin/bash
# (2026-12-13 s300 AMEND, RHP) <ds>: cluster -> experts 0,1,2 (in parallel, each from theta0, 100 epochs) -> router -> view folders. No test step.
# smoke: AMEND_SMOKE=1 (2 epochs, output runs/rhp/_smoke/<ds>/amend)
set -u
DS=${1:?ds}; ROOT=/media/user/서도현7; RQ=$ROOT/RHP_ours_v7; PY=/home/user/anaconda3/envs/QCNet/bin/python; L=$ROOT/FEND_GALTraj/experiments/_code/run_with_ledger.sh
S=$ROOT/TB_SCI/s300; HERE=$S/rhp/amend; T0=$S/runs/rhp/$DS/theta0/ckpt
if [ "${AMEND_SMOKE:-0}" = 1 ]; then O=$S/runs/rhp/_smoke/$DS/amend; EP=2; SFX=smoke; else O=$S/runs/rhp/$DS/amend; EP=100; SFX=""; fi
[ -e $O ] && { echo "exists $O"; exit 4; }
mkdir -p $O; export OMP_NUM_THREADS=8 IJAT_ROOT=$ROOT/ijat
say(){ echo "[$(date '+%F %T')] rhp amend$SFX $DS $*" | tee -a $O/chain.log; }
cd $RQ/run
say "cluster"
env RHP_DATA=data_p50 bash $L s300_rhp_amend${SFX}_cluster_$DS 6 -- $PY $HERE/amend_rhp.py cluster $DS $O > $O/cluster.log 2>&1 || { say "cluster failed"; exit 1; }
for c in 0 1 2; do
  ( env RHP_DATA=data_p50 RHP_BEST=minade5dyn RHP_E0=1 RHP_KEEP=bestlast RHP_LR=1e-4 RHP_LR_GAMMA=1.0 RHP_INIT=$T0 AMEND_LABELS=$O/cluster.npz AMEND_C=$c AMEND_ALPHA=0.5 \
      bash $L s300_rhp_amend${SFX}_e${c}_$DS 6 -- $PY $HERE/train_rhp_amend.py $DS $O/expert$c $EP > $O/expert$c.log 2>&1; echo $? > $O/expert$c.rc ) &
done
wait
for c in 0 1 2; do [ "$(cat $O/expert$c.rc)" = 0 ] || { say "expert $c failed"; exit 2; }; say "expert $c $(tr -d '\n ' < $O/expert$c/amend_best.json)"; done
say "router"
env RHP_DATA=data_p50 bash $L s300_rhp_amend${SFX}_router_$DS 6 -- $PY $HERE/amend_rhp.py router $DS $O $EP > $O/router.log 2>&1 || { say "router failed"; exit 3; }
for c in 0 1 2; do $PY $S/rhp/s300_tools.py view $DS $O/expert$c/amend_ckpt $O/expert$c/view > /dev/null || { say "view $c failed"; exit 5; }; done
say "DONE $(tr -d '\n ' < $O/router_best.json | cut -c1-400)"
echo "[$(date '+%F %T')] rhp amend$SFX $DS rc=0" >> $S/logs/status.txt
