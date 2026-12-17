#!/bin/bash
# (2026-12-13 s300 AMEND, QCNet) <ds>: cluster -> experts 0,1,2 (one after another, each from theta0, 100 epochs) -> router. No test step.
# smoke: AMEND_SMOKE=1 (2 epochs, 3 train batches per epoch for experts, output runs/qcnet/<ds>/amend_smoke)
set -u
DS=${1:?ds}; S3=/media/user/서도현7/TB_SCI/s300; H=$S3/qcnet/amend; RQ=/media/user/서도현7/QCNet_ours_v7; FG=$RQ/FEND_GALTraj
PY=/home/user/anaconda3/envs/QCNet/bin/python; L=/media/user/서도현7/FEND_GALTraj/experiments/_code/run_with_ledger.sh
QENG=$RQ/ijat/gal/models/predictors/qcnet/gal_qcnet/highD/_qcnet_patched
if [ "${AMEND_SMOKE:-0}" = 1 ]; then O=$S3/runs/qcnet/$DS/amend_smoke; EP=2; SFX=smoke; XT="--vc_o13_limit_train 3"; else O=$S3/runs/qcnet/$DS/amend; EP=100; SFX=""; XT=""; fi
case $DS in ind_dyn) GIB=${GIB:-64};; lis_multi|lis_ny) GIB=${GIB:-20};; *) exit 2;; esac
mkdir -p $O; say(){ echo "[$(date '+%F %T')] qcnet amend$SFX $DS $*" | tee -a $O/chain.log; }
export PYTHONPATH="$RQ/run/topo_site:$FG:$QENG" PV7_TOPO=1 PV7_TOPO_LOG=$O/topo_patch.jsonl; cd $FG
stage(){ # <name> <mode> <done file> <extra...>
  local N=$1 M=$2 DONE=$3; shift 3; [ -f $DONE ] && { say "$N done already"; return 0; }
  [ -e $O/$N/lightning_logs ] && { say "$N has an earlier run: $O/$N"; return 9; }
  mkdir -p $O/$N; local LS; LS=$($PY $H/amend_qc_prep.py $DS $M $O/$N $O $EP "$@" 2>$O/$N.prep.err) || { say "$N prep failed $(tail -2 $O/$N.prep.err)"; return 4; }
  say "$N start"; bash $L s3qc_amend${SFX}_${N}_$DS $GIB -- bash $LS > $O/$N/logs/train.log 2>&1; say "$N rc=$?"
  [ -f $DONE ] || { say "$N did not finish"; return 5; }; }
stage cluster cluster $O/cluster.done || exit 1
say "cluster $(tail -1 $O/cluster.jsonl | cut -c1-400)"
for c in 0 1 2; do
  stage expert$c expert $O/expert$c/amend.done --am_labels $O/cluster.npz --am_c $c --am_alpha 0.5 $XT || exit 2
  say "expert $c $(tr -d '\n' < $O/expert$c/amend_best.json | cut -c1-400)"
done
EX=$($PY -c "import json;print(','.join(json.load(open('$O/expert%d/amend_best.json' % c))['ckpt'] for c in range(3)))")
stage router router $O/router.done --am_labels $O/cluster.npz --am_experts "$EX" --am_epochs $EP || exit 3
say "DONE $(tr -d '\n ' < $O/router_best.json | cut -c1-500)"
echo "[$(date '+%F %T')] qcnet amend$SFX $DS rc=0" >> $S3/logs/status.txt
