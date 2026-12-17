#!/bin/bash
# (2026-12-13 s300 AMEND, QCNet) the kept router applied to one split: run_amend_qc_route.sh <ds> <val|test>  -> runs/qcnet/<ds>/amend/router_choice_<split>.npz
set -u
DS=${1:?ds}; SP=${2:?split}; S3=/media/user/서도현7/TB_SCI/s300; H=$S3/qcnet/amend; RQ=/media/user/서도현7/QCNet_ours_v7; FG=$RQ/FEND_GALTraj
PY=/home/user/anaconda3/envs/QCNet/bin/python; L=/media/user/서도현7/FEND_GALTraj/experiments/_code/run_with_ledger.sh
QENG=$RQ/ijat/gal/models/predictors/qcnet/gal_qcnet/highD/_qcnet_patched; O=$S3/runs/qcnet/$DS/amend; N=route_$SP
case $DS in ind_dyn) GIB=64;; *) GIB=20;; esac
[ -f $O/$N.done ] && { echo "$N done already"; exit 0; }; [ -e $O/$N/lightning_logs ] && { echo "$N has an earlier run"; exit 9; }
export PYTHONPATH="$RQ/run/topo_site:$FG:$QENG" PV7_TOPO=1 PV7_TOPO_LOG=$O/topo_patch.jsonl; cd $FG; mkdir -p $O/$N
LS=$($PY $H/amend_qc_prep.py $DS route $O/$N $O 1 --am_split $SP 2>$O/$N.prep.err) || { echo "prep failed"; exit 4; }
bash $L s3qc_amend_${N}_$DS $GIB -- bash $LS > $O/$N/logs/train.log 2>&1; [ -f $O/$N.done ] || { echo "$N did not finish"; exit 5; }; tail -1 $O/route.jsonl
