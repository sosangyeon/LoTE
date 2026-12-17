#!/bin/bash
ds=$1; S=$(dirname $0)
for g in 1.0 0.5 2.0; do v=lr3e4_tw$(echo $g | tr -d .); bash $S/run_ds_lr.sh $ds $v --lr 0.0003 --tailw $g; done
echo "ALL_DONE $ds"
