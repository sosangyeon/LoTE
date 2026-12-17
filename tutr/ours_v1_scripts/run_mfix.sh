#!/bin/bash
# (12-06 ①) 칸 수 m 을 학습·채굴·best 선택에 일치시킨 전문가. usage: run_mfix.sh <ds> <m>
ds=$1; m=$2; S=$(dirname $0)
bash $S/run_ds_lr.sh $ds lr3e4_m${m}seq --lr 0.0003 --rho 1.0 --m $m
echo "ALL_DONE $ds"
