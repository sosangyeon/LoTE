#!/bin/bash
# (12-06) inD 칸 4개 손해 항 계수 λL 비교. usage: run_lamL.sh <λL> <tag>
S=$(dirname $0); bash $S/run_ds_lr.sh ind_dyn lr3e4_m4seq_$2 --lr 0.0003 --rho 1.0 --m 4 --lamL $1; echo "ALL_DONE $2"
