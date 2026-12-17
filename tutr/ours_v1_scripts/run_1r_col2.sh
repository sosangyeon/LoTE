#!/bin/bash
# (12-07 사용자 제안) 1라운드 × 100 epoch. usage: run_1r.sh <ds> <variant> <extra chain args...>  → 학습 + val/test 덤프(최종 = r1)
ds=$1; v=$2; shift 2; S=$(cd "$(dirname "$0")" && pwd); B=/media/user/서도현7/TB_SCI/s300/runs/tutr/$ds; PY=/home/user/anaconda3/envs/QCNet/bin/python
cd /media/user/서도현7/TB_SCI/s300/tutr
$PY s300_tutr_cx_col2.py $ds cx --variant $v --g0 base --beta 0.5 --reg closest --epochs 100 "$@" || echo "TRAINFAIL $ds $v"
ck=$B/ours_cx_$v/r1/ckpt/best.pth; [ -f $B/ours_cx_$v/r2/best.json ] && { echo "라운드 2 존재 — 1라운드 판 아님"; exit 1; }
[ -f $ck ] && $PY $S/dump_ds3.py $ds cx_$v=$ck=$B/ours_cx_$v/test_dump && SPLIT=val $PY $S/dump_ds3.py $ds cx_$v=$ck=$B/ours_cx_$v/val_dump2
echo "RUN_DONE $ds $v"
