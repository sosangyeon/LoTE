#!/bin/bash
# usage: run_ds_lr.sh <ds> <variant> <extra chain args...>   → 학습 + val/test 덤프
ds=$1; v=$2; shift 2; S=$(cd "$(dirname "$0")" && pwd); B=/media/user/서도현7/TB_SCI/s300/runs/tutr/$ds; PY=/home/user/anaconda3/envs/QCNet/bin/python
cd /media/user/서도현7/TB_SCI/s300/tutr
$PY s300_tutr_cx.py $ds cx --variant $v --g0 base --beta 0.5 --reg closest "$@" || echo "TRAINFAIL $ds $v"
ck=$B/ours_cx_$v/r3/ckpt/best.pth
[ -f $ck ] && $PY $S/dump_ds3.py $ds cx_$v=$ck=$B/ours_cx_$v/test_dump && SPLIT=val $PY $S/dump_ds3.py $ds cx_$v=$ck=$B/ours_cx_$v/val_dump2
echo "RUN_DONE $ds $v"
