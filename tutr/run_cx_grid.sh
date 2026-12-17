#!/bin/bash
# 사전 등록 격자(PLAN_tutr_cx_build S6): g0 base × β{0.25,0.5,1}, g0 none × β{0.5,1}. 한 칸씩 순차.
DS=$1; PY=/home/user/anaconda3/envs/QCNet/bin/python
for v in "gbase_b050 base 0.5" "gbase_b025 base 0.25" "gbase_b100 base 1.0" "gnone_b050 none 0.5" "gnone_b100 none 1.0"; do
  set -- $v; name=$1; g0=$2; beta=$3
  $PY s300_tutr_cx.py $DS cx --variant $name --g0 $g0 --beta $beta || { echo "FAIL $name"; exit 1; }
done
echo GRID_DONE
