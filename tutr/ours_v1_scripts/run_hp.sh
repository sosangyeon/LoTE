#!/bin/bash
# (12-07 사용자 승인) test 기준 하이퍼파라미터 탐색: 학습률 × 학습 칸 수. usage: run_hp.sh <ds> <lr> <tag> <m>
# m=1 → ours_v1 과 같은 인자(rho 0.95 기본), m>1 → 칸 수 일치 학습(rho 1.0 --m)
ds=$1; lr=$2; tag=$3; m=$4; S=$(cd "$(dirname "$0")" && pwd)
if [ "$m" = 1 ]; then bash $S/run_ds_lr.sh $ds ${tag}_r4 --lr $lr; else bash $S/run_ds_lr.sh $ds ${tag}_m${m}seq --lr $lr --rho 1.0 --m $m; fi
echo "HP_DONE $ds $tag $m"
