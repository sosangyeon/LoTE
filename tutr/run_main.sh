#!/bin/bash
# (2026-12-04 s300 TUTR) 본 학습: 칸 순서 lis_ny → lis_multi → ind_dyn, 칸 안에서는 네 방법(기본 판·전문가·GAL·FEND)을 동시에(GPU 는 원장이 조정), 끝나면 val 덤프.
# 사용: nohup bash run_main.sh > out/run_main.out 2>&1 &     (칸 지정: bash run_main.sh lis_multi ind_dyn)
set -u
H=/media/user/서도현7/TB_SCI/s300/tutr; PY=/home/user/anaconda3/envs/QCNet/bin/python; cd $H; mkdir -p out
say(){ echo "[$(date '+%F %T')] run_main $*" | tee -a $H/pipeline.log; }
DSL="${*:-lis_ny lis_multi ind_dyn}"
for DS in $DSL; do
  say "$DS 시작"
  $PY s300_tutr.py $DS theta0 > out/main_${DS}_theta0.out 2>&1 || { say "$DS theta0 실패"; exit 1; }
  PIDS=""
  for M in base expert gal fend; do
    $PY s300_tutr.py $DS $M > out/main_${DS}_$M.out 2>&1 &
    PIDS="$PIDS $!"
    sleep 20
  done
  FAIL=0
  for P in $PIDS; do wait $P || FAIL=1; done
  [ $FAIL = 0 ] || { say "$DS 방법 중 실패 있음 — out/main_${DS}_*.out 확인 (다음 칸으로 넘어가지 않음)"; exit 1; }
  $PY s300_tutr.py $DS dump > out/main_${DS}_dump.out 2>&1 || { say "$DS dump 실패"; exit 1; }
  say "$DS 끝"
done
say "S300_TUTR_MAIN_DONE"
