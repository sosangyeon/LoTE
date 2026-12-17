#!/bin/bash
# (2026-12-04) ind_dyn 재개: 표본 구성 검사(내 검증 코드의 배치 가정) 수정 뒤 GAL·전문가만 다시 → 덤프. 기본 판·FEND 는 끝남(건너뜀).
set -u
H=/media/user/서도현7/TB_SCI/s300/tutr; PY=/home/user/anaconda3/envs/QCNet/bin/python; cd $H
say(){ echo "[$(date '+%F %T')] run_resume_ind $*" | tee -a $H/pipeline.log; }
$PY s300_tutr.py ind_dyn expert > out/main_ind_dyn_expert2.out 2>&1 &
P1=$!
sleep 20
$PY s300_tutr.py ind_dyn gal > out/main_ind_dyn_gal2.out 2>&1 &
P2=$!
F=0
wait $P1 || F=1
wait $P2 || F=1
[ $F = 0 ] || { say "실패 있음"; exit 1; }
$PY s300_tutr.py ind_dyn dump > out/main_ind_dyn_dump.out 2>&1 || { say "dump 실패"; exit 1; }
say "S300_TUTR_IND_DONE"
