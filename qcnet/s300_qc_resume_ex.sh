#!/bin/bash
# (2026-12-04 s300, QCNet) 사용자 승인 (A): 병합 대조 허용 1e-6 에 걸려 멈춘 ours_ex 체인을 이어서 돌린다.
#   1) 실패 라운드의 train 폴더(학습 흔적 없음)를 train_fail_tol1e-6 으로 이름만 바꿔 보존
#   2) 그 칸의 s300_qc_ds.sh 가 아직 돌면 끝날 때까지 대기(다른 체인 완료 대기)
#   3) ours_ex 체인 재실행(marks 로 끝난 단계 건너뜀, 새 허용 1e-5)
#   4) 네 방법 모두 final.json 이 있으면 s300_qc_eval.sh (val 만, test 없음)
# 사용: s300_qc_resume_ex.sh <ds> <실패 라운드 번호>
set -u
DS=$1; K=$2
S3=/media/user/서도현7/TB_SCI/s300; H=$S3/qcnet; RUN=$S3/runs/qcnet/$DS
say(){ echo "[$(date '+%F %T')] $DS 재개 $*" | tee -a $H/logs/resume_$DS.log; }
F=$RUN/ours_ex/r$K/train
if [ -d $F ]; then
  [ -e $F/lightning_logs ] && { say "r$K 에 학습 흔적 있음 — 중단"; exit 2; }
  mv $F $RUN/ours_ex/r$K/train_fail_tol1e-6 && say "r$K 실패 폴더 보존 → train_fail_tol1e-6"
fi
SR=/media/user/서도현7/QCNet_ours_v7/FEND_GALTraj/experiments/${DS}_qcnet_galtraj_s300ex/outputs/E_gal_v$K/train_raw
if [ -d $SR ]; then
  [ -e $SR/processed ] && { say "준비 폴더에 processed 있음 — 중단: $SR"; exit 2; }
  mv $SR ${SR}_fail_tol1e-6 && say "r$K 학습 데이터 준비 폴더 보존 → train_raw_fail_tol1e-6"
fi
while pgrep -f "s300_qc_ds.sh $DS\$" > /dev/null; do sleep 120; done
say "칸 실행기 끝남 → ours_ex 체인 재실행"
bash $H/s300_qc_chain.sh $DS ours_ex >> $H/logs/chain_${DS}_ours_ex.out 2>&1; rc=$?
say "ours_ex rc=$rc"; [ $rc = 0 ] || exit 3
for M in fend gal ours_ex ours_base; do
  test -f $RUN/$M/final.json || { say "$M final.json 없음 — 평가로 넘어가지 않음"; exit 4; }
done
bash $H/s300_qc_eval.sh $DS > $H/logs/eval_$DS.out 2>&1; rc=$?
say "평가·검증 rc=$rc"; exit $rc
