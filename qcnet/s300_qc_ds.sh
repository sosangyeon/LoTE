#!/bin/bash
# (2026-12-04 s300, QCNet) 한 칸 전체: θ0 준비(logs/status.txt "qcnet <ds> rc=0") 대기 → 네 방법 체인(원장이 GPU 를 조정) → val 평가·덤프·검증. test 없음.
# 사용: s300_qc_ds.sh <ds>
set -u
DS=$1; S3=/media/user/서도현7/TB_SCI/s300; H=$S3/qcnet; LOG=$S3/qcnet/logs/ds_$DS.log; mkdir -p $S3/qcnet/logs
say(){ echo "[$(date '+%F %T')] $DS $*" | tee -a $LOG; }
until grep -q "qcnet $DS rc=" $S3/logs/status.txt; do sleep 120; done
grep -q "qcnet $DS rc=0" $S3/logs/status.txt || { say "Vanilla 실패 표시 — 중단: $(grep "qcnet $DS rc=" $S3/logs/status.txt)"; exit 3; }
say "θ0 준비됨 → 네 방법 시작"
RC=$S3/qcnet/logs/rc_$DS.txt; : > $RC
for M in ours_ex gal fend ours_base; do
  ( bash $H/s300_qc_chain.sh $DS $M > $S3/qcnet/logs/chain_${DS}_$M.out 2>&1; echo "$M rc=$?" >> $RC ) &
  sleep 45
done
wait; say "체인 끝 $(tr '\n' ' ' < $RC)"
grep -q "rc=[1-9]" $RC && { say "실패한 체인 있음 — 평가로 넘어가지 않음"; exit 4; }
bash $H/s300_qc_eval.sh $DS > $S3/qcnet/logs/eval_$DS.out 2>&1; rc=$?
say "평가·검증 rc=$rc"; exit $rc
