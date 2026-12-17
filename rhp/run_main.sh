#!/bin/bash
# (2026-12-04) s300 RHP 본 학습 큐 — 칸 순서대로: θ0 준비(logs/status.txt 의 "rhp <ds> rc=0") 대기 → theta0 → 네 방법 병렬 → val 평가·덤프 → LoRA 출력 검사. test 없음.
HERE=/media/user/서도현7/TB_SCI/s300/rhp; S=/media/user/서도현7/TB_SCI/s300
PY=/home/user/anaconda3/envs/QCNet/bin/python; L=/media/user/서도현7/FEND_GALTraj/experiments/_code/run_with_ledger.sh
st(){ echo "- [$(date '+%m-%d %H:%M')] $*" >> $HERE/status.md; }
for DS in "$@"; do
  R=$S/runs/rhp/$DS; mkdir -p $R
  until grep -q "rhp $DS rc=" $S/logs/status.txt; do sleep 60; done
  grep -q "rhp $DS rc=0" $S/logs/status.txt || { st "$DS vanilla 300 실패(rc≠0) — 이 칸 건너뜀"; continue; }
  bash $HERE/s300_rhp_chain.sh $DS theta0 > $R/main_theta0.out 2>&1 || { st "$DS theta0 실패"; continue; }
  st "$DS 본 학습 시작(θ0 = vanilla best200 epoch $($PY -c "import json;print(json.load(open('$R/theta0/theta0.json'))['best200']['epoch'])"))"
  : > $R/main_rc.txt
  for M in expert gal fend base; do ( bash $HERE/s300_rhp_chain.sh $DS $M > $R/main_$M.out 2>&1; echo "$M rc=$?" >> $R/main_rc.txt ) & sleep 20; done; wait
  st "$DS 학습 끝: $(tr '\n' ' ' < $R/main_rc.txt)"
  bash $HERE/s300_rhp_chain.sh $DS eval > $R/main_eval.out 2>&1; echo "eval rc=$?" >> $R/main_rc.txt
  env RHP_DATA=data_p50 bash $L s300_rhp_loracheck_$DS 8 -- $PY $HERE/s300_lora_check.py $DS $R/theta0/ckpt $R/expert $R/expert/lora_check.json > $R/expert/lora_check.log 2>&1; echo "lora_check rc=$?" >> $R/main_rc.txt
  st "$DS 평가·검사 끝: $(tr '\n' ' ' < $R/main_rc.txt)"
  echo "MAIN_END $DS" >> $R/main_rc.txt
done
echo ALL_END >> $HERE/logs/run_main.done
