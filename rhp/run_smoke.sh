#!/bin/bash
# (2026-12-04) SPEC 6 스모크 — lis_ny, 라운드당 2 epoch × 3. 네 방법 병렬 → val 평가·덤프 → LoRA 출력 검사
HERE=/media/user/서도현7/TB_SCI/s300/rhp; DS=${1:-lis_ny}; export S300_SMOKE=1
R=/media/user/서도현7/TB_SCI/s300/runs/rhp/_smoke/$DS; mkdir -p $R
PY=/home/user/anaconda3/envs/QCNet/bin/python; L=/media/user/서도현7/FEND_GALTraj/experiments/_code/run_with_ledger.sh
for M in expert gal fend base; do ( bash $HERE/s300_rhp_chain.sh $DS $M > $R/smoke_$M.out 2>&1; echo "$M rc=$?" >> $R/smoke_rc.txt ) & sleep 5; done; wait
bash $HERE/s300_rhp_chain.sh $DS eval > $R/smoke_eval.out 2>&1; echo "eval rc=$?" >> $R/smoke_rc.txt
env RHP_DATA=data_p50 bash $L s300_rhp_loracheck_smoke_$DS 8 -- $PY $HERE/s300_lora_check.py $DS /media/user/서도현7/TB_SCI/s300/runs/rhp/$DS/theta0/ckpt $R/expert $R/lora_check.json > $R/lora_check.log 2>&1; echo "lora_check rc=$?" >> $R/smoke_rc.txt
echo SMOKE_END >> $R/smoke_rc.txt
