#!/bin/bash
# (2026-12-11 ablation) LoRA 랭크 16 (alpha 8, alpha/r = 0.5 유지), 나머지는 최종 판과 같은 설정. 일반 전문가 학습(run_ex1r.sh)이 끝난 뒤 시작
A=/media/user/서도현7/TB_SCI/s300/analysis_ablation_20261210; S=/media/user/서도현7/TB_SCI/s300/tutr/ours_v1_scripts
until grep -q ALL_DONE $A/run_ex1r.log; do sleep 60; done
bash $S/run_1r.sh lis_ny lr3e3_m4seq_1r100_r16 --lr 0.003 --m 4 --rho 1.0 --rank 16
bash $S/run_1r.sh lis_multi lr3e4_1r100_r16 --lr 0.0003 --rho 0.95 --rank 16
bash $S/run_1r.sh ind_dyn lr3e3_m4seq_1r100_r16 --lr 0.003 --m 4 --rho 1.0 --rank 16
echo ALL_DONE_R16
