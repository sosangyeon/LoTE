#!/bin/bash
# (2026-12-11 ablation) RHP 일반 전문가 1라운드 x 100 epoch (최종 판과 같은 학습률·LoRA 부분) + test/val 덤프
H=/media/user/서도현7/TB_SCI/s300/rhp; B=/media/user/서도현7/TB_SCI/s300/runs/rhp
one(){ local ds=$1 lt=$2 pt=$3 tag; tag=ex1r${lt:+lr$lt}$pt
  RHP_LT=$lt RHP_PT=$pt bash $H/s300_rhp_ex1r_chain.sh $ds ex1r || { echo "TRAINFAIL $ds"; return; }
  bash $H/s300_rhp_eval_test.sh $ds $tag $B/$ds/$tag/r1; SPLIT=val bash $H/s300_rhp_eval_test.sh $ds $tag $B/$ds/$tag/r1; echo "RUN_DONE $ds $tag"; }
one lis_ny "" ""; one lis_multi "" ""; one ind_dyn 3e3 gda
echo ALL_DONE_RHP
