#!/bin/bash
# (2026-12-14) C2 ablation, nine cells: copies that switch off ONE component of the r-driven training. Existing files are not edited.
#   nh = no harm term (lamL 0) · ns = no score-target mixing (beta 0) · nr = resampling by the expert's own error instead of r
# Creates: tutr/s300_tutr_cx_c2.py, tutr/ours_v1_scripts/run_1r_c2.sh, RHP run/rhp_v7_train_cx_c2.py, rhp/s300_rhp_cx1r_c2_chain.sh,
#          qcnet/s300_cx1r_c2pt_chain.sh + spec overrides (lis_ny decoder-only cell). Run once.
set -eu
S=/media/user/서도현7/TB_SCI/s300; RQ=/media/user/서도현7/RHP_ours_v7
new(){ [ -e "$1" ] && { echo "exists $1"; exit 1; }; return 0; }

# ---------- TUTR: option --nosignal (drops --cx_signal r)
T=$S/tutr/s300_tutr_cx_c2.py; new $T
sed -e 's/^ap.add_argument("--epochs", default="", help="smoke 용/ap.add_argument("--nosignal", action="store_true", help="(12-14 C2 ablation) 재표집 오차를 r 대신 전문가 단독 오차로(--cx_signal 을 넘기지 않음)")\nap.add_argument("--epochs", default="", help="smoke 용/' \
    -e 's/"--cx_val": 1, "--cx_signal": "r", "--cx_slot_loss": 1,/"--cx_val": 1, **({} if A.nosignal else {"--cx_signal": "r"}), "--cx_slot_loss": 1,/' $S/tutr/s300_tutr_cx.py > $T
[ "$(diff $S/tutr/s300_tutr_cx.py $T | grep -c '^[<>]')" = 3 ] || { echo "tutr copy diff unexpected"; diff $S/tutr/s300_tutr_cx.py $T | cut -c1-200; exit 1; }
U=$S/tutr/ours_v1_scripts/run_1r_c2.sh; new $U
sed -e 's/\$PY s300_tutr_cx\.py /$PY s300_tutr_cx_c2.py /' $S/tutr/ours_v1_scripts/run_1r.sh > $U; grep -q s300_tutr_cx_c2.py $U

# ---------- RHP trainer: option --cx_rs_own 1 (resampling error = expert alone, the non-cx branch of rs_mine)
P=$RQ/run/rhp_v7_train_cx_c2.py; new $P
sed -e 's/^\(ap.add_argument("--cx_beta", type=float, default=0.5);.*\)$/\1; ap.add_argument("--cx_rs_own", type=int, default=0, help="(12-14 C2 ablation) 1 = 재표집 오차를 r 대신 전문가 단독 오차로")/' \
    -e 's/^        if CX:\( *# (12-07) 재표집 오차 = r\)/        if CX and not int(v7.cx_rs_own):\1/' $RQ/run/rhp_v7_train_cx.py > $P
[ "$(diff $RQ/run/rhp_v7_train_cx.py $P | grep -c '^[<>]')" = 4 ] || { echo "rhp trainer copy diff unexpected"; diff $RQ/run/rhp_v7_train_cx.py $P | cut -c1-200; exit 1; }

# ---------- RHP chain: from the lr/parts copy; adds lr tag 1e4, parts tag all (= default parts), C2TG
C=$S/rhp/s300_rhp_cx1r_c2_chain.sh; new $C
sed -e 's/case \$RLT in 3e4) RLR=3e-4;;/case $RLT in 1e4) RLR=1e-4;; 3e4) RLR=3e-4;;/' \
    -e 's/case \$RPT in gda) RPARTS=gda;; \*) exit 2;; esac; LTS=lr\$RLT\$RPT/case $RPT in gda) RPARTS=gda;; all) RPARTS=;; *) exit 2;; esac; C2TG=${C2TG:?C2TG=nh|ns|nr}; C2B=0.5; C2L=1.0; C2O=0; case $C2TG in nh) C2L=0.0;; ns) C2B=0.0;; nr) C2O=1;; *) exit 2;; esac; LTS=lr$RLT$RPT$C2TG/' \
    -e 's#\$RQ/run/rhp_v7_train_cx\.py \(.*\)--cx 1 --cx_beta 0\.5 --cx_lamL 1\.0 --cx_rho 0\.95 --v7_lora_parts \$RPARTS#$RQ/run/rhp_v7_train_cx_c2.py \1--cx 1 --cx_beta $C2B --cx_lamL $C2L --cx_rho 0.95 --cx_rs_own $C2O ${RPARTS:+--v7_lora_parts $RPARTS}#' \
    -e '2s/^/# (2026-12-14 C2 ablation 사본: r 학습 요소 하나를 끈 arm — C2TG=nh|ns|nr, RHP_LT 에 1e4, RHP_PT 에 all(= 기본 부분) 추가, 학습기 = rhp_v7_train_cx_c2.py)\n/' \
    $S/rhp/s300_rhp_cx1r_lrpt_chain.sh > $C
grep -q 'rhp_v7_train_cx_c2.py' $C && grep -q 'cx_rs_own \$C2O' $C && grep -q 'LTS=lr\$RLT\$RPT\$C2TG' $C && grep -q '1e4) RLR=1e-4' $C

# ---------- QCNet lis_ny cell (decoder only): from the lr/parts chain
Q=$S/qcnet/s300_cx1r_c2pt_chain.sh; new $Q
sed -e 's/^DS=\$1; LT=\$2; PT=\$3; MODE=\${4:-};/DS=$1; LT=$2; PT=$3; TG=$4; MODE=${5:-}; case $TG in nh) C2X="--cx_reg=closest --cx_beta=0.5 --cx_lamL=0.0 --cx_rho=0.95";; ns) C2X="--cx_reg=closest --cx_beta=0.0 --cx_lamL=1.0 --cx_rho=0.95";; nr) C2X="--cx_reg=closest --cx_beta=0.5 --cx_lamL=1.0 --cx_rho=0.95"; export CX_NOSIGNAL=1;; *) echo "tag nh|ns|nr"; exit 2;; esac;/' \
    -e 's/lr\$LT\$PT/lr$LT$PT$TG/g' \
    -e 's/CX_EXTRA="--cx_reg=closest --cx_beta=0\.5 --cx_lamL=1\.0 --cx_rho=0\.95 --vc_lora_parts=\$PARTS"/CX_EXTRA="$C2X --vc_lora_parts=$PARTS"/' \
    -e 's#\$H/cx_lib\.py#$H/cx_lib_c2.py#' \
    -e '2s/^/# (2026-12-14 C2 ablation 사본: r 학습 요소 하나를 끈 arm — 인자 <ds> <lr태그> <부분태그> <nh|ns|nr>)\n/' \
    $S/qcnet/s300_cx1r_lrpt_chain.sh > $Q
grep -q 'TG=\$4' $Q && grep -q 'CX_EXTRA="\$C2X --vc_lora_parts=\$PARTS"' $Q && grep -q 'cx_lib_c2.py' $Q && ! grep -q 'cx_lib\.py' $Q
for TG in nh ns nr; do for SM in "" smoke; do
  F=$S/qcnet/spec/overrides_s300cx1rlr1e3dec$TG$SM.yaml; new $F
  printf '# (2026-12-14 C2 ablation %s %s) method.yaml 값 그대로. 바꾼 줄 = arm_suffix 하나.\narm_suffix: _s300cx1rlr1e3dec%s%s\n' $TG "$SM" $TG "$SM" > $F
done; done
echo "--- tutr"; diff $S/tutr/s300_tutr_cx.py $T | cut -c1-230
echo "--- rhp trainer"; diff $RQ/run/rhp_v7_train_cx.py $P | cut -c1-230
echo "--- rhp chain"; diff $S/rhp/s300_rhp_cx1r_lrpt_chain.sh $C | cut -c1-330
echo "--- qcnet pt chain"; diff $S/qcnet/s300_cx1r_lrpt_chain.sh $Q | cut -c1-260
echo MK_OK
