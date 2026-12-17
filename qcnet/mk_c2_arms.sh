#!/bin/bash
# (2026-12-14) C2 ablation (QCNet): copies of the r-driven chain with ONE component of the r-driven training switched off. Existing files are not edited.
#   nh = no harm term (--cx_lamL=0) · ns = no score-target mixing (--cx_beta=0) · nr = resampling by the expert's own error instead of r (no --cx_signal r)
# Everything else (rank 4, lr tag, mining, generation, epochs, best = Val r) is the registered cell. Run once.
set -eu
H=/media/user/서도현7/TB_SCI/s300/qcnet
C=$H/s300_cx1r_c2_chain.sh; LB=$H/cx_lib_c2.py
[ -e $C ] || [ -e $LB ] && { echo "already there"; exit 1; }
# --- chain: from the full-rank copy (same lr-tag form), rank option removed, tag argument added
sed -e 's/^DS=\$1; LT=\$2; MODE=\${3:-};/DS=$1; LT=$2; TG=$3; MODE=${4:-}; case $TG in nh) C2X="--cx_reg=closest --cx_beta=0.5 --cx_lamL=0.0 --cx_rho=0.95";; ns) C2X="--cx_reg=closest --cx_beta=0.0 --cx_lamL=1.0 --cx_rho=0.95";; nr) C2X="--cx_reg=closest --cx_beta=0.5 --cx_lamL=1.0 --cx_rho=0.95"; export CX_NOSIGNAL=1;; *) echo "tag nh|ns|nr"; exit 2;; esac;/' \
    -e 's/lr\${LT}fr/lr${LT}${TG}/g' \
    -e 's/ CX_RANK=128 CX_EXTRA="[^"]*"/ CX_EXTRA="$C2X"/' \
    -e 's/cx_lib_fr\.py/cx_lib_c2.py/' \
    -e '2s/^/# (2026-12-14 C2 ablation 사본: r 학습의 요소 하나를 끈 arm — 원본과 다른 점 = 태그 nh|ns|nr 에 따른 CX_EXTRA \/ CX_NOSIGNAL, 방법·arm 이름 끝에 태그)\n/' \
    $H/s300_cx1r_fr_chain.sh > $C
grep -q 'TG=\$3' $C && grep -q 'CX_EXTRA="\$C2X"' $C && ! grep -q 'CX_RANK' $C && ! grep -q 'LT}fr' $C && grep -q 'cx_lib_c2.py' $C
# --- lib: from the original (rank untouched), --cx_signal r dropped when CX_NOSIGNAL is set
sed -e 's/^CX_FLAGS = \[\["--cx_val", "1"\], \["--cx_signal", "r"\], \["--cx_slot_loss", "1"\], \["--cx_check", "1"\]\]/CX_FLAGS = [["--cx_val", "1"]] + ([] if os.environ.get("CX_NOSIGNAL") else [["--cx_signal", "r"]]) + [["--cx_slot_loss", "1"], ["--cx_check", "1"]]   # (12-14 C2 ablation: nr arm = 재표집을 전문가 단독 오차로)/' $H/cx_lib.py > $LB
grep -q 'CX_NOSIGNAL' $LB
# --- spec overrides (one line differs: arm_suffix)
for TG in nh ns nr; do for SM in "" smoke; do
  F=$H/spec/overrides_s300cx1rlr3e3$TG$SM.yaml; [ -e $F ] && { echo "exists $F"; exit 1; }
  printf '# (2026-12-14 C2 ablation %s) method.yaml 값 그대로. 바꾼 줄 = arm_suffix 하나.\narm_suffix: _s300cx1rlr3e3%s\n' $TG $TG > $F
done; done
diff $H/s300_cx1r_fr_chain.sh $C | cut -c1-260; diff $H/cx_lib.py $LB | cut -c1-260; ls $H/spec | grep -E "3e3n[hsr]"
