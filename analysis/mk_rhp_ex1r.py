"""(2026-12-11 ablation) s300_rhp_cx1r_lrpt_chain.sh -> s300_rhp_ex1r_chain.sh : add stage ex1r = plain expert, 1 round x 100 epochs,
same learning rate / LoRA parts as the registered cx1r cell, mining by the original port_step1_mine.py, training by rhp_v7_train_cx.py --cx 0 (= original loss, best = val minADE5).
The source file is not modified."""
from pathlib import Path
H = Path("/media/user/서도현7/TB_SCI/s300/rhp"); src = (H / "s300_rhp_cx1r_lrpt_chain.sh").read_text(); dst = H / "s300_rhp_ex1r_chain.sh"; assert not dst.exists(), dst
def rep(s, a, b):
    assert s.count(a) == 1, (s.count(a), a); return s.replace(a, b)
s = src
s = rep(s, "#!/bin/bash\n", "#!/bin/bash\n# (2026-12-11 ablation 사본: 단계 ex1r 추가 = 일반 전문가 1라운드 x 100 epoch. RHP_LT(빈 값 = 1e-4)·RHP_PT(빈 값 = g,f,gda). 채굴 = port_step1_mine.py, 학습 = rhp_v7_train_cx.py --cx 0)\n")
s = rep(s, "RLT=${RHP_LT:?RHP_LT=3e4|1e3|3e3}; case $RLT in 3e4) RLR=3e-4;; 1e3) RLR=1e-3;; 3e3) RLR=3e-3;; *) exit 2;; esac; RPT=${RHP_PT:?RHP_PT=gda}; case $RPT in gda) RPARTS=gda;; *) exit 2;; esac; LTS=lr$RLT$RPT",
        "RLT=${RHP_LT:-}; case \"$RLT\" in \"\") RLR=1e-4;; 3e4) RLR=3e-4;; 1e3) RLR=1e-3;; 3e3) RLR=3e-3;; *) exit 2;; esac; RPT=${RHP_PT:-}; case \"$RPT\" in \"\") RPARTS=g,f,gda;; gda) RPARTS=gda;; *) exit 2;; esac; LTS=${RLT:+lr$RLT}$RPT")
s = rep(s, "NK=${#EPS1[@]}; MINE=port_step1_mine_cx.py; else ARM=galtraj_galrhp_s300ex$SFX; TAG=_s300ex$SFX; fi",
        "NK=${#EPS1[@]}; MINE=port_step1_mine_cx.py; elif [ $MODE = ex1r ]; then ARM=galtraj_galrhp_s300ex1r$LTS$SFX; TAG=_s300ex1r$LTS$SFX; NK=${#EPS1[@]}; else ARM=galtraj_galrhp_s300ex$SFX; TAG=_s300ex$SFX; fi")
s = rep(s, "[ $MODE = cx1r ] && EP=${EPS1[$((K-1))]};", "{ [ $MODE = cx1r ] || [ $MODE = ex1r ]; } && EP=${EPS1[$((K-1))]};")
s = rep(s, "      else\n        if [ $K = 1 ]; then X $M/c$K.train.log env RHP_DATA=$M/data_r$K RHP_BEST=minade5 bash $L s300_rhp_ex${SFX}_train_${DS}_r$K 12",
        "      elif [ $MODE = ex1r ]; then\n        [ $K = 1 ] || { say \"ex1r 는 1라운드 전용\"; return 9; }\n"
        "        X $M/c$K.train.log env RHP_DATA=$M/data_r$K RHP_BEST=minade5 bash $L s300_rhp_ex1r$LTS${SFX}_train_${DS}_r$K 14 -- $PY $RQ/run/rhp_v7_train_cx.py --ds $DS --arm Van --v7_van 1 --out $RUN --epochs $EP --init_dir $T0/ckpt $LORA_ARGS --rhp_lr $RLR --cx 0 --v7_lora_parts $RPARTS; rc=$?\n"
        "      else\n        if [ $K = 1 ]; then X $M/c$K.train.log env RHP_DATA=$M/data_r$K RHP_BEST=minade5 bash $L s300_rhp_ex${SFX}_train_${DS}_r$K 12")
s = rep(s, "  cx1r) do_cycle cx1r; rc=$?;;\n", "  cx1r) do_cycle cx1r; rc=$?;;\n  ex1r) do_cycle ex1r; rc=$?;;\n")
dst.write_text(s); print("written", dst)
