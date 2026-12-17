#!/bin/bash
# 고친 학습기 2개의 기본 경로(새 옵션 없이)가 백업본과 같은 출력을 내는지: 같은 인자로 백업본·수정본을 각각 돌려 저장 가중치를 비교한다.
set -u
PY=/home/user/anaconda3/envs/QCNet/bin/python; R7=/media/user/서도현7/TUTR_ours_v7; FG=$R7/FEND_GALTraj; LED=/media/user/서도현7/FEND_GALTraj/experiments/_code/run_with_ledger.sh
G=/media/user/서도현7/TB_SCI/s300/tutr/regress; S=/media/user/서도현7/TB_SCI/s300; T=$FG/predictor/percycle/tutr_cycle_trainer.py
TH0=$S/runs/tutr/lis_ny/vanilla/ckpt/LISN_init_p50/best_0-199.pth
export IJAT_ROOT=/media/user/서도현7/ijat
for V in old new; do
  [ $V = old ] && TR=$T.bak_s300_20261204 || TR=$T
  if [ ! -f $G/tr_$V/done.json ]; then
    $PY - $G/tr_$V $TH0 $TR > $G/launch_tr_$V.sh <<'PYE'
import json, sys, shlex
a = json.load(open('/media/user/서도현7/TUTR_ours_v7/runs/van13/lis_ny_B1/argv.json'))['_argv'][1:]
rep = {'--init_ckpt': sys.argv[2], '--out': sys.argv[1] + '/ckpt', '--load_audit': sys.argv[1] + '/ckpt/load_audit.json', '--o13_run_dir': sys.argv[1], '--epochs': '2'}
for k, v in rep.items(): a[a.index(k) + 1] = v
print(' '.join(shlex.quote(x) for x in ['/home/user/anaconda3/envs/QCNet/bin/python', sys.argv[3]] + a))
PYE
    ( cd $FG && PYTHONPATH="$FG:$FG/predictor:$FG/predictor/tutr:$FG/experiments/_code/cp_choi" bash $LED s300_regress_tr_$V 12 -- bash $G/launch_tr_$V.sh ) > $G/tr_$V.log 2>&1
    echo "trainer $V rc=$?"
  fi
done
E0=/media/user/서도현7/ijat/gal/models/predictors/tutr/_tutr_patched; NP=LISN_init_p50
for V in old new old2; do
  [ $V = new ] && TR=/media/user/서도현7/sota/train_tutr.py || TR=/media/user/서도현7/sota/train_tutr.py.bak_s300_20261204
  if [ ! -f $G/fend_$V/last_state.pth ]; then
    ( cd /media/user/서도현7 && bash $LED s300_regress_fend_$V 18 -- $PY $TR --method fend --dataset-dir $E0/dataset --dataset-name $NP --hp $E0/config/lisn.py --motion-modes $E0/dataset/${NP}_motion_modes.pkl --epochs 2 --seed 2023 --num-k 5 --eval-every 1 --eval-bf16 --fend-official --fend-hyper --fend-hyper-variant official --fend-instance --fend-gate thres --fend-thres 0.0 --fend-ks 20 50 100 --fend-ae-epochs 100 --grad-clip 1.0 --momentum-m 0.9 --save-state --num-workers 4 --init-ckpt $TH0 --fend-warmup 1 --fend-lam-values 1.0 --out $G/fend_$V ) > $G/fend_$V.log 2>&1
    echo "fend $V rc=$?"
  fi
done
$PY - <<'PYE'
import torch, json, glob, os
G = '/media/user/서도현7/TB_SCI/s300/tutr/regress'; out = {}
def eq(a, b):
    x, y = torch.load(a, map_location='cpu', weights_only=False), torch.load(b, map_location='cpu', weights_only=False)
    return list(x) == list(y) and all(torch.equal(x[k], y[k]) for k in x)
out['trainer_default_path'] = {f: eq(f'{G}/tr_old/ckpt/{f}', f'{G}/tr_new/ckpt/{f}') for f in ('ep_init.pth', 'ep000.pth', 'ep001.pth', 'ep001_lora.pt', 'last.pth')}
out['fend_default_path_new_vs_old'] = {f: eq(f'{G}/fend_old/{f}', f'{G}/fend_new/{f}') for f in ('best_state.pth', 'last_state.pth')}
out['fend_old_vs_old2(같은 파일 두 번 = 재현성 기준)'] = {f: eq(f'{G}/fend_old/{f}', f'{G}/fend_old2/{f}') for f in ('best_state.pth', 'last_state.pth')}
out['fend_new_has_no_all_dir'] = not os.path.exists(f'{G}/fend_new/all')
def tl(d): return [json.loads(l) for l in open(f'{G}/{d}/train_log.jsonl')]
out['fend_train_log'] = {d: [(r['epoch'], r.get('loss'), r.get('val_minADE')) for r in tl(d)] for d in ('fend_old', 'fend_new', 'fend_old2')}
json.dump(out, open(f'{G}/regress_result.json', 'w'), ensure_ascii=False, indent=1); print(json.dumps(out, ensure_ascii=False, indent=1))
PYE
