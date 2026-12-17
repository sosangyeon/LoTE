"""(2026-12-04 s300, QCNet × FEND) 기존 FEND 학습기 run/train_qcnet_fend_T.py 를 **고치지 않고** 그대로 실행하되,
best 기준(val_minADE5)을 평가기 식(움직이는 표본 dyn · 원 데이터 forward · TF32 끔)으로 바꾸고 epoch 0(학습 전) val 을 기록한다(SPEC 0절).
방법: 기존 학습기가 바탕 클래스로 쓰는 qcnet_vanilla_const_trainer.QCNetVanillaConst 의 기존 스위치 vc_o13 을 켠다(van13 LoRA 실행과 같은 val 경로:
      val.jsonl · monitor val_minADE5 = 평가기 식 · 학습 전 val 1회). FEND 학습 신호·옵티마이저·인자는 원 학습기 그대로. test 는 부르지 않는다(원 학습기에도 없음).
사용: python train_qcnet_fend_s300.py <train_qcnet_fend_T.py 인자 그대로>   (--fend_monitor val_minADE5 필수)
"""
import json
import sys
import time
from pathlib import Path

RQ = "/media/user/서도현7/QCNet_ours_v7"
sys.path.insert(0, RQ); sys.path.insert(0, f"{RQ}/run")
from sota.adapters.qcnet_fend import import_cycle_cls                                        # noqa: E402

import_cycle_cls()                                                                          # 엔진·qcnet_machine 경로
_A = list(sys.argv)
import qcnet_vanilla_const_trainer as W                                                     # noqa: E402
import qcnet_v7_trainer as V7                                                               # noqa: E402  (도우미 _o13_rows·_o13_metrics·_o13_fit_start)
sys.argv[:] = _A
assert str(Path(W.__file__).resolve()).startswith(RQ + "/"), W.__file__
a = sys.argv[1:]
assert a[a.index("--fend_monitor") + 1] == "val_minADE5", "s300 FEND 는 --fend_monitor val_minADE5"
root = a[a.index("--default_root_dir") + 1]
Path(root).mkdir(parents=True, exist_ok=True)
W._V7MOD = V7
W.QCNetVanillaConst.vc_o13 = 1; W.QCNetVanillaConst.vc_dir = root
(Path(root) / "argv.json").write_text(json.dumps({"argv_full": list(sys.argv), "wrapper": __file__, "vc_o13": 1, "at": time.strftime("%F %T")}, ensure_ascii=False, indent=1))
print(f"[s300-fend] vc_o13 켬 → monitor val_minADE5 = 평가기 식, 기록 {root}/val.jsonl", flush=True)
import train_qcnet_fend_T as T                                                              # noqa: E402  (run/ 무수정)

T.main()
