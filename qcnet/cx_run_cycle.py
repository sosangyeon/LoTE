"""(2026-12-05, QCNet 보완 전문가) run_cycle.py(무수정)를 그대로 돌리되 step1 만 cx_step1_predict.py(점수 = r)로 바꾼다.
환경 변수 CX_THETA0 = θ0 체크포인트(필수). --qcnet_ckpt = 전문가 병합 체크포인트(라운드 1 은 θ0).
step3(상위 1 %)·step4·step5(GAL 생성)·품질 필터는 원 코드 그대로. 바뀐 step1 명령은 원 로그 형식("$ [step1] ...")으로 run_cycle 이 찍은 뒤, 실제 실행 명령을 "[cx] step1 →" 줄로 덧붙인다.
사용: cx_run_cycle.py <run_cycle.py 인자 그대로>
"""
import os
import subprocess
import sys
from pathlib import Path

QM = Path("/media/user/서도현7/QCNet_ours_v7/FEND_GALTraj/experiments/_code/qcnet_machine")
CX1 = str(Path(__file__).resolve().parent / "cx_step1_predict.py")
T0 = os.environ.get("CX_THETA0", "")
assert T0 and Path(T0).is_file(), f"CX_THETA0 없음: {T0!r}"
_run = subprocess.run
n_sw = 0


def run(argv, *a, **k):
    global n_sw
    argv = [str(x) for x in argv]
    if len(argv) > 1 and Path(argv[1]).name == "step1_predict.py":
        assert Path(argv[1]).resolve() == (QM / "step1_predict.py").resolve(), argv[1]
        argv = [argv[0], CX1] + argv[2:] + ["--ckpt_theta0", T0]; n_sw += 1
        print("[cx] step1 → " + " ".join(argv), flush=True)
    return _run(argv, *a, **k)


subprocess.run = run
sys.path.insert(0, str(QM))
sys.argv = [str(QM / "run_cycle.py")] + sys.argv[1:]
import run_cycle  # noqa: E402

run_cycle.main()
assert n_sw == 1, f"step1 교체 횟수 {n_sw} ≠ 1"
print("[cx] step1 교체 1회 확인", flush=True)
