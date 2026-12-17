"""(2026-12-06, TUTR 보완 전문가) tutr_cycle.py(무수정)를 그대로 돌리되 mine 명령의 스크립트만 cx_mine_tutr.py 로 바꾼다.
환경변수 CX_THETA0 = θ0 체크포인트(필수). 사용: cx_run_cycle_tutr.py <tutr_cycle.py 인자 그대로>"""
import os
import runpy
import subprocess
import sys
from pathlib import Path

PC = Path("/media/user/서도현7/TUTR_ours_v7/FEND_GALTraj/predictor/percycle")
ORIG = "01_test_scenario_csv_by_prob_ade_v3.py"
CX = str(Path(__file__).resolve().parent / "cx_mine_tutr.py")
assert os.environ.get("CX_THETA0") and Path(os.environ["CX_THETA0"]).is_file(), "CX_THETA0 없음"
_run = subprocess.run
n_sw = 0


def run(argv, *a, **k):
    global n_sw
    argv = [str(x) for x in argv]
    if len(argv) > 1 and Path(argv[1]).name == ORIG:
        argv = [argv[0], CX] + argv[2:]; n_sw += 1
        print("[cx] mine → " + " ".join(argv), flush=True)
    return _run(argv, *a, **k)


subprocess.run = run
sys.path.insert(0, str(PC.parent.parent)); sys.path.insert(0, str(PC.parent))
sys.argv = [str(PC / "tutr_cycle.py")] + sys.argv[1:]
try:
    runpy.run_path(str(PC / "tutr_cycle.py"), run_name="__main__")
finally:
    print(f"[cx] mine 교체 {n_sw}회", flush=True)
assert n_sw == 1, f"mine 교체 횟수 {n_sw} ≠ 1"
