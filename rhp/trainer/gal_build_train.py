"""(2026-10-13 RHP vanilla GALTraj 빌드) 사이클 k 학습 데이터 = init(revive 와 같은 표본) + 누적 증강(사이클 1..k, 속도 보정 AH2 수정 CSV) → RHP 표본 pkl.
port_build_train.py 와 같은 구성·같은 검사: 표본화 = rhp_data.build(같은 규칙 ①∧③·④·이웃·변환), dsId 는 1..N 연속(로더가 T[dsId−1] 로 읽음).
차이: ① 증강 CSV 는 사이클별 폴더에 두고(이름 겹침 방지, 파일 이름 무변경) 사이클 k 분만 새로 표본화 → 직전 pkl(k−1; k=1 이면 init.pkl)에 이어 붙임
      ② K4 검사 = 이어 붙인 앞부분이 직전 pkl 과 키·D·T 비트 동일(k=1 이면 data/<ds>/init.pkl 과 rhp_data.build 재생성본까지 3점 대조)
      ③ B["ver"] = 표본별 출처(0 = init, j = 사이클 j 증강) — 학습 가중 로그·감사용
사용: python gal_build_train.py <ds> <k> [--aug_dir <AH2 폴더, 시험용> --out <pkl, 시험용> --prev <직전 pkl, 시험용>]
출력: data/<ds>/train_gal_c<k>.pkl · .json"""
import sys, os, json, pickle, glob, shutil, argparse
from pathlib import Path
import numpy as np
RQ = Path("/media/user/서도현7/RHP_ours_v7"); sys.path.insert(0, str(RQ / "run"))
import rhp_data as RD                                                                             # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("ds"); ap.add_argument("k", type=int); ap.add_argument("--aug_dir", default=""); ap.add_argument("--out", default=""); ap.add_argument("--prev", default="")
a = ap.parse_args(); DS, K = a.ds, a.k; assert K >= 1
TAG = os.environ.get("GAL_TAG", ""); E = RQ / (f"FEND_GALTraj/experiments/{DS}_rhp_" + os.environ.get("GAL_ARM", "galtraj_galrhp") + "/outputs")
AUG = Path(a.aug_dir) if a.aug_dir else E / f"E_gal_v{K}_velAH2/aug_av2"
OUT = Path(a.out) if a.out else RQ / os.environ.get("RHP_DATA", "data") / DS / f"train_gal{TAG}_c{K}.pkl"
assert AUG.is_dir(), AUG
I0 = pickle.load(open(RQ / os.environ.get("RHP_DATA", "data") / DS / "init.pkl", "rb"))
if K == 1:
    PREV = I0; PREV["ver"] = [0] * len(I0["keys"])
    I1 = RD.build(DS, "init")                                                                      # init.pkl 이 지금 코드·데이터로 그대로 재생성되는지(revive 와 같은 표본)
    eqT = I0["T"].shape == I1["T"].shape and all(np.array_equal(x, y, equal_nan=True) for x, y in zip(I0["T"].ravel(), I1["T"].ravel()))
    K4 = {"n": [len(I0["keys"]), len(I1["keys"])], "keys_equal": I0["keys"] == I1["keys"], "D_equal": bool(np.array_equal(I0["D"], I1["D"], equal_nan=True)), "T_equal": bool(eqT)}
else:
    pp = Path(a.prev) if a.prev else RQ / os.environ.get("RHP_DATA", "data") / DS / f"train_gal{TAG}_c{K - 1}.pkl"; assert pp.is_file(), pp
    PREV = pickle.load(open(pp, "rb")); K4 = {}
# 사이클 k 증강 CSV 를 누적 풀에 사이클별 폴더로 보관(이름 무변경) — 시험용 --aug_dir 이면 복사 생략
files = sorted(glob.glob(str(AUG / "scenario_*.csv"))); assert files, f"증강 CSV 없음: {AUG}"
if not a.aug_dir:
    pool = E / "cumulative_aug" / f"E_gal_v{K}"; assert not pool.exists(), pool; pool.mkdir(parents=True)
    for f in files: shutil.copy2(f, pool / Path(f).name)
    files = sorted(glob.glob(str(pool / "scenario_*.csv")))
A = RD.build(DS, f"aug_gal_v{K}", files=files)
n0, n1 = len(PREV["keys"]), len(A["keys"])
T = np.empty((n0 + n1, PREV["T"].shape[1]), dtype=object); T[:n0] = PREV["T"]; T[n0:] = A["T"]
D = np.concatenate([PREV["D"], A["D"]], 0).copy(); D[:, 0] = np.arange(1, n0 + n1 + 1)
assert np.array_equal(D[:n0], PREV["D"])                                                           # 앞부분 D 는 dsId 포함 그대로(직전 pkl 도 1..n0)
assert A["spec"] == PREV["spec"], (A["spec"], PREV["spec"])
ver = list(PREV["ver"]) + [K] * n1
B = {"T": T, "D": D, "keys": list(PREV["keys"]) + A["keys"], "ver": ver, "stats": {"prev": PREV["stats"], f"aug_v{K}": A["stats"]}, "ds": DS, "split": f"train_gal{TAG}_c{K}", "spec": PREV["spec"]}
K4["prefix_identical_to_prev"] = bool(np.array_equal(B["D"][:n0], PREV["D"]) and B["keys"][:n0] == list(PREV["keys"]))
K4["pass"] = all(v for k_, v in K4.items() if k_ in ("keys_equal", "D_equal", "T_equal", "prefix_identical_to_prev"))
OUT.parent.mkdir(parents=True, exist_ok=True); pickle.dump(B, open(OUT, "wb"), protocol=4)
R = {"ds": DS, "cycle": K, "K4_init_prefix": K4, "init_samples": int(sum(v == 0 for v in ver)), "aug_this_cycle_files": len(files), "aug_this_cycle_scenes_kept": A["stats"]["scenes_kept"],
     "aug_this_cycle_samples": n1, "total_samples": n0 + n1, "aug_cumulative_samples": int(sum(v > 0 for v in ver)),
     "aug_dims_missing_n": A["stats"]["dims_missing_n"], "aug_dims_missing_head": A["stats"]["dims_missing"], "aug_nb_hist": A["stats"]["nb_hist"], "out": str(OUT)}
OUT.with_suffix(".json").write_text(json.dumps(R, ensure_ascii=False, indent=1)); print(json.dumps(R, ensure_ascii=False)[:1800], flush=True)
assert K4["pass"], K4
