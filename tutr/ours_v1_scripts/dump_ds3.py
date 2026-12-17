"""(12-06) test 후보 덤프: 기준 = 그 데이터셋 옛 전문가 val 덤프 명령(cmds.jsonl 첫 줄)에서 --ckpt·--av2(val→test)·--name·출력 경로만 교체."""
import json, os, subprocess, sys
ds = sys.argv[1]; items = sys.argv[2:]; SPLIT = os.environ.get("SPLIT", "test"); assert SPLIT in ("val", "test")                                   # 이름=체크포인트=출력폴더
R7 = "/media/user/서도현7/TUTR_ours_v7"; FG = R7 + "/FEND_GALTraj"; PY = "/home/user/anaconda3/envs/QCNet/bin/python"
LED = "/media/user/서도현7/FEND_GALTraj/experiments/_code/run_with_ledger.sh"; need = {"lis_ny": 9, "lis_multi": 14, "ind_dyn": 38}[ds]
B = f"/media/user/서도현7/TB_SCI/s300/runs/tutr/{ds}/"
ref = json.loads(open(B + "ours_expert/val_dump/cmds.jsonl").readline())["argv"]
env = {**os.environ, "IJAT_ROOT": "/media/user/서도현7/ijat", "PYTHONPATH": f"{FG}:{FG}/predictor:{FG}/predictor/tutr:{FG}/experiments/_code/cp_choi", "MPLBACKEND": "Agg"}; env.pop("FEND_SPEC_OVERRIDES", None)
def base(ck, n):
    a = list(ref); cut = a.index("--out"); a = a[:cut]                    # --out 이후(--dump_*)는 버리고 새로 붙임
    a[a.index("--ckpt") + 1] = ck; i = a.index("--av2") + 1; assert a[i].endswith("/val/AV2"), a[i]; a[i] = a[i][:-len("/val/AV2")] + f"/{SPLIT}/AV2"; assert os.path.isdir(a[i]), a[i]
    a[a.index("--name") + 1] = f"s300_{ds}_{SPLIT}_{n}"; return a
for it in items:
    n, ck, dd, *xx = it.split("="); XT = ["--fend_hyper", "--fend_hyper_variant", "official"] if xx == ["fend"] else []; assert xx in ([], ["fend"]); os.makedirs(dd, exist_ok=True); assert os.path.isfile(ck), ck
    a = base(ck, n) + XT; p = f"{dd}/{n}"
    r1 = subprocess.run(["bash", LED, f"s300_tutr_test_{ds}_{n}", str(need), "--"] + a + ["--out", p + ".json", "--dump_sel", p + "_sel.npz"], cwd=FG, env=env, stdout=open(p + ".log", "w"), stderr=subprocess.STDOUT).returncode
    subprocess.run(["bash", LED, f"s300_tutr_tests_{ds}_{n}", str(need), "--"] + a + ["--out", p + "_scenerun.json", "--dump_sel", p + "_scenesel.npz", "--dump_scene", p + "_scene.npz"], cwd=FG, env=env, stdout=open(p + "_scenerun.log", "w"), stderr=subprocess.STDOUT)
    lf = open(p + "_post.log", "w")
    r2 = subprocess.run([PY, R7 + "/run/van13_scene_ok.py", p + "_scenerun.log", p + "_scene.npz", p + "_sel.npz", p + "_scenesel.npz", p + "_scene_ok.json"], stdout=lf, stderr=subprocess.STDOUT).returncode
    r3 = subprocess.run([PY, R7 + "/run/o13_scene2traj.py", p + "_scene.npz", p + f"_{SPLIT}_traj.npz"], stdout=lf, stderr=subprocess.STDOUT).returncode
    r4 = subprocess.run([PY, R7 + "/run/o13_dumpcheck.py", p + f"_{SPLIT}_traj.npz", p + "_sel.npz", p + ".json", p + "_dumpcheck.json", "0"], stdout=lf, stderr=subprocess.STDOUT).returncode
    print(f"{ds} {n} ev={r1} scene_ok={r2} traj={r3} dumpcheck={r4}", flush=True)
