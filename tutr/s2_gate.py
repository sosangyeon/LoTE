"""S2 관문 실행: LIS-NY 라운드 1 기준 argv(실제 s300 전문가 r1 과 같은 데이터·시드) 로 2 epoch 학습을 옵션별로 돌린다. G0 = 옵션 없음, G1 = +cx_val, G2 = +cx_signal r, G3 = +slot_loss.
사용: s2_gate.py <G0|G1|G2|G3>   출력: runs/tutr/_smoke/cx_gate/<G>/"""
import json, subprocess, sys, time
from pathlib import Path
G = sys.argv[1]; S3 = Path("/media/user/서도현7/TB_SCI/s300"); OUT = S3 / f"runs/tutr/_smoke/cx_gate/{G}"
assert not OUT.exists(), f"이미 있음: {OUT}"
ref = [json.loads(l) for l in open(S3 / "runs/tutr/lis_ny/ours_expert/cmds.jsonl")]; ref = [o for o in ref if o["tag"] == "train:r1"][0]
a = list(ref["argv"])
def setv(k, v): a[a.index(k) + 1] = str(v)
setv("--epochs", 2); setv("--out", OUT / "ckpt"); setv("--load_audit", OUT / "ckpt/load_audit.json"); setv("--o13_run_dir", OUT)
extra = {"G0": [], "G0b": [], "G1": ["--cx_val", "1"], "G2": ["--cx_val", "1", "--cx_signal", "r"], "G3": ["--cx_val", "1", "--cx_signal", "r", "--cx_slot_loss", "1"],
         "G1s0": ["--cx_val", "1"], "G1s1": ["--cx_val", "1"], "G4": ["--cx_val", "1", "--cx_signal", "r", "--cx_slot_loss", "1", "--cx_g0", "none"]}[G]
a += extra; OUT.mkdir(parents=True)
(OUT / "cmd.json").write_text(json.dumps({"argv": a, "ref": "runs/tutr/lis_ny/ours_expert/cmds.jsonl train:r1", "extra": extra}, ensure_ascii=False, indent=1))
env_py = "/media/user/서도현7/TUTR_ours_v7/FEND_GALTraj"
import os
env = {**os.environ, "IJAT_ROOT": "/media/user/서도현7/ijat", "PYTHONPATH": f"{env_py}:{env_py}/predictor:{env_py}/predictor/tutr:{env_py}/experiments/_code/cp_choi", "MPLBACKEND": "Agg"}; env.pop("FEND_SPEC_OVERRIDES", None)
led = "/media/user/서도현7/FEND_GALTraj/experiments/_code/run_with_ledger.sh"
t = time.time()
with open(OUT / "train.log", "w") as lf:
    rc = subprocess.run(["bash", led, f"s300_tutr_cxgate_{G}", "12", "--"] + [str(x) for x in a], cwd=env_py, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
print(G, "rc", rc, f"{time.time() - t:.0f}s"); sys.exit(0 if rc in (0, 120) else rc)
