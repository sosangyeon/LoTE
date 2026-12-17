"""(2026-12-14 ablation: s300_tutr_ex1r.py 복사본 + --rank(LoRA 랭크, 전체 랭크 arm 용). 출력 폴더 ours_expert_1r100_fr<rank>. 원 파일 무수정)
(2026-12-11 ablation: 일반 전문가 1라운드 x 100 epoch, --lr 지정. s300_tutr.py 복사본, 원 파일 무수정)
(2026-12-04 s300, TUTR) θ0(Vanilla 0~199 best) 에서 시작하는 FEND · GAL · ours 꼬리 전문가(LoRA, 방식 B) · ours 기본 판 체인. 사양 = ../SPEC.md
  사용: python s300_tutr.py <ind_dyn|lis_multi|lis_ny> <theta0|base|expert|gal|fend|dump> [--smoke]
  * test 분할은 평가하지 않는다 — 평가기 호출은 ev() 하나뿐이고 --av2 는 <splits_root>/val/AV2 로 고정(분할 인자 없음). 사이클 드라이버(tutr_cycle.py)는 --stop_after pkl 로
    데이터 단계까지만 돌리고(재학습·tutr_eval(test) 단계 안 돎), 재학습 명령은 같은 드라이버의 --dry_run 조립 결과를 그대로 받아 직접 실행한다.
  * best = 평가기(cp_select_eval_diag.py, 무수정) val λ0 dyn minADE@5 최소, 학습 전 상태(epoch 0)도 후보, 동률은 이른 epoch.
  * 출력 = /media/user/서도현7/TB_SCI/s300/runs/tutr/<ds>/<method>/ (스모크 = runs/tutr/_smoke/<ds>/<method>/). 공용 dataset/ 폴더에는 쓰지 않는다(pkl 은 arm 의 cycle<N>/dataset/).
  * GPU 는 전부 run_with_ledger.sh 경유. 모든 하위 명령 argv 는 <method>/cmds.jsonl 에 기록."""
import sys, os, json, time, shlex, shutil, hashlib, argparse, subprocess, pickle
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

ROOT7 = Path("/media/user/서도현7"); S300 = ROOT7 / "TB_SCI/s300"; HERE = S300 / "tutr"
R7 = ROOT7 / "TUTR_ours_v7"; FG = R7 / "FEND_GALTraj"; OFG = ROOT7 / "FEND_GALTraj"; SOTA = ROOT7 / "sota"
PY = "/home/user/anaconda3/envs/QCNet/bin/python"; LED = str(OFG / "experiments/_code/run_with_ledger.sh")
TENG0 = ROOT7 / "ijat/gal/models/predictors/tutr/_tutr_patched"           # Vanilla 300 을 학습한 엔진(앵커·val pkl 원본, 읽기 전용)
EVAL = str(FG / "experiments/tools/gate/cp_select_eval_diag.py")
DSS = {"ind_dyn": dict(NP="inDdyn_init_mf2_p50", hp="config/ind.py", evneed=38, evw=2),
       "lis_multi": dict(NP="LISM_init_p50", hp="config/lism.py", evneed=14, evw=3),
       "lis_ny": dict(NP="LISN_init_p50", hp="config/lisn.py", evneed=9, evw=3)}
ap = argparse.ArgumentParser(); ap.add_argument("ds", choices=list(DSS)); ap.add_argument("method", choices=["theta0", "base", "expert", "gal", "fend", "dump"]); ap.add_argument("--smoke", action="store_true")
ap.add_argument("--lr", type=float, required=True); ap.add_argument("--rank", type=int, required=True); A = ap.parse_args(); assert A.method == "expert"; DS = A.ds; D = DSS[DS]; NP = D["NP"]; SMOKE = A.smoke
EPOCHS = [2] if SMOKE else [100]; BASE_EP = 2 if SMOKE else 100
OUT = S300 / "runs/tutr" / (f"_smoke/{DS}" if SMOKE else DS); TAG = "s300smk" if SMOKE else "s300"
TH0 = S300 / f"runs/tutr/{DS}/vanilla/ckpt/{NP}/best_0-199.pth"                # θ0 (스모크도 같은 θ0)
MM = TENG0 / f"dataset/{NP}_motion_modes.pkl"                                    # θ0 가 학습된 앵커(vanilla300 로그 "motion modes loading ..." = 이 파일 적재) = spec motion_modes
assert TH0.is_file() and MM.is_file(), (TH0, MM)
THETA = json.load(open(OFG / f"experiments/_gate_maps/results/mr_ref/{DS}_init_q0999_cpcanon_v2_p50.json"))["mrcp_threshold"]
sys.path.insert(0, str(FG))
from predictor.percycle.spec import load_spec  # noqa: E402
assert not os.environ.get("FEND_SPEC_OVERRIDES"), "FEND_SPEC_OVERRIDES 가 켜진 채로 부르지 말 것"
_SP = load_spec(); _DSP = _SP.dataset(DS); SPLITS = str(_DSP.d["splits_root"]); VAL_AV2 = f"{SPLITS}/val/AV2"
assert str(Path(_DSP.d["tutr"]["motion_modes"])) == str(MM), ("spec 앵커 ≠ θ0 앵커", _DSP.d["tutr"]["motion_modes"], MM)
ENV_T = {**os.environ, "IJAT_ROOT": str(ROOT7 / "ijat"), "PYTHONPATH": f"{FG}:{FG}/predictor:{FG}/predictor/tutr:{FG}/experiments/_code/cp_choi", "MPLBACKEND": "Agg"}
ENV_T.pop("FEND_SPEC_OVERRIDES", None)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
J = lambda p: json.load(open(p)); JL = lambda p: [json.loads(l) for l in open(p) if l.strip()]


def wj(p, o):
    Path(p).parent.mkdir(parents=True, exist_ok=True); Path(p).write_text(json.dumps(o, ensure_ascii=False, indent=1, default=str))


def say(msg, mdir=None):
    line = f"[{time.strftime('%F %T')}] {DS}{' SMOKE' if SMOKE else ''} {A.method} {msg}"; print(line, flush=True)
    with open(HERE / "pipeline.log", "a") as f: f.write(line + "\n")
    if mdir is not None:
        with open(Path(mdir) / "chain.log", "a") as f: f.write(line + "\n")


def run(argv, log, mdir, tag, cwd=FG, env=None, ledger=None, ok120=None):
    """하위 명령 1회. ledger=(이름, GiB) 면 원장 경유. argv 를 <mdir>/cmds.jsonl 에 기록. ok120 = 종료 코드 120 을 성공으로 볼 조건 함수(로그에 Traceback 없음 + 완료 표지)."""
    argv = [str(x) for x in argv]
    assert not any("/test/" in x or x.endswith("/test") for x in argv), ("test 경로 금지", [x for x in argv if "/test" in x])
    full = (["bash", LED, ledger[0], str(ledger[1]), "--"] if ledger else []) + argv
    Path(mdir).mkdir(parents=True, exist_ok=True); Path(log).parent.mkdir(parents=True, exist_ok=True)
    with open(Path(mdir) / "cmds.jsonl", "a") as f: f.write(json.dumps({"t": time.strftime("%F %T"), "tag": tag, "argv": argv, "cwd": str(cwd), "ledger": ledger, "log": str(log)}, ensure_ascii=False) + "\n")
    with open(log, "a") as lf:
        rc = subprocess.run(full, cwd=str(cwd), env=env or ENV_T, stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc == 120 and ok120 is not None and "Traceback" not in open(log, errors="ignore").read() and ok120():
        say(f"[{tag}] rc=120 (종료 시 unraisablehook) — 로그에 Traceback 없음·완료 표지 있음 → 성공 처리", mdir); rc = 0
    if rc != 0: say(f"[{tag}] 실패 rc={rc} (로그 {log})", mdir); raise SystemExit(f"[{tag}] rc={rc}")
    return rc


def argd(argv):
    """argv → {플래그: 값 목록}"""
    d, k = {}, None
    for x in argv:
        if x.startswith("--"): k = x; d[k] = []
        elif k is not None: d[k].append(x)
    return {k: (v[0] if len(v) == 1 else v) for k, v in d.items()}


def argv_diff(base, now, allowed, path, note=""):
    b, n = argd(base), argd(now)
    ch = {k: [b[k], n[k]] for k in b if k in n and b[k] != n[k]}; ad = {k: n[k] for k in n if k not in b}; rm = {k: b[k] for k in b if k not in n}
    bad = [k for k in sorted(set(ch) | set(ad) | set(rm)) if k not in allowed]
    wj(path, {"note": note, "base_argv": base, "now_argv": now, "changed": ch, "added": ad, "removed": rm, "allowed": sorted(allowed), "not_allowed": bad, "pass": not bad})
    assert not bad, ("기준 실행 대비 허용 밖 인자 차이", bad, path)


# ───────────────────────── 평가기(val 전용) ─────────────────────────
def ev_argv(ckpt, name, outdir, extra=(), dump_cand=False, dump_scene=False):
    a = [PY, EVAL, "--dataset", DS, "--ckpt", str(ckpt), "--motion_modes", str(MM), "--gate", "none", "--eta", "0", "--theta_mr", str(THETA), "--scene_mod5", "-1", "--lams", "0", "--mr_all", "1",
         "--av2", VAL_AV2, "--name", f"{TAG}_{DS}_{name}", "--out", f"{outdir}/{name}{'_scenerun' if dump_scene else ''}.json", "--dump_sel", f"{outdir}/{name}{'_scenesel' if dump_scene else '_sel'}.npz", *extra]
    if dump_cand: a += ["--dump_cand", f"{outdir}/{name}_cand.npz"]
    if dump_scene: a += ["--dump_scene", f"{outdir}/{name}_scene.npz"]
    return a


def ev(ckpt, name, outdir, mdir, extra=(), dump_cand=False):
    """평가기 1회(val, λ0). 이미 json 이 있으면 건너뜀."""
    if Path(f"{outdir}/{name}.json").exists() and Path(f"{outdir}/{name}_sel.npz").exists(): return
    Path(outdir).mkdir(parents=True, exist_ok=True)
    run(ev_argv(ckpt, name, outdir, extra, dump_cand), f"{outdir}/{name}.log", mdir, f"ev:{name}", ledger=(f"{TAG}_tutr_ev_{DS}_{A.method}_{name}", D["evneed"]))


def ev_row(js, selp):
    """평가기 json λ0 행 + 선택 덤프 대조(o13_val.py 와 같은 검사)."""
    j = J(js); r = [x for x in j["rows"] if abs(float(x["lam"])) < 1e-12][0]
    s = np.load(selp); err = s["err"][0][s["dyn"].astype(bool)].astype(np.float64); a5 = err[:, :5].min(1); fin = np.isfinite(a5); q = np.quantile(a5[fin], .99)
    assert abs(float(a5[fin].mean()) - r["minADE@5"]) <= 1e-5 and abs(float(a5[fin][a5[fin] >= q].mean()) - r["top1@5"]) <= 1e-4, ("선택 덤프 ≠ 평가기 json", js)
    return {"val_minADE5": r["minADE@5"], "val_top1at5": r["top1@5"], "val_top5at5": r["top5@5"], "val_minFDE5": r["minFDE@5"], "val_var999at5": r["var999@5"], "val_fpr5at5": r["fpr5@5"],
            "val_ADE1": r["minADE@1"], "val_FDE1": r["minFDE@1"], "val_MR_CP_GT_all": r.get("MR_CP^GT_all"), "nonfinite": int((~np.isfinite(err)).sum()), "n": j["n"], "n_dyn": j["n_dyn"], "eval_json": str(js)}


def sel_maxdiff(a, b):
    x, y = np.load(a), np.load(b)
    if not np.array_equal(x["sid"].astype(str), y["sid"].astype(str)): return float("inf")
    return float(max(np.nanmax(np.abs(x["err"].astype(np.float64) - y["err"].astype(np.float64))), np.nanmax(np.abs(x["ferr"].astype(np.float64) - y["ferr"].astype(np.float64)))))


def theta0_eval():
    """θ0 의 val 평가(모든 방법의 epoch 0 기준) → runs/tutr/<ds>/vanilla/val_theta0/e0.json"""
    d = S300 / f"runs/tutr/{DS}/vanilla/val_theta0"; ev(TH0, "e0", d, d)
    return d / "e0.json", d / "e0_sel.npz"


def val_epochs(rdir, items, mdir, extra=(), e0_note=""):
    """items = [(epoch, prefix, ckpt 경로 | None, (json, sel) 복사원 | None)] — 평가기를 epoch 마다(동시 D['evw']) 돌리고 <rdir>/val.jsonl · best.json 을 쓴다. best = minADE5 최소(epoch 0 포함), 동률 이른 epoch."""
    rdir = Path(rdir); VD = rdir / "valrun"; VD.mkdir(parents=True, exist_ok=True)
    for e, pre, ck, src in items:
        if src is not None and not (VD / f"e{e}.json").exists():
            shutil.copyfile(src[0], VD / f"e{e}.json"); shutil.copyfile(src[1], VD / f"e{e}_sel.npz")
    todo = [(e, pre, ck) for e, pre, ck, src in items if src is None and not ((VD / f"e{e}.json").exists() and (VD / f"e{e}_sel.npz").exists())]
    for e, pre, ck in todo: assert Path(ck).is_file(), ("체크포인트 없음", ck)
    wj(rdir / "val_cmd_example.json", {"argv": ev_argv("<ckpt>", "e<N>", str(VD), extra), "rule": "표 Vanilla 평가 인자(van13 o13_val.py --van 1 LITE_VAN) + --motion_modes(θ0 앵커 명시), --av2 = val 고정"})
    if todo:
        say(f"평가기 val {len(todo)}회 시작 (동시 {D['evw']}, 1회 {D['evneed']} GiB) → {VD}", mdir)
        with ThreadPoolExecutor(D["evw"]) as ex:
            list(ex.map(lambda t: ev(t[2], f"e{t[0]}", VD, mdir, extra), todo))
    rows = []
    for e, pre, ck, src in items:
        r = {"epoch": e, "prefix": pre, **ev_row(VD / f"e{e}.json", VD / f"e{e}_sel.npz")}
        if e == 0: r["note"] = "학습 전 시작 상태(best 후보)" + (" — " + e0_note if e0_note else "")
        rows.append(r)
    with open(rdir / "val.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    b = sorted(rows, key=lambda r: (r["val_minADE5"], r["epoch"]))[0]; b1 = sorted([r for r in rows if r["epoch"] >= 1], key=lambda r: (r["val_minADE5"], r["epoch"]))[0]
    best = {"best_key": "val_minADE5", "epoch": b["epoch"], "prefix": b["prefix"], "val_minADE5": b["val_minADE5"], "val_top1at5": b["val_top1at5"],
            "rule": "평가기 val λ0(dyn) minADE@5 최소 epoch(0 = 학습 전 포함), 동률 이른 epoch", "best_epoch_ge1": {k: b1[k] for k in ("epoch", "prefix", "val_minADE5", "val_top1at5")},
            "e0": {k: rows[0][k] for k in ("val_minADE5", "val_top1at5")}, "n_evaluated": len(rows), "n": b["n"], "n_dyn": b["n_dyn"], "written_at": time.strftime("%F %T")}
    return rows, best


def trainer_ok(rdir):
    return lambda: (Path(rdir) / "done.json").exists()


# ───────────────────────── 사이클 드라이버(데이터 단계) ─────────────────────────
def arm_setup(mdir, suffix):
    """spec arm 폴더(experiments/<ds>_tutr_galtraj<suffix>)를 s300 출력 폴더 안 arm/ 으로 가는 심링크로 만든다 → 드라이버 산출물이 칸·방법별 폴더에 떨어짐."""
    real = Path(mdir) / "arm"; real.mkdir(parents=True, exist_ok=True); lnk = FG / "experiments" / f"{DS}_tutr_galtraj{suffix}"
    if lnk.is_symlink(): assert os.path.realpath(lnk) == os.path.realpath(real), (lnk, os.path.realpath(lnk))
    else:
        assert not lnk.exists(), f"arm 이름 충돌: {lnk}"; lnk.symlink_to(real)
    return lnk


def cycle_data(mdir, suffix, c, init_ckpt, ep):
    """tutr_cycle.py --method galtraj --cycle c --stop_after pkl : 채굴 → 상위 1% → LCSim 생성 → 변환 → 누적 → pkl. 반환 = (arm 심링크, manifest, override yaml)."""
    arm = arm_setup(mdir, suffix); cyc = arm / f"cycle{c}"; ov = Path(mdir) / f"spec_overrides_c{c}.yaml"
    ov.write_text(f"arm_suffix: {suffix}\nretrain:\n  val_k: 5\n  epochs_per_cycle: {ep}\n")
    env = {**ENV_T, "FEND_SPEC_OVERRIDES": str(ov), "PYTHONPATH": f"{FG}:{FG}/predictor"}
    mf = cyc / "manifest.json"
    if not (mf.exists() and (J(mf).get("stop") or {}).get("after") == "pkl"):
        if cyc.exists():                                                      # 끝나지 않은 사이클 재실행: 이 사이클이 누적 폴더에 넣은 파일만 치우고 다시(드라이버가 mine·gen 은 스스로 지움)
            for f in (arm / "cumulative_aug").glob(f"cycle{c}_*"): f.unlink()
        say(f"c{c} 데이터 단계 시작 (채굴 가중치 {init_ckpt})", mdir)
        run([PY, "predictor/percycle/tutr_cycle.py", "--dataset", DS, "--method", "galtraj", "--cycle", c, "--init_ckpt", init_ckpt, "--stop_after", "pkl"],
            Path(mdir) / f"logs/cycle{c}_data.log", mdir, f"cycle_data:c{c}", env=env, ledger=(f"{TAG}_tutr_data_{DS}_{A.method}_c{c}", 24))
    m = J(mf); assert (m.get("stop") or {}).get("after") == "pkl" and str(m["init_ckpt"]["path"]) == str(init_ckpt), (m.get("stop"), m["init_ckpt"])
    for bad in ("longtail.csv", "eval_per_sample.npz"): assert not (cyc / bad).exists(), f"test 평가 산출물 발견: {cyc / bad}"
    assert not any(x["tag"] in ("retrain", "eval") for x in m["commands"]), "드라이버가 재학습·평가를 실행함"
    return arm, m, ov, env


def gen_check(m):
    """생성 명령 판정: GALTraj 생성기·가이던스, membership(within)·RSS(alloc)·어휘·stitch·앵커 당김 없음."""
    g = [x for x in m["commands"] if x["tag"].startswith("gen")]; assert len(g) == 1, [x["tag"] for x in m["commands"]]
    av = g[0]["argv"]; d = argd(av); forb = [x for x in av if x.startswith(("--within", "--alloc", "--membership", "--stitch", "--anchor", "--drop_head", "--tail_only", "--stack_real"))]
    ok = (Path(av[1]).name == "generate_aug_csv_260122.py" and not forb and "--use_gradient_guidance" in d and "--tail_guided" in d and d["--num_samples"] == "6" and d["--lambda_tail"] == "0.25" and d["--lambda_rel"] == "0.6"
          and d["--lambda_head"] == "1.0" and d["--guidance_steps"] == "18" and d["--num_steps"] == "50")
    return {"pass": bool(ok), "script": av[1], "forbidden_flags_found": forb, "num_samples": d["--num_samples"], "lambda_tail/rel/head": [d["--lambda_tail"], d["--lambda_rel"], d["--lambda_head"]],
            "guidance_steps/num_steps": [d["--guidance_steps"], d["--num_steps"]], "lcsim_seed": d["--seed"], "tag": g[0]["tag"], "argv": av}


def mine_check(m, arm, c):
    """채굴이 Remain 에서만: 채굴 입력 = <splits>/remain/<variant>/TUTR, 뽑힌 장면 전부 remain AV2 에 있고 init·val AV2 에는 없음."""
    mi = [x for x in m["commands"] if x["tag"] == "mine"][0]["argv"]; d = argd(mi)
    top = sorted(p.stem for p in (arm / f"cycle{c}/top_av2").glob("scenario_*.csv"))
    stems = lambda root: {p.stem for p in Path(root).rglob("scenario_*.csv")}
    rem = stems(_DSP.remain_av2); ini = stems(_DSP.init_av2); val = stems(Path(SPLITS) / "val/AV2")
    r = {"csv_path": d["--csv_path"], "csv_path_is_remain": str(d["--csv_path"]) == str(_DSP.remain_tutr), "checkpoint": d["--checkpoint"], "n_top": len(top), "top_in_remain": sum(s in rem for s in top),
         "top_in_init": sum(s in ini for s in top), "top_in_val": sum(s in val for s in top), "n_remain_av2": len(rem), "top_scenes": top, "argv": mi}
    r["pass"] = bool(r["csv_path_is_remain"] and r["top_in_remain"] == len(top) > 0 and r["top_in_init"] == 0 and r["top_in_val"] == 0)
    return r


def h3(t):
    m = hashlib.sha256()
    for x in t[:3]: x = np.ascontiguousarray(x); m.update(x.tobytes()); m.update(str(x.dtype).encode()); m.update(str(x.shape).encode())
    return m.hexdigest()


def data_check(train_pkl, m):
    """학습 표본 수 = Init + 누적 생성분: 학습 pkl 안에 Vanilla init 학습 pkl 표본이 전부(중복 수까지, 서로의 순서 그대로) 들어 있고, 나머지(= n_train − n_init)는 init 에 없는 표본(누적 생성 장면에서 온 것).
    엔진 get_data_pkl 의 배치는 칸마다 다르다(LIS = 생성분이 앞, inD = init 이 앞; 기존 GAL p50 pkl 도 같은 배치) → 배치와 무관하게 검사하고 배치를 기록."""
    from collections import Counter
    v = pickle.load(open(TENG0 / f"dataset/{NP}_train.pkl", "rb")); t = pickle.load(open(train_pkl, "rb")); hv = [h3(x) for x in v]; ht = [h3(x) for x in t]; cv, ct = Counter(hv), Counter(ht); na = len(t) - len(v)
    aug_idx = [i for i, h in enumerate(ht) if h not in cv]
    r = {"train_pkl": str(train_pkl), "n_train": len(t), "n_init": len(v), "n_aug_samples": na, "init_all_contained(multiset)": all(ct[k] == n for k, n in cv.items()), "init_order_preserved": [h for h in ht if h in cv] == hv,
         "aug_samples_not_in_init": len(aug_idx), "layout": ("aug_first" if aug_idx and aug_idx[-1] == na - 1 else "init_first" if aug_idx and aug_idx[0] == len(v) else "none" if not aug_idx else "mixed"),
         "cum_csv": (m.get("aug") or {}).get("cumulative"), "cycle_generated": (m.get("aug") or {}).get("generated"), "cycle_kept": (m.get("aug") or {}).get("kept"), "cycle_converted": (m.get("aug") or {}).get("converted")}
    r["pass"] = bool(r["init_all_contained(multiset)"] and r["init_order_preserved"] and na >= 0 and len(aug_idx) == na)
    return r


def stage_diff(m, ref_manifest, path):
    """데이터 단계 명령(mine·gen·convert·pkl)을 기존 GAL p50 같은 사이클과 대조 — 경로 인자만 달라야 함."""
    ref = {x["tag"].split("×")[0]: x["argv"] for x in J(ref_manifest)["commands"]}; out = {}; ok = True
    allow = {"mine": {"--checkpoint", "--out_dir"}, "gen": {"--input_dir", "--output_dir", "--tail_agent_json"}, "convert": {"--src", "--dst"}, "pkl": {"--train", "--dataset_name"}}
    for x in m["commands"]:
        t = x["tag"].split("×")[0]; b, n = argd(ref[t]), argd(x["argv"]); ch = {k: [b.get(k), n.get(k)] for k in set(b) | set(n) if b.get(k) != n.get(k)}
        bad = [k for k in ch if k not in allow[t]] + ([] if ref[t][:2] == x["argv"][:2] else ["<script>"])
        if t == "pkl" and "--train" in ch: bad += [] if b["--train"][0] == n["--train"][0] else ["--train[0](init)"]
        out[t] = {"changed": ch, "not_allowed": bad, "tag": x["tag"]}; ok = ok and not bad
    wj(path, {"ref": str(ref_manifest), "pass": ok, "stages": out}); assert ok, ("데이터 단계 인자 차이", path)


# ───────────────────────── LoRA 학습(기본 판·전문가 공통) ─────────────────────────
def lora_train(rdir, mdir, kind, repl, add, allowed, ledname):
    """van13 <ds>_<kind> 의 argv 를 기준으로 repl(값 교체)·add(추가) 만 바꿔 트레이너 실행. argv_diff.json 기록."""
    rdir = Path(rdir); base = J(R7 / f"runs/van13/{DS}_{kind}/argv.json")["_argv"]; now = list(base)
    for k, v in repl.items(): i = now.index(k); now[i + 1] = str(v)
    for k, v in add.items(): now += [k, str(v)]
    argv_diff(base[1:], now[1:], allowed, rdir / "argv_diff.json", note=f"기준 = runs/van13/{DS}_{kind}/argv.json (10-22 @van)")
    if not (rdir / "done.json").exists():
        assert not (rdir / "ckpt").exists() or not any((rdir / "ckpt").iterdir()), f"끝나지 않은 run 폴더: {rdir} (덮어쓰기 금지 — 폴더를 옮긴 뒤 재실행)"
        run([PY] + now, rdir / "train.log", mdir, f"train:{rdir.name}", ledger=(ledname, 12), ok120=trainer_ok(rdir))
    assert (rdir / "done.json").exists() and (rdir / "lora_audit.json").exists(), rdir
    return now


def lora_items(rdir, n_ep):
    ck = Path(rdir) / "ckpt"; return [(0, "ep_init", ck / "ep_init.pth", None)] + [(e, f"ep{e - 1:03d}", ck / f"ep{e - 1:03d}.pth", None) for e in range(1, n_ep + 1)]


def lora_finish(rdir, best, extra=None):
    ck = Path(rdir) / "ckpt"; shutil.copyfile(ck / f"{best['prefix']}.pth", ck / "best.pth"); shutil.copyfile(ck / f"{best['prefix']}_lora.pt", ck / "best_lora.pt")
    best.update(ckpt=str(ck / "best.pth"), src_ckpt=str(ck / f"{best['prefix']}.pth"), lora=str(ck / "best_lora.pt"), **(extra or {})); wj(Path(rdir) / "best.json", best)


def m_theta0():
    js, sel = theta0_eval(); r = ev_row(js, sel); say(f"θ0 val minADE5 {r['val_minADE5']:.4f} Top1% {r['val_top1at5']:.3f} n {r['n']} dyn {r['n_dyn']}")


def m_base():
    md = OUT / "ours_base"; md.mkdir(parents=True, exist_ok=True); t0j, t0s = theta0_eval()
    repl = {"--init_ckpt": TH0, "--out": md / "ckpt", "--load_audit": md / "ckpt/load_audit.json", "--o13_run_dir": md}
    if SMOKE: repl["--epochs"] = BASE_EP
    lora_train(md, md, "B1", repl, {}, set(repl), f"{TAG}_tutr_base_{DS}")
    rows, best = val_epochs(md, lora_items(md, BASE_EP), md)
    d0 = sel_maxdiff(md / "valrun/e0_sel.npz", t0s); best["e0_vs_theta0_sel_maxdiff"] = d0
    lora_finish(md, best); say(f"기본 판 best e{best['epoch']} minADE5 {best['val_minADE5']:.4f} Top1% {best['val_top1at5']:.3f} · e0(θ0) {best['e0']['val_minADE5']:.4f} · e0 대 θ0 평가 차 {d0}", md)


def m_expert():
    md = OUT / f"ours_expert_1r100_fr{A.rank}"; md.mkdir(parents=True, exist_ok=True); t0j, t0s = theta0_eval(); suffix = ("_s300ex1rsmoke" if SMOKE else "_s300ex1r") + f"fr{A.rank}"
    prev_best, prev_lora, prev_sel = TH0, None, t0s
    for r in (1,):
        rd = md / f"r{r}"; ep = EPOCHS[r - 1]
        if (rd / "best.json").exists() and (rd / "round_record.json").exists():
            b = J(rd / "best.json"); prev_best, prev_lora, prev_sel = Path(b["ckpt"]), Path(b["lora"]), rd / f"valrun/e{b['epoch']}_sel.npz"; say(f"r{r} 이미 끝남 → 건너뜀", md); continue
        arm, m, ov, env = cycle_data(md, suffix, r, prev_best, ep); cyc = arm / f"cycle{r}"
        ref_m = FG / f"experiments/{DS}_tutr_galtraj_galp50/cycle{r}/manifest.json"; stage_diff(m, ref_m, rd / "data_stage_argv_diff.json")
        gck, mck = gen_check(m), mine_check(m, arm, r); assert gck["pass"] and mck["pass"], (gck["forbidden_flags_found"], {k: v for k, v in mck.items() if k not in ("top_scenes", "argv")})
        dsn = m["pkl"]["ds_name"]; dck = data_check(cyc / "dataset" / f"{dsn}_train.pkl", m); assert dck["pass"], dck
        repl = {"--dataset_name": dsn, "--data_dir": cyc / "dataset", "--init_ckpt": TH0, "--epochs": ep, "--out": rd / "ckpt", "--load_audit": rd / "ckpt/load_audit.json", "--o13_run_dir": rd,
                "--o13_data_tag": f"{DS}:init+s300 전문가 라운드 1..{r} 누적 생성분:{dsn}"}
        add = {"--o13_lora_init": prev_lora} if r >= 2 else {}; add["--o13_lr"] = A.lr; repl["--o13_lora_r"] = A.rank; repl["--o13_lora_alpha"] = A.rank / 2.0
        lora_train(rd, md, "EX", repl, add, set(repl) | set(add), f"{TAG}_tutr_ex1rfr{A.rank}_{DS}_r{r}")
        av = J(rd / "argv.json"); assert av["_data"]["n_train"] == dck["n_train"], (av["_data"]["n_train"], dck["n_train"])
        rows, best = val_epochs(rd, lora_items(rd, ep), md, e0_note=("θ0 + LoRA(B=0)" if r == 1 else f"θ0 + 라운드 {r - 1} best LoRA 적재 직후"))
        # 시작 상태 검사: 라운드 1 = θ0, 라운드 r≥2 = 직전 라운드 best 병합 가중치 (가중치 최대 차 + 평가기 표본별 오차 최대 차)
        import torch
        a_, b_ = torch.load(rd / "ckpt/ep_init.pth", map_location="cpu", weights_only=True), torch.load(prev_best, map_location="cpu", weights_only=True)
        wd = max(float((a_[k].float() - b_[k].float()).abs().max()) for k in b_); start = {"ref": str(prev_best), "keys_equal": list(a_) == list(b_), "weight_max_abs": wd, "weight_bit_equal": all(torch.equal(a_[k], b_[k]) for k in b_),
                                                                               "eval_sel_maxdiff": sel_maxdiff(rd / "valrun/e0_sel.npz", prev_sel)}
        la = J(rd / "lora_audit.json"); lau = J(rd / "load_audit.json")
        rec = {"round": r, "epochs": ep, "mine_ckpt": str(prev_best), "lora_init": str(prev_lora) if prev_lora else None, "start_state": start, "mining": m["mining"], "aug": m["aug"], "mine_check": mck, "gen_check": gck, "data_check": dck,
               "n_train": av["_data"]["n_train"], "n_val_pkl": av["_data"]["n_val"], "tail_agents_json": str(cyc / "tail_agents.json"), "manifest": str(cyc / "manifest.json"), "spec_overrides": str(ov),
               "frozen_bit_identical": la["frozen_bit_identical"], "opt_only_lora": all(".parametrizations." in x and not x.endswith(".original") for x in la["opt_names"]), "n_opt": len(la["opt_names"]),
               "backbone_vs_theta0_max_abs_at_start": lau.get("backbone_vs_init_max_abs"), "lora_delta_max_abs_at_start": lau.get("lora_delta_max_abs_at_start"), "theta0_sha256": sha(TH0),
               "init_ckpt_sha256_in_audit": lau.get("init_ckpt_sha256"), "resample": {"rs_meta": str(rd / "rs_meta.json"), "n_lines": len(JL(rd / "rs_resamp.jsonl")) if (rd / "rs_resamp.jsonl").exists() else None}}
        assert start["keys_equal"] and start["weight_max_abs"] <= 1e-6 and start["eval_sel_maxdiff"] <= 1e-4 and rec["frozen_bit_identical"] and rec["opt_only_lora"] and rec["theta0_sha256"] == rec["init_ckpt_sha256_in_audit"], rec["start_state"]
        lora_finish(rd, best, {"round": r}); wj(rd / "round_record.json", rec)
        prev_best, prev_lora, prev_sel = rd / "ckpt/best.pth", rd / "ckpt/best_lora.pt", rd / f"valrun/e{best['epoch']}_sel.npz"
        say(f"r{r} best e{best['epoch']} minADE5 {best['val_minADE5']:.4f} Top1% {best['val_top1at5']:.3f} · e0 {best['e0']['val_minADE5']:.4f} · 꼬리 장면 {m['mining']['n_top']} · 생성 {m['aug'].get('generated')}→{m['aug'].get('kept')} 누적 {m['aug'].get('cumulative')} · n_train {rec['n_train']} · 시작 가중치 차 {wd} 평가 차 {start['eval_sel_maxdiff']}", md)
    b3 = J(md / "r1/best.json"); wj(md / "final.json", {"rule": "전문가 최종 = 라운드 1 best (1라운드 100 epoch)", "round": 1, **{k: b3[k] for k in ("epoch", "prefix", "val_minADE5", "val_top1at5", "ckpt", "lora")}, "per_round": {f"r{r}": J(md / f"r{r}/best.json") for r in (1,)}})
    say(f"전문가 최종 = r3 e{b3['epoch']} minADE5 {b3['val_minADE5']:.4f} Top1% {b3['val_top1at5']:.3f}", md)


def m_gal():
    md = OUT / "gal"; md.mkdir(parents=True, exist_ok=True); t0j, t0s = theta0_eval(); suffix = "_s300galsmoke" if SMOKE else "_s300gal"
    prev, prev_src = TH0, (t0j, t0s)
    for c in (1, 2, 3):
        ep = EPOCHS[c - 1]; arm, m, ov, env = cycle_data(md, suffix, c, prev, ep); cyc = arm / f"cycle{c}"; rd = cyc / "run"
        ref_m = FG / f"experiments/{DS}_tutr_galtraj_galp50/cycle{c}/manifest.json"
        if not (cyc / "best.json").exists():
            stage_diff(m, ref_m, cyc / "data_stage_argv_diff.json"); gck, mck = gen_check(m), mine_check(m, arm, c); assert gck["pass"] and mck["pass"]
            dsn = m["pkl"]["ds_name"]; dck = data_check(cyc / "dataset" / f"{dsn}_train.pkl", m); assert dck["pass"], dck
            dry = subprocess.run([PY, "predictor/percycle/tutr_cycle.py", "--dataset", DS, "--method", "galtraj", "--cycle", str(c), "--init_ckpt", str(prev), "--dry_run"], cwd=str(FG), env=env, capture_output=True, text=True)
            ln = [l for l in dry.stdout.splitlines() if l.startswith("$ [retrain] ")]; assert dry.returncode == 0 and len(ln) == 1, dry.stderr[-2000:]
            base = ln[0][len("$ [retrain] "):].split("   (cwd=")[0].split(" "); ref = [x for x in J(ref_m)["commands"] if x["tag"] == "retrain"][0]["argv"]
            now = base + ["--o13_save_all", "1", "--o13_run_dir", str(rd)]
            argv_diff(ref[2:], now[2:], {"--init_ckpt", "--epochs", "--dataset_name", "--data_dir", "--out", "--o13_save_all", "--o13_run_dir"}, cyc / "argv_diff.json", note=f"기준 = 기존 GAL p50 cycle{c} manifest 의 retrain argv")
            d = argd(now); assert d["--init_ckpt"] == str(prev) and d["--epochs"] == str(ep) and d["--method"] == "galtraj" and d["--val_k"] == "5" and d["--out"] == str(cyc / "ckpt"), d
            if not (rd / "done.json").exists():
                assert not (cyc / "ckpt").exists(), f"끝나지 않은 ckpt 폴더: {cyc / 'ckpt'}"
                run(now, cyc / "retrain.log", md, f"retrain:c{c}", env={**ENV_T, "PYTHONPATH": f"{FG}:{FG}/predictor"}, ledger=(f"{TAG}_tutr_gal_{DS}_c{c}", 18), ok120=trainer_ok(rd))
            ck = cyc / "ckpt"; items = [(0, "ep_init", None, prev_src)] + [(e, f"ep{e - 1:03d}", ck / f"ep{e - 1:03d}.pth", None) for e in range(1, ep + 1)]
            rows, best = val_epochs(cyc, items, md, e0_note=("θ0" if c == 1 else f"사이클 {c - 1} best"))
            import torch
            a_, b_ = torch.load(ck / "ep_init.pth", map_location="cpu", weights_only=True), torch.load(prev, map_location="cpu", weights_only=True)
            best["start_weight_bit_equal_init"] = bool(list(a_) == list(b_) and all(torch.equal(a_[k], b_[k]) for k in b_)); assert best["start_weight_bit_equal_init"]
            shutil.copyfile(ck / f"{best['prefix']}.pth", ck / "best.pth")
            av = J(rd / "argv.json"); assert av["_data"]["n_train"] == dck["n_train"]
            best.update(ckpt=str(ck / "best.pth"), src_ckpt=str(ck / f"{best['prefix']}.pth"), cycle=c, init_ckpt=str(prev), mining=m["mining"], aug=m["aug"], n_train=av["_data"]["n_train"], mine_check={k: v for k, v in mck.items() if k != "argv"},
                        gen_check=gck, data_check=dck, trainer_best=(ck / "best_ckpt.txt").read_text().splitlines()[1:3]); wj(cyc / "best.json", best)
            say(f"c{c} best e{best['epoch']} minADE5 {best['val_minADE5']:.4f} Top1% {best['val_top1at5']:.3f} · e0 {best['e0']['val_minADE5']:.4f} · 꼬리 장면 {m['mining']['n_top']} · 생성 {m['aug'].get('generated')}→{m['aug'].get('kept')} 누적 {m['aug'].get('cumulative')} · n_train {best['n_train']}", md)
        b = J(cyc / "best.json"); prev, prev_src = Path(b["ckpt"]), (cyc / f"valrun/e{b['epoch']}.json", cyc / f"valrun/e{b['epoch']}_sel.npz")
    per = {f"c{c}": J(arm / f"cycle{c}/best.json") for c in (1, 2, 3)}; ch = min(per, key=lambda k: (per[k]["val_minADE5"], k))
    wj(md / "selection.json", {"rule": "사이클별 best(평가기 val minADE@5, epoch 0 포함) 중 최소, 동률 이른 사이클", "chosen_cycle": ch, "ckpt": per[ch]["ckpt"], "val_minADE5": per[ch]["val_minADE5"], "val_top1at5": per[ch]["val_top1at5"],
                               "final_val_json": str(arm / f"cycle{ch[1]}/valrun/e{per[ch]['epoch']}.json"), "per_cycle": {k: {x: v[x] for x in ("epoch", "val_minADE5", "val_top1at5", "ckpt", "n_train", "trainer_best", "e0")} for k, v in per.items()}})
    say(f"GAL 최종 = {ch} e{per[ch]['epoch']} minADE5 {per[ch]['val_minADE5']:.4f} Top1% {per[ch]['val_top1at5']:.3f}", md)


def m_fend():
    """기존 run_tutr_fend_p50.sh 의 COMMON·사이클 인자 그대로, 시작 = θ0, 길이 33·33·34(사이클 1 워밍업 = 그 사이클 길이), --save-all 추가(평가기 val 로 best)."""
    md = OUT / "fend"; md.mkdir(parents=True, exist_ok=True); t0j, t0s = theta0_eval(); E = TENG0; HX = ["--fend_hyper", "--fend_hyper_variant", "official"]
    import torch
    def common(ep):
        return ["--method", "fend", "--dataset-dir", E / "dataset", "--dataset-name", NP, "--hp", E / D["hp"], "--motion-modes", MM, "--epochs", ep, "--seed", 2023, "--num-k", 5, "--eval-every", 1, "--eval-bf16",
                "--fend-official", "--fend-hyper", "--fend-hyper-variant", "official", "--fend-instance", "--fend-gate", "thres", "--fend-thres", "0.0", "--fend-ks", 20, 50, 100, "--fend-ae-epochs", 100,
                "--grad-clip", "1.0", "--momentum-m", "0.9", "--save-state", "--num-workers", 4]
    prev_src = (t0j, t0s); prev_state = prev_full = None
    for c in (1, 2, 3):
        ep = EPOCHS[c - 1]; o = md / f"c{c}"
        if c == 1: cyc = ["--init-ckpt", TH0, "--fend-warmup", ep, "--fend-lam-values", "1.0"]
        else: cyc = ["--init-ckpt", prev_state, "--init-head", prev_full, "--fend-clusters", md / "c1/clusters.npz", "--fend-warmup", 0, "--fend-lam-values", "1.0" if c == 2 else "0.2"]
        argv = [PY, SOTA / "train_tutr.py"] + common(ep) + cyc + ["--out", o, "--save-all"]
        if not (o / "best.json").exists():
            refa = torch.load(SOTA / f"out/{DS}_tutr_fend_p50/c{c}/best.pth", map_location="cpu", weights_only=False)["args"]
            if not (o / "last_state.pth").exists():
                assert not o.exists() or not any(o.iterdir()), f"끝나지 않은 폴더: {o}"
                run(argv, md / f"c{c}.log", md, f"fend_train:c{c}", cwd=ROOT7, env={k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "FEND_SPEC_OVERRIDES")}, ledger=(f"{TAG}_tutr_fend_{DS}_c{c}", 18),
                    ok120=lambda: (o / "last_state.pth").exists())
            nowa = torch.load(o / "last.pth", map_location="cpu", weights_only=False)["args"]
            ch = {k: [refa.get(k), nowa.get(k)] for k in sorted(set(refa) | set(nowa)) if str(refa.get(k)) != str(nowa.get(k))}
            allow = {"init_ckpt", "init_head", "fend_clusters", "epochs", "fend_warmup", "out", "save_all"}; bad = [k for k in ch if k not in allow]
            wj(o / "argv_diff.json", {"note": f"기준 = sota/out/{DS}_tutr_fend_p50/c{c}/best.pth 의 args(실행 시 Namespace)", "argv": [str(x) for x in argv], "changed": ch, "allowed": sorted(allow), "not_allowed": bad, "pass": not bad}); assert not bad, bad
            assert str(nowa["init_ckpt"]) == str(TH0 if c == 1 else prev_state) and int(nowa["epochs"]) == ep and int(nowa["fend_warmup"]) == (ep if c == 1 else 0) and [float(x) for x in nowa["fend_lam_values"]] == [1.0 if c < 3 else 0.2], nowa
            items = [(0, "e0", None, prev_src)] + [(e, f"ep{e:03d}", o / f"all/ep{e:03d}_state.pth", None) for e in range(1, ep + 1)]
            rows, best = val_epochs(o, items, md, extra=HX, e0_note=("θ0(FEND 헤드 없음, hyper 디코더 교체 전)" if c == 1 else f"사이클 {c - 1} best"))
            tl = JL(o / "train_log.jsonl"); tb = min(tl, key=lambda r: r.get("val_minADE", 9e9)); best["trainer_own_best"] = {"epoch": tb["epoch"], "val_minADE_K5_pkl": tb.get("val_minADE")}
            # 다음 사이클 시작점: best 가 epoch 0 이면 (c=1) θ0 에는 FEND 헤드가 없으므로 epoch ≥ 1 best 로 잇고 그 사실을 기록, (c≥2) 직전 사이클 best 파일 그대로
            if best["epoch"] >= 1: st, fu = o / f"all/{best['prefix']}_state.pth", o / f"all/{best['prefix']}.pth"; best["chain_from"] = "best"
            elif c == 1: b1 = best["best_epoch_ge1"]; st, fu = o / f"all/{b1['prefix']}_state.pth", o / f"all/{b1['prefix']}.pth"; best["chain_from"] = f"best_epoch_ge1(e{b1['epoch']}) — epoch 0(θ0)이 val 최소지만 FEND 헤드가 없어 다음 사이클은 epoch ≥ 1 best 에서 이음"
            else: st, fu = prev_state, prev_full; best["chain_from"] = f"epoch 0 = 사이클 {c - 1} best 그대로"
            shutil.copyfile(st, o / "chain_state.pth"); shutil.copyfile(fu, o / "chain_full.pth")
            best.update(cycle=c, chain_state=str(o / "chain_state.pth"), chain_full=str(o / "chain_full.pth"), best_state=(str(TH0) if (c == 1 and best["epoch"] == 0) else str(o / "chain_state.pth")),
                        best_is_theta0=bool(c == 1 and best["epoch"] == 0), eval_extra=([] if (c == 1 and best["epoch"] == 0) else HX), n_train=None); wj(o / "best.json", best)
            say(f"c{c} best e{best['epoch']} minADE5 {best['val_minADE5']:.4f} Top1% {best['val_top1at5']:.3f} · e0 {best['e0']['val_minADE5']:.4f} · e≥1 best e{best['best_epoch_ge1']['epoch']} {best['best_epoch_ge1']['val_minADE5']:.4f} · 학습기 자체 best e{tb['epoch']} {tb.get('val_minADE')}", md)
        b = J(o / "best.json"); prev_state, prev_full = Path(b["chain_state"]), Path(b["chain_full"])
        e_chain = b["epoch"] if b["chain_from"] == "best" or c > 1 else b["best_epoch_ge1"]["epoch"]
        prev_src = (o / f"valrun/e{e_chain}.json", o / f"valrun/e{e_chain}_sel.npz")
    per = {f"c{c}": J(md / f"c{c}/best.json") for c in (1, 2, 3)}; ch = min(per, key=lambda k: (per[k]["val_minADE5"], k))
    per1 = {k: (v["best_epoch_ge1"] if v["best_is_theta0"] else v) for k, v in per.items()}; ch1 = min(per1, key=lambda k: (per1[k]["val_minADE5"], k))
    wj(md / "selection.json", {"rule": "사이클별 best(평가기 val minADE@5, epoch 0 포함) 중 최소, 동률 이른 사이클", "chosen_cycle": ch, "ckpt_state": per[ch]["best_state"], "eval_extra": per[ch]["eval_extra"], "best_is_theta0": per[ch]["best_is_theta0"],
                               "val_minADE5": per[ch]["val_minADE5"], "val_top1at5": per[ch]["val_top1at5"], "final_val_json": str(md / f"{ch}/valrun/e{per[ch]['epoch']}.json"),
                               "alt_excluding_theta0": {"chosen_cycle": ch1, "epoch": per1[ch1]["epoch"], "val_minADE5": per1[ch1]["val_minADE5"], "val_top1at5": per1[ch1]["val_top1at5"]},
                               "per_cycle": {k: {x: v[x] for x in ("epoch", "val_minADE5", "val_top1at5", "best_state", "chain_from", "trainer_own_best", "e0", "best_epoch_ge1")} for k, v in per.items()}})
    say(f"FEND 최종 = {ch} e{per[ch]['epoch']} minADE5 {per[ch]['val_minADE5']:.4f} Top1% {per[ch]['val_top1at5']:.3f}" + (" (★θ0 그대로)" if per[ch]["best_is_theta0"] else ""), md)


def m_dump():
    """val 후보 덤프(ours13_fuse.load_traj 형식: keys·wp[N,K,T,2] 점수 내림차순·gt·score): θ0 · 기본 판 best · 전문가 라운드 3 best. 평가기 --dump_scene 우회 실행(van13 과 같은 절차·판정 도구)."""
    H = R7 / "run"
    for name, ck, dd in (("theta0", TH0, S300 / f"runs/tutr/{DS}/vanilla/val_theta0"), ("base_best", Path(J(OUT / "ours_base/best.json")["ckpt"]), OUT / "ours_base/val_dump"), ("expert_r3_best", Path(J(OUT / "ours_expert/final.json")["ckpt"]), OUT / "ours_expert/val_dump")):
        dd.mkdir(parents=True, exist_ok=True)
        if (dd / f"{name}_dump.json").exists(): say(f"덤프 {name} 이미 있음", dd); continue
        ev(ck, name, dd, dd, dump_cand=True)
        if not (dd / f"{name}_scene.npz").exists() or not (dd / f"{name}_scene_ok.json").exists():
            a = [str(x) for x in ev_argv(ck, name, dd, dump_scene=True)]
            with open(dd / "cmds.jsonl", "a") as f: f.write(json.dumps({"t": time.strftime("%F %T"), "tag": f"evs:{name}", "argv": a, "note": "장면 덤프 실행 — 평가기가 npz 저장 뒤 print 의 KeyError 'e' 로 끝나는 것이 정상(van13_scene_ok.py 가 판정)"}, ensure_ascii=False) + "\n")
            with open(dd / f"{name}_scenerun.log", "w") as lf:
                subprocess.run(["bash", LED, f"{TAG}_tutr_evs_{DS}_{name}", str(D["evneed"]), "--"] + a, cwd=str(FG), env=ENV_T, stdout=lf, stderr=subprocess.STDOUT)
            run([PY, H / "van13_scene_ok.py", dd / f"{name}_scenerun.log", dd / f"{name}_scene.npz", dd / f"{name}_sel.npz", dd / f"{name}_scenesel.npz", dd / f"{name}_scene_ok.json"], dd / f"{name}_post.log", dd, f"scene_ok:{name}")
        run([PY, H / "o13_scene2traj.py", dd / f"{name}_scene.npz", dd / f"{name}_val_traj.npz"], dd / f"{name}_post.log", dd, f"scene2traj:{name}")
        try: run([PY, H / "o13_dumpcheck.py", dd / f"{name}_val_traj.npz", dd / f"{name}_sel.npz", dd / f"{name}.json", dd / f"{name}_dumpcheck.json", "0"], dd / f"{name}_post.log", dd, f"dumpcheck:{name}")
        except SystemExit: pass                                               # 재현 검사(o13_dumpcheck.py 무수정) FAIL 이어도 덤프는 남기고 판정·수치를 기록해 보고(임의로 허용 오차를 바꾸지 않음)
        dc = J(dd / f"{name}_dumpcheck.json"); l0 = dc["lams"]["0.0"]
        dcs = {"dumpcheck_pass": bool(dc["pass"]), "dumpcheck_max_tail_diff": l0["max_tail_diff"], "dumpcheck_top1_diff": l0["top1_diff"], "dumpcheck_perm_max_diff": l0["perm"]["perm_max_diff"], "dumpcheck_tie_slots": l0["perm"]["tie_slots"]}
        if not dc["pass"]: say(f"★덤프 {name} 재현 검사 FAIL(덤프는 저장): {dcs}", dd)
        r = ev_row(dd / f"{name}.json", dd / f"{name}_sel.npz"); wj(dd / f"{name}_dump.json", {"ckpt": str(ck), "ckpt_sha256": sha(ck), "traj": str(dd / f"{name}_val_traj.npz"), "eval_json": str(dd / f"{name}.json"), "cand": str(dd / f"{name}_cand.npz"), **r, **dcs})
        say(f"덤프 {name}: minADE5 {r['val_minADE5']:.4f} Top1% {r['val_top1at5']:.3f} → {dd / (name + '_val_traj.npz')}", dd)


{"theta0": m_theta0, "base": m_base, "expert": m_expert, "gal": m_gal, "fend": m_fend, "dump": m_dump}[A.method]()
say("끝")
