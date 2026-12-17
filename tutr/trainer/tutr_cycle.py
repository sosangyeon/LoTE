"""TUTR 사이클 드라이버 — spec 기반, galtraj / wmemstra 두 method 만. (run_cycle_rarity.py 대체)

한 사이클:  MINE(remain, 01_test) → FILTER(top_ratio, tail_rule) → [C3 RSS alloc] → GENERATE(LCSim; C2 within+stitch | GAL guidance)
            → [품질 필터] → CONVERT(AV2→TUTR) → 누적(cumulative_aug) → PKL(init+누적) → RETRAIN(tutr_cycle_trainer) → EVAL(tutr_eval → longtail.csv)

  python predictor/percycle/tutr_cycle.py --dataset ind --method wmemstra --cycle 1 --init_ckpt <baseline best.pth>

원칙(감사 후속):
  * 값은 experiments/spec/{method,datasets}.yaml 에서만 온다(R3). 이 파일에 숫자 리터럴 없음.
  * 커맨드는 Cmd 로 조립(중복 플래그 불가, R2). --dry_run 은 조립된 커맨드만 출력(preflight 용).
  * 스크래치는 arm 별: experiments/<ds>_tutr_<method>_clean/cycle<N>/ (공용 outputs/cycleN 폐지 → arm 병렬 가능).
  * 각 단계 산출 개수·인자·spec 해시를 cycle<N>/manifest.json 에 남긴다(4단계 manifest 의 골격).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

FEND = Path(__file__).resolve().parents[2]
if str(FEND) not in sys.path:
    sys.path.insert(0, str(FEND))
from predictor.percycle.cmd_builder import Cmd                                   # noqa: E402
from predictor.percycle.manifest import Manifest                                 # noqa: E402
from predictor.percycle.method_core import tail_rule                             # noqa: E402
from predictor.percycle.spec import load_spec                                    # noqa: E402

HERE = Path(__file__).resolve().parent


class Runner:
    def __init__(self, dry: bool, manifest: Manifest):
        self.dry, self.manifest = dry, manifest

    def sh(self, cmd: Cmd, cwd: Path | None = None, env: dict | None = None, tag: str = "") -> None:
        argv = cmd.argv()
        print(f"$ [{tag}] " + " ".join(argv) + (f"   (cwd={cwd})" if cwd else ""), flush=True)
        self.manifest.cmd(tag, argv, cwd)
        if self.dry:
            return
        r = subprocess.run(argv, cwd=str(cwd) if cwd else None, env=env)
        if r.returncode != 0:
            raise SystemExit(f"[{tag}] exit {r.returncode}")


def focal_frozen(av2_csv: Path, obs_len: int, obs_min: float = 3.0, fut_max: float = 2.0) -> bool:
    """변환기 손상 시나리오(obs 에선 움직였는데 GT future 가 한 점에 고정) 제외. LIS 전용(spec.drop_frozen)."""
    d = pd.read_csv(av2_csv)
    fid = d["focal_track_id"].iloc[0]
    a = d[d["track_id"] == fid].sort_values("timestep")
    obs = a[a["timestep"] < obs_len][["position_x", "position_y"]].values
    fut = a[a["timestep"] >= obs_len][["position_x", "position_y"]].values
    if len(obs) < 2 or len(fut) < 2:
        return False
    return float(np.hypot(*(obs[-1] - obs[0]))) > obs_min and float(np.hypot(*(fut[-1] - fut[0]))) < fut_max


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--cycle", type=int, required=True)
    ap.add_argument("--init_ckpt", type=Path, required=True, help="cycle1=vanilla best.pth, 2+=이전 사이클 best.pth")
    ap.add_argument("--aug_reuse", type=Path, default=None,
                    help="증강 재사용(2026-09-22 사용자 요청). 지정하면 cycle1 에서 이 디렉터리를 "
                         "cumulative_aug 로 복사하고 GENERATE/필터/CONVERT(4~6)를 건너뛴다. "
                         "LCSim 생성이 확률적이라 arm 마다 증강이 달라지는 교란을 없앤다 "
                         "(실측: 채굴·할당 md5 는 같은데 cumulative_aug 내용 해시가 arm 마다 전부 달랐다)")
    ap.add_argument("--dry_run", action="store_true", help="커맨드만 출력(실행 안 함)")
    ap.add_argument("--stop_after", default="", choices=["", "pkl"], help="(2026-10-08 vanilla TUTR 이식) pkl = 학습 pkl(7·7.6) 빌드 뒤 멈춤 — 재학습·평가 안 함, manifest 기록. 기본 '' = 기존 동작")
    args = ap.parse_args()

    S = load_spec(); ds = S.dataset(args.dataset); mth = S.method(args.method)
    if args.dry_run:      # 조립만: 경로는 spec 그대로(존재 검사는 실제 실행 때)
        # C1 종류는 실제 실행(require_vocabs)과 **같은 규칙**으로 정한다 — 어긋나면 preflight 가 거짓을 본다
        _sfx = S.c1_vocab_suffix("tutr")      # ★규칙 원본은 Spec 하나뿐(복제 금지)
        vocabs = {k: S.vocab_path(args.dataset, kind) for k, kind in
                  (("c1", f"c1_tutr{_sfx}"),
                   ("c2", f"c2_lcsim{S.c2_vocab_suffix()}")) if getattr(mth, k)}
    else:
        vocabs = S.require_vocabs(args.dataset, "tutr", args.method)
    R = S.roots; QPY, LPY = R["python_qcnet"], R["python_lcsim"]
    TENG, LCSIM = Path(R["tutr_engine"]), Path(R["lcsim_engine"])
    gal, mining, resamp, retrain = mth["gal"], mth["mining"], mth["resamp"], mth["retrain"]
    obs_len, pred_len, T = int(ds["obs_len"]), int(ds["pred_len"]), ds.T
    tcfg = ds["tutr"]; prefix = tcfg["prefix"]

    arm = S.arm_dir(args.dataset, "tutr", args.method)
    cyc = arm / f"cycle{args.cycle}"
    cum_aug = arm / "cumulative_aug"
    if args.cycle == 1 and cum_aug.exists() and not args.dry_run:
        shutil.rmtree(cum_aug)                                 # 새 실험 시작: 이전 run 잔존 제거
    if args.aug_reuse is not None and args.cycle == 1 and not args.dry_run:
        if not args.aug_reuse.is_dir():
            raise SystemExit(f"[aug_reuse] 없음: {args.aug_reuse}")
        shutil.copytree(args.aug_reuse, cum_aug)
        print(f"[aug_reuse] ★ 증강 재사용: {args.aug_reuse} → {cum_aug} "
              f"({len(glob.glob(str(cum_aug / '*.csv')))} csv) · GENERATE/필터/CONVERT 건너뜀", flush=True)
    if not args.dry_run:
        for d in (cyc, cum_aug):
            d.mkdir(parents=True, exist_ok=True)
    # 학습 pkl 은 arm 안(<cycle>/dataset/)에 물리 분리하고 이름에도 arm 접미를 넣는다(2026-09-17 공유 pkl 경쟁 사고)
    ds_name = f"{prefix}_{args.method}{S.m['arm_suffix']}_c{args.cycle}"
    pkl_dir = cyc / "dataset"                                  # <pkl_dir>/<ds_name>_{train,val,test,motion_modes}.pkl
    manifest = Manifest(dataset=args.dataset, backbone="tutr", method=args.method, cycle=args.cycle, arm_dir=arm,
                        init_ckpt=args.init_ckpt, spec_fingerprint=S.fingerprint(args.method),
                        repos={"fend": FEND, "ijat": Path(R["ijat"])}, vocabs=vocabs)
    manifest.set("pkl", ds_name=ds_name, dir=str(pkl_dir), path=str(pkl_dir / f"{ds_name}_train.pkl"))
    run = Runner(args.dry_run, manifest)
    # ★2026-09-30 "RHP 위에 ours": spec methods[<m>].rhp 가 켜지면 사이클 1 의 시작점을 RHP s900 백본 state 로 바꾼다(채굴·재학습 모두). 2+ 는 이전 사이클 best.pth 그대로
    if bool(S.m["methods"][args.method].get("rhp", False)) and args.cycle == 1:
        _rs = Path(str(S.m["rhp"]["state_tmpl"]).format(dataset=args.dataset))
        print(f"[tutr_cycle] ★ RHP 위에 ours — 사이클 1 init_ckpt {args.init_ckpt} → {_rs}", flush=True)
        args.init_ckpt = _rs
    if not args.init_ckpt.is_file() and not args.dry_run:
        raise SystemExit(f"init_ckpt 없음: {args.init_ckpt}")
    mm = Path(tcfg["motion_modes"]); hp = ds.tutr_hp_config
    env = {**os.environ, "PYTHONPATH": f"{FEND}:{FEND / 'predictor'}:" + os.environ.get("PYTHONPATH", ""), "IJAT_ROOT": R["ijat"], "MPLBACKEND": "Agg"}

    # ── 1 MINE ──
    mine = cyc / "mine"
    if mine.exists() and not args.dry_run:
        shutil.rmtree(mine)
    run.sh(Cmd(QPY, TENG / "01_test_scenario_csv_by_prob_ade_v3.py")
           .opt("--csv_path", ds.remain_tutr).opt("--checkpoint", args.init_ckpt).opt("--motion_modes_path", mm)
           .opt("--out_dir", mine).opt("--hp_config", hp).opt("--obs_len", obs_len).opt("--pred_len", pred_len)
           .opt("--num_k", S.m["num_k"]).flag("--dump_agent_minade").opt("--gpu", 0)
           # ★2026-09-23 채굴도 규칙 ③·④ (학습 pkl·AV2 평가와 동일). spec 값이 기본(0/1)이면 argv 불변
           .extend_if(ds.min_path > 0, "--min_path", ds.min_path)
           .extend_if(ds.min_focal > 1, "--min_focal", ds.min_focal)
           .extend_if(ds.pair_radius > 0, "--pair_radius", ds.pair_radius), cwd=TENG, env=env, tag="mine")   # ★규칙 ⑤(2026-10-14) 끔이면 argv 불변

    # ── 2 FILTER: 시나리오 점수 = max agent minADE, top_ratio, tail_rule ──
    av2_map = {Path(p).stem: Path(p) for p in glob.glob(str(ds.remain_av2 / "**" / "scenario_*.csv"), recursive=True)}
    top_av2 = cyc / "top_av2"; tail_json_p = cyc / "tail_agents.json"
    if not args.dry_run:
        rows = []
        for f in glob.glob(str(mine / "*.csv")):
            d = pd.read_csv(f, usecols=["track_id", "track_minade"]).dropna(subset=["track_minade"])
            if not len(d):
                continue
            per = d.groupby("track_id")["track_minade"].max()
            rows.append((Path(f).stem, float(per.max()), {int(k): float(v) for k, v in per.items()}))
        rows.sort(key=lambda r: r[1], reverse=True)
        k = max(1, int(round(len(rows) * float(mining["top_ratio"]))))
        chosen, tails, dropped = [], {}, 0
        for stem, worst, per in rows:
            if len(chosen) >= k:
                break
            av2 = av2_map.get(stem)
            if av2 is None:
                raise SystemExit(f"[filter] AV2 없음: {stem}")
            if ds["drop_frozen"] and focal_frozen(av2, obs_len):
                dropped += 1; continue
            chosen.append(stem)
            sid = str(pd.read_csv(av2, nrows=1)["scenario_id"].iloc[0])
            tails[sid] = tail_rule(list(per.keys()), list(per.values()), frac=float(mining["tail_frac"]))
        if top_av2.exists():
            shutil.rmtree(top_av2)
        top_av2.mkdir()
        for stem in chosen:
            shutil.copy(av2_map[stem], top_av2 / f"{stem}.csv")
        tail_json_p.write_text(json.dumps(tails))
        manifest.set("mining", n_pool=len(rows), n_top=len(chosen), dropped_frozen=dropped, n_tail_total=sum(len(v) for v in tails.values()))
        print(f"[filter] pool {len(rows)} → top {len(chosen)} (frozen 제외 {dropped}), tails {manifest.d['mining']['n_tail_total']}")

    # ── 3 C3: RSS alloc ──
    alloc_json = None
    if mth.c3:
        alloc_json = cyc / "alloc.json"
        run.sh(Cmd(QPY, HERE / "rss_alloc.py").opt("--top_av2", top_av2).opt("--tail_json", tail_json_p).opt("--out", alloc_json)
               .opt("--base", gal["num_samples"]).opt("--gamma", mth["c3"]["gamma"]).opt("--cap", mth["c3"]["cap"])
               .opt("--floor", mth["c3"]["floor"]).opt("--cluster_vocab", vocabs.get("c1", "")), cwd=FEND, env=env, tag="rss")

    # ★ aug_reuse: 증강을 재사용하면 GENERATE/품질필터/CONVERT 를 통째로 건너뛴다.
    #   (cycle1 에서 cumulative_aug 를 이미 복사해 두었다. cycle2+ 는 평소대로 생성한다)
    _skip_aug = (args.aug_reuse is not None and args.cycle == 1)
    if not _skip_aug:
        # ── 4 GENERATE ──
        aug_root = cyc / "aug_av2"; aug_gen = aug_root / "gen"
        if aug_gen.exists() and not args.dry_run:
            shutil.rmtree(aug_gen)
        if not args.dry_run:
            aug_gen.mkdir(parents=True, exist_ok=True)
        c2 = mth["c2"]
        # 2026-09-16 확정: ours = membership + 앵커 당김. anchor_pull>0 이면 물리 사본 생성기(generate_aug_csv_anchor.py)
        _anchor_w = float(c2.get("anchor_pull", 0.0)) if mth.c2 else 0.0
        script = LCSIM / (("generate_aug_csv_anchor.py" if _anchor_w > 0 else "generate_aug_csv_within_rss.py") if mth.c2 else "generate_aug_csv_260122.py")

        def gen_cmd(in_dir: Path) -> Cmd:
            c = (Cmd(LPY, script).opt("--ckpt_path", ds["lcsim_ckpt"]).opt("--input_dir", in_dir).opt("--output_dir", aug_gen)
                 .opt("--map_json_dir" if ds.map_is_dir else "--map_json", ds.map_path)
                 .opt("--num_samples", gal["num_samples"]).opt("--device", "cuda").opt("--seed", gal["lcsim_seed"])
                 .opt("--num_steps", gal["num_steps"])
                 .flag("--tail_guided").opt("--tail_agent_json", tail_json_p)
                 .opt("--lambda_tail", gal["lambda_tail"]).opt("--lambda_rel", mth.lambda_rel).opt("--lambda_head", gal["lambda_head"]))   # λ_rel 은 method 별(spec)
            if mth.c2:
                (c.flag("--within_guidance").opt("--guidance_steps", gal["guidance_steps"])   # ★galtraj 와 **같은 키** (2026-09-15 단일화)
                 .opt("--within_margin", -1.0 if str(c2["margin"]) == "auto" else float(c2["margin"]))   # ★2026-09-16 복구: 어제 인라인 주석이 이 호출을 삼켜 δ 가 생성기 기본 0.2 로 돌았다
                  .opt("--within_betadiv", c2["betadiv"]).opt("--within_alpha", c2["alpha"]).opt("--within_tau", c2["tau"])
                  .opt("--within_anchor", c2["anchor"]).opt("--within_numstep", c2["numstep"])
                  .opt("--within_vocab", vocabs["c2"]).opt("--membership_scope", c2["membership_scope"]))
                c.extend_if(bool(c2["denoised"]), "--within_denoised")
                c.extend_if(bool(c2.get("drop_head", False)), "--drop_head")   # E: head 삭제
                c.extend_if(bool(c2["tail_only"]), "--tail_only")      # C2: tail 만 생성, 이웃 원본 유지
                # ablation(2026-09-16): 기본 off 면 아무 플래그도 안 붙는다
                c.extend_if(bool(c2.get("stack_real_guidance", False)), "--stack_real_guidance")
                # 앵커 당김(확정 구성요소): w>0 일 때만 — 기본 off 면 argv 불변
                if float(c2.get("anchor_pull", 0.0)) > 0:
                    c.opt("--anchor_pull", float(c2["anchor_pull"]))
                    c.opt("--anchor_scope", str(c2.get("anchor_scope", "violators")))
                if mth.c3:
                    c.opt("--alloc_json", alloc_json)
            else:
                c.flag("--use_gradient_guidance").opt("--guidance_steps", gal["guidance_steps"])
            c.extend_if(mth.stitch, "--stitch")
            # inD 데이터셋 프로토콜(2026-09-16): 정지 agent 원본 복원 — 생성하는 모든 method 공통(galtraj·ours). 생성기 3종 모두 지원
            if float(ds.d.get("freeze_static", 0.0)) > 0:
                c.opt("--freeze_static", float(ds.d["freeze_static"]))
            if int(gal.get("gen_dt", 0)):                              # (2026-10-21 ours13) 사용자 규칙 "증강 생성기 --dt 지정"(속도 버그 이력). spec gal.gen_dt 없으면 argv 불변
                c.opt("--dt", float(ds["dt"]))
            return c

        gen_env = {**os.environ, "PYTHONPATH": str(FEND), "IJAT_ROOT": R["ijat"], "MPLBACKEND": "Agg"}   # lcsim 의 utils/motion_diff 가 가려지지 않게
        csvs = sorted(glob.glob(str(top_av2 / "scenario_*.csv")))
        shards = 1 if args.dry_run else (max(1, min(int(gal["aug_shards"]), len(csvs))) if csvs else 1)   # dry-run 은 디스크 상태와 무관
        if shards <= 1:
            run.sh(gen_cmd(top_av2), cwd=LCSIM, env=gen_env, tag="gen")
        else:
            sroot = aug_root / "_shards"
            if sroot.exists():
                shutil.rmtree(sroot)
            sdirs = []
            for i in range(shards):
                d = sroot / f"s{i}"; d.mkdir(parents=True); sdirs.append(d)
            for j, cpath in enumerate(csvs):
                os.symlink(os.path.abspath(cpath), sdirs[j % shards] / Path(cpath).name)
            cmds = [gen_cmd(d) for d in sdirs]
            print(f"$ [gen×{shards}] " + " ".join(cmds[0].argv()) + f"   (cwd={LCSIM}; shard 0 of {shards})")
            manifest.cmd(f"gen×{shards}", cmds[0].argv(), LCSIM)
            if not args.dry_run:
                procs = [subprocess.Popen(c.argv(), cwd=str(LCSIM), env=gen_env) for c in cmds]
                rc = [p.wait() for p in procs]
                if any(r != 0 for r in rc):
                    raise SystemExit(f"[gen] shard 실패 rc={rc}")
                shutil.rmtree(sroot, ignore_errors=True)
        n_gen = len(glob.glob(str(aug_gen / "*.csv")))
        if not args.dry_run:
            from predictor.percycle.aug_gate import gate_dir       # 프레임 연속성(순간이동) 구조 검사 — 초과 시 SystemExit (T14)
            gate_dir(aug_gen)

        # ── 5 품질 필터(dataset 이 결정) ──
        n_kept = n_gen
        if ds["quality_filter"] and not args.dry_run:
            sys.path.insert(0, str(TENG))
            from aug_quality_filter import filter_aug_dir      # type: ignore
            filter_aug_dir(str(aug_gen), str(ds.map_path), dt=float(ds["dt"]))
            n_kept = len(glob.glob(str(aug_gen / "*.csv")))
        manifest.set("aug", generated=n_gen, kept=n_kept)
        manifest.attach_alloc_meta(alloc_json)
        manifest.attach_tail_validity(aug_gen)
        manifest.attach_aug_gate(aug_gen)

        # ── 6 CONVERT + 누적 ──
        aug_tutr = cyc / "aug_tutr"
        if aug_tutr.exists() and not args.dry_run:
            shutil.rmtree(aug_tutr)
        if not args.dry_run:
            aug_tutr.mkdir(exist_ok=True)
        run.sh(Cmd(QPY, TENG / "argoverse2tutr_aug_260113.py").opt("--src", aug_root).opt("--dst", aug_tutr), cwd=TENG, env=env, tag="convert")
        if not args.dry_run:
            nfix = 0
            for f in sorted(aug_tutr.rglob("scenario_*.csv")):           # init 스키마 정합: ax,ay=0.0 열 삽입
                lines = f.read_text(encoding="utf-8").splitlines()
                if not lines or "ax" in lines[0].split(","):
                    continue
                hdr = lines[0].split(",")
                if "vy" not in hdr:
                    raise SystemExit(f"unexpected aug schema (no vy): {f}")
                i = hdr.index("vy") + 1
                out = [",".join(hdr[:i] + ["ax", "ay"] + hdr[i:])]
                for ln in lines[1:]:
                    if ln:
                        c = ln.split(","); out.append(",".join(c[:i] + ["0.0", "0.0"] + c[i:]))
                f.write_text("\n".join(out) + "\n", encoding="utf-8"); nfix += 1
            for f in glob.glob(str(aug_tutr / "*.csv")):
                shutil.copy(f, cum_aug / f"cycle{args.cycle}_{Path(f).name}")
            n_cum = len(glob.glob(str(cum_aug / "*.csv")))
            manifest.set("aug", converted=len(glob.glob(str(aug_tutr / '*.csv'))), cumulative=n_cum)
            print(f"[convert] cycle aug {manifest.d['aug']['converted']}, cumulative {n_cum}")

    # ── 7 PKL (init + 누적 aug) ──
    #   get_data_pkl 은 <cwd>/dataset/ 에 쓴다 → cwd 를 사이클 디렉터리로 두어 pkl 이 arm 안에 떨어지게 한다(엔진 공유 폴더에 쓰지 않음)
    if not args.dry_run:
        pkl_dir.mkdir(parents=True, exist_ok=True)
    run.sh(Cmd(QPY, TENG / "get_data_pkl.py").opt_multi("--train", ds.init_tutr, cum_aug).opt("--config", hp)
           .opt("--dataset_name", ds_name).opt("--stride", tcfg["stride"]).opt("--frameskip", tcfg["frameskip"])
           .opt("--min_path", ds.min_path).opt("--nb_radius", ds.nb_radius)   # ★이웃 반경(spec). dist_threshold 와 쌍
           .extend_if(ds.min_focal > 1, "--min_focal", ds.min_focal)         # ★규칙 ④(2026-09-23) — 키 없으면 argv 불변
           .extend_if(ds.pair_radius > 0, "--pair_radius", ds.pair_radius),   # ★규칙 ⑤(2026-10-14) — 끔이면 argv 불변
           cwd=cyc, env=env, tag="pkl")
    _ptag = f"_p{float(ds.pair_radius):g}" if ds.pair_radius > 0 else ""
    if not args.dry_run:
        for sp in ("val", "test"):
            lnk = pkl_dir / f"{ds_name}_{sp}.pkl"; src = TENG / "dataset" / f"{tcfg['val_test_name']}{_ptag}_{sp}.pkl"   # (10-14 규칙 ⑤) 켜면 _p50 판 공유 pkl
            if not src.exists():
                raise SystemExit(f"[pkl] 공유 {sp} pkl 없음: {src}")
            if not lnk.exists():
                lnk.symlink_to(src)
        mm_dst = pkl_dir / f"{ds_name}_motion_modes.pkl"
        if not mm_dst.exists():
            shutil.copy(mm, mm_dst)

    # ── 7.6 (2026-10-03 clean V8) spec rv2u.nbR = lastframe_k4 → 학습·검증 pkl 을 4-요소 (hist, future, 엔진 neighbor, neighbor_R) 로 교체 ──
    #   build_tutr_k4_pkl.py 가 처음 세 요소를 기존 pkl(학습 = 방금 만든 3-요소, 검증 = 공유 val pkl)과 표본 순서까지 대조(불일치 시 중단). 3-요소 학습 pkl 은 *_train.base3.pkl 로 보존.
    if bool(S.m["methods"][args.method].get("rv2u", False)) and str(S.m["rv2u"].get("nbR", "none")) == "lastframe_k4":
        def _k4cmd(paths, out, ref):
            k = Cmd(QPY, HERE / "build_tutr_k4_pkl.py").opt_multi("--paths", *paths).opt("--config", hp).opt("--out", out)
            k.opt("--stride", tcfg["stride"]).opt("--frameskip", tcfg["frameskip"]).opt("--min_path", ds.min_path)
            k.opt("--nb_radius", ds.nb_radius).opt("--min_focal", max(int(ds.min_focal), 1)).opt("--ref_pkl", ref)
            k.extend_if(ds.pair_radius > 0, "--pair_radius", ds.pair_radius)   # (10-14 규칙 ⑤)
            return k
        _tr = pkl_dir / f"{ds_name}_train.pkl"; _tr3 = pkl_dir / f"{ds_name}_train.base3.pkl"
        _va = pkl_dir / f"{ds_name}_val.pkl"; _vsrc = TENG / "dataset" / f"{tcfg['val_test_name']}{_ptag}_val.pkl"
        if not args.dry_run and not _tr3.exists():
            shutil.move(str(_tr), str(_tr3))
        run.sh(_k4cmd([ds.init_tutr, cum_aug], _tr, _tr3), cwd=FEND, env=env, tag="pkl_k4_train")
        if not args.dry_run and _va.is_symlink():
            _va.unlink()
        run.sh(_k4cmd([Path(ds.d["splits_root"]) / "val" / "TUTR"], _va, _vsrc), cwd=FEND, env=env, tag="pkl_k4_val")

    # ── 7.5 CP 주석 (최유민 2026 재현) ──
    #   난이도 = **vanilla** 예측의 씬 CP_max. arm 과 무관한 고정 주석이 되도록 항상 baseline ckpt 를 쓴다.
    #   대상 = 학습셋 전체(init TUTR + 누적 aug) — get_data_pkl 에 준 --train 루트와 같아야 정렬이 맞는다.
    cp_csv = cyc / "cp_max.csv"
    if bool(S.m["methods"][args.method].get("cpcl", False)) and (args.dry_run or not cp_csv.exists()):
        run.sh(Cmd(QPY, HERE.parents[1] / "experiments/_code/cp_choi/dump_pred_cp.py")
               .opt_multi("--av2", ds.init_tutr, cum_aug)
               .opt("--ckpt", ds.d["tutr"]["baseline"]).opt("--motion_modes", mm)
               .opt("--hp_config", TENG / hp).opt("--obs_len", obs_len).opt("--pred_len", pred_len)
               .opt("--cache_dir", str(FEND / S.m["cpcl"].get("cache_dir", "experiments/_cp_cache")))
               .opt("--nb_radius", ds.nb_radius)   # ★pkl 빌드와 **같은 값** — 안 맞으면 CP 가 다른 입력에서 나온다
               .opt("--out", cp_csv), cwd=FEND, env=env, tag="cp_choi")

    if args.stop_after == "pkl":                                            # (2026-10-08 이식) C2 증강·pkl 까지만
        if args.dry_run:
            print("[dry_run] stop_after=pkl — 재학습 전 멈춤"); return
        manifest.set("stop", after="pkl"); manifest.finish(cyc / "manifest.json")
        print(f"[stop_after] pkl — {pkl_dir} 까지 만들고 멈춤 (manifest: {cyc / 'manifest.json'})"); return
    # ── 8 RETRAIN ──
    ckpt_dir = cyc / "ckpt"
    c = (Cmd(QPY, HERE / "tutr_cycle_trainer.py").opt("--method", args.method).opt("--tutr_dir", TENG).opt("--hp_config", hp)
         .opt("--dataset_name", ds_name).opt("--data_dir", pkl_dir)
         .opt("--init_ckpt", args.init_ckpt).opt("--epochs", retrain["epochs_per_cycle"])
         .opt("--motion_modes", mm).opt("--out", ckpt_dir).opt("--seed", S.m["seed"]).opt("--num_k", S.m["num_k"])
         .opt("--obs_len", obs_len).opt("--pred_len", pred_len).opt("--val_select", retrain["val_select"])
         .opt("--tail_ratio", resamp["tail_ratio"]).opt("--mine_num_k", resamp["mine_num_k"])
         .opt("--weight_decay_resample", resamp["weight_decay"]).opt("--tail_boost", resamp["tail_boost"])
         .opt("--min_weight", resamp["min_weight"]).opt("--max_weight", resamp["max_weight"])
         # 2026-09-23 리샘플러 warmup. spec 에 키가 없으면 0 = 기존 동작(전 arm argv 불변)
         .opt("--resamp_warmup", int(resamp.get("warmup", 0)))
         .opt("--resamp_boost_mode", str(resamp.get("boost_mode", "add")))
         .opt("--resamp_ema_m", resamp.get("ema_m", 0.3))
         .opt("--resamp_ema_target", resamp.get("ema_target", 3.0)))
    # (2026-10-15 사용자: vanilla 이후 best = val minADE@5) spec retrain.val_k 가 있으면 val 전용 K 전달. 없으면 argv 불변
    c.extend_if(int(retrain.get("val_k", 0) or 0) > 0, "--val_k", retrain.get("val_k"))
    if int(resamp.get("no_resample", 0)):
        c.opt("--no_resample", 1)
    if int(retrain.get("load_audit", 0)):
        c.opt("--load_audit", ckpt_dir / "load_audit.json")      # (2026-10-03 2×2) 적재 검증 JSON(학습 시작 시 기록). 키 없으면 argv 불변          # (2026-10-03) spec resamp.no_resample: 1 → 꼬리 재가중 끔(증강은 그대로). 키 없으면 argv 불변
    if bool(S.m["methods"][args.method].get("cpcl", False)):
        cc = S.m["cpcl"]
        c.flag("--cpcl_enable").opt("--cpcl_csv", cp_csv)
        c.opt_multi("--cpcl_tutr_roots", ds.init_tutr, cum_aug)
        c.opt("--cpcl_lambda", cc["lam"]).opt("--cpcl_tau", cc["tau"])
        c.opt("--cpcl_pos_delta", cc["pos_delta"]).opt("--cpcl_neg_delta", cc["neg_delta"])
        c.opt("--cpcl_min_path", ds.min_path)   # CP 정렬이 pkl 의 동적 필터와 같은 규칙을 재현해야 한다
        if cc.get("theta_quantile"):        # θ 를 arm 의 CP 분포에서 잡는다(도메인·백본 보정)
            c.opt("--cpcl_theta_quantile", cc["theta_quantile"])
        # 2026-09-16 c1_cp_maneuver: mode!=cp 일 때만 플래그(기본 cp → 기존 arm argv 불변). 어휘 = 데이터셋 C2 v6
        if str(cc.get("mode", "cp")) != "cp":
            c.opt("--cpcl_mode", str(cc["mode"])).opt("--cpcl_vocab", vocabs["c2"])
            c.opt("--cpcl_anchor_gamma", float(cc.get("anchor_gamma", 1.0))).opt("--cpcl_lambda_m", float(cc.get("lambda_m", 0.5)))
    # 2026-09-17 C2 v6 기동 멤버십 손실(예측 궤적, tail). 어휘 = 데이터셋 C2 v6(생성 가이던스와 같은 파일). 기본 off → 기존 arm argv 불변
    if bool(S.m["methods"][args.method].get("c2m", False)):
        cm = S.m["c2m"]
        c.flag("--c2m_enable").opt("--c2m_vocab", vocabs["c2"]).opt("--c2m_rho", cm["rho"])
        c.opt("--c2m_lambda_ema", cm["lambda_ema"]).opt("--c2m_lambda_every", cm["lambda_every"])
        c.opt("--c2m_weight_thresh", cm["weight_thresh"])
        if str(cm.get("margin", "auto")) != "auto":
            c.opt("--c2m_margin", float(cm["margin"]))
    # 2026-09-19 MRisk: 기동 공간 조건부 위험 장. c1cp 대체(cpcl:false + mrisk:true). 기본 off → 기존 arm argv 불변
    if bool(S.m["methods"][args.method].get("mrisk", False)):
        mr = S.m["mrisk"]
        c.flag("--mrisk_enable").opt("--mrisk_beta", mr["beta"]).opt("--mrisk_width", int(mr["width"]))
        c.opt("--mrisk_pool_heads", int(mr["pool_heads"])).opt("--mrisk_feat", str(mr["feat"]))
        c.opt("--mrisk_r_epochs", int(mr["r_epochs"])).opt("--mrisk_r_lr", mr["r_lr"])
        c.opt("--mrisk_r_patience", int(mr["r_patience"]))
        c.opt("--mrisk_warmup", int(mr["warmup"]))
        c.opt("--mrisk_center", int(bool(mr["center"]))).opt("--mrisk_sample_weight", int(bool(mr["sample_weight"])))
        c.opt("--mrisk_mechanism", str(mr["mechanism"]))
        c.opt("--mrisk_n_bins", int(mr["n_bins"]))
        if int(mr["n_bins"]) > 0:
            c.opt("--mrisk_reduce", str(mr["reduce"])).opt("--mrisk_cvar_alpha", mr["cvar_alpha"])
        if str(mr["mechanism"]) == "kl":
            c.opt("--mrisk_kl_tau", mr["kl_tau"]).opt("--mrisk_kl_lambda_target", mr["kl_lambda_target"])
            c.opt("--mrisk_kl_pool", int(mr["kl_pool"])).opt("--mrisk_kl_detach", int(mr["kl_detach"]))
    # 2026-09-21 sfRevB: 질의형 위험장 R(FieldRisk) + 변조. 위 mrisk(soft_label/kl)와 **독립 기전**이라
    #   --mrisk_enable 을 켜지 않는다(실측: mod_on 은 mrisk_enable 과 무관, 구형 R 이 아예 생성되지 않음).
    #   기본 off → 기존 arm argv 불변. docs/조건부 위험 확률 분포/ours/sfRevB_method_20260921.md
    if bool(S.m["methods"][args.method].get("mrisk_field", False)):
        fd = S.m["mrisk"]["field"]
        c.flag("--mrisk_mod").flag("--mrisk_mod_field")
        c.opt("--mrisk_mod_rev", int(fd["rev"]))
        # 변조 게이트. method.yaml 에 없으면 "field"(기존 동작) — 기존 arm argv 불변.
        c.opt("--mrisk_mod_gate", str(fd.get("gate", "field")))
        # 재구성 보조손실. method.yaml 에 없으면 0(기존 동작) — 기존 arm argv 불변.
        c.opt("--mrisk_mod_rec", int(fd.get("rec", 0)))
        c.opt("--mrisk_mod_ln", int(fd.get("ln", 0)))
        c.opt("--mrisk_mod_horq", str(fd.get("horq", "t1")))
        c.opt("--mrisk_mod_horpool", str(fd.get("horpool", "mean")))
        c.opt("--mrisk_mod_inject", str(fd.get("inject", "attn")))
        c.opt("--mrisk_mod_agate", int(fd.get("agate", 0)))
        c.opt("--mrisk_mod_keep_top", int(fd.get("keep_top", 0)))
        c.opt("--mrisk_mod_gem_p", fd.get("gem_p", 3.0))
        # 위험벡터 생성 순서(2026-09-22). time=기존, branch=gems→r_emb→GT잔차·역할→갈래축 attn
        c.opt("--mrisk_mod_lr", fd.get("mod_lr", 0.0))
        # L_dir (2026-09-23). 키가 없으면 0 — 기존 arm argv 불변
        c.opt("--mrisk_dir", int(fd.get("dir", 0)))
        if int(fd.get("dir", 0)):
            c.opt("--mrisk_dir_c", fd.get("dir_c", 0.65)).opt("--mrisk_dir_pool", int(fd.get("dir_pool", 20)))
            c.opt("--mrisk_dir_target", fd.get("dir_target", 0.25)).opt("--mrisk_dir_alpha", int(fd.get("dir_alpha", 1)))
        c.opt("--mrisk_mod_hord", str(fd.get("hord", "time")))
        c.opt("--mrisk_mod_gtidx", int(fd.get("gtidx", -1)))
        if int(fd.get("rec", 0)):
            c.opt("--mrisk_mod_rec_target", fd.get("rec_target", 0.10))
        c.opt("--mrisk_field_phi", int(fd["phi"])).opt("--mrisk_field_target", str(fd["target"]))
        c.opt("--mrisk_field_loss", str(fd["loss"])).opt("--mrisk_field_bins", int(fd["bins"]))
        c.opt("--mrisk_field_lr", fd["lr"]).opt("--mrisk_clip", fd["clip"])
        c.opt("--mrisk_field_warmup", int(fd["warmup"]))
        c.opt("--mrisk_field_frozen_target", int(fd["frozen_target"]))
        c.opt("--mrisk_field_frozen", int(fd.get("frozen", 0)))
        c.opt("--mrisk_field_spw", fd.get("spw", 0.0))    # 온라인 R 산포 정합(2026-09-23). 키 없으면 0 = 기존 동작
        # 이웃 가설은 target=pred 에서만 쓰인다 — gt 는 이웃 **실제 미래**를 쓰므로 호출되지 않는다.
        if str(fd["target"]) == "pred":
            c.opt("--mrisk_n_hyp", int(fd["n_hyp"])).opt("--mrisk_hyp_w", str(fd["hyp_w"]))
        # 장면 조건부 R (2026-09-22) — 배선 + 사전학습 경로만 다르다(_scene 접미).
        c.opt("--mrisk_scene", int(fd.get("scene", 0)))
        if int(fd.get("scene", 0)):
            c.opt("--mrisk_scene_npred", int(fd.get("scene_npred", 6)))
            c.opt("--mrisk_scene_multi", int(fd.get("scene_multi", 0)))
        # 규약 ③ — 파이프라인 밖에서 한 번 학습한 R 을 전 사이클이 복원한다(경계까지 함께).
        _tmpl = str(fd["ckpt_tmpl"])
        if int(fd.get("scene", 0)):
            _tmpl = _tmpl.replace("_field.pt",
                                  "_scene_m.pt" if int(fd.get("scene_multi", 0)) else "_scene.pt")
        # ★2026-09-23 R 파일 꼬리표 — spec `mrisk.field.ckpt_tag`(예 "_mf2", 규칙 ①~④ 데이터로 재사전학습한 R). 키 없으면 불변
        if str(fd.get("ckpt_tag", "")):
            _tmpl = _tmpl.replace("_scene_m.pt", f"_scene_m{fd['ckpt_tag']}.pt")
        # ★2026-09-23 φ-질의 R — spec `mrisk.field.phiq: exact|rep` 일 때만. 키가 없으면 기존 argv 불변
        _phiq = str(fd.get("phiq", "none"))
        if _phiq != "none":
            _tmpl = _tmpl.replace("_scene_m.pt", f"_scene_m_phiq_{_phiq}.pt")
            c.opt("--mrisk_phiq", _phiq)
        if str(fd.get("resref", "gt")) != "gt":
            c.opt("--mrisk_mod_resref", str(fd["resref"]))
        # ★2026-09-24 npc 별 R — spec `mrisk.field.npc: 1` 일 때만. R 파일 = _scene_m_npc{ckpt_tag}.pt. 키 없으면 argv 불변
        if int(fd.get("npc", 0)):
            _tmpl = _tmpl.replace("_scene_m", "_scene_m_npc", 1)
            c.opt("--mrisk_npc", 1)
            # ★2026-09-24 ours_v3 — 변조 시점 접기. spec `mrisk.field.tfold: lstm` 일 때만 인자를 붙인다(gems 면 argv 불변)
            if str(fd.get("tfold", "gems")) != "gems":
                c.opt("--mrisk_npc_tfold", str(fd["tfold"]))
            # ★2026-09-27 ours_v4 — 위험+과거 결합 토큰(spec `mrisk.field.past: 1`) · self-attn 없음(`noself: 1`). 키 없으면 argv 불변
            if int(fd.get("past", 0)):
                c.opt("--mrisk_mod_past", 1)
            if int(fd.get("noself", 0)):
                c.opt("--mrisk_mod_noself", 1)
            # ★2026-09-28 E3 attention 대조 손실 — spec `mrisk.field.attnc: 1` 일 때만(form·grad 기본 hinge·mod). 키 없으면 argv 불변
            if int(fd.get("attnc", 0)):
                c.opt("--attnc", 1).opt("--attnc_form", str(fd.get("attnc_form", "hinge"))).opt("--attnc_grad", str(fd.get("attnc_grad", "mod")))
                if float(fd.get("attnc_lam", 0) or 0) > 0:          # (2026-09-28) 고정 λ 하이퍼파라미터. 키 없으면 argv 불변
                    c.opt("--attnc_lam", float(fd["attnc_lam"]))
            # ★2026-09-28 갈래 순서 섞기(학습만, role 지름길 차단) · 변조 차이 기준. 키 없으면 argv 불변
            if int(fd.get("brshuf", 0)):
                c.opt("--mrisk_branch_shuffle", 1)
            if str(fd.get("drvref", "")):
                c.opt("--mrisk_mod_drvref", str(fd["drvref"]))
        _fck = FEND / _tmpl.format(dataset=args.dataset, backbone="tutr")
        if not _fck.is_file():
            raise SystemExit(f"[tutr_cycle] 사전학습 R 이 없다: {_fck}\n"
                             f"  mrisk.field.ckpt_tmpl 규약 ③ — 파이프라인 밖에서 한 번 학습해 두어야 한다")
        c.opt("--mrisk_field_ckpt", _fck)
        # ★2026-09-23 사이클 이어받기 — spec `mrisk.field.resume_mod: 1` 일 때만, 사이클 2+ 에서
        #   이전 사이클(=init_ckpt 가 있는 디렉터리)의 mrisk_mod_best.pt 를 넘긴다. 키가 없으면 기존 동작.
        if int(fd.get("resume_mod", 0)) and args.cycle >= 2:
            _pm = Path(args.init_ckpt).parent / "mrisk_mod_best.pt"
            if not _pm.is_file() and not args.dry_run:
                raise SystemExit(f"[tutr_cycle] resume_mod=1 인데 이전 사이클 변조 체크포인트가 없다: {_pm}")
            c.opt("--mrisk_mod_ckpt", _pm)
    # ★2026-09-30 R_v2 범용판(ours_v6) — spec methods[<m>].rv2u: true 일 때만. 기본 off → 기존 arm argv 불변
    if bool(S.m["methods"][args.method].get("rv2u", False)):
        rv = S.m["rv2u"]
        _rck = FEND / "experiments/_mrisk_field" / f"{args.dataset}_tutr{rv['ckpt_tag']}.pt"
        if not _rck.is_file() and not args.dry_run:
            raise SystemExit(f"[tutr_cycle] R_v2 사전학습 R 이 없다: {_rck}")
        c.opt("--rv2_ckpt", _rck).opt("--rv2_topm", int(rv["topm"])).opt("--rv2_lam_dir", rv["lam_dir"]).opt("--rv2_lr", rv["lr"])
        c.opt("--rv2_warm_lr", rv["warm_lr"]).opt("--rv2u_variant", str(rv["variant"])).opt("--rv2u_dim", int(rv["dim"]))
        c.opt("--rv2u_lossform", str(rv["lossform"])).opt("--rv2u_tokform", str(rv["tokform"])).opt("--rv2u_tau", rv["tau"])
        c.opt("--rv2u_dec_in", int(rv.get("dec_in", 0))).opt("--rv2u_score_fix", int(rv.get("score_fix", 0)))
        # ★2026-10-01 위험 정렬 항 번역 수정(접근형 l_ttc · 단방향 · 비정답만). spec 에 없거나 0 이면 argv 불변
        if float(rv.get("ttc_lam", 0)) > 0:
            c.opt("--rv2u_ttc_lam", float(rv["ttc_lam"])).opt("--rv2u_ttc_thr", float(rv.get("ttc_thr", 3.0))).opt("--rv2u_ttc_s", float(rv.get("ttc_s", 0.5))).opt("--rv2u_ttc_dt", float(ds.d["dt"]))
        if int(rv.get("risk_onesided", 0)):
            c.opt("--rv2u_risk_onesided", 1)
        if int(rv.get("risk_nongt", 0)):
            c.opt("--rv2u_risk_nongt", 1)
        if str(rv.get("risk_target", "gt")) == "qhinge":                                     # ★2026-10-02 검토 ④ 조건부 분위 힌지(φ·r·β 없음)
            c.opt("--rv2u_risk_target", "qhinge").opt("--rv2u_rng_q", float(rv.get("rng_q", 0.9)))
        if int(rv.get("bb_detach", 0)):                                                       # ★2026-10-02 검토 ② 역누수 차단
            c.opt("--rv2u_bb_detach", 1)
        if str(rv.get("risk_repr", "reldist")) != "reldist":                                  # ★2026-10-04 RDRM ablation(후보 토큰 입력 표현). 기본 reldist → 기존 argv 불변
            c.opt("--rv2u_risk_repr", str(rv["risk_repr"]))
        if rv.get("mod_wd") is not None:                                                     # ★2026-10-02 검토 ③ 변조 wd
            c.opt("--rv2_mod_wd", float(rv["mod_wd"]))
        if str(rv.get("risk_target", "gt")) == "range":                                      # ★2026-10-01 C-SPF 꼴 범위 항; r 은 데이터셋별 dict
            _rr = rv["rng_r"]; _rr = float(_rr[args.dataset]) if isinstance(_rr, dict) else float(_rr)
            c.opt("--rv2u_risk_target", "range").opt("--rv2u_rng_r", _rr).opt("--rv2u_rng_beta", float(rv.get("rng_beta", 5.0)))
            if str(rv.get("rng_phi", "cspf")) != "cspf":                                      # ★2026-10-02 힌지 대조(기본 cspf → 기존 argv 불변)
                c.opt("--rv2u_rng_phi", str(rv["rng_phi"]))
                if str(rv["rng_phi"]) == "ecdf":
                    _ec = rv["rng_ecdf"]; c.opt("--rv2u_rng_ecdf", str(_ec[args.dataset]) if isinstance(_ec, dict) else str(_ec))
        if str(retrain.get("val_select")) == "safe_band":                                 # ★2026-10-02 체크포인트 선택 규약(사용자 확정; 체이닝 밖에 둔다)
            c.opt("--val_band", float(retrain.get("val_band", 0.01))).opt("--val_safe_metric", str(retrain.get("val_safe_metric", "range")))
        if int(rv.get("own_rng_w", 0)):
            c.opt("--rv2u_own_rng_w", 1)
        if int(rv.get("no_acc", 0)):
            c.opt("--rv2u_no_acc", 1)
        if int(rv.get("diag_grad", 0)):
            c.opt("--rv2u_diag_grad", 1)
        if str(rv.get("nb_src", "none")) != "none":                                           # (2026-10-03 v8) 이웃 자기-전개 → R 입력
            c.opt("--rv2u_nb_src", str(rv["nb_src"]))
        if str(rv.get("nbR", "none")) == "lastframe_k4":
            c.opt("--rv2u_nbR", "lastframe_k4")          # (2026-10-03 clean V8) R_online 이웃 = lastframe_k4 · 4-요소 pkl 은 7.6 단계
        if int(rv.get("mod_dec_eval", 0)):                                                   # (2026-10-05 P1) L_mod τ·τ0 디코더 dropout 끔. 키 없으면 argv 불변
            c.opt("--rv2u_mod_dec_eval", 1)
        if str(rv.get("mod_src", "risk")) != "risk":                                             # (2026-10-06 CandMod) 변조 잔차 입력 경로. 키 없으면 argv 불변
            c.opt("--rv2u_mod_src", str(rv["mod_src"]))
        if "own_w" in rv and float(rv["own_w"]) != 1.0:                                        # (2026-10-06 l_own ablation) β_own. 키 없거나 1.0 이면 argv 불변
            c.opt("--rv2u_own_w", float(rv["own_w"]))
        if str(rv.get("acc_winner", "anchor")) != "anchor":                                   # (2026-10-06 N-A1) l_acc 승자 배정. 키 없으면 argv 불변
            c.opt("--rv2u_acc_winner", str(rv["acc_winner"]))
        if int(rv.get("tgt_dec_eval", 0)):                                                   # (2026-10-05 P2) CE_c 후보 정답 디코드 dropout 끔. 키 없으면 argv 불변
            c.opt("--rv2u_tgt_dec_eval", 1)
        if float(rv.get("lam_cp_max", 0)) > 0:                                               # F3 배율 상한(§7.2 폭주 방지)
            c.opt("--rv2u_lam_cp_max", float(rv["lam_cp_max"]))
        # ★2026-09-30 "ours 위에 RHP" (c) = DI + aux_nfut(RHP ③ 이웃 종점 보조 과제). spec rv2u.aux_nfut 없거나 0 이면 argv 불변
        if int(rv.get("aux_nfut", 0)):
            c.opt("--aux_nfut", 1).opt("--aux_nfut_lam", float(rv.get("aux_nfut_lam", 1.0)))
        _rt1 = str(rv.get("resume_tmpl", "") or "")         # (2026-10-03 2×2 C/D) 사이클 1 에서도 지정 V8 체크포인트의 R+변조 이어받기. 키 없으면 argv 불변
        if int(rv.get("resume", 1)) and args.cycle >= 2:
            _pr = Path(args.init_ckpt).parent / "rv2_best.pt"
            if not _pr.is_file() and not args.dry_run:
                raise SystemExit(f"[tutr_cycle] rv2u resume=1 인데 이전 사이클 rv2_best.pt 가 없다: {_pr}")
            c.opt("--rv2u_resume", _pr).opt("--rv2_warmup", int(rv.get("resume_warmup", 0)))
        elif _rt1 and args.cycle == 1:
            _pr1 = Path(_rt1.format(dataset=args.dataset))
            if not _pr1.is_file() and not args.dry_run:
                raise SystemExit(f"[tutr_cycle] rv2u.resume_tmpl 파일이 없다: {_pr1}")
            c.opt("--rv2u_resume", _pr1).opt("--rv2_warmup", int(rv.get("resume_warmup", 0)))
        else:
            c.opt("--rv2_warmup", int(rv["warmup"]))
    # ★2026-09-30 "RHP 위에 ours" — spec methods[<m>].rhp: true 일 때만. RHP 헤드 = 사이클 1 head_tmpl, 2+ 이전 사이클 rhp_head_best.pt. dt = 데이터셋 spec
    if bool(S.m["methods"][args.method].get("rhp", False)):
        rh = S.m["rhp"]
        _hd = Path(str(rh["head_tmpl"]).format(dataset=args.dataset)) if args.cycle == 1 else Path(args.init_ckpt).parent / "rhp_head_best.pt"
        if not _hd.is_file() and not args.dry_run:
            raise SystemExit(f"[tutr_cycle] RHP 헤드가 없다: {_hd}")
        c.opt("--rhp_head", _hd).opt("--rhp_dt", float(ds.d["dt"])).opt("--rhp_branch", str(rh.get("branch", "highd")))
        c.opt("--rhp_goal_weight", rh.get("goal_weight", 0.2)).opt("--rhp_freeze", int(rh.get("freeze", 0)))
        if int(rh.get("eval_aux", 0)):                                                       # (2026-10-05 P3) 자기 전개·val·워밍업 동안 RHP 헤드 eval. 키 없으면 argv 불변
            c.opt("--rhp_eval_aux", 1)
    # 2026-09-17 범용 기동 집합 손실(MSL): 후보 집합 커버리지 + 점수 순위, tail. 어휘 = 데이터셋 C2 v6. 기본 off → 기존 arm argv 불변
    if bool(S.m["methods"][args.method].get("msl", False)):
        ms = S.m["msl"]
        c.flag("--msl_enable").opt("--msl_vocab", vocabs["c2"]).opt("--msl_pool", int(ms["pool"]))
        c.opt("--msl_cov", int(bool(ms["cov"]))).opt("--msl_rank", int(bool(ms["rank"])))
        c.opt("--msl_tau_g", ms["tau_g"]).opt("--msl_tau_s", ms["tau_s"]).opt("--msl_lambda_target", ms["lambda_target"])
        c.opt("--msl_lambda_ema", ms["lambda_ema"]).opt("--msl_lambda_every", ms["lambda_every"]).opt("--msl_weight_thresh", ms["weight_thresh"])
        if str(ms.get("margin", "auto")) != "auto":
            c.opt("--msl_margin", float(ms["margin"]))
    if bool(S.m["methods"][args.method].get("c1s", False)):
        cs = S.m["c1s"]
        c.flag("--c1s_enable").opt("--c1s_dt", ds["dt"]).opt("--c1s_tau", cs["tau"])
        c.opt("--c1s_agg", cs["agg"]).opt("--c1s_pool", cs["pool"]).opt("--c1s_scope", cs["scope"])
        c.opt("--c1s_lambda_target", cs["lambda_target"])
        if cs.get("lambda_freeze", True):
            c.flag("--c1s_lambda_freeze")
    if bool(S.m["methods"][args.method].get("c1c", False)):   # Method 는 고정 필드라 원본 dict 에서
        # C1_c — score 헤드 기동 감독. 어휘는 C2 와 **같은 것**(생성·손실·선택 한 정의).
        cc = S.m["c1c"]
        c.opt("--c1c_vocab", S.vocab_path(args.dataset, f"c2_lcsim{S.c2_vocab_suffix()}"))
        c.opt("--c1c_lambda_target", cc["lambda_target"]).opt("--c1c_scope", cc["scope"])
        if cc.get("lambda_freeze", True):
            c.flag("--c1c_lambda_freeze")
    if mth.c1:
        c1 = mth["c1"]
        c.opt("--c1_vocab", vocabs["c1"]).opt("--c1_scope", c1["scope"])
        c.opt("--c1_warmup", c1["warmup_epochs"]).opt("--c1_weight_thresh", c1["weight_thresh"])
        _sc = S.c1_scorer("tutr")
        if _sc == "factored_bins":
            # schema 6: 인수분해 구간 마진. δ·경계·stop_path 는 전부 어휘 파일에서 온다.
            v6 = c1.get("v6", {})
            c.opt("--c1_version", "v6").opt("--c1_target", v6.get("target", "score_top1"))
            c.opt("--c1_lambda_target", c1["lambda_target"]).opt("--c1_lambda_ema", c1["lambda_ema"])
            c.opt("--c1_lambda_every", c1["lambda_every"])
            if v6.get("lambda_freeze", True):
                c.flag("--c1_lambda_freeze")
            if v6.get("factor_weights"):
                c.opt("--c1_factor_weights", v6["factor_weights"])
        elif _sc == "gmm_logpost":
            # schema 5: δ 는 어휘 파일에서, λ 는 gradient 노름 비 적응 (§20.2)
            c.opt("--c1_lambda_target", c1["lambda_target"]).opt("--c1_lambda_ema", c1["lambda_ema"])
            c.opt("--c1_lambda_every", c1["lambda_every"])
        else:
            # --c1_grad_scale 은 넘기지 않는다(2026-09-15): 트레이너가 읽지 않는 死flag 였다.
            c.opt("--c1_lambda", c1["lambda"]).opt("--c1_margin", c1["margin"])
    run.sh(c, cwd=FEND, env=env, tag="retrain")
    best = ckpt_dir / "best.pth"
    if not args.dry_run and not best.is_file():
        raise SystemExit(f"retrain 이 best.pth 를 만들지 않았다: {best}")

    # ── 9 EVAL (test split, with-neighbor) → cycle<N>/longtail.csv  (QCNet step9 와 같은 지표 함수·스키마) ──
    run.sh(Cmd(QPY, HERE / "tutr_eval.py").opt("--dataset", args.dataset).opt("--ckpt", best)
           .opt("--out_csv", cyc / "longtail.csv").opt("--cond", f"{args.dataset}_tutr_{args.method}_c{args.cycle}")
           .opt("--dump", cyc / "eval_per_sample.npz"), cwd=FEND, env=env, tag="eval")
    bf = {}
    if not args.dry_run and (ckpt_dir / "best_ckpt.txt").is_file():
        ln = (ckpt_dir / "best_ckpt.txt").read_text().splitlines()
        bf = {"val": ln[1].split("=")[-1] if len(ln) > 1 else None, "epoch": ln[2].split("=")[-1] if len(ln) > 2 else None}
    if args.dry_run:
        print("[dry_run] 조립 완료 — 파일을 쓰지 않음"); return
    manifest.attach_c1_selfcheck(ckpt_dir)          # C1 재가중 실측 기록(방안 3 검증)
    manifest.finish(cyc / "manifest.json", best_ckpt=best, **bf)
    print(f"[done] {args.dataset}/tutr/{args.method} cycle {args.cycle} → {best}  (manifest: {cyc / 'manifest.json'})")


if __name__ == "__main__":
    main()
