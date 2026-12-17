"""(2026-12-04 s300, QCNet) 명령 생성·학습 폴더 준비·라운드 best·기록 — 단일 출처. 기존 파일은 읽기만 한다(import: qv_const_lib·fend_qc_lib·qcnet_van13_launch.parse).
SPEC: /media/user/서도현7/TB_SCI/s300/SPEC.md
  gal       : 기준 = 기존 p50 GALTraj 사이클 k 실행 argv(gal_qc_meta.json). 바뀌는 것 = 시작(θ0/직전 사이클 best)·epoch(33·33·34)·데이터·출력 + `--vc_o13 1`(best = 평가기 식, epoch 0 val 기록).
  ours_ex   : 기준 = 10-22 @van 전문가(runs/van13/<ds>_EX/logs/launch.sh). 바뀌는 것 = θ0·epoch·데이터(init + 라운드 1..r 누적 생성분)·출력
              + 학습기 = 래퍼 qcnet_s300_trainer.py · `--vc_save_all 0`(병합 저장은 best·last 만) · `--s3_lora_states 1`(매 epoch LoRA 상태) · `--vc_reuse_only 0`(새 학습 폴더 처리)
              + r ≥ 2: `--s3_lora_init`(직전 라운드 best 의 LoRA A·B)·`--s3_lora_check`(직전 라운드 best 병합 저장).
  ours_base : 기준 = 10-22 @van 기본 판(runs/van13/<ds>_B1/logs/launch.sh). 바뀌는 것 = θ0·출력 + 래퍼·`--vc_save_all 0`·`--s3_lora_states 1`. epoch 100 그대로.
  fend      : 기준 = 기존 p50 FEND 사이클 k launch.sh. 바뀌는 것 = 시작·epoch·출력·warm-up(= 사이클 1 epoch 수) + 학습기 = 래퍼 train_qcnet_fend_s300.py(best = 평가기 식).
사용: python s300_qc_lib.py <명령> ...   (아래 __main__)
"""
import glob
import hashlib
import json
import os
import re
import shlex
import shutil
import sys
import time
from pathlib import Path

S3 = Path("/media/user/서도현7/TB_SCI/s300"); HERE = S3 / "qcnet"
RQ = Path("/media/user/서도현7/QCNet_ours_v7"); FG = RQ / "FEND_GALTraj"; EXP = FG / "experiments"
sys.path.insert(0, str(RQ / "run")); sys.path.insert(0, str(RQ / "run/van13"))
import qv_const_lib as QL                                                                          # noqa: E402
import qcnet_van13_launch as VL                                                                    # noqa: E402  (parse 만 사용)

TRAINER_S3 = str(HERE / "qcnet_s300_trainer.py"); FEND_S3 = str(HERE / "train_qcnet_fend_s300.py")
EPOCHS = (33, 33, 34)
ARM_SUFFIX = {"gal": "_s300gal", "ours_ex": "_s300ex"}
GEN_FORBID = ("--within_guidance", "--alloc_json", "--within_vocab", "--membership_scope", "--stitch", "--within_margin", "--anchor_pull", "--tail_only")
GEN_EXPECT = {"--num_samples": "6", "--lambda_tail": "0.25", "--lambda_rel": "0.6", "--lambda_head": "1.0", "--guidance_steps": "18", "--num_steps": "50"}
J = lambda p: json.load(open(p))


def theta0(ds):
    p = S3 / f"runs/qcnet/{ds}/vanilla/lightning_logs/version_0/checkpoints/best_0-199.ckpt"
    assert p.is_file(), f"θ0 없음: {p}"
    return str(p)


def run_dir(ds, method, smoke=""):
    return S3 / f"runs/qcnet/{ds}/{method}{smoke}"


def arm_name(ds, method, smoke=""):
    return f"{ds}_qcnet_galtraj{ARM_SUFFIX[method]}{smoke.replace('_', '')}"


def pairs_of(args):
    out, j = [], 0
    while j < len(args):
        k = args[j]; assert k.startswith("--"), (j, k)
        if j + 1 < len(args) and not args[j + 1].startswith("--"):
            out.append([k, args[j + 1]]); j += 2
        else:
            out.append([k, None]); j += 1
    return out


def flat(pairs):
    return [y for k, v in pairs for y in ([k] if v is None else [k, v])]


def diff(ref_pairs, new_pairs, **extra):
    rd, nd = dict((k, v) for k, v in ref_pairs), dict((k, v) for k, v in new_pairs)
    return {"changed": {k: [rd[k], nd[k]] for k in rd if k in nd and rd[k] != nd[k]}, "added": {k: nd[k] for k in nd if k not in rd},
            "removed": {k: rd[k] for k in rd if k not in nd}, **extra}


def check_diff(d, allow_changed, allow_added, allow_removed=()):
    bad = sorted(set(d["changed"]) - set(allow_changed)) + sorted(set(d["added"]) - set(allow_added)) + sorted(set(d["removed"]) - set(allow_removed))
    assert not bad, ("허용 밖 argv 차이", bad)


def setp(pairs, k, v):
    hit = [p for p in pairs if p[0] == k]; assert len(hit) == 1, (k, len(hit)); hit[0][1] = None if v is None else str(v)


def quote_cmd(head, args):
    """head = ['cd', dir, '&&', 'PYTHONPATH=...', python, (steplog), script] (van13 launch 와 같은 꼴)."""
    out = []
    for x in head + args:
        if x in ("cd", "&&"): out.append(x)
        elif re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", x): out.append(x.split("=", 1)[0] + "=" + shlex.quote(x.split("=", 1)[1]))
        else: out.append(shlex.quote(x))
    return " ".join(out)


# ── 학습 폴더(init + 누적 생성분) — run/gal_qc_train.py 와 같은 배치 ─────────────────────────────
def stage(ds, arm, k):
    base = QL.new_args(ds, "/x"); d0 = dict((a, b) for a, b in pairs_of(base))
    init_raw = Path(d0["--train_raw_dir"]); vroot = Path(d0["--root"])
    root = EXP / arm / "outputs" / f"E_gal_v{k}" / "train_raw"; raw = root / "raw"
    assert not root.exists(), f"이미 있음(덮어쓰기 금지): {root}"
    raw.mkdir(parents=True)
    n_link = n_copy = 0
    for f in sorted(init_raw.glob("*.csv")):
        try: os.link(f, raw / f.name); n_link += 1
        except OSError: shutil.copy2(f, raw / f.name); n_copy += 1
    n_aug = {}
    for j in range(1, k + 1):
        src = EXP / arm / "outputs" / f"E_gal_v{j}_velAH2" / "aug_av2"; assert src.is_dir(), src
        fs = sorted(src.glob("scenario_*.csv")); n_aug[j] = len(fs)
        for f in fs:
            dst = raw / f"{f.stem}__E_gal_v{j}.csv"; assert not dst.exists(), dst; shutil.copy2(f, dst)
    links = {}
    for sp in ("val", "test"):                                                                     # 처리 캐시 링크(읽기만; test 는 데이터모듈이 폴더를 요구해서 둘 뿐 평가하지 않는다)
        if (vroot / sp).is_dir(): os.symlink(vroot / sp, root / sp); links[sp] = str(vroot / sp)
    n_init = len(list(init_raw.glob("*.csv"))); n_raw = len(list(raw.glob("*.csv")))
    assert n_raw == n_init + sum(n_aug.values()), (n_raw, n_init, n_aug)
    return {"train_root": str(root), "train_raw": str(raw), "init_raw": str(init_raw), "init_files": n_init, "init_hardlink": n_link, "init_copy": n_copy,
            "aug_files_by_round": n_aug, "train_raw_files": n_raw, "val_test_links": links}


def _write(out, cmd, df, meta):
    out = Path(out); (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs/launch.sh").write_text(cmd + "\n"); (out / "logs/argv_diff.json").write_text(json.dumps(df, ensure_ascii=False, indent=1))
    (out / "s300_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return str(out / "logs/launch.sh")


def prep_gal(ds, k, init, out, ep, smoke="", dry=False):
    arm = arm_name(ds, "gal", smoke)
    ref_meta = EXP / f"{ds}_qcnet_galtraj_galqcT_p50_c{k}_s2024/gal_qc_meta.json"; ref = pairs_of(J(ref_meta)["argv"])
    p = [list(x) for x in ref]
    st = {"train_root": "<dry>", "train_raw": "<dry>/raw"} if dry else stage(ds, arm, k)
    for key, v in (("--root", st["train_root"]), ("--train_raw_dir", st["train_raw"]), ("--default_root_dir", out), ("--max_epochs", ep), ("--T_max", ep), ("--init_ckpt", init)):
        setp(p, key, v)
    p += [["--vc_o13", "1"]]
    df = diff(ref, p, ref_argv=str(ref_meta), note="기준 = 기존 p50 GALTraj 사이클 %d 실행 argv. --vc_o13 1 = best 기준을 평가기 식(dyn)으로 + epoch 0 val 기록(SPEC 0절)" % k)
    check_diff(df, ("--root", "--train_raw_dir", "--default_root_dir", "--max_epochs", "--T_max", "--init_ckpt"), ("--vc_o13",))
    cmd = QL.cmd(QL.WRAPPER, flat(p), wrap_steplog=True)
    if dry: return cmd, df
    return _write(out, cmd, df, {"ds": ds, "method": "gal", "cycle": k, "init_ckpt": init, "epochs": ep, **st, "argv": flat(p)})


def _van13(ds, arm):
    f = RQ / f"runs/van13/{ds}_{arm}/logs/launch.sh"; txt = f.read_text(); head, pairs = VL.parse(txt)
    return f, hashlib.sha256(txt.encode()).hexdigest(), head, pairs


def prep_ex(ds, k, out, ep, lora_init="", lora_check="", smoke="", dry=False):
    arm = arm_name(ds, "ours_ex", smoke)
    f, sha, head, ref = _van13(ds, "EX"); p = [list(x) for x in ref]
    st = {"train_root": "<dry>", "train_raw": "<dry>/raw"} if dry else stage(ds, arm, k)
    for key, v in (("--root", st["train_root"]), ("--train_raw_dir", st["train_raw"]), ("--default_root_dir", out), ("--max_epochs", ep), ("--T_max", ep),
                   ("--init_ckpt", theta0(ds)), ("--vc_save_all", "0")):
        setp(p, key, v)
    add = [["--vc_reuse_only", "0"], ["--s3_lora_states", "1"]]
    if k >= 2:
        assert lora_init and lora_check, "라운드 ≥ 2 는 직전 라운드 best 의 LoRA 상태·병합 저장 필요"
        # 12-04 사용자 승인 (A): 병합 가중치 대조 허용 1e-6 → 1e-5 (r≥2 실측 1.9e-6~2.1e-6 = float32 반올림 수준, 백본 Δ 0)
        add += [["--s3_lora_init", lora_init], ["--s3_lora_check", lora_check], ["--s3_lora_check_tol", "1e-5"]]
    else:
        assert not lora_init and not lora_check
    p += add
    assert head[-1].endswith("qcnet_vanilla_const_trainer.py"); head2 = head[:-1] + [TRAINER_S3]
    df = diff(ref, p, ref_launch=str(f), ref_launch_sha256=sha, trainer=[head[-1], TRAINER_S3],
              note="기준 = 10-22 @van 전문가. 래퍼는 원 학습기를 무수정 import. --vc_save_all 0 = 병합 저장을 best·last 로 줄임(매 epoch LoRA 상태는 lora_states/)")
    check_diff(df, ("--root", "--train_raw_dir", "--default_root_dir", "--max_epochs", "--T_max", "--init_ckpt", "--vc_save_all"),
               ("--vc_reuse_only", "--s3_lora_states", "--s3_lora_init", "--s3_lora_check", "--s3_lora_check_tol"))
    cmd = quote_cmd(head2, flat(p))
    if dry: return cmd, df
    return _write(out, cmd, df, {"ds": ds, "method": "ours_ex", "round": k, "theta0": theta0(ds), "epochs": ep, "lora_init": lora_init, "lora_check": lora_check, **st, "argv": flat(p)})


def prep_base(ds, out, ep=100, dry=False):
    f, sha, head, ref = _van13(ds, "B1"); p = [list(x) for x in ref]
    for key, v in (("--default_root_dir", out), ("--init_ckpt", theta0(ds)), ("--vc_save_all", "0"), ("--max_epochs", ep), ("--T_max", ep)):
        setp(p, key, v)
    p += [["--s3_lora_states", "1"]]
    head2 = head[:-1] + [TRAINER_S3]
    df = diff(ref, p, ref_launch=str(f), ref_launch_sha256=sha, trainer=[head[-1], TRAINER_S3], note="기준 = 10-22 @van 기본 판. epoch 100 그대로(스모크만 줄임)")
    check_diff(df, ("--default_root_dir", "--init_ckpt", "--vc_save_all") + (("--max_epochs", "--T_max") if int(ep) != 100 else ()), ("--s3_lora_states",))
    cmd = quote_cmd(head2, flat(p))
    if dry: return cmd, df
    d0 = dict((a, b) for a, b in p)
    return _write(out, cmd, df, {"ds": ds, "method": "ours_base", "theta0": theta0(ds), "epochs": int(ep), "train_raw": d0["--train_raw_dir"],
                                 "init_files": len(list(Path(d0["--train_raw_dir"]).glob("*.csv"))), "argv": flat(p)})


def prep_fend(ds, k, init, out, ep, warm, lam, labels, dry=False):
    ref_f = EXP / f"{ds}_qcnet_fend_fqcT_p50/c{k}/logs/launch.sh"; t = shlex.split(ref_f.read_text())
    i = next(n for n, x in enumerate(t) if x.endswith("train_qcnet_fend_T.py")); head, ref = t[:i + 1], pairs_of(t[i + 1:])
    p = [list(x) for x in ref]
    for key, v in (("--default_root_dir", out), ("--max_epochs", ep), ("--T_max", ep), ("--init_ckpt", init), ("--fend_labels", labels), ("--fend_warmup", warm), ("--fend_lam_values", lam)):
        setp(p, key, v)
    df = diff(ref, p, ref_launch=str(ref_f), trainer=[head[-1], FEND_S3], note="기준 = 기존 p50 FEND 사이클 %d. 래퍼는 원 FEND 학습기를 무수정 실행 + best 기준 평가기 식(vc_o13)" % k)
    check_diff(df, ("--default_root_dir", "--max_epochs", "--T_max", "--init_ckpt", "--fend_labels", "--fend_warmup"), ())
    cmd = " ".join(shlex.quote(x) for x in head[:-1] + [FEND_S3] + flat(p))
    if dry: return cmd, df
    return _write(out, cmd, df, {"ds": ds, "method": "fend", "cycle": k, "init_ckpt": init, "epochs": int(ep), "warmup": int(warm), "lam": float(lam), "labels": labels, "argv": flat(p)})


# ── 라운드(사이클) best: val.jsonl 전체(epoch 0 포함) 최소 val_minADE5, 동률이면 이른 epoch ────────────
def round_best(run, init_merged, kind="lora"):
    run = Path(run); vl = [json.loads(l) for l in open(run / "val.jsonl") if l.strip()]
    eps = [r["epoch"] for r in vl]; assert eps == list(range(len(eps))) and len(eps) >= 2, ("val.jsonl epoch 열이 0..E 가 아님", eps[:5], len(eps))
    key = lambda r: (r["val_minADE5"], r["epoch"])
    b0 = min(vl, key=key); b1 = min(vl[1:], key=key)
    ln = (run / "best_ckpt.txt").read_text().splitlines(); lck = Path(ln[0].strip()); assert lck.is_file(), lck
    m = re.search(r"best-epoch(\d+)-val_minADE5", lck.name); assert m, lck.name
    assert int(m.group(1)) + 1 == b1["epoch"], ("Lightning best epoch ≠ val.jsonl epoch≥1 최소", lck.name, b1["epoch"])
    assert abs(float(ln[1].split("=")[1]) - b1["val_minADE5"]) < 5e-6, (ln[1], b1["val_minADE5"])
    out = {"rule": "val.jsonl 전체(epoch 0 = 학습 전 포함) 최소 val_minADE5(평가기 식·dyn), 동률 이른 epoch (SPEC 0절)", "n_epochs": len(eps) - 1,
           "epoch0": {k: vl[0][k] for k in ("val_minADE5", "val_top1at5", "n_dyn")},
           "best": {k: b0[k] for k in ("epoch", "val_minADE5", "val_top1at5", "val_minFDE5", "val_ADE1", "n_dyn")},
           "best_excl0": {k: b1[k] for k in ("epoch", "val_minADE5", "val_top1at5", "val_minFDE5", "val_ADE1", "n_dyn")},
           "init_merged_ckpt": str(init_merged), "lightning_best_ckpt": str(lck)}
    if kind == "fend":
        cl = lck.with_name("best_clean.ckpt"); assert cl.is_file(), cl; out["lightning_best_clean"] = str(cl)
    out["best_merged_ckpt"] = str(init_merged) if b0["epoch"] == 0 else str(lck)                    # 다음 라운드 채굴·시작(FEND 는 fend 상태 포함 원본)
    out["best_eval_ckpt"] = out["best_merged_ckpt"] if (kind != "fend" or b0["epoch"] == 0) else out["lightning_best_clean"]
    if kind == "lora":
        ls = run / "lora_states" / f"ep{b0['epoch']:03d}.pt"; assert ls.is_file(), ls; out["best_lora_state"] = str(ls)
        n = len(list((run / "lora_states").glob("ep*.pt"))); assert n == len(eps), ("LoRA 상태 파일 수", n, len(eps)); out["n_lora_states"] = n
    (run / "round_best.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def eval_ckpt_of(init_eval, rb):
    """FEND 용: epoch 0 best 면 평가용 체크포인트 = 이 사이클 시작의 평가용 체크포인트."""
    return init_eval if rb["best"]["epoch"] == 0 else rb["best_eval_ckpt"]


# ── 채굴·생성 기록 + 관문(Remain 에서만 · membership/RSS 없음 · 장면당 6개) ─────────────────────────
def record_round(ds, method, k, smoke=""):
    import pandas as pd
    sys.path.insert(0, str(FG))
    os.environ["FEND_SPEC_OVERRIDES"] = str(HERE / f"spec/overrides{ARM_SUFFIX[method]}{smoke.replace('_', '')}.yaml")
    from predictor.percycle.spec import load_spec
    S = load_spec(); d = S.dataset(ds)
    arm = EXP / arm_name(ds, method, smoke); O = arm / "outputs" / f"E_gal_v{k}"; RD = run_dir(ds, method, smoke)
    top = pd.read_csv(O / "top.csv"); ids = [Path(str(s)).name for s in top["scenario_idx"].astype(str)]
    names = lambda p: {f.stem for f in Path(p).glob("*.csv")}
    remain = names(d.remain_av2); init = names(d.init_av2); val = names(d.splits_root / "val" / "AV2"); test = names(d.splits_root / "test" / "AV2")
    log = (RD / f"logs/c{k}.aug.log").read_text(errors="replace")
    cmds = {m.group(1): m.group(2).strip() for m in re.finditer(r"^\$ \[(step1|step3|step4|step5)\] (.*)$", log, re.M)}
    s1 = shlex.split(cmds["step1"]); raw_dir = s1[s1.index("--raw_dir") + 1]; ck = s1[s1.index("--ckpt") + 1]
    gj = O / "aug_av2/_gen_cmd.json"
    if gj.is_file(): gen = J(gj)["argv"]
    else:
        m = re.search(r"^\$ \[gen[^\]]*\] (.*?)\s+\(cwd=", log, re.M); assert m, "생성 명령을 로그에서 못 찾음"; gen = shlex.split(m.group(1))
    gd = dict((a, b) for a, b in pairs_of(gen[2:]))
    n_top = len(glob.glob(str(O / "top_scenarios/scenario_*.csv")))
    kept = sorted(Path(f).stem for f in glob.glob(str(O / "aug_av2/scenario_*.csv")))
    ah2 = sorted(Path(f).stem for f in glob.glob(str(arm / "outputs" / f"E_gal_v{k}_velAH2/aug_av2/scenario_*.csv")))
    src_of = lambda s: re.sub(r"_aug[0-9]+$", "", s)
    per_scene = {}
    for s in ah2: per_scene[src_of(s)] = per_scene.get(src_of(s), 0) + 1
    m_gen = re.search(r"\[done\] augmented (\d+) CSV", log)
    prev = []
    for j in range(1, k):
        pj = RD / f"r{j}/round_data.json"
        if pj.is_file(): prev.append(set(J(pj)["tail_scenes"]))
    rec = {"ds": ds, "method": method, "round": k, "mining": {"cmd_step1": cmds["step1"], "cmd_step3": cmds.get("step3"), "cmd_step4": cmds.get("step4"), "ckpt": ck, "raw_dir": raw_dir,
                                                               "remain_av2(spec)": str(d.remain_av2), "n_remain_files": len(remain), "top_ratio": S.m["mining"]["top_ratio"], "top_csv": str(O / "top.csv")},
           "tail_scenes": ids, "n_tail_scenes": len(ids), "n_top_scenarios_copied": n_top,
           "overlap_with_prev_rounds": {f"r{j + 1}": len(set(ids) & p) for j, p in enumerate(prev)},
           "gen": {"argv": gen, "script": Path(gen[1]).name, "n_generated": int(m_gen.group(1)) if m_gen else None, "n_after_quality_filter": len(kept), "n_velAH2": len(ah2),
                   "n_source_scenes_with_aug": len(per_scene), "per_scene_max": max(per_scene.values(), default=0), "per_scene_min": min(per_scene.values(), default=0)},
           "velfix": {"A": J(arm / "outputs" / f"E_gal_v{k}_velA/velfix_A.json"), "AH2": J(arm / "outputs" / f"E_gal_v{k}_velAH2/velfix_AH2.json")}}
    chk = {"mining_raw_dir_is_remain": Path(raw_dir).resolve() == Path(d.remain_av2).resolve(), "tail_all_in_remain": set(ids) <= remain,
           "tail_not_in_init_val_test": not (set(ids) & (init | val | test)), "top_copied_eq_tail": n_top == len(ids),
           "gen_script_galtraj": Path(gen[1]).name == "generate_aug_csv_260122.py", "gen_no_membership_rss_vocab": not [x for x in gen if x in GEN_FORBID],
           "gen_forbidden_found": [x for x in gen if x in GEN_FORBID], "gen_gradient_guidance": "--use_gradient_guidance" in gen and "--tail_guided" in gen,
           "gen_values": {q: gd.get(q) for q in GEN_EXPECT}, "gen_values_ok": all(float(gd.get(q, "nan")) == float(v) for q, v in GEN_EXPECT.items()),
           "per_scene_le_6": max(per_scene.values(), default=0) <= 6, "aug_sources_in_tail": set(per_scene) <= set(ids), "velAH2_eq_kept": ah2 == kept and len(ah2) > 0}
    rec["checks"] = chk; rec["pass"] = all(v for q, v in chk.items() if isinstance(v, bool)); rec["at"] = time.strftime("%F %T")
    (RD / f"r{k}").mkdir(parents=True, exist_ok=True); (RD / f"r{k}/round_data.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    return rec


if __name__ == "__main__":
    c = sys.argv[1]; a = sys.argv[2:]
    if c == "theta0": print(theta0(a[0]))
    elif c == "arm": print(arm_name(a[0], a[1], a[2] if len(a) > 2 else ""))
    elif c == "gal": print(prep_gal(a[0], int(a[1]), a[2], a[3], int(a[4]), a[5] if len(a) > 5 else ""))
    elif c == "ex": print(prep_ex(a[0], int(a[1]), a[2], int(a[3]), a[4], a[5], a[6] if len(a) > 6 else ""))
    elif c == "base": print(prep_base(a[0], a[1], int(a[2]) if len(a) > 2 else 100))
    elif c == "fend": print(prep_fend(a[0], int(a[1]), a[2], a[3], a[4], a[5], a[6], a[7]))
    elif c == "best":
        r = round_best(a[0], a[1], a[2] if len(a) > 2 else "lora"); print(json.dumps({"best": r["best"], "best_excl0": r["best_excl0"]}, ensure_ascii=False))
    elif c == "record":
        r = record_round(a[0], a[1], int(a[2]), a[3] if len(a) > 3 else ""); print(json.dumps({"pass": r["pass"], "n_tail": r["n_tail_scenes"], "gen": {k: v for k, v in r["gen"].items() if k != "argv"}, "overlap": r["overlap_with_prev_rounds"], "checks": r["checks"]}, ensure_ascii=False))
        sys.exit(0 if r["pass"] else 1)
    elif c == "dry":                                                                              # 드라이런: 네 방법 명령·argv 차이(파일 안 씀)
        ds = a[0]; t0 = theta0(ds); out = {}
        for k in (1, 2, 3):
            out[f"gal_c{k}"] = prep_gal(ds, k, t0, "<out>", EPOCHS[k - 1], dry=True)[1]
            out[f"ex_r{k}"] = prep_ex(ds, k, "<out>", EPOCHS[k - 1], *(("<lora>", "<ckpt>") if k >= 2 else ("", "")), dry=True)[1]
            out[f"fend_c{k}"] = prep_fend(ds, k, t0, "<out>", EPOCHS[k - 1], EPOCHS[0] if k == 1 else 0, 0.2 if k == 3 else 1.0, "<labels>", dry=True)[1]
        out["base"] = prep_base(ds, "<out>", dry=True)[1]
        print(json.dumps(out, ensure_ascii=False, indent=1))
    elif c == "evalplan": pass
    else: raise SystemExit(c)


# ── val 평가 계획(평가기 식) — s300_qc_eval.sh 가 읽는다. test 경로는 여기 없다 ─────────────────────
def eval_plan(ds, smoke=""):
    R = lambda m: run_dir(ds, m, smoke); roles = {}; t0 = theta0(ds)
    roles["theta0"] = {"ckpt": t0, "dump": True, "dir": str(S3 / f"runs/qcnet/{ds}/theta0_eval{smoke}")}
    b = R("ours_base") / "run/round_best.json"
    if b.is_file():
        rb = J(b); roles["base_best"] = {"ckpt": rb["best_merged_ckpt"], "dump": True, "dir": str(R("ours_base")), "run": str(R("ours_base") / "run"), "epoch": rb["best"]["epoch"]}
        roles["base_best_excl0"] = {"ckpt": rb["lightning_best_ckpt"], "dump": True, "dir": str(R("ours_base")), "run": str(R("ours_base") / "run"), "epoch": rb["best_excl0"]["epoch"]}
    if (R("ours_ex") / "final.json").is_file():
        for k in (1, 2, 3):
            rb = J(R("ours_ex") / f"r{k}/train/round_best.json"); run = str(R("ours_ex") / f"r{k}/train")
            roles[f"ex_r{k}_best"] = {"ckpt": rb["best_merged_ckpt"], "dump": k == 3, "dir": str(R("ours_ex")), "run": run, "epoch": rb["best"]["epoch"]}
            roles[f"ex_r{k}_best_excl0"] = {"ckpt": rb["lightning_best_ckpt"], "dump": k == 3, "dir": str(R("ours_ex")), "run": run, "epoch": rb["best_excl0"]["epoch"]}
    for m in ("fend", "gal"):
        f = R(m) / "final.json"
        if not f.is_file(): continue
        fj = J(f); ch = fj["chosen_cycle"]; sub = (lambda c: f"{c}" if m == "fend" else f"r{c[1:]}/train")
        roles[f"{m}_final"] = {"ckpt": fj["eval_ckpt"], "dump": True, "dir": str(R(m)), "run": str(R(m) / sub(ch)), "epoch": fj["per_cycle"][ch]["best"]["epoch"], "cycle": ch}
        x = fj["참고_epoch0_제외(옛 규칙: epoch≥1 만)"]
        roles[f"{m}_final_excl0"] = {"ckpt": x["eval_ckpt"], "dump": True, "dir": str(R(m)), "run": str(R(m) / sub(x["chosen_cycle"])), "epoch": fj["per_cycle"][x["chosen_cycle"]]["best_excl0"]["epoch"], "cycle": x["chosen_cycle"]}
    uniq = {}
    for r, v in roles.items():                                                                     # 같은 체크포인트는 한 번만 평가(첫 역할 이름으로)
        key = str(Path(v["ckpt"]).resolve())
        if key not in uniq: uniq[key] = {"name": r, "ckpt": v["ckpt"], "dir": v["dir"], "dump": v["dump"]}
        else: uniq[key]["dump"] = uniq[key]["dump"] or v["dump"]
        v["eval_name"] = uniq[key]["name"]; v["eval_dir"] = uniq[key]["dir"]
    plan = {"ds": ds, "smoke": smoke, "split": "val", "roles": roles, "evals": list(uniq.values()), "at": time.strftime("%F %T")}
    out = S3 / f"runs/qcnet/{ds}/eval_plan{smoke}.json"; out.write_text(json.dumps(plan, ensure_ascii=False, indent=1))
    return plan, out


if __name__ == "__main__" and sys.argv[1] == "evalplan":
    plan, out = eval_plan(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
    for e in plan["evals"]: print(e["name"], e["ckpt"], e["dir"], int(e["dump"]))
