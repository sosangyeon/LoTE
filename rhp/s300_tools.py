"""(2026-12-04 s300, RHP) 체인 보조 도구 — SPEC.md 0·3·6절. GPU 안 씀(scene 만 CPU 로 표본화).
  theta0   <ds> <vanilla_run> <view>           θ0 보기 폴더(ckpt/best_* → vanilla best200_*, v7.json) + sha 기록. status.txt 의 "rhp <ds> rc=0" 확인
  view     <ds> <ckpt_dir> <view>              FEND·GAL 최종 체크포인트 보기 폴더(평가기 rhp_van_run 경로용)
  fendlabel <ds> <labels.pt>                   기존 FEND 라벨(runs/fendrhp_p50)이 지금 init.pkl 과 같은 행 수·같은 데이터 경로인지
  scene    <ds> <k> <aug_outputs> <sample_pkl> <data_dir>   전문가 라운드 k 장면 pkl = init + 라운드 1..k 누적 생성분(cumulative_aug/E_gal_v1..k)
  select   <method_dir> <c1,c2,c3>             FEND·GAL 최종 = 사이클별 best 중 best_key 최소(동률 → 이른 사이클)
  valcheck <eval.json> <best.json> <out.json>  학습 중 val(best.json) = 평가기 val λ0 행(같은 표본 수·minADE@5)
  minecheck <ds> <aug_outputs> <k> <out.json>  채굴이 Remain 에서만·생성 명령에 membership/RSS 없음·장면당 6개
  argvdiff <kind> <ref> <new> <out.json>       기준 실행 대비 바뀐 인자
"""
import sys, os, json, glob, hashlib, pickle, time
from pathlib import Path
ROOT = Path("/media/user/서도현7"); RQ = ROOT / "RHP_ours_v7"; S = ROOT / "TB_SCI/s300"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def theta0(ds, van, view):
    van, view = Path(van), Path(view)
    st = (S / "logs/status.txt").read_text()
    assert f"rhp {ds} rc=0" in st, f"vanilla 300 미완료: logs/status.txt 에 'rhp {ds} rc=0' 없음"
    b = json.loads((van / "ckpt/best200.json").read_text()); assert 1 <= int(b["epoch"]) <= 200, b
    (view / "ckpt").mkdir(parents=True, exist_ok=True); rec = {"ds": ds, "vanilla_run": str(van), "best200": b, "files": {}}
    for s in ("g", "f", "gda"):
        src = van / f"ckpt/best200_{s}.tar"; assert src.is_file(), src
        L = view / f"ckpt/best_{s}.tar"
        if not L.exists(): L.symlink_to(src)
        assert L.resolve() == src.resolve(), (L, L.resolve())
        rec["files"][s] = {"path": str(src), "sha256": sha(src), "bytes": src.stat().st_size}
    vj = view / "v7.json"
    if not vj.exists():
        vj.write_text(json.dumps({"ds": ds, "v7_van": 1, "arm": "Van", "init_dir": str(van / "ckpt"), "note": "s300 θ0 보기 폴더(학습 아님): ckpt/best_* → vanilla 300 의 best200_* (0~199 구간 best, val minADE@6)"}, ensure_ascii=False, indent=1))
    old = view / "theta0.json"
    if old.exists(): assert json.loads(old.read_text())["files"] == rec["files"], "θ0 파일이 바뀜"
    old.write_text(json.dumps(rec, ensure_ascii=False, indent=1)); print(json.dumps(rec, ensure_ascii=False))


def view(ds, ckdir, vw):
    ckdir, vw = Path(ckdir), Path(vw); (vw / "ckpt").mkdir(parents=True, exist_ok=True)
    for s in ("g", "f", "gda"):
        src = ckdir / f"best_{s}.tar"; assert src.is_file(), src
        L = vw / f"ckpt/best_{s}.tar"
        if not L.exists(): L.symlink_to(src)
        assert L.resolve() == src.resolve(), (L, L.resolve())
    (vw / "v7.json").write_text(json.dumps({"ds": ds, "v7_van": 1, "arm": "Van", "init_dir": str(ckdir), "note": "s300 최종 체크포인트 보기 폴더(학습 아님)"}, ensure_ascii=False, indent=1))
    print(f"[view] {vw} → {ckdir}")


def fendlabel(ds, lab):
    import torch
    t = torch.load(lab, map_location="cpu", weights_only=False); n = len(pickle.load(open(RQ / f"data_p50/{ds}/init.pkl", "rb"))["keys"])
    r = {"labels": lab, "sha256": sha(lab), "n": int(t["n"]), "n_init": n, "ks": list(t["ks"]), "data": t["data"], "seed": t["seed"], "ae_epochs": t["ae_epochs"],
         "src": str(RQ / f"runs/fendrhp_p50/{ds}/labels.pt"), "src_sha256": sha(RQ / f"runs/fendrhp_p50/{ds}/labels.pt")}
    r["pass"] = r["n"] == n and Path(t["data"]).resolve() == (RQ / f"data_p50/{ds}/init.pkl").resolve() and r["sha256"] == r["src_sha256"] and r["ks"] == [20, 50, 100]
    Path(lab).with_suffix(".json").write_text(json.dumps(r, ensure_ascii=False, indent=1)); print(json.dumps(r, ensure_ascii=False)); sys.exit(0 if r["pass"] else 1)


def scene(ds, k, aug_out, sample_pkl, data_dir):
    k = int(k); aug_out, data_dir = Path(aug_out), Path(data_dir); sys.path.insert(0, str(RQ / "run"))
    assert os.environ.get("RHP_DATA") == "data_p50", "RHP_DATA=data_p50 로 실행"
    import numpy as np
    import port_scene_data as PSD                                                                   # 무수정 — files_of 이름만 바꿔 끼움(init 뒤 라운드 1..k 순서, 라운드 안은 이름순)
    import rhp_data as RD
    init = sorted(glob.glob(f"{RD.DS_CFG[ds]['root']}/init/AV2/*.csv")); per = []
    for j in range(1, k + 1):
        fs = sorted(glob.glob(str(aug_out / f"cumulative_aug/E_gal_v{j}/scenario_*.csv"))); assert fs, f"라운드 {j} 누적 생성분 없음"; per.append(fs)
    files = init + [f for fs in per for f in fs]
    PSD.files_of = lambda d, sp: files if sp == "train" else (_ for _ in ()).throw(AssertionError(sp))
    B = PSD.build(ds, "train")
    ego_keys = [tuple(x) for x, r in zip(B["keys"], B["role"]) if r == 1]
    SP = pickle.load(open(sample_pkl, "rb")); sk = [tuple(x) for x in SP["keys"]]; n_init = int(sum(v == 0 for v in SP["ver"]))
    P0 = pickle.load(open(RQ / f"data_p50/{ds}/scene_train.pkl", "rb")); k0 = [tuple(x) for x, r in zip(P0["keys"], P0["role"]) if r == 1]
    I0 = [tuple(x) for x in pickle.load(open(RQ / f"data_p50/{ds}/init.pkl", "rb"))["keys"]]
    n0 = len(P0["keys"])
    R = {"ds": ds, "round": k, "files_init": len(init), "files_aug_per_round": [len(x) for x in per], "n_ego": len(ego_keys), "n_scene": int(B["scene"].max()) + 1, "n_rows": len(B["keys"]),
         "n_init_ego": n_init, "n_aug_ego_cumulative": len(ego_keys) - n_init, "aug_ego_per_round": [int(sum(v == j for v in SP["ver"])) for j in range(1, k + 1)],
         "checks": {"ego_keys_equal_sample_pkl": ego_keys == sk, "init_ego_equal_init_pkl": ego_keys[:n_init] == I0 and n_init == len(I0), "init_ego_equal_data_p50_scene": ego_keys[:len(k0)] == k0 and len(k0) == n_init,
                    "init_rows_prefix_equal_data_p50_scene": [tuple(x) for x in B["keys"][:n0]] == [tuple(x) for x in P0["keys"]] and bool(np.array_equal(B["D"][:n0], P0["D"], equal_nan=True)) and bool(np.array_equal(B["role"][:n0], P0["role"]))},
         "sample_pkl": str(sample_pkl), "aug_pool": [str(aug_out / f"cumulative_aug/E_gal_v{j}") for j in range(1, k + 1)], "stats": {kk: v for kk, v in B["stats"].items() if kk != "dims_missing"}}
    R["pass"] = all(R["checks"].values())
    d = data_dir / ds; d.mkdir(parents=True, exist_ok=True)
    if R["pass"]:
        pickle.dump(B, open(d / "scene_train.pkl", "wb"), protocol=4)
        for nm in ("goals", "scene_val.pkl", "scene_val_items.pkl", "val.pkl", "init.pkl"):      # test 는 연결하지 않음(이 폴더로는 test 를 읽을 수 없음)
            L = d / nm
            if not L.exists(): L.symlink_to(RQ / f"data_p50/{ds}/{nm}")
    (d / "scene_train.json").write_text(json.dumps(R, ensure_ascii=False, indent=1)); print(json.dumps({kk: v for kk, v in R.items() if kk != "stats"}, ensure_ascii=False))
    sys.exit(0 if R["pass"] else 1)


def select(mdir, cycles):
    mdir = Path(mdir); per = {}
    for c in cycles.split(","):
        b = json.loads((mdir / c / "best.json").read_text()); per[c] = {"key": b["best_key"], "val": b[b["best_key"]], "epoch": b["epoch"], "val_top1at5_dyn": b.get("val_top1at5_dyn"), "run": str(mdir / c)}
    assert {v["key"] for v in per.values()} == {"val_minADE5_dyn"}, per
    ch = min(per, key=lambda c: per[c]["val"])
    r = {"rule": "best_cycle_val (사이클별 best 중 val_minADE5_dyn 최소, 동률 → 이른 사이클)", "per_cycle": per, "chosen_cycle": ch, "run": per[ch]["run"]}
    (mdir / "selected.json").write_text(json.dumps(r, ensure_ascii=False, indent=1)); print(json.dumps(r, ensure_ascii=False))


def valcheck(ev, best, out, tol="1e-4"):
    e = json.load(open(ev)); b = json.load(open(best)); r0 = [r for r in e["rows"] if abs(float(r["lam"])) < 1e-12][0]
    R = {"eval": ev, "best": best, "split_av2": e.get("av2"), "eval_n": e["n"], "eval_n_dyn": e["n_dyn"], "train_n": b["n"], "train_n_dyn": b.get("val_n_dyn"), "best_epoch": b["epoch"],
         "eval_minADE5": r0["minADE@5"], "train_val_minADE5_dyn": b.get("val_minADE5_dyn"), "eval_top1at5": r0["top1@5"], "train_val_top1at5_dyn": b.get("val_top1at5_dyn"), "tol": float(tol)}
    R["abs_diff_minADE5"] = abs(R["eval_minADE5"] - R["train_val_minADE5_dyn"]); R["abs_diff_top1"] = abs(R["eval_top1at5"] - R["train_val_top1at5_dyn"])
    R["pass"] = bool(R["eval_n"] == R["train_n"] and R["eval_n_dyn"] == R["train_n_dyn"] and R["abs_diff_minADE5"] <= float(tol) and R["abs_diff_top1"] <= 10 * float(tol))
    Path(out).write_text(json.dumps(R, ensure_ascii=False, indent=1)); print(json.dumps(R, ensure_ascii=False)); sys.exit(0 if R["pass"] else 1)


def minecheck(ds, aug_out, k, out):
    import pandas as pd
    sys.path.insert(0, str(RQ / "run")); sys.path.insert(0, str(RQ / "FEND_GALTraj"))
    import rhp_data as RD
    from predictor.percycle.spec import load_spec
    O = Path(aug_out) / f"E_gal_v{k}"; root = Path(RD.DS_CFG[ds]["root"]); remain_av2 = Path(str(load_spec().dataset(ds).remain_av2))
    stems = {sp: {Path(f).stem for f in glob.glob(f"{root}/{sp}/AV2/*.csv")} for sp in ("init", "val", "test")}; rem = {Path(f).stem for f in glob.glob(f"{remain_av2}/*.csv")}
    top = [str(x) for x in pd.read_csv(O / "top.csv")["scenario_idx"]]; pred = [str(x) for x in pd.read_parquet(O / "predict/preds.parquet")["scenario_idx"]]
    mm = json.load(open(O / "predict/mine_meta.json")); nrem = len(pickle.load(open(RQ / f"data_p50/{ds}/remain.pkl", "rb"))["keys"])
    remkeys = {k_[0] for k_ in pickle.load(open(RQ / f"data_p50/{ds}/remain.pkl", "rb"))["keys"]}
    gen = json.load(open(O / "aug_av2/_gen_cmd.json"))["argv"] if (O / "aug_av2/_gen_cmd.json").is_file() else None
    if gen is None:                                                                                 # shard 1개면 _gen_cmd.json 이 없음 → 호출자가 aug 로그의 "$ [gen]" 줄을 넘김
        gl = os.environ.get("S300_GEN_LINE", ""); gen = gl.split() if gl else []
    BAD = ("--within_guidance", "--alloc_json", "--within_vocab", "--membership_scope", "--anchor_pull", "--stitch", "--within_margin", "--tail_only", "--drop_head")
    def opt(name):
        return gen[gen.index(name) + 1] if name in gen else None
    aug = sorted(Path(f).stem for f in glob.glob(str(O / "aug_av2/scenario_*.csv"))); src = {}
    for a in aug: src.setdefault(a.rsplit("_aug", 1)[0], []).append(a)
    fj = json.load(open(O / "gal_aug_filter.json"))
    R = {"ds": ds, "round": int(k), "outputs": str(O), "remain_av2": str(remain_av2), "mine_ckpt": mm["ckpt"], "n_pred_scenarios": len(pred), "n_top": len(top), "top": top,
         "mine_n_samples": mm["n_samples"], "remain_pkl_samples": nrem, "gen_argv": gen, "gen_script": Path(gen[1]).name if len(gen) > 1 else None,
         "generated": fj["generated"], "kept_after_filter": fj["kept"], "aug_per_source_hist": {str(n): sum(len(v) == n for v in src.values()) for n in sorted({len(v) for v in src.values()})},
         "checks": {"pred_all_in_remain": set(pred) <= rem and set(pred) <= remkeys, "top_all_in_remain": set(top) <= rem, "top_not_in_init_val_test": not (set(top) & (stems["init"] | stems["val"] | stems["test"])),
                    "mine_samples_equal_remain_pkl": mm["n_samples"] == nrem, "aug_sources_subset_top": set(src) <= set(top), "generated_equals_6_per_top": fj["generated"] == 6 * len(top),
                    "gen_script_galtraj": len(gen) > 1 and Path(gen[1]).name == "generate_aug_csv_260122.py", "no_membership_rss_flags": bool(gen) and not any(b in gen for b in BAD),
                    "no_alloc_json_file": not (O / "alloc.json").exists(), "num_samples_6": opt("--num_samples") == "6", "lambda_tail_0.25": opt("--lambda_tail") == "0.25", "lambda_rel_0.6": opt("--lambda_rel") == "0.6",
                    "lambda_head_1.0": opt("--lambda_head") == "1.0", "guidance_18_of_50": opt("--guidance_steps") == "18" and opt("--num_steps") == "50", "gradient_guidance": "--use_gradient_guidance" in gen and "--tail_guided" in gen}}
    R["pass"] = all(R["checks"].values()); Path(out).write_text(json.dumps(R, ensure_ascii=False, indent=1))
    print(json.dumps({"round": int(k), "n_top": len(top), "generated": fj["generated"], "kept": fj["kept"], "checks": R["checks"], "pass": R["pass"]}, ensure_ascii=False)); sys.exit(0 if R["pass"] else 1)


def argvdiff(kind, ref, new, out):
    """kind = lora(v7.json 끼리) | wrap(run_meta.json + gal_meta/fend_meta 끼리). 바뀌어도 되는 것(SPEC 0): 시작 체크포인트·epoch 수·데이터 경로·출력 폴더·새 옵션."""
    ref, new = Path(ref), Path(new)
    if kind == "lora":
        a, b = json.loads((ref / "v7.json").read_text()), json.loads((new / "v7.json").read_text())
        ALLOW = {"out": "출력 폴더", "init_dir": "시작 체크포인트(θ0)", "epochs": "epoch 수", "v7_best_dyn": "새 옵션(SPEC 0: best = dyn 표본)", "v7_best_e0": "새 옵션(SPEC 0: epoch 0 도 best 후보)",
                 "v7_lora_init": "새 옵션(SPEC 3: 직전 라운드 LoRA 적재)", "v7_save_lora_all": "새 옵션(매 epoch LoRA 상태만 저장)", "v7_save_all": "저장 방식(매 epoch 병합 가중치 3파일 → LoRA 상태 1파일, NTFS 파일 수 절약)"}
        da = {"RHP_DATA": [json.loads((ref / "data.json").read_text())["RHP_DATA"], json.loads((new / "data.json").read_text())["RHP_DATA"]]}
    else:
        a, b = json.loads((ref / "run_meta.json").read_text()), json.loads((new / "run_meta.json").read_text())
        a = {**{k: v for k, v in a.items() if k not in ("args", "started", "argv")}, **{f"args.{k}": v for k, v in a["args"].items()}, "argv_tail": a["argv"][4:]}
        b = {**{k: v for k, v in b.items() if k not in ("args", "started", "argv")}, **{f"args.{k}": v for k, v in b["args"].items()}, "argv_tail": b["argv"][4:]}
        if (ref / "best.json").is_file() and (new / "best.json").is_file():
            a["best_key"] = json.loads((ref / "best.json").read_text()).get("best_key"); b["best_key"] = json.loads((new / "best.json").read_text()).get("best_key")
        b["env.RHP_E0"] = "1"; a["env.RHP_E0"] = "0(없음)"
        for nm in ("gal_meta.json", "fend_meta.json"):
            if (ref / nm).is_file() and (new / nm).is_file():
                x, y = json.loads((ref / nm).read_text()), json.loads((new / nm).read_text())
                a.update({f"{nm[:-5]}.{k}": v for k, v in x.items() if k != "started"}); b.update({f"{nm[:-5]}.{k}": v for k, v in y.items() if k != "started"})
        ALLOW = {"epochs": "epoch 수", "args.epoch": "epoch 수", "init": "시작 체크포인트", "args.path": "출력 폴더", "gal_meta.train_pkl": "데이터 경로(같은 규칙으로 새로 만든 init + 누적 생성분)", "gal_meta.train_pkl_bytes": "데이터 내용(새 생성분)",
                 "gal_meta.init": "시작 체크포인트", "fend_meta.init": "시작 체크포인트", "fend_meta.state_in": "직전 사이클 con_head(출력 폴더)", "fend_meta.labels": "라벨 파일 경로(같은 파일 복사본, sha 는 labels.json)",
                 "fend_meta.warmup": "사이클 1 워밍업 = 사이클 길이(epoch 수)", "fend_meta.best_key": "SPEC 0: best = dyn 표본(RHP_BEST=minade5dyn)", "best_key": "SPEC 0: best = dyn 표본(RHP_BEST=minade5dyn)", "env.RHP_E0": "새 옵션(SPEC 0: epoch 0 도 best 후보)"}
        da = {}
    diff = {k: {"ref": a.get(k), "new": b.get(k), "class": ALLOW.get(k, "UNEXPECTED")} for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
    for k, v in da.items():
        if v[0] != v[1]: diff[k] = {"ref": v[0], "new": v[1], "class": "데이터 경로"}
    R = {"kind": kind, "ref": str(ref), "new": str(new), "diff": diff, "n_same": sum(a.get(k) == b.get(k) for k in set(a) | set(b)), "pass": all(v["class"] != "UNEXPECTED" for v in diff.values())}
    Path(out).write_text(json.dumps(R, ensure_ascii=False, indent=1)); print(json.dumps({"diff": {k: v["class"] for k, v in diff.items()}, "pass": R["pass"]}, ensure_ascii=False)); sys.exit(0 if R["pass"] else 1)


if __name__ == "__main__":
    {"theta0": theta0, "view": view, "fendlabel": fendlabel, "scene": scene, "select": select, "valcheck": valcheck, "minecheck": minecheck, "argvdiff": argvdiff}[sys.argv[1]](*sys.argv[2:])
