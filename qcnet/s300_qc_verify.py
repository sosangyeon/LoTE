"""(2026-12-04 s300, QCNet) SPEC 6절 관문 + 덤프·평가기·학습 val 대조. 하나라도 어긋나면 rc 1 (다음 단계로 넘어가지 말고 보고).
  V1 채굴이 Remain 에서만 · 생성 명령에 membership/RSS/어휘 없음 · 장면당 ≤ 6            ← r<k>/round_data.json (s300_qc_lib.record_round 관문)
  V2 학습 표본 수 = Init + 누적 생성분(파일 수) · 처리 뒤 장면 수(rs_meta n_scene) 기록
  V3 LoRA 붙인 직후 출력 = θ0 출력 : 각 LoRA 실행 epoch 0 val(학습 전) = 평가기 θ0 val (≤ 1e-5) + load_audit 백본 차 0 (+ 스모크: s300_smoke_identity.py 출력 차)
  V4 라운드 r ≥ 2 시작 = 라운드 r−1 best 병합 : lora_init.json 병합 가중치 최대차 ≤ 1e-6 · epoch 0 val = 직전 라운드 best epoch val (≤ 1e-6)
  V5 고정 가중치 비트 동일 · 옵티마이저 = LoRA A·B 만 (lora_audit.json·optimizer_names.json)
  V6 학습 중 val = 평가기 val : 평가한 체크포인트마다 평가기 λ0 행 minADE@5·top1@5 = val.jsonl 그 epoch (≤ 1e-5), 표본 수 n_dyn 같음
  V7 덤프 형식(ours13_fuse.load_traj) : 키 = 평가기 sid, 덤프로 다시 계산한 minADE5·Top1% = 평가기 행 (≤ 1e-5)
  V8 test 미평가 : 평가기 실행 인자의 --av2 가 전부 val · 실행 폴더에 test 결과 파일 없음 · 학습 로그에 test 단계 흔적 없음
사용: python s300_qc_verify.py <ds> [_smoke]"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

S3 = Path("/media/user/서도현7/TB_SCI/s300")
O13 = Path("/media/user/서도현7/FEND_GALTraj/docs/조건부 위험 확률 분포/OURS_V7/ours13"); sys.path.insert(0, str(O13))
import ours13_fuse as O                                                                             # noqa: E402

DS = sys.argv[1]; SMK = sys.argv[2] if len(sys.argv) > 2 else ""
B = S3 / f"runs/qcnet/{DS}"; R = lambda m: B / f"{m}{SMK}"
J = lambda p: json.load(open(p)); JL = lambda p: [json.loads(l) for l in open(p) if l.strip()]
plan = J(B / f"eval_plan{SMK}.json"); roles = plan["roles"]
out = {"ds": DS, "smoke": SMK, "checks": {}, "info": {}, "at": time.strftime("%F %T")}; ok = True


def chk(name, passed, **detail):
    global ok
    out["checks"][name] = {"pass": bool(passed), **detail}; ok &= bool(passed)
    print(f"[verify] {'PASS' if passed else 'FAIL'} {name} {json.dumps(detail, ensure_ascii=False)[:300]}", flush=True)


def row(role):
    v = roles[role]; j = J(Path(v["eval_dir"]) / "eval" / f"{v['eval_name']}_val.json")
    r = [x for x in j["rows"] if abs(float(x["lam"])) < 1e-9][0]
    return r, j


def vj(run):
    return {x["epoch"]: x for x in JL(Path(run) / "val.jsonl")}


# V6 · V8(평가 인자)
for role, v in roles.items():
    r, j = row(role); rec = J(Path(v["eval_dir"]) / "eval" / f"{v['eval_name']}_val.topo_rec.json")
    av = rec["argv"][rec["argv"].index("--av2") + 1]
    if "run" in v:
        x = vj(v["run"])[v["epoch"]]
        d = {"minADE5": abs(r["minADE@5"] - x["val_minADE5"]), "Top1%": abs(r["top1@5"] - x["val_top1at5"])}
        chk(f"V6_{role}", max(d.values()) <= 1e-5 and j["n_dyn"] == x["n_dyn"], epoch=v["epoch"], diff=d, n_dyn=[j["n_dyn"], x["n_dyn"]], eval_minADE5=r["minADE@5"], eval_top1=r["top1@5"])
    chk(f"V8_av2_val_{role}", av.rstrip("/").endswith("/val/AV2"), av2=av)
r0, j0 = row("theta0"); out["info"]["theta0_val"] = {"minADE5": r0["minADE@5"], "Top1%": r0["top1@5"], "n": j0["n"], "n_dyn": j0["n_dyn"]}

# V3 · V4 · V5 · V2 · V1
lora_runs = []
if (R("ours_base") / "run/val.jsonl").is_file(): lora_runs.append(("base", R("ours_base") / "run", None))
for k in (1, 2, 3):
    p = R("ours_ex") / f"r{k}/train"
    if (p / "val.jsonl").is_file(): lora_runs.append((f"ex_r{k}", p, k))
first = [("base", R("ours_base") / "run"), ("ex_r1", R("ours_ex") / "r1/train"), ("gal_r1", R("gal") / "r1/train"), ("fend_c1", R("fend") / "c1")]
for tag, p in first:
    if (p / "val.jsonl").is_file():
        x = vj(p)[0]; d = {"minADE5": abs(x["val_minADE5"] - r0["minADE@5"]), "Top1%": abs(x["val_top1at5"] - r0["top1@5"])}
        chk(f"V3_epoch0_eq_theta0_{tag}", max(d.values()) <= 1e-5 and x["n_dyn"] == j0["n_dyn"], diff=d)
for tag, p, k in lora_runs:
    la = J(p / "load_audit.json"); au = J(p / "lora_audit.json"); on = J(p / "optimizer_names.json"); lm = J(p / "lora_meta.json")
    chk(f"V3_load_{tag}", la["backbone_vs_init_ckpt_max_abs"] == 0.0 and not la["model_keys_not_in_ckpt"] and not la["ckpt_keys_not_in_model"] and la.get("lora_applied_after_load") is True,
        backbone_max_abs=la["backbone_vs_init_ckpt_max_abs"], init=la["init_ckpt"])
    names_ok = all(".parametrizations." in n and not n.endswith(".original") and n.split(".")[-1] in ("A", "B") for n in on["names"])
    chk(f"V5_frozen_{tag}", au["frozen_bit_identical"] is True and names_ok and on["n"] == on["n_lora"] > 0, frozen_bit_identical=au["frozen_bit_identical"], optimizer_n=on["n"],
        only_lora_AB=names_ok, B_fro_norm=au["B_fro_norm"], r=lm["r"], alpha=lm["alpha"])
    if k and k >= 2:
        li = J(p / "lora_init.json"); prev = J(R("ours_ex") / f"r{k - 1}/train/round_best.json"); x = vj(p)[0]
        d = {"minADE5": abs(x["val_minADE5"] - prev["best"]["val_minADE5"]), "Top1%": abs(x["val_top1at5"] - prev["best"]["val_top1at5"])}
        chk(f"V4_round{k}_start_eq_round{k - 1}_best", li.get("pass") is True and li["merged_vs_check_max_abs"] <= 1e-6 and max(d.values()) <= 1e-6 and li["lora_init"] == prev["best_lora_state"]
            and li["check_ckpt"] == prev["best_merged_ckpt"], merged_max_abs=li["merged_vs_check_max_abs"], val_diff=d, prev_best_epoch=prev["best"]["epoch"])
for m in ("gal", "ours_ex"):
    cum = 0
    for k in (1, 2, 3):
        p = R(m) / f"r{k}"
        if not (p / "round_data.json").is_file(): continue
        rd = J(p / "round_data.json"); chk(f"V1_{m}_r{k}_mining_gen", rd["pass"] is True, n_tail=rd["n_tail_scenes"], n_gen=rd["gen"]["n_generated"], n_kept=rd["gen"]["n_velAH2"],
                                             forbidden=rd["checks"]["gen_forbidden_found"], gen_values=rd["checks"]["gen_values"], overlap_prev=rd["overlap_with_prev_rounds"])
        if (p / "train/s300_meta.json").is_file():
            sm = J(p / "train/s300_meta.json"); cum += rd["gen"]["n_velAH2"]; rs = J(p / "train/rs_meta.json")
            chk(f"V2_{m}_r{k}_samples", sm["train_raw_files"] == sm["init_files"] + cum and sum(sm["aug_files_by_round"].values()) == cum, init=sm["init_files"], cum_aug=cum, train_raw_files=sm["train_raw_files"],
                n_scene_after_rule=rs["n_scene"], n_ego=rs.get("n_ego"))

# V7 덤프
s0 = np.load(Path(roles["theta0"]["eval_dir"]) / "eval" / f"{roles['theta0']['eval_name']}_val_sel.npz")
for role in ("theta0", "base_best", "ex_r3_best"):
    if role not in roles: continue
    v = roles[role]; f = Path(v["eval_dir"]) / "dumps" / f"{v['eval_name']}_val.npz"
    if not f.is_file():
        chk(f"V7_dump_{role}", False, missing=str(f)); continue
    T = O.load_traj(f); s = np.load(Path(v["eval_dir"]) / "eval" / f"{v['eval_name']}_val_sel.npz")
    A = O.align(T, s["sid"], s["dyn"]); m = O.metrics(A, A, 0); r, _ = row(role)
    d = {"minADE5": abs(m["minADE5"] - r["minADE@5"]), "Top1%": abs(m["Top1%"] - r["top1@5"]), "minFDE5": abs(m["minFDE5"] - r["minFDE@5"])}
    chk(f"V7_dump_{role}", bool(np.array_equal(T["keys"], s["sid"].astype(str))) and bool(np.array_equal(s["sid"].astype(str), s0["sid"].astype(str))) and max(d.values()) <= 1e-5,
        file=str(f), N=int(len(T["keys"])), K=int(T["wp"].shape[1]), diff=d)
    out["info"][f"dump_{role}"] = str(f)

# V8 test 흔적
hits = []
for m in ("fend", "gal", "ours_ex", "ours_base"):
    if not R(m).is_dir(): continue
    hits += [str(p) for p in R(m).rglob("*test*.json")] + [str(p) for p in R(m).rglob("*_test.npz")]
    for lg in list(R(m).rglob("train.log")):
        t = lg.read_text(errors="replace")
        if re.search(r"Testing DataLoader|trainer\.test|test_step|Testing:", t): hits.append(f"{lg}: test 단계 문자열")
chk("V8_no_test_artifacts", not hits, hits=hits[:10])

out["pass"] = bool(ok); f = B / f"verify{SMK}.json"; f.write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(f"[verify] {DS}{SMK} 전체 {'PASS' if ok else 'FAIL'} → {f}")
sys.exit(0 if ok else 1)
