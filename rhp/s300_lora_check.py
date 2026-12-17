"""(2026-12-04 s300, RHP, SPEC 6) LoRA 출력 검사 — val 분할만(test 안 봄).
 A) θ0 에 LoRA 를 붙인 직후(B = 0) 출력 = θ0 출력 (최대 절대차 0 이어야)
 B) 라운드 k ≥ 2 시작 상태(θ0 + LoRA 붙임 + 라운드 k−1 best_lora.pt 적재, rhp_v7_train.py --v7_lora_init 과 같은 절차) 출력
    = 라운드 k−1 best 의 병합 가중치(best_{g,f,gda}.tar)를 LoRA 없는 모델에 넣은 출력
 C) 라운드 k 학습 기록의 epoch 0 val = 라운드 k−1 best 기록 val (val_minADE6·val_minADE5_dyn·val_top1at5_dyn)
 D) 라운드별 lora_audit(고정 가중치 비트 동일·옵티마이저 A·B 만)·load_audit(백본 = θ0, 차 0)
사용: RHP_DATA=data_p50 python s300_lora_check.py <ds> <theta0 ckpt 폴더> <expert 폴더(r1,r2,r3)> <out.json>"""
import sys, json, time
from pathlib import Path
RQ = Path("/media/user/서도현7/RHP_ours_v7"); sys.path.insert(0, str(RQ / "run"))
import rhp_v7_core as C                                                                            # noqa: E402
import rhp_lora as LR                                                                              # noqa: E402
import torch                                                                                       # noqa: E402
DS, T0, EX, OUTP = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]); dev = torch.device("cuda")
assert C.DATA == "data_p50", C.DATA
torch.manual_seed(0); t0 = time.time()
sd = C.SceneData(RQ / f"{C.DATA}/{DS}/scene_val.pkl"); items = RQ / f"{C.DATA}/{DS}/scene_val_items.pkl"
if items.is_file(): C.build_item_cache(sd, items)


def run(model):
    P, PI = [], []
    with torch.no_grad():
        for gidx, batch in C.make_loader(sd, False, 0, workers=8):
            o = model(batch, gidx, sd); c = model._last; model._last = None
            if c is None: continue
            idx = c["idx"]; P.append(o["predicted_trajectory"][idx][..., 0:2].float().cpu()); PI.append(o["predicted_probability"][idx].float().cpu())
    return torch.cat(P), torch.cat(PI)


def plain(ckdir):
    m = C.RHPV7(DS, cache_only=True, device="cuda"); m.nb_src = "none"; m.load_backbone(ckdir, "best"); return m.to(dev).eval()


def with_lora(lora_pt=None):
    m = C.RHPV7(DS, cache_only=True, device="cuda"); m.nb_src = "none"; m.load_backbone(T0, "best")
    for m_ in (m.gen, m.foe, m.gda): LR.apply_lora(m_, 4, 2.0)
    if lora_pt is not None:
        li = torch.load(lora_pt, map_location="cpu")
        for m_, s in ((m.gen, "g"), (m.foe, "f"), (m.gda, "gda")):
            cur = {n_: p for n_, p in m_.named_parameters() if ".parametrizations." in n_ and not n_.endswith(".original")}; assert set(cur) == set(li[s])
            with torch.no_grad():
                for n_, p in cur.items(): p.copy_(li[s][n_].to(p.dtype))
    return m.to(dev).eval()


def mad(a, b):
    return max(float((a[0] - b[0]).abs().max()), float((a[1] - b[1]).abs().max()))


R = {"ds": DS, "theta0": str(T0), "expert": str(EX), "split": "val", "n_val_ego": None}
O0 = run(plain(T0)); R["n_val_ego"] = int(len(O0[0]))
R["A_lora_B0_vs_theta0_max_abs"] = mad(run(with_lora()), O0)
R["B_round_start_vs_prev_best_merged"] = {}; R["C_epoch0_vs_prev_best_record"] = {}; R["D_audit"] = {}
for k in (1, 2, 3):
    rk = EX / f"r{k}"
    if not (rk / "done.json").is_file(): continue
    la, ld, v7 = json.loads((rk / "lora_audit.json").read_text()), json.loads((rk / "load_audit.json").read_text()), json.loads((rk / "v7.json").read_text())
    R["D_audit"][f"r{k}"] = {"frozen_bit_identical": la["frozen_bit_identical"], "opt_only_lora_AB": la.get("opt_only_lora_AB"), "bb_vs_init_max_abs": max(ld[f"bb_{s}_vs_init_max_abs"] for s in ("g", "f", "gda")),
                             "init_dir_is_theta0": Path(v7["init_dir"]).resolve() == T0.resolve(), "lora_init": v7.get("v7_lora_init", ""), "B_fro_norm": la["B_fro_norm"]}
    vl = [json.loads(l) for l in open(rk / "val.jsonl") if l.strip()]; e0 = [x for x in vl if x["epoch"] == 0][0]
    if k == 1:
        R["C_epoch0_vs_prev_best_record"]["r1_epoch0_is_theta0"] = {"val_minADE6": e0["val_minADE6"], "val_minADE5_dyn": e0["val_minADE5_dyn"]}
        continue
    pk = EX / f"r{k - 1}"; pb = json.loads((pk / "best.json").read_text())
    assert Path(v7["v7_lora_init"]).resolve() == (pk / "ckpt/best_lora.pt").resolve(), v7["v7_lora_init"]
    R["B_round_start_vs_prev_best_merged"][f"r{k}"] = {"max_abs": mad(run(with_lora(pk / "ckpt/best_lora.pt")), run(plain(pk / "ckpt"))), "prev_best_epoch": pb["epoch"]}
    R["C_epoch0_vs_prev_best_record"][f"r{k}"] = {m: abs(e0[m] - pb[m]) for m in ("val_minADE6", "val_minADE5_dyn", "val_top1at5_dyn")}
okB = all(v["max_abs"] <= 1e-5 for v in R["B_round_start_vs_prev_best_merged"].values())
okC = all(max(v.values()) <= 1e-6 for k_, v in R["C_epoch0_vs_prev_best_record"].items() if k_ != "r1_epoch0_is_theta0")
okD = all(v["frozen_bit_identical"] and v["opt_only_lora_AB"] and v["bb_vs_init_max_abs"] == 0.0 and v["init_dir_is_theta0"] for v in R["D_audit"].values())
R.update({"pass": bool(R["A_lora_B0_vs_theta0_max_abs"] == 0.0 and okB and okC and okD), "tol": "A = 0 · B ≤ 1e-5 ft(병합 저장 float32 덧셈 순서) · C ≤ 1e-6 · D 전부 참", "sec": round(time.time() - t0, 1)})
OUTP.parent.mkdir(parents=True, exist_ok=True); OUTP.write_text(json.dumps(R, ensure_ascii=False, indent=1)); print(json.dumps(R, ensure_ascii=False)); sys.exit(0 if R["pass"] else 1)
