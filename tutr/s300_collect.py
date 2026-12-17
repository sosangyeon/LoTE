"""(2026-12-04 s300 TUTR) 결과 모음 — 산출물 json 만 읽어 칸×방법 표를 results_tutr.md · results_tutr.json 으로 쓴다(val 만, test 없음).
사용: python s300_collect.py [ds ...]"""
import sys, json
from pathlib import Path
S = Path("/media/user/서도현7/TB_SCI/s300"); H = S / "tutr"; J = lambda p: json.load(open(p)); JL = lambda p: [json.loads(l) for l in open(p) if l.strip()]
DSL = sys.argv[1:] or ["lis_ny", "lis_multi", "ind_dyn"]; out = {}; L = ["# s300 TUTR 결과 (val, 평가기 λ0·dyn, K=5) — test 미평가", ""]
f4 = lambda x: "-" if x is None else f"{x:.4f}"; f3 = lambda x: "-" if x is None else f"{x:.3f}"
for ds in DSL:
    R = S / f"runs/tutr/{ds}"; o = out[ds] = {}
    if not (R / "vanilla/val_theta0/e0.json").exists(): continue
    r0 = [x for x in J(R / "vanilla/val_theta0/e0.json")["rows"] if abs(x["lam"]) < 1e-12][0]; j0 = J(R / "vanilla/val_theta0/e0.json")
    o["theta0"] = {"val_minADE5": r0["minADE@5"], "val_top1at5": r0["top1@5"], "n": j0["n"], "n_dyn": j0["n_dyn"]}
    L += [f"## {ds}  (val n {j0['n']}, dyn {j0['n_dyn']})", "", "| 방법 | 단계 | 시작 체크포인트 | epoch 수 | best epoch | val minADE5 | val Top1% | 꼬리 장면 | 생성→남김(누적 csv) | 학습 표본 |", "|---|---|---|---|---|---|---|---|---|---|",
          f"| θ0 (Vanilla 0~199 best) | - | - | - | - | {f4(r0['minADE@5'])} | {f3(r0['top1@5'])} | - | - | - |"]
    if (R / "ours_base/best.json").exists():
        b = J(R / "ours_base/best.json"); a = J(R / "ours_base/argv.json"); o["base"] = {**{k: b[k] for k in ("epoch", "val_minADE5", "val_top1at5", "ckpt")}, "n_train": a["_data"]["n_train"], "epochs": a["epochs"]}
        L.append(f"| ours 기본 판 (LoRA) | - | θ0 | {a['epochs']} | {b['epoch']} | {f4(b['val_minADE5'])} | {f3(b['val_top1at5'])} | - | - | {a['_data']['n_train']} |")
    for r in (1, 2, 3):
        p = R / f"ours_expert/r{r}"
        if not (p / "round_record.json").exists(): continue
        b, rc = J(p / "best.json"), J(p / "round_record.json"); o[f"expert_r{r}"] = {**{k: b[k] for k in ("epoch", "val_minADE5", "val_top1at5", "ckpt", "lora")}, "epochs": rc["epochs"], "n_top": rc["mining"]["n_top"], "aug": rc["aug"], "n_train": rc["n_train"], "mine_ckpt": rc["mine_ckpt"], "lora_init": rc["lora_init"], "e0": b["e0"]}
        st = "θ0 (채굴 θ0)" if r == 1 else f"θ0 + r{r - 1} best LoRA (채굴 = 그 병합 가중치)"
        L.append(f"| ours 꼬리 전문가 (LoRA, 방식 B) | r{r} | {st} | {rc['epochs']} | {b['epoch']} | {f4(b['val_minADE5'])} | {f3(b['val_top1at5'])} | {rc['mining']['n_top']} | {rc['aug'].get('generated')}→{rc['aug'].get('kept')} ({rc['aug'].get('cumulative')}) | {rc['n_train']} |")
    if (R / "gal/selection.json").exists():
        s = J(R / "gal/selection.json"); o["gal_selection"] = s
        for c in (1, 2, 3):
            b = J(R / f"gal/arm/cycle{c}/best.json"); o[f"gal_c{c}"] = {k: b[k] for k in ("epoch", "val_minADE5", "val_top1at5", "ckpt", "n_train", "mining", "aug", "trainer_best", "init_ckpt")}
            st = "θ0" if c == 1 else f"c{c - 1} best"
            L.append(f"| GAL (전체 미세조정){' ★최종' if s['chosen_cycle'] == f'c{c}' else ''} | c{c} | {st} | {len(JL(R / f'gal/arm/cycle{c}/val.jsonl')) - 1} | {b['epoch']} | {f4(b['val_minADE5'])} | {f3(b['val_top1at5'])} | {b['mining']['n_top']} | {b['aug'].get('generated')}→{b['aug'].get('kept')} ({b['aug'].get('cumulative')}) | {b['n_train']} |")
    if (R / "fend/selection.json").exists():
        s = J(R / "fend/selection.json"); o["fend_selection"] = s
        for c in (1, 2, 3):
            b = J(R / f"fend/c{c}/best.json"); g = b["best_epoch_ge1"]; o[f"fend_c{c}"] = {k: b[k] for k in ("epoch", "val_minADE5", "val_top1at5", "best_state", "chain_from", "trainer_own_best", "best_epoch_ge1", "e0")}
            st = "θ0" if c == 1 else f"c{c - 1} 이음 가중치"
            L.append(f"| FEND{' ★최종' if s['chosen_cycle'] == f'c{c}' else ''} | c{c} | {st} | {len(JL(R / f'fend/c{c}/val.jsonl')) - 1} | {b['epoch']} (e≥1 best e{g['epoch']}: {f4(g['val_minADE5'])} / {f3(g['val_top1at5'])}) | {f4(b['val_minADE5'])} | {f3(b['val_top1at5'])} | - | - | init |")
        a = s["alt_excluding_theta0"]; L.append(f"| FEND (θ0 후보 제외 시 최종) | {a['chosen_cycle']} | | | {a['epoch']} | {f4(a['val_minADE5'])} | {f3(a['val_top1at5'])} | | | |")
    d = {}
    for name, dd in (("theta0", R / "vanilla/val_theta0"), ("base_best", R / "ours_base/val_dump"), ("expert_r3_best", R / "ours_expert/val_dump")):
        if (dd / f"{name}_dump.json").exists(): d[name] = J(dd / f"{name}_dump.json")["traj"]
    o["val_dumps"] = d; L += ["", "val 덤프: " + " · ".join(f"{k} `{v}`" for k, v in d.items()), ""]
(H / "results_tutr.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); (H / "results_tutr.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
