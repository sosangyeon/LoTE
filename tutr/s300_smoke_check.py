"""(2026-12-04 s300 TUTR) SPEC 6절 스모크 판정 — 스모크 산출물(runs/tutr/_smoke/<ds>/)만 읽어 항목별 수치와 PASS/FAIL 을 <smoke>/smoke_check.json 에 쓴다.
사용: python s300_smoke_check.py <ds>"""
import sys, json, glob, os, re
from pathlib import Path
import numpy as np

DS = sys.argv[1]; S300 = Path("/media/user/서도현7/TB_SCI/s300"); SM = S300 / f"runs/tutr/_smoke/{DS}"; J = lambda p: json.load(open(p)); JL = lambda p: [json.loads(l) for l in open(p) if l.strip()]
EX, B1, GAL, FEND = SM / "ours_expert", SM / "ours_base", SM / "gal", SM / "fend"; T0 = S300 / f"runs/tutr/{DS}/vanilla/val_theta0"
NP = {"ind_dyn": "inDdyn_init_mf2_p50", "lis_multi": "LISM_init_p50", "lis_ny": "LISN_init_p50"}[DS]; TH0 = str(S300 / f"runs/tutr/{DS}/vanilla/ckpt/{NP}/best_0-199.pth")
out = {}; R = {r: J(EX / f"r{r}/round_record.json") for r in (1, 2, 3)}; BST = {r: J(EX / f"r{r}/best.json") for r in (1, 2, 3)}
out["1_채굴이_Remain_에서만"] = {"pass": all(R[r]["mine_check"]["pass"] for r in R), "rounds": {r: {k: R[r]["mine_check"][k] for k in ("csv_path", "csv_path_is_remain", "n_top", "top_in_remain", "top_in_init", "top_in_val", "checkpoint")} for r in R}}
out["2_생성_명령에_membership·RSS_없음"] = {"pass": all(R[r]["gen_check"]["pass"] for r in R), "rounds": {r: {k: R[r]["gen_check"][k] for k in ("script", "forbidden_flags_found", "num_samples", "lambda_tail/rel/head", "guidance_steps/num_steps", "lcsim_seed")} for r in R}}
out["3_학습_표본_수_=_Init_+_누적_생성분"] = {"pass": all(R[r]["data_check"]["pass"] and R[r]["n_train"] == R[r]["data_check"]["n_train"] for r in R),
                                    "rounds": {r: {**{k: R[r]["data_check"].get(k) for k in ("n_train", "n_init", "n_aug_samples", "init_suffix_equal_in_order", "init_order_preserved", "aug_samples_not_in_init", "layout", "cum_csv", "cycle_generated", "cycle_kept", "cycle_converted")}, "trainer_n_train": R[r]["n_train"]} for r in R}}
s1 = R[1]["start_state"]; b0 = J(B1 / "best.json")
out["4_LoRA_붙인_직후_출력_=_θ0_출력"] = {"pass": bool(s1["weight_bit_equal"] and s1["eval_sel_maxdiff"] == 0.0 and R[1]["lora_delta_max_abs_at_start"] == 0.0 and b0["e0_vs_theta0_sel_maxdiff"] == 0.0),
                                  "expert_r1": {"ep_init_vs_θ0_weight_max_abs": s1["weight_max_abs"], "weight_bit_equal": s1["weight_bit_equal"], "평가기_표본별_ADE·FDE_최대_차(e0 vs θ0)": s1["eval_sel_maxdiff"], "lora_delta_max_abs_at_start": R[1]["lora_delta_max_abs_at_start"]},
                                  "base": {"평가기_표본별_ADE·FDE_최대_차(e0 vs θ0)": b0["e0_vs_theta0_sel_maxdiff"], "lora_delta_max_abs_at_start": J(B1 / "load_audit.json").get("lora_delta_max_abs_at_start")}}
out["5_라운드_r_시작_출력_=_라운드_r-1_best_병합_출력"] = {"pass": all(R[r]["start_state"]["weight_max_abs"] <= 1e-6 and R[r]["start_state"]["eval_sel_maxdiff"] <= 1e-4 and J(EX / f"r{r}/lora_meta.json").get("lora_init", {}).get("max_abs_after_load") == 0.0 for r in (2, 3)),
                                             "rounds": {r: {"ref": R[r]["start_state"]["ref"], "prev_best_epoch": BST[r - 1]["epoch"], "weight_max_abs": R[r]["start_state"]["weight_max_abs"], "weight_bit_equal": R[r]["start_state"]["weight_bit_equal"],
                                                            "평가기_표본별_ADE·FDE_최대_차": R[r]["start_state"]["eval_sel_maxdiff"], "lora_init": J(EX / f"r{r}/lora_meta.json").get("lora_init"), "backbone(θ0)_vs_init_max_abs_at_start": R[r]["backbone_vs_theta0_max_abs_at_start"],
                                                            "lora_delta_max_abs_at_start(θ0 대비 ΔW, 0 이 아니어야 적재된 것)": R[r]["lora_delta_max_abs_at_start"]} for r in (2, 3)}}
la = {f"expert_r{r}": J(EX / f"r{r}/lora_audit.json") for r in R}; la["base"] = J(B1 / "lora_audit.json")
out["6_고정_가중치_비트_동일·옵티마이저_A·B_만"] = {"pass": all(v["frozen_bit_identical"] and all(".parametrizations." in x and not x.endswith(".original") for x in v["opt_names"]) and len(v["opt_names"]) == 2 * v["n_B"] for v in la.values()),
                                       "runs": {k: {"frozen_bit_identical": v["frozen_bit_identical"], "n_frozen_tensors": v["n_frozen_tensors"], "n_opt": len(v["opt_names"]), "n_B": v["n_B"], "B_nonzero": f"{v['B_nonzero_modules']}/{v['n_B']}"} for k, v in la.items()},
                                       "theta0_sha256_same_all_rounds": len({R[r]["theta0_sha256"] for r in R} | {R[r]["init_ckpt_sha256_in_audit"] for r in R}) == 1}
# 7 학습 중 val = 평가기 val (같은 표본·식): val.jsonl 의 모든 행이 평가기 json 에서 왔고 표본 집합(sid)·n·n_dyn 이 θ0 평가와 같음 + best 병합 가중치를 평가기로 다시 돌린 값(덤프 단계)과 val.jsonl 행 일치
t0 = np.load(T0 / "e0_sel.npz"); sid0 = t0["sid"].astype(str); v7 = {}
for name, rd in [("base", B1)] + [(f"expert_r{r}", EX / f"r{r}") for r in R] + [(f"gal_c{c}", GAL / f"arm/cycle{c}") for c in (1, 2, 3)] + [(f"fend_c{c}", FEND / f"c{c}") for c in (1, 2, 3)]:
    rows = JL(rd / "val.jsonl"); same = all(np.array_equal(np.load(str(r["eval_json"])[:-5] + "_sel.npz")["sid"].astype(str), sid0) for r in rows)
    ex = J(rd / "val_cmd_example.json")["argv"]; v7[name] = {"n_rows": len(rows), "epochs": [r["epoch"] for r in rows], "sid_equal_theta0_eval": bool(same), "n": sorted({r["n"] for r in rows}), "n_dyn": sorted({r["n_dyn"] for r in rows}),
                                                              "av2": ex[ex.index("--av2") + 1], "evaluator": ex[1]}
rr = {}
for name, dd, ref in (("base_best", B1 / "val_dump", b0), ("expert_r3_best", EX / "val_dump", BST[3])):
    if (dd / f"{name}_dump.json").exists():
        d = J(dd / f"{name}_dump.json"); rr[name] = {"rerun_minADE5": d["val_minADE5"], "val_jsonl_minADE5": ref["val_minADE5"], "abs_diff": abs(d["val_minADE5"] - ref["val_minADE5"]), "top1_abs_diff": abs(d["val_top1at5"] - ref["val_top1at5"]), "dumpcheck_pass": J(dd / f"{name}_dumpcheck.json")["pass"]}
out["7_학습_중_val_=_평가기_val"] = {"pass": all(x["sid_equal_theta0_eval"] and x["av2"].endswith("/val/AV2") and len(x["n"]) == 1 for x in v7.values()) and len(rr) == 2 and all(x["abs_diff"] <= 1e-5 and x["top1_abs_diff"] <= 1e-4 and x["dumpcheck_pass"] for x in rr.values()),
                             "runs": v7, "best_ckpt_rerun": rr, "theta0_eval": {"n": int(len(sid0)), "n_dyn": int(t0["dyn"].sum())}}
# 8 test 미평가: 실행한 모든 명령(cmds.jsonl·사이클 manifest)·로그에 test 경로·tutr_eval 없음, 사이클 폴더에 test 평가 산출물 없음
cmds = [c for f in glob.glob(str(SM / "**/cmds.jsonl"), recursive=True) for c in JL(f)] + [c for f in glob.glob(str(T0 / "cmds.jsonl")) for c in JL(f)]
man = [c for f in glob.glob(str(SM / "*/arm/cycle*/manifest.json")) for c in J(f)["commands"]]
bad_cmd = [c["tag"] for c in cmds + man if any(("/test/" in str(x) or str(x).endswith("/test") or "tutr_eval.py" in str(x)) for x in c["argv"])]
ev_av2 = sorted({c["argv"][c["argv"].index("--av2") + 1] for c in cmds if "--av2" in c["argv"]})
logs = [f for f in glob.glob(str(SM / "**/*.log"), recursive=True)]; bad_log = [f for f in logs if re.search(r"/test/AV2|tutr_eval\.py|split\s*=\s*test", open(f, errors="ignore").read())]
arts = glob.glob(str(SM / "**/longtail.csv"), recursive=True) + glob.glob(str(SM / "**/eval_per_sample.npz"), recursive=True)
out["8_test_미평가"] = {"pass": not bad_cmd and not bad_log and not arts and all(x.endswith("/val/AV2") for x in ev_av2), "n_cmds": len(cmds), "n_manifest_cmds": len(man), "cmds_with_test_or_tutr_eval": bad_cmd, "evaluator_av2_values": ev_av2,
                      "n_logs_scanned": len(logs), "logs_with_test": bad_log, "test_artifacts(longtail.csv·eval_per_sample.npz)": arts, "manifest_tags": sorted({c["tag"].split("×")[0] for c in man}),
                      "note": "사이클 폴더 dataset/ 의 *_test.pkl 은 드라이버가 만드는 공유 pkl 심링크(읽지 않음)"}
# FEND·GAL: 시작점·사이클 길이 반영
g = {}
for c in (1, 2, 3):
    b = J(GAL / f"arm/cycle{c}/best.json"); a = J(GAL / f"arm/cycle{c}/run/argv.json"); d = J(GAL / f"arm/cycle{c}/argv_diff.json")
    g[f"c{c}"] = {"init_ckpt": a["init_ckpt"], "epochs": a["epochs"], "method": a["method"], "seed": a["seed"], "val_k": a["val_k"], "n_train": a["_data"]["n_train"], "n_ep_saved": len(glob.glob(str(GAL / f"arm/cycle{c}/ckpt/ep[0-9]*.pth"))), "start_bit_equal_init": b["start_weight_bit_equal_init"],
                  "argv_changed": sorted(d["changed"]), "argv_added": sorted(d["added"]), "argv_diff_pass": d["pass"], "best_epoch": b["epoch"], "val_minADE5": b["val_minADE5"], "gen_pass": b["gen_check"]["pass"], "mine_pass": b["mine_check"]["pass"]}
out["9_GAL_시작점·사이클_길이"] = {"pass": g["c1"]["init_ckpt"] == TH0 and all(g[f"c{c}"]["epochs"] == 2 and g[f"c{c}"]["n_ep_saved"] == 2 and g[f"c{c}"]["start_bit_equal_init"] and g[f"c{c}"]["argv_diff_pass"] for c in (1, 2, 3))
                            and g["c2"]["init_ckpt"] == J(GAL / "arm/cycle1/best.json")["ckpt"] and g["c3"]["init_ckpt"] == J(GAL / "arm/cycle2/best.json")["ckpt"], "cycles": g}
f = {}
for c in (1, 2, 3):
    d = J(FEND / f"c{c}/argv_diff.json"); b = J(FEND / f"c{c}/best.json"); ch = d["changed"]
    f[f"c{c}"] = {"init_ckpt": ch.get("init_ckpt", [None, None])[1], "epochs": ch.get("epochs", [None, None])[1], "fend_warmup": ch.get("fend_warmup", [None, "기준과 같음"])[1], "changed_keys": sorted(ch), "argv_diff_pass": d["pass"],
                  "n_ep_saved": len(glob.glob(str(FEND / f"c{c}/all/ep*_state.pth"))), "best_epoch": b["epoch"], "val_minADE5": b["val_minADE5"], "chain_from": b["chain_from"], "trainer_own_best": b["trainer_own_best"]}
out["10_FEND_시작점·사이클_길이"] = {"pass": f["c1"]["init_ckpt"] == TH0 and all(f[f"c{c}"]["epochs"] == 2 and f[f"c{c}"]["n_ep_saved"] == 2 and f[f"c{c}"]["argv_diff_pass"] for c in (1, 2, 3)) and f["c1"]["fend_warmup"] == 2
                              and f["c2"]["init_ckpt"] == J(FEND / "c1/best.json")["chain_state"] and f["c3"]["init_ckpt"] == J(FEND / "c2/best.json")["chain_state"], "cycles": f}
out["rounds_summary"] = {f"r{r}": {"epochs": R[r]["epochs"], "best_epoch": BST[r]["epoch"], "val_minADE5": BST[r]["val_minADE5"], "val_top1at5": BST[r]["val_top1at5"], "e0": BST[r]["e0"], "n_top": R[r]["mining"]["n_top"], "aug": R[r]["aug"], "n_train": R[r]["n_train"]} for r in R}
out["PASS"] = all(v["pass"] for k, v in out.items() if isinstance(v, dict) and "pass" in v)
(SM / "smoke_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
for k, v in out.items():
    if isinstance(v, dict) and "pass" in v: print(("PASS " if v["pass"] else "FAIL ") + k)
print("전체", "PASS" if out["PASS"] else "FAIL", "→", SM / "smoke_check.json"); sys.exit(0 if out["PASS"] else 1)
