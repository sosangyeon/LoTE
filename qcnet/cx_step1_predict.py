"""(2026-12-05, QCNet 보완 전문가) 단계 A3 — Remain 채굴 점수를 r 로. PLAN_complement_expert_20261204.md 6절.
기존 step1_predict.py(qcnet_machine, 무수정)와 같은 표본 규칙·같은 출력 형식(preds.parquet: scenario_idx, minADE, n_full_valid + tail_agents.json).
바뀌는 것 = agent 점수: 전문가 단독 minADE@6 → r = min(a, b) (θ0·전문가 두 예측, m = 1, δ(x) = d(p5)). 식은 qcnet_cx_trainer.cx_terms 를 그대로 import.
열 이름 'minADE' 는 step3_filter(--metric minADE) 무수정 사용을 위해 유지하고, 값은 장면 안 규칙 agent r 의 최댓값이다(원 식 scenario_score 와 같은 집계).
덧붙인 열: e0(θ0 minADE@5 의 장면 최댓값), minADE6_expert(원 step1 점수, 대조용).
추가 인자: --ckpt_theta0 (θ0 체크포인트). --ckpt = 전문가 병합 체크포인트(라운드 1 은 θ0 와 같은 파일 → r = e0).
scope 는 'all' 만(s300 설정).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

QM = Path("/media/user/서도현7/QCNet_ours_v7/FEND_GALTraj/experiments/_code/qcnet_machine")
sys.path.insert(0, str(QM))
import step1_predict as S1                                                                    # noqa: E402  (무수정 import: 인자·사이드카 함수)
from predictor.percycle.method_core import (agent_min_ade, dynamic_mask, full_window_valid,    # noqa: E402
                                            rule_agent_mask, scenario_score, tail_rule)


TOL_EQ = 1e-4


def cx_terms_fn():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import qcnet_cx_trainer as CX
    return CX.cx_terms, CX.EPS_REL


def main() -> None:
    sys.argv, t0 = list(sys.argv), None
    if "--ckpt_theta0" in sys.argv:
        i = sys.argv.index("--ckpt_theta0"); t0 = Path(sys.argv[i + 1]); del sys.argv[i:i + 2]
    assert t0 is not None and t0.is_file(), "--ckpt_theta0 필요"
    args = S1.parse_args()
    assert args.mining_scope == "all", "cx 채굴은 scope=all 만"
    import yaml
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    sys.path.insert(0, str(Path(cfg["paths"]["qcnet_dir"])))
    from _dataset_factory import make_dataset
    from torch_geometric.loader import DataLoader
    from qcnet_ckpt_loader import load_qcnet_ckpt
    cx_terms, eps = cx_terms_fn()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds = make_dataset(cfg, args.raw_dir, split="test", min_focal=args.min_focal, min_path=args.min_path, pair_radius=args.pair_radius)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                    pin_memory=args.num_workers > 0, persistent_workers=args.num_workers > 0)
    mE, kE = load_qcnet_ckpt(str(args.ckpt)); m0, k0 = load_qcnet_ckpt(str(t0))
    assert kE == k0 == "qcnet", (kE, k0)
    mE, m0 = mE.cuda().eval(), m0.cuda().eval()
    same = Path(args.ckpt).resolve() == t0.resolve()

    sidecar_dir = Path(ds.processed_dir) / "_agent_ids"
    tail_map, rows = {}, []
    n_no_full = 0; n_ag = 0; n_has = 0; n_U = 0; n_g = 0; sum_r = 0.0; sum_e0 = 0.0; max_r_gt_e0 = 0
    scen_iter = iter(ds._raw_file_names)
    with torch.no_grad():
        for batch in dl:
            batch = batch.cuda()
            o0 = m0(batch.clone()); oE = o0 if same else mE(batch.clone())   # 전문가 = θ0(라운드 1)이면 같은 출력 재사용 → r = e0 정확히(12-05 LIS-multi: 따로 순전파하면 π 5·6위 동점 장면 1개가 뒤집혀 r ≠ e0)
            gt = batch["agent"]["target"][..., :2]
            valid = batch["agent"]["valid_mask"][:, -gt.shape[1]:]
            full_valid = full_window_valid(batch["agent"]["valid_mask"], args.T)
            dyn = dynamic_mask(batch["agent"]["position"], batch["agent"]["valid_mask"], args.min_path)
            full_valid = full_valid & dyn.to(full_valid.device)
            if args.min_focal > 1:
                full_valid = rule_agent_mask(batch["agent"]["position"], batch["agent"]["valid_mask"], args.T, args.min_path, pair_radius=args.pair_radius,
                                             batch=batch["agent"]["batch"], obs_len=int(cfg["qcnet"]["num_historical_steps"])).to(full_valid.device)
            em = full_valid.bool()
            r_all = torch.full((gt.shape[0],), float("nan"), device=gt.device); e0_all = r_all.clone()
            if int(em.sum()):
                t = cx_terms(o0, oE, gt, valid[em].float(), em)
                r_all[em] = t["r"].float(); e0_all[em] = t["e0"].float()
                n_ag += int(em.sum()); n_has += int(t["has"].sum()); n_U += int(t["U"].sum()); n_g += int(t["g"].sum())
                sum_r += float(t["r"].sum()); sum_e0 += float(t["e0"].sum())
            ptr = batch["agent"]["ptr"]; B = ptr.numel() - 1
            for b in range(B):
                s, e = int(ptr[b]), int(ptr[b + 1])
                try:
                    scen_id = next(scen_iter)
                except StopIteration:
                    scen_id = ""
                meta = S1._load_sidecar(sidecar_dir, Path(str(scen_id)).name)
                tids, rs, e0s, a6 = [], [], [], []
                for ai in range(e - s):
                    if not bool(em[s + ai]):
                        continue
                    tid = S1._idx_to_track(meta, ai) if meta is not None else None
                    if tid is None:
                        continue
                    tids.append(int(tid)); rs.append(float(r_all[s + ai])); e0s.append(float(e0_all[s + ai]))
                    a6.append(float(agent_min_ade(oE["loc_refine_pos"][s + ai], gt[s + ai], valid[s + ai]).item()))
                if not tids:
                    n_no_full += 1
                    continue
                rows.append({"scenario_idx": scen_id, "minADE": scenario_score(rs), "n_full_valid": len(tids),
                             "e0": scenario_score(e0s), "minADE6_expert": scenario_score(a6)})
                sid = meta.get("scenario_id") if meta else None
                if sid is None:
                    raise SystemExit(f"[cx_step1] sidecar 에 scenario_id 없음: {scen_id}")
                tail_map[str(sid)] = tail_rule(tids, rs, frac=args.tail_frac)

    df = pd.DataFrame(rows)
    df.to_parquet(args.out_dir / "preds.parquet")
    json.dump(tail_map, open(args.out_dir / "tail_agents.json", "w", encoding="utf-8"))
    sc_eq = int((np.abs(df["minADE"].values - df["e0"].values) <= TOL_EQ).sum())   # 두 모델 객체의 순전파 반올림(실측 ≤ 2.6e-6, LIS-NY Remain)
    meta = {"script": str(Path(__file__).resolve()), "ckpt_expert": str(args.ckpt), "ckpt_theta0": str(t0), "expert_is_theta0": same, "eps_rel": eps,
            "raw_dir": str(args.raw_dir), "n_scenarios": len(df), "n_scen_no_full": n_no_full, "n_rule_agents": n_ag,
            "agent_mean_r": sum_r / max(n_ag, 1), "agent_mean_e0": sum_e0 / max(n_ag, 1),
            "expert_slot_used_frac": n_has / max(n_ag, 1), "U_frac": n_U / max(n_ag, 1), "g_frac": n_g / max(n_ag, 1),
            "tol_eq": TOL_EQ, "max_abs_r_minus_e0": float(np.abs(df["minADE"].values - df["e0"].values).max()) if len(df) else 0.0, "scene_score_eq_e0_frac": sc_eq / max(len(df), 1),
            "check_expert_is_theta0_r_eq_e0": (sc_eq == len(df)) if same else None,
            "argv": sys.argv}
    (args.out_dir / "cx_mine.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"[done] {len(df)} scenarios -> {args.out_dir / 'preds.parquet'} (점수 = r, 규칙 agent {n_ag}, 평균 r {meta['agent_mean_r']:.4f} vs e0 {meta['agent_mean_e0']:.4f}, "
          f"전문가 칸 사용 {meta['expert_slot_used_frac'] * 100:.1f} %, 전구간 유효 없음 {n_no_full})")
    print(f"[done] tail agents for {len(tail_map)} scenarios -> {args.out_dir / 'tail_agents.json'}")
    if same and sc_eq != len(df):
        raise SystemExit(f"[cx_step1] 전문가 = θ0 인데 r ≠ e0 인 장면 {len(df) - sc_eq}개")


if __name__ == "__main__":
    main()
