"""(2026-12-07 사본: ours_v1 1라운드 채굴 — 원본과 다른 점 = agent 점수가 π 상위 5 후보의 minADE(= 전문가 = θ0 일 때의 r = e0). 나머지 그대로)
(2026-10-10) RHP_ours_v7 이식 S1 — QCNet step1_predict 자리. RHP 0~600 best 로 remain 분할 예측 → QCNet 판과 같은 형식의
preds.parquet(scenario_idx, minADE, n_full_valid) · tail_agents.json({scenario_id: [track_id…]}). 사전 등록 kpi/prereg_port_build.json S1.
시나리오 점수·tail 규칙·agent minADE = method_core 같은 함수(복사본, 해시 = QCNet_ours_v7). agent 단위 = rhp_data 의 ego(규칙 ①∧③, 장면 ④).
사용: python port_step1_mine.py <ds> <ckpt_dir(best_{g,f,gda}.tar)> <out_dir> [tail_frac]"""
import sys, json, time
from pathlib import Path
import numpy as np
RQ = Path("/media/user/서도현7/RHP_ours_v7"); sys.path.insert(0, str(RQ / "run"))
DS, CK, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]); TF = float(sys.argv[4]) if len(sys.argv) > 4 else None
FT = 0.3048
import rhp_data as RD                                                                             # noqa: E402
import rhp_dataset as RS                                                                          # noqa: E402 (cwd → 공식 복사본)
import torch                                                                                      # noqa: E402
torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False); torch.backends.cuda.enable_math_sdp(True)
import train_shrp2 as TS                                                                          # noqa: E402
from torch.utils.data import DataLoader                                                           # noqa: E402
sys.path.insert(0, str(RQ / "FEND_GALTraj"))
from predictor.percycle import method_core as MC                                                  # noqa: E402
assert str(Path(MC.__file__).resolve()).startswith(str(RQ) + "/"), MC.__file__
TF = MC.TAIL_FRAC if TF is None else TF
import pandas as pd                                                                               # noqa: E402
DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

a = dict(TS.args); a.update(in_length=10, out_length=30, dataset="shrp2", ego_goals_path=str(RQ / __import__("os").environ.get("RHP_DATA", "data") / DS / "goals"), device=DEV, train_flag=False)
gda, foe, gen = TS.GDEncoder_all(a).to(DEV), TS.FoePredict_risky_time(a).to(DEV), TS.Risk_Decoder_auto_time(a).to(DEV)
for m, s in ((gen, "g"), (foe, "f"), (gda, "gda")):
    m.load_state_dict(torch.load(CK / f"best_{s}.tar", map_location=DEV)); m.eval()
import pickle                                                                                     # noqa: E402
B = pickle.load(open(RQ / __import__("os").environ.get("RHP_DATA", "data") / DS / "remain.pkl", "rb")); keys = B["keys"]
dset = RS.OursRiskyDataset(B); dl = DataLoader(dset, batch_size=128, shuffle=False, num_workers=8, collate_fn=dset.collate_fn)
P, FUT = [], []; t0 = time.time()
with torch.no_grad():
    for hist, fut, mask, gf, adj, dsId, vehId, fr, ego_cur, v_fut, foe_future, foe_truth, man in dl:
        gf, adj, foe_future = gf.to(DEV), adj.to(DEV), foe_future.to(DEV)
        vals = gda(gf, adj); fg = foe(gf, adj, vals)
        out = gen(vals[:, 0], ego_cur, torch.cat((foe_future[:, :, 0:1, 0:4], fg), dim=2), gf)
        _o = torch.sort(out["predicted_probability"].float(), dim=-1, descending=True, stable=True).indices[:, :5]
        P.append(out["predicted_trajectory"][..., 0:2].float().gather(1, _o[:, :, None, None].expand(-1, -1, out["predicted_trajectory"].shape[2], 2)).cpu()); FUT.append(fut.float())
P, FUT = torch.cat(P).double(), torch.cat(FUT).double()                                           # 피트, ego 프레임 — 회전·평행이동은 거리 불변 → m 로만 환산
assert len(P) == len(keys)
ade = torch.stack([MC.agent_min_ade(P[i] * FT, FUT[i] * FT, torch.ones(P.shape[2], dtype=torch.bool)) for i in range(len(P))]).numpy()
by = {}
for (stem, tid), v in zip(keys, ade): by.setdefault(stem, []).append((int(tid), float(v)))
rows, tail = [], {}
for stem in sorted(by):
    tids, ades = [t for t, _ in by[stem]], [v for _, v in by[stem]]
    rows.append({"scenario_idx": stem, "minADE": MC.scenario_score(ades), "n_full_valid": len(tids)})
    assert stem.startswith("scenario_"), stem
    tail[stem[len("scenario_"):]] = MC.tail_rule(tids, ades, frac=TF)
OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_parquet(OUT / "preds.parquet"); json.dump(tail, open(OUT / "tail_agents.json", "w"))
meta = {"ds": DS, "ckpt": str(CK), "n_samples": int(len(P)), "n_scenarios": len(rows), "tail_frac": TF, "sec": round(time.time() - t0, 1),
        "ade_mean_m": float(ade.mean()), "note": "agent 점수 = method_core.agent_min_ade(π 상위 5 후보 = θ0 r, 30 시점 전부 유효), 시나리오 점수·tail = method_core", "score": "minADE@5(pi top5)"}
json.dump(meta, open(OUT / "mine_meta.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(meta, ensure_ascii=False), flush=True)
