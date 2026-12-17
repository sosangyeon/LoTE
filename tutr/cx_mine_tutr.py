"""(2026-12-06, TUTR 보완 전문가) 원 채굴 스크립트 01_test_scenario_csv_by_prob_ade_v3.py 를 무수정으로 불러 쓰되,
모델 호출을 "융합 후보 5개" 로 바꿔 track_minade 가 곧 r 이 되게 한다(PLAN_tutr_cx_build_20261206.md S3).
  --checkpoint = 전문가(병합 가중치; 라운드 1 은 θ0),  환경변수 CX_THETA0 = θ0 체크포인트.
  융합 후보 = {θ0 상위 4개 p1..p4, (새로움 통과한 첫 전문가 후보 q_s 있으면 q_s, 없으면 p5)} → 6칸으로 p1 복제 → minADE@6 = min(a, b) = r.
  전문가 = θ0 이면 θ0 출력을 재사용(따로 순전파 2회 사이 동점 순서 뒤집힘 방지; QCNet 12-05 교훈).
사용: 원 스크립트와 같은 인자.
"""
import importlib.util
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr")
from tutr_cx_lib import cx_terms_traj  # noqa: E402

ORIG = Path("/media/user/서도현7/TUTR_ours_v7/ijat/gal/models/predictors/tutr/_tutr_patched/01_test_scenario_csv_by_prob_ade_v3.py")
T0 = os.environ.get("CX_THETA0", "")
CX_M = int(os.environ.get("CX_M", "1"))                                                     # (12-06 ①) 전문가 칸 수 — 추론 융합과 같은 m
assert T0 and Path(T0).is_file(), f"CX_THETA0 없음: {T0!r}"
assert Path.cwd().resolve() == ORIG.parent.resolve(), ("채굴 cwd 는 _tutr_patched 여야 한다(model 임포트)", Path.cwd())
sys.path.insert(0, str(ORIG.parent))
spec = importlib.util.spec_from_file_location("orig_mine", ORIG)
om = importlib.util.module_from_spec(spec); spec.loader.exec_module(om)
STAT = {"n": 0, "n_has": 0, "n_reuse": 0, "r_sum": 0.0, "e0_sum": 0.0}


class CXWrap:
    def __init__(self, expert, th0, same):
        self.expert, self.th0, self.same = expert, th0, same

    def parameters(self):
        return self.expert.parameters()

    def eval(self):
        self.expert.eval(); self.th0.eval(); return self


# 원 함수는 pred_trajs 와 정답 gt 를 한 번에 쓰므로, 정답이 필요한 융합은 gt 를 아는 지점(함수 안)에서만 가능하다.
# → 원 함수를 무수정으로 둔 채 torch.norm 호출 시점에 정답을 가로채는 대신, loader 를 감싸 정답을 미리 받아 둔다.
class GTLoader:
    def __init__(self, loader, wrap, obs_len):
        self.loader, self.wrap, self.obs_len = loader, wrap, obs_len

    def __iter__(self):
        for ped, neis, mask, meta in self.loader:
            self.wrap.gt = ped[:, self.obs_len:]
            yield ped, neis, mask, meta

    def __len__(self):
        return len(self.loader)


class CXModel(CXWrap):
    def __call__(self, obs, neis_obs, mm, mask, closest, test=True, num_k=6):
        assert test and closest is None and num_k == 6, (test, closest, num_k)
        with torch.no_grad():
            P, _ = self.th0(obs, neis_obs, mm, mask, None, test=True, num_k=6); P = P.float().reshape(obs.shape[0], 6, -1, 2)
            if self.same:
                Q = P; STAT["n_reuse"] += int(P.shape[0])
            else:
                Q, _ = self.expert(obs, neis_obs, mm, mask, None, test=True, num_k=6); Q = Q.float().reshape(P.shape)
            y = self.gt.to(P.device).float(); t = cx_terms_traj(P, Q, y, m=CX_M)
            if CX_M > 1:
                fused = t["F"]                                                              # 칸 m개 융합 5칸(msel.fuse_m 과 같은 규칙)
            else:
                fused = torch.cat([P[:, :4], torch.where(t["has"][:, None, None], Q.gather(1, t["s"][:, None, None, None].expand(-1, 1, P.shape[2], 2)).squeeze(1), P[:, 4])[:, None]], 1)
            fused = torch.cat([fused, P[:, :1]], 1)                                         # 6칸(p1 복제) — minADE@6 = min(a, b) = r
            STAT["n"] += int(P.shape[0]); STAT["n_has"] += int(t["has"].sum()); STAT["r_sum"] += float(t["r"].sum()); STAT["e0_sum"] += float(t["e0"].sum())
        return fused, torch.zeros(P.shape[0], 6, device=P.device)


_orig_dump = om.dump_to_scenario_csv
_TH0 = {}


def dump(model, loader, motion_modes, obs_len, *a, **k):
    if "m" not in _TH0:
        import importlib
        hp_path = sys.argv[sys.argv.index("--hp_config") + 1]
        hs = importlib.util.spec_from_file_location("hp_config", hp_path); hp = importlib.util.module_from_spec(hs); hs.loader.exec_module(hp)
        from model import TrajectoryModel
        dev = next(model.parameters()).device
        m0 = TrajectoryModel(in_size=2, obs_len=obs_len, pred_len=int(sys.argv[sys.argv.index("--pred_len") + 1]), embed_size=hp.model_hidden_dim, enc_num_layers=2, int_num_layers_list=[1, 1],
                             heads=4, forward_expansion=2).to(dev)
        ck = torch.load(T0, map_location=dev); m0.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck); m0.eval()
        _TH0["m"] = m0; _TH0["same"] = Path(sys.argv[sys.argv.index("--checkpoint") + 1]).resolve() == Path(T0).resolve()
        print(f"[cx] θ0 적재 {T0} · 전문가 = θ0: {_TH0['same']} · 칸 수 m = {CX_M}", flush=True)
    w = CXModel(model, _TH0["m"], _TH0["same"])
    return _orig_dump(w, GTLoader(loader, w, obs_len), motion_modes, obs_len, *a, **k)


om.dump_to_scenario_csv = dump
if __name__ == "__main__":
    om.main()
    print(f"[cx] 채굴 r: 표본 {STAT['n']} · 전문가 칸 사용 {STAT['n_has']} · θ0 재사용 {STAT['n_reuse']} · 평균 r {STAT['r_sum'] / max(STAT['n'], 1):.5f} · 평균 e0 {STAT['e0_sum'] / max(STAT['n'], 1):.5f}", flush=True)
