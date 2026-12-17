"""TUTR 사이클 재학습 트레이너 — galtraj / wmemstra **공용** (감사 R5: train_cycle.py + train_cycle_mlp_margin*.py 통합).

  loss = reg(SmoothL1) + cls(CE)  [+ λ_C1 · margin(pred→GT 기동클러스터)  (method.c1 일 때, GAL tail 표본만)]

* method 는 --method 로 명시(폴백 없음). wmemstra 는 --c1_vocab 필수, galtraj 는 금지.
* 리샘플링(GALTraj §3.5)은 항상 ON — tail 의 정의가 여기서 나온다(C1 범위도 이 가중치>thresh).
* 옵티마이저는 매 사이클 새로(AdamW, lr=hp.lr, 스케줄 없음 — TUTR 원본과 동일). --init_ckpt 는 가중치만.
* hp(batch/lr/dist_threshold)는 --hp_config 로 dataset 별로 받는다(감사 M11: highd.py 하드코딩 제거).
* --seed 필수(감사 M12). 모든 값은 드라이버가 spec 에서 읽어 넘긴다 — 이 파일에 숫자 기본값 없음.
* 산출: <out>/best.pth (val minADE@K 최적), <out>/last.pth, <out>/best_ckpt.txt(epoch·val), <out>/train_log.jsonl
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

FEND = Path(__file__).resolve().parents[2]
if str(FEND) not in sys.path:
    sys.path.insert(0, str(FEND))
sys.path.insert(0, str(FEND / "predictor" / "tutr"))     # model_feat.py, galtraj_resampling.py
from predictor.percycle.c1_loss import (adaptive_lambda, assign_trainset, c1_margin,   # noqa: E402
                                        c1_selfcheck)
from predictor.percycle.c1_v6_adapter import (assign_trainset_v6, c1_margin_v6,          # noqa: E402
                                              c1_selfcheck_v6, load_vocab_v6)
from predictor.percycle.c1_safe import c1_safe_loss, c1_safe_selfcheck                    # noqa: E402
from predictor.percycle.c1_score import (build_remap, c1_score_loss, c1_score_selfcheck,   # noqa: E402
                                          gt_clusters as c1c_gt, mode_clusters)
from predictor.percycle.method_core import C1Scope                                                      # noqa: E402
from predictor.percycle.vocab_c1 import load_vocab as load_vocab_c1                                     # noqa: E402


def get_cls_label(gt, motion_modes):
    gt = gt.reshape(gt.shape[0], -1).unsqueeze(1)
    mm = motion_modes.reshape(motion_modes.shape[0], -1).unsqueeze(0)
    distance = torch.norm(gt - mm, dim=-1)
    return F.softmax(-distance, dim=-1), torch.argmin(distance, dim=-1)


@torch.no_grad()
def _mrisk_ped_feat(model, ped_obs: torch.Tensor, motion_modes: torch.Tensor) -> torch.Tensor:
    """model_feat.py:77-86 과 **같은 식**으로 ped_feat [B,K,E] 를 만든다.

    model_feat.py 를 건드리지 않고 cls_head 입력을 detach 하기 위해 필요하다
    (그 파일은 CP 라벨 생성기 dump_pred_cp.py:158 도 import 한다).

    ★ **eval 모드 + no_grad** 로 돈다. mode_encoder 의 TransformerBlock 에 Dropout(0.1) 이 있어
      train 모드로 다시 돌리면 학습 경로의 scores 와 다른 dropout 표본이 나온다(실측 최대차 7.99).
      어차피 출력을 detach 해 쓰므로 backward 그래프도 필요 없다 — 메모리·연산 둘 다 절약된다."""
    was_train = model.training
    model.eval()
    try:
        B, K = ped_obs.shape[0], motion_modes.shape[0]
        seq = torch.cat((ped_obs.unsqueeze(1).repeat(1, K, 1, 1),
                         motion_modes.unsqueeze(0).repeat(B, 1, 1, 1)), dim=-2).reshape(B, K, -1)
        return model.mode_encoder(model.embedding(seq))
    finally:
        if was_train:
            model.train()


@torch.no_grad()
def mrisk_val_cos(R, phi, motion_modes, val_loader, device, obs_len, pred_len, args, full: bool = False):
    """MRisk R 의 **held-out** 진단. 기본은 표본 내 순위 상관(cos) 하나.

    full=True 면 (cos, gt_pct) 를 준다. gt_pct = GT 최근접 모드의 위험 분위(0=가장 안전, 0.5=무정보).
    ★ cos 은 200 후보 **전체 평균**이라 회피 압력이 실제로 작동하는 한 점(정답 기동)을 보지 못한다 —
      실측으로 cos(val) +0.50 인데 gt_pct 0.488(무정보)인 R 이 게이트를 통과했다."""
    from predictor.percycle.maneuver_risk import prepare_target, risk_targets, selfcheck
    from predictor.percycle.maneuver_risk_adapter import tutr_parts, tutr_cls_dist
    was_train = R.training; R.eval(); acc, n, pacc = 0.0, 0, 0.0
    K = motion_modes.shape[0]
    for b in val_loader:
        ped, neis, mk = b[0].to(device), b[1].to(device), b[2].to(device)
        ego, nei, nm, nf = tutr_parts(ped, neis, mk, obs_len)
        tg = risk_targets(motion_modes.unsqueeze(0).expand(ped.shape[0], -1, -1, -1), nf,
                          obs_len, pred_len, args.mrisk_feat)
        tg, _ = prepare_target(tg, bool(args.mrisk_center), bool(args.mrisk_sample_weight))
        r, _ = R(phi, ego, nei, nm)
        acc += selfcheck(r, tg)["cos"] * ped.shape[0]; n += ped.shape[0]
        if full:
            g = tutr_cls_dist(ped[:, obs_len:], motion_modes).argmin(-1)
            pacc += float(((r < r.gather(1, g[:, None])).sum(1).float() / (K - 1)).sum())
    if was_train:
        R.train()
    c = acc / max(n, 1)
    return (c, pacc / max(n, 1)) if full else c


@torch.no_grad()
def mrisk_grid(motion_modes, neis, obs_len, pred_len, src, goals, shape=None, nb_mode="cv",
               field=None, mask=None, gate_mode="field", gate_cal=None):
    """RHP 위험 격자 → (grid [B,K,P,C], gate [B] 또는 None).
    ★ 학습·검증이 **같은 함수**를 쓴다(train/test 불일치 방지).

    field(FieldRisk)를 주면 src 와 무관하게 **R 의 장**을 채널로 쓴다 — 이때 질의점은
    디코드된 후보가 아니라 **고정 200 모드**다. 변조가 `cls_head` **앞**에서 일어나므로
    그 시점에 디코드된 궤적이 존재하지 않기 때문이다. 게이트도 같은 diag 에서 나온다.
    """
    from predictor.percycle.cp_risk import cp2d, o_risk2d, s_risk2d
    from predictor.percycle.maneuver_risk import NeighborForecast, nb_swap_future
    B, K = neis.shape[0], motion_modes.shape[0]
    if field is not None:
        from predictor.percycle.maneuver_risk import field_gate, scene_gate, calib_gate, SceneRisk
        from predictor.percycle.maneuver_risk_adapter import tutr_h_parts
        if getattr(field, "npc", False):
            # ★2026-09-24 npc 별 R — r_grid [B,7,N,P,4](mean·conf·p0·npc유효), 게이트는 npc 판 s(x)
            from predictor.percycle.maneuver_risk_npc import npc_grid, calib_gate_npc
            ch, dg = npc_grid(field, neis, mask, obs_len)
            if gate_mode == "calib":
                assert gate_cal is not None, "gate_mode=calib 인데 gate_cal 이 없다"
                return ch, calib_gate_npc(dg, gate_cal)
            return ch, None
        _, _, nmk = tutr_h_parts(neis[:, :, :obs_len], mask)
        if isinstance(field, SceneRisk):
            # ★ 장면 조건부 — 질의 궤적이 없다. 출력 [B,P,3], 게이트는 conf 만(spread 정의 불가).
            with torch.no_grad():
                _, dg = field(neis[:, 0, :obs_len].float(), neis[:, 1:, :obs_len].float(), nmk)
            ch = torch.stack([dg["mean"], dg["conf"], dg["p0"]], -1)      # [B,P,3]
            if gate_mode == "calib":
                # 보정 고정 게이트(2026-09-22) — τ·κ·채널통계는 R 체크포인트의 gate_cal 에서 온다.
                assert gate_cal is not None, "gate_mode=calib 인데 gate_cal 이 없다 — R 체크포인트에 gate_cal 이 필요하다"
                return ch, calib_gate(dg, gate_cal)
            return ch, (scene_gate(dg) if gate_mode == "field" else None)
        q = motion_modes[None].expand(B, -1, -1, -1)
        with torch.no_grad():
            # ★ 예측 손실이 R 로 흐르면 R 이 cp_field 근사기이기를 그만둔다 — 증류를 보존하려면
            #   여기서 끊는다. 기존 격자(cp2d/o_risk)도 상수였으므로 동작 규약이 같다.
            _, dg = field(q, neis[:, 0, :obs_len].float(), neis[:, 1:, :obs_len].float(), nmk)
        ch = torch.stack([dg["mean"], dg["conf"], dg["p0"]], -1)          # [B,K,P,3]
        # gate_mode="none" 이면 게이트를 끈다(2026-09-21 사용자 요청, 변조 최적점 탐색용).
        #   기본 "field" 는 기존 동작과 **완전히 동일**하다 — 기존 arm 은 영향받지 않는다.
        return ch, (field_gate(dg) if gate_mode == "field" else None)
    with torch.no_grad():
        if nb_mode == "cv":
            _f = NeighborForecast.const_vel(neis[:, 1:, :obs_len].float(), pred_len)
            nn_ = nb_swap_future(neis.float(), _f, obs_len, pred_len)
        else:
            nn_ = neis.float()
        nbm = nn_[:, None].expand(-1, K, -1, -1, -1).reshape(B * K, *nn_.shape[1:])
    cd = motion_modes[None].expand(B, -1, -1, -1).reshape(B * K, pred_len, 2)
    srp = orp = None
    if shape is not None:
        srp, orp = shape()            # RHP risk_para[0:7] / [7:11]
    ch = []
    if src in ("cp2d", "both", "rhp3", "rhpraw"):
        ch.append(cp2d(cd, nbm, obs_len=obs_len, pred_len=pred_len, feat="prof").reshape(B, K, pred_len))
    if src in ("oraw", "rhpraw"):
        # 포화 전 중간량 — (최소접근거리 dm, 도달시간 td). exp 로 뭉개기 전이라 정보 손실이 없다.
        #   실측(2026-09-20): prof 는 양끝몰림 0.882(사실상 이진), raw 는 dm 0.263 / td 0.504
        ch.append(o_risk2d(cd, nbm, obs_len=obs_len, pred_len=pred_len,
                           nb_mode="cv", feat="raw").reshape(B, K, pred_len, 2))   # raw 는 형상 무관
    if src in ("rhp", "rhp3"):
        ch.append(s_risk2d(cd, nbm, obs_len=obs_len, pred_len=pred_len, nb_mode="cv",
                           feat="prof", branch="shrp2", rp=srp).reshape(B, K, pred_len))
    if src in ("orisk", "both", "rhp", "rhp3"):
        ch.append(o_risk2d(cd, nbm, obs_len=obs_len, pred_len=pred_len, nb_mode="cv",
                           feat="prof", rp=orp).reshape(B, K, pred_len))
    ch = [c if c.dim() == 4 else c[..., None] for c in ch]
    if goals:
        mv = torch.cat([motion_modes[:, :1] * 0, motion_modes[:, 1:] - motion_modes[:, :-1]], 1)
        ch.append(torch.cat([motion_modes, mv], -1)[None].expand(B, -1, -1, -1))     # RHP ego_goals
    return torch.cat(ch, -1), None


def mod_past(model, mod, neis_obs):
    """(2026-09-27) npc 변조 토큰용 과거 임베딩 [B,N-1,2E] = [ego ‖ 이웃 i] (백본 nei_embedding). 이웃 축은 R/r_grid 와 같은 neis[:,1:]."""
    if getattr(mod, "past_src", "backbone") == "r":
        fi = getattr(getattr(mod, "_r_ref", None), "_fi", None)      # mrisk_grid → npc_grid 가 방금 보관한 R 내부 fi (no_grad)
        assert fi is not None and fi.shape[0] == neis_obs.shape[0] and fi.shape[1] == neis_obs.shape[1] - 1, \
            f"R fi 없음/모양 불일치 {None if fi is None else tuple(fi.shape)} vs neis {tuple(neis_obs.shape)}"
        return fi.float()
    e = model.nei_embedding(neis_obs.reshape(neis_obs.shape[0], neis_obs.shape[1], -1)).float()   # [B,N,E]
    return torch.cat([e[:, :1].expand(-1, e.shape[1] - 1, -1), e[:, 1:]], -1)


def mrisk_forward(model, ped_obs, neis_obs, mask, motion_modes, mod, rgrid,
                  closest=None, test=False, num_k=6, gate=None, rec=None, keep_top=0, aux=None):
    """변조 forward. model_feat.py 무수정 — 하위 모듈을 직접 호출한다.
    closest 가 있으면 학습 경로, test=True 면 추론 경로. **둘 다 같은 ped_feat' 를 쓴다.**"""
    B, K = ped_obs.shape[0], motion_modes.shape[0]
    # ★ keep_top 은 모듈에 붙여 둔다 — 학습·검증·평가 호출부 3 곳이 인자를 따로 넘기다
    #   어긋나는 것을 막는다(호출부에서 명시로 넘기면 그쪽이 우선).
    keep_top = int(keep_top) or int(getattr(mod, "keep_top", 0) or 0)
    seq = torch.cat((ped_obs.unsqueeze(1).repeat(1, K, 1, 1),
                     motion_modes.unsqueeze(0).repeat(B, 1, 1, 1)), dim=-2).reshape(B, K, -1)
    feat = model.mode_encoder(model.embedding(seq))                       # 변조 전 ped_feat [B,K,E]
    _pk = {"past": mod_past(model, mod, neis_obs)} if int(getattr(mod, "past_dim", 0) or 0) > 0 else {}
    if aux is not None:
        aux["past"] = _pk.get("past")
        aux["feat"] = feat                    # ★2026-09-23 L_dir 용 — 호출부가 detach 해서 쓴다
    if rec is not None:
        pf, _hor, _rn = mod(feat, rgrid.to(torch.float32), gate=gate, return_rec=True)
        rec["hor"], rec["rn"] = _hor, _rn      # 호출부가 받아갈 자리(dict in-place)
    elif keep_top > 0:
        # ★2026-09-22 사용자 지시(제안 2) — **상위 keep_top 개 모드에는 변조를 걸지 않는다**.
        #   순위는 변조 전 점수로 정한다(변조 후 점수로 정하면 순환이다).
        _pf0 = feat
        with torch.no_grad():
            _s0 = model.cls_head(_pf0).squeeze(-1)                       # [B,K]
            _ti = _s0.topk(min(int(keep_top), _s0.shape[-1]), dim=-1).indices
        _d = mod(_pf0, rgrid.to(torch.float32), gate=gate, **_pk) - _pf0
        _msk = torch.ones_like(_s0).scatter_(1, _ti, 0.0)[..., None].to(_d.dtype)
        pf = _pf0 + _d * _msk
    else:
        pf = mod(feat, rgrid.to(torch.float32), gate=gate, **_pk)
    scores = model.cls_head(pf).squeeze(-1)
    bi = torch.arange(B, device=pf.device)
    if test:
        ti = torch.topk(scores, k=num_k, dim=-1).indices
        bx = bi.unsqueeze(1).repeat(1, num_k).reshape(-1)
        tf = pf[bx, ti.reshape(-1)].view(B, num_k, -1)
        return model.reg_head(model.spatial_interaction(tf, neis_obs, mask)), scores, None
    z = pf[bi, closest.long()]
    return model.reg_head(model.spatial_interaction(z.unsqueeze(1), neis_obs, mask).squeeze(1)), scores, z


@torch.no_grad()      # ★2026-09-22: 검증에 기울기 추적이 켜져 있어 OOM(같은 파일의 다른 평가 함수 3개는 이미 붙어 있다)
def eval_val_minade(model, val_loader, motion_modes, obs_len, pred_len, device, num_k,
                    mod=None, mod_cfg=None, rv2=None, pre_fwd=None, safe_out=None, nb_fn=None, nbR_on=False, rhp_head=None):
    """추론 경로(test=True, top-k) 그대로 → (overall, top10%, top1%) minADE@K. nb_fn: (2026-10-03 v8) 이웃 자기-전개 → R 입력.
    ★ mod 가 주어지면 **학습과 같은 변조 경로**로 디코딩한다 — 안 하면 train/test 불일치다."""
    was_train = model.training; model.eval()
    h_was = rhp_head.training if rhp_head is not None else None                     # (2026-10-05 P3) rhp_head 를 주면 검증 동안 RHP 주입 dropout 끔
    if rhp_head is not None:
        rhp_head.eval()
    mwas = mod.training if mod is not None else False
    if mod is not None:
        mod.eval()
    _fld = (mod_cfg or {}).get("field")
    fwas = _fld.training if _fld is not None else False
    if _fld is not None:
        _fld.eval()
    allmin = []
    for batch in val_loader:
        ped, neis, mask = batch[0].to(device), batch[1].to(device), batch[2].to(device)
        _nbk = {}
        _R = (batch[-2].to(device).float(), batch[-1].to(device)) if nbR_on else None      # (clean V8) R 이웃 lastframe_k4
        if globals().get("_RV2U_NB_SRC", "none") == "gtfut" and _R is not None and rv2 is not None:   # (2026-10-07 teacher 관문) 검증도 이웃 정답 미래(상한). main 이 전역에 기록
            _nbk = {"nb_fut": _R[0][:, 1:, obs_len:obs_len + rv2.P], "neis_R": (_R[0][:, :, :obs_len], _R[1])}
        if nb_fn is not None and rv2 is not None and getattr(rv2, "universal", False):     # (2026-10-03 v8) 검증도 같은 R 입력
            _np_, _pi_, _ = nb_fn(ped[:, :obs_len], *((_R[0][:, :, :obs_len], _R[1]) if _R is not None else (neis[:, :, :obs_len], mask))); _nbk = {"nb_pred": _np_, "nb_pi": _pi_}
            if _R is not None: _nbk["neis_R"] = (_R[0][:, :, :obs_len], _R[1])
        if pre_fwd is not None:
            pre_fwd(neis[:, :, :obs_len], mask, ped[:, :obs_len])                        # (2026-09-30 RHP 위에 ours) 주입 arm
        if rv2 is not None:                  # (2026-09-29) R_v2(TUTR) — 학습과 같은 변조 경로
            from predictor.percycle.rv2_tutr import rv2_forward
            from predictor.percycle.rv2u_tutr import rv2u_forward
            _fw = rv2u_forward if getattr(rv2, "universal", False) else rv2_forward
            _cx = {} if (safe_out is not None and getattr(rv2, "universal", False)) else None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_trajs, _, _ = _fw(model, ped[:, :obs_len], neis[:, :, :obs_len], mask, motion_modes, rv2,
                                       test=True, num_k=num_k, **({"ctx": _cx} if _cx is not None else {}), **_nbk)
            if _cx is not None and _cx.get("lg_g") is not None:                       # (2026-10-02 체크포인트 선택 규약) val 안전 지표: top-1 의 범위 밖(φmax>0.5) 비율·CP_max
                from predictor.percycle.maneuver_risk_npc import cp_field_for as _cff
                _cfn = lambda *a_: _cff(getattr(rv2, "cp_kernel", "npc"), *a_)                # (2026-10-02 ①) R 과 같은 커널
                _B = ped.shape[0]; _t1 = pred_trajs.float().reshape(_B, num_k, pred_len, 2)[:, 0]
                _nm = _cx["nm"]; _N = _nm.shape[1]
                if _N > 0 and bool(_nm.any()):
                    _cp = _cfn(_t1, (_R[0] if _R is not None else neis)[:, 1:1 + _N, obs_len:obs_len + pred_len].float(), _nm, obs_len, pred_len)      # [B,N,P] (clean V8: R 이웃 미래)
                    _pg = _cx["lg_g"].detach().float().softmax(-1)
                    _up = torch.cat([rv2.edges.to(_pg), torch.ones(1, device=_pg.device, dtype=_pg.dtype)])
                    if getattr(rv2, "risk_target", "") == "qhinge":                                           # (2026-10-02 ④) 이진 φmax = 1[top-1 최악 셀 위반>0]
                        _pm = ((_cp - rv2.rng_hi(_pg)).clamp(min=0.0) > 0).float().masked_fill(~_nm[:, :, None], 0.0).amax((-1, -2))
                    else:
                        _x = (_cp[..., None] - _up).clamp(min=0.0); _phi = rv2.rng_phi_fn(_x)                     # (2026-10-02) 손실과 같은 φ(cspf|hinge)
                        _pm = (_pg * _phi).sum(-1).masked_fill(~_nm[:, :, None], 0.0).amax((-1, -2))               # [B] φmax
                    _has = _nm.any(1)
                    safe_out.setdefault("phimax", []).append(_pm[_has].cpu()); safe_out.setdefault("cpmax", []).append(_cp.masked_fill(~_nm[:, :, None], 0.0).amax((-1, -2))[_has].cpu())
        elif mod is not None:
            with torch.autocast("cuda", enabled=False):
                rg, _gate = mrisk_grid(motion_modes, neis, obs_len, pred_len, mask=mask, **mod_cfg)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_trajs, _, _ = mrisk_forward(model, ped[:, :obs_len], neis[:, :, :obs_len], mask,
                                                 motion_modes, mod, rg, test=True, num_k=num_k, gate=_gate)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_trajs, _ = model(ped[:, :obs_len], neis[:, :, :obs_len], motion_modes, mask, None, test=True, num_k=num_k)
        pt = pred_trajs.float().reshape(pred_trajs.shape[0], num_k, pred_len, 2)
        gt = ped[:, obs_len:obs_len + pred_len].float()
        allmin.append(torch.norm(pt - gt.unsqueeze(1), dim=-1).mean(-1).min(1).values.cpu())
    if was_train:
        model.train()
    if rhp_head is not None:
        rhp_head.train(h_was)
    if mod is not None and mwas:
        mod.train()
    if _fld is not None and fwas:
        _fld.train()
    v = torch.cat(allmin); vs = torch.sort(v, descending=True).values; n = v.numel()
    return v.mean().item(), vs[:max(1, n // 10)].mean().item(), vs[:max(1, n // 100)].mean().item()


@torch.no_grad()      # ★2026-09-22: 검증에 기울기 추적이 켜져 있어 OOM(같은 파일의 다른 평가 함수 3개는 이미 붙어 있다)
def eval_val_safety(model, val_loader, motion_modes, obs_len, pred_len, device, num_k, dt,
                    ttc_thr: float = 3.0, mod=None, mod_cfg=None):
    """**전 표본** 안전 지표 — 추론 경로 그대로. (highrisk%, falserisk%, ttc_q10)

    왜 새로 다나 — 기존 `eval_val_minade` 의 top10%/top1% 는 **minADE 상위 꼬리의 평균**이지
    안전 지표가 아니다(정확도 꼬리다). `tutr_eval.py` 의 TTC 지표도 `et1 = ade >= q99` 로
    minADE 상위 1% 표본에만 건다. 안전을 겨냥하려면 전 표본에서 재야 한다.

      highrisk  : P( 예측 top-1 의 min-TTC < thr )        낮을수록 안전
      falserisk : P( 예측은 위험 ∧ GT 는 안전 )            환각 위험. 낮을수록 좋다
      ttc_q10   : 예측 min-TTC 의 하위 10% 분위(유한값만)  높을수록 안전

    `min_ttc` 는 `tutr_eval.py` 의 것을 그대로 쓴다(단일 소스). 이웃 유효성 판정도 그 파일과
    같은 식(`abs().sum(-1) > 1e-6`)이라 표 숫자와 정의가 어긋나지 않는다 — 센티넬 이웃은
    거리가 1e9 라 TTC 가 커져 위험으로 잡히지 않으므로 무해하다.
    """
    from predictor.percycle.tutr_eval import min_ttc
    was_train = model.training; model.eval()
    mwas = mod.training if mod is not None else False
    if mod is not None:
        mod.eval()
    _fld = (mod_cfg or {}).get("field")
    fwas = _fld.training if _fld is not None else False
    if _fld is not None:
        _fld.eval()
    pt_, gt_ = [], []
    for batch in val_loader:
        ped, neis, mask = batch[0].to(device), batch[1].to(device), batch[2].to(device)
        if mod is not None:
            with torch.autocast("cuda", enabled=False):
                rg, _gate = mrisk_grid(motion_modes, neis, obs_len, pred_len, mask=mask, **mod_cfg)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_trajs, _, _ = mrisk_forward(model, ped[:, :obs_len], neis[:, :, :obs_len], mask,
                                                 motion_modes, mod, rg, test=True, num_k=num_k, gate=_gate)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_trajs, _ = model(ped[:, :obs_len], neis[:, :, :obs_len], motion_modes, mask,
                                      None, test=True, num_k=num_k)
        pt = pred_trajs.float().reshape(pred_trajs.shape[0], num_k, pred_len, 2)
        gt = ped[:, obs_len:obs_len + pred_len].float()
        nb = neis[:, 1:, obs_len:obs_len + pred_len, :2].float()
        valid = (nb.abs().sum(-1) > 1e-6)
        pt_.append(min_ttc(pt[:, 0], nb, valid, dt).cpu())
        gt_.append(min_ttc(gt, nb, valid, dt).cpu())
    if was_train:
        model.train()
    if mod is not None and mwas:
        mod.train()
    if _fld is not None and fwas:
        _fld.train()
    p, g = torch.cat(pt_), torch.cat(gt_)
    ph, gh = p < ttc_thr, g < ttc_thr
    fin = torch.isfinite(p)
    return {"highrisk": float(ph.float().mean()) * 100,
            "falserisk": float((ph & ~gh).float().mean()) * 100,
            "ttc_q10": float(p[fin].quantile(0.1)) if bool(fin.any()) else float("nan"),
            "gt_highrisk": float(gh.float().mean()) * 100}


def _load_hp(path: Path):
    spec = importlib.util.spec_from_file_location("hp_config", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    # ★method 목록과 "C1 을 쓰는가"는 method.yaml 이 원본이다. 하드코딩하면 새 method 를 추가할 때마다
    #   여기서 막힌다(실측: 2026-09-13 `ours` 가 argparse 에서 거부돼 cycle1 이 통째로 날아갔다).
    from predictor.percycle.spec import load_spec as _ls
    _M = _ls().m["methods"]
    ap.add_argument("--method", required=True, choices=sorted(_M))
    ap.add_argument("--tutr_dir", type=Path, required=True)
    ap.add_argument("--hp_config", type=Path, required=True, help="TENG/config/{highd,ind,lis}.py")
    ap.add_argument("--dataset_name", required=True, help="<data_dir>/<name>_{train,val}.pkl 이 이미 있어야 한다")
    ap.add_argument("--data_dir", type=Path, default=None,
                    help="pkl 디렉터리(2026-09-17: 드라이버가 arm 안 <cycle>/dataset 을 준다). 비우면 TENG/dataset (옛 공유 폴더)")
    ap.add_argument("--init_ckpt", type=Path, required=True, help="가중치만 로드(옵티마이저 새로)")
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--motion_modes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--num_k", type=int, required=True)
    # (2026-10-15 사용자: vanilla 이후 best = val minADE@5) val 지표·best 선정에만 쓰는 K. 0 = num_k(기존 동작). 채굴·rv2 등 다른 곳의 num_k 는 그대로
    ap.add_argument("--val_k", type=int, default=0)
    ap.add_argument("--obs_len", type=int, required=True)
    ap.add_argument("--pred_len", type=int, required=True)
    ap.add_argument("--val_band", type=float, default=0.01, help="(2026-10-02 safe_band) val minADE 동률 범위: best + band 안의 epoch 중 val 안전 지표 최소를 채택")
    ap.add_argument("--val_safe_metric", default="range", choices=["range", "cpmax"], help="(2026-10-02) safe_band 의 안전 지표: range = top-1 범위 밖(φmax>0.5) 비율 | cpmax = top-1 CP_max 평균 (둘 다 rv2 범용판 필요)")
    ap.add_argument("--val_select", choices=["overall", "tail10", "tail1", "safe_band",
                                             "falserisk", "highrisk", "last"], required=True,
                    help="best 체크포인트 선택 기준. overall/tail10/tail1 = minADE 계열, "
                         "falserisk/highrisk = **전 표본 안전 지표**(--mrisk_eval_safety 필요). "
                         "last = **선택기를 끈다** — 마지막 에폭을 저장한다. 선택이 만드는 교란이 사라지고 "
                         "후반30 평균과 같은 구간을 대표한다. "
                         "★설계 B 실측: minADE 로 고르면 변조가 아직 꺼진 초기 에폭(best_ep 1~16)을 "
                         "집는다 — 변조가 켜지면 정확도가 나빠지므로 선택기가 그걸 피한다")
    # --c1_grad_scale 제거(2026-09-15): schema 4 의 크기보정은 §9.5 에서 폐기됐고,
    #   schema 5/6 재작성 때 적용부(`pc_w * scale_preserve`)가 사라졌는데 **선언만 남아**
    #   args.c1_grad_scale 을 아무도 읽지 않는 死flag 가 됐다(= within_steps 사고와 같은 종류:
    #   넘겨도 조용히 무시되니 "켰다"고 믿게 된다). method.yaml 의 c1.grad_scale 은
    #   schema 4 호환용 잔존 키로만 남는다.
    # GALTraj resampling
    ap.add_argument("--tail_ratio", type=float, required=True)
    ap.add_argument("--mine_num_k", type=int, required=True)
    ap.add_argument("--weight_decay_resample", type=float, required=True)
    ap.add_argument("--tail_boost", type=float, required=True)
    ap.add_argument("--min_weight", type=float, required=True)
    ap.add_argument("--max_weight", type=float, required=True)
    # C1
    ap.add_argument("--c1_vocab", type=Path, default=None)
    ap.add_argument("--c1_lambda", type=float, default=None)
    ap.add_argument("--c1_margin", type=float, default=None)
    ap.add_argument("--c1_warmup", type=int, default=None)
    ap.add_argument("--c1_weight_thresh", type=float, default=None)
    ap.add_argument("--c1_scope", choices=["tail_focal", "all"], default="tail_focal",
                    help="tail_focal=리샘플러 tail 표본만(기본) / all=배치 전 표본에 대조 손실")
    # C1 schema 5 (GMM 사후 log p + 적응 λ). δ 는 어휘 파일에서 읽는다.
    ap.add_argument("--c1_lambda_target", type=float, default=None,
                    help="λ_eff = target·‖∂reg/∂θ‖/‖∂C1/∂θ‖. 주면 적응 모드(고정 --c1_lambda 무시)")
    ap.add_argument("--c1_lambda_ema", type=float, default=0.9)
    ap.add_argument("--c1_lambda_every", type=int, default=50)
    ap.add_argument("--c1_lambda_freeze", action="store_true",
                    help="λ 를 **첫 측정 한 번만** 잡고 동결. 적응 제어기(역이득·상한없음·EMA 지연)의 "
                         "런 내 27~96배 변동을 없애면서, 도메인별 ‖∂reg‖/‖∂c1‖ 차이(실측 16배)는 "
                         "반영한다 — 고정값을 손으로 정하는 것보다 이식성이 좋다")
    # C1 v6 (인수분해 어휘). 기본은 v5 — 기존 arm 재현이 바뀌지 않는다.
    ap.add_argument("--c1_version", choices=["v5", "v6"], default="v5",
                    help="v5=schema5 GMM 사후(부호 무관) / v6=인수분해 M·L·T·V 구간 마진")
    ap.add_argument("--c1_target", choices=["closest", "score_top1"], default="closest",
                    help="C1 을 걸 궤적. closest=GT최근접 모드 디코드(v5 관행) / "
                         "score_top1=score 1위 모드 디코드(v6′, 실제 배포되는 예측)")
    # C1_c — score 헤드 기동 감독 (궤적이 아니라 분류 헤드에 건다). 기존 C1 과 **독립**이다.
    ap.add_argument("--c1c_vocab", type=Path, default=None,
                    help="C1_c 어휘(= C2 와 같은 것). 주면 켜진다")
    ap.add_argument("--c1c_lambda_target", type=float, default=None,
                    help="λ = target·‖∂reg‖/‖∂C1_c‖. 1 회 측정 후 동결(--c1c_lambda_freeze)")
    ap.add_argument("--c1c_lambda", type=float, default=None, help="고정 λ (target 미지정 시)")
    ap.add_argument("--c1c_lambda_freeze", action="store_true")
    ap.add_argument("--c1c_scope", choices=["tail_focal", "all"], default="tail_focal")
    # C1_s — 안전 충실도(마찰원 S). score 헤드에 건다. 기존 C1·C1_c 와 독립.
    ap.add_argument("--c1s_enable", action="store_true")
    ap.add_argument("--c1s_dt", type=float, default=None, help="도메인 dt (S 계산에 필수)")
    ap.add_argument("--c1s_tau", type=float, default=0.02)
    ap.add_argument("--c1s_agg", default="mean", choices=["mean", "q75", "q90", "max"])
    ap.add_argument("--c1s_pool", type=int, default=None, help="재순위 후보 수 (기본 num_k)")
    ap.add_argument("--c1s_lambda_target", type=float, default=None)
    ap.add_argument("--c1s_lambda", type=float, default=None)
    ap.add_argument("--c1s_lambda_freeze", action="store_true")
    ap.add_argument("--c1s_scope", choices=["tail_focal", "all"], default="tail_focal")
    ap.add_argument("--c1_factor_weights", default=None,
                    help="v6 인수 가중 'M:1,L:2,T:1,V:1' (기본 전부 1)")
    # ── CP 대조(최유민 2026 재현). 난이도 = vanilla 예측 씬 CP_max, 손실은 bottleneck z 에 건다 ──
    ap.add_argument("--cpcl_enable", action="store_true")
    ap.add_argument("--cpcl_csv", type=Path, default=None, help="dump_pred_cp.py 산출 CSV")
    ap.add_argument("--cpcl_tutr_roots", nargs="+", default=None,
                    help="get_data_pkl 에 준 --train 루트들 (샘플 순서 재현용)")
    ap.add_argument("--cpcl_lambda", type=float, default=0.5)     # 원본 λ
    ap.add_argument("--cpcl_mode", type=str, default="cp", help="cp(현행 c1cp) | A | B | C — c1_cp_maneuver (2026-09-16)")
    ap.add_argument("--cpcl_vocab", type=str, default="", help="C2 v6 어휘. mode!=cp 면 필수")
    ap.add_argument("--cpcl_anchor_gamma", type=float, default=1.0)
    ap.add_argument("--cpcl_lambda_m", type=float, default=0.5)
    ap.add_argument("--cpcl_tau", type=float, default=0.5)        # 원본 τ
    ap.add_argument("--cpcl_pos_delta", type=float, default=0.33)  # 원본 θ_p
    ap.add_argument("--cpcl_neg_delta", type=float, default=0.33)  # 원본 θ_n
    ap.add_argument("--cpcl_min_path", type=float, default=0.0,
                    help="pkl 의 동적 agent 필터와 **같은 값**. build_cp_index 가 샘플 순서를 재현할 때 쓴다")
    # 2026-09-17 C2 v6 기동 멤버십 손실 — 예측 궤적 ŷ 에, tail(리샘플러 가중치 > thresh) 표본만 (predictor/percycle/c2_membership_loss.py)
    ap.add_argument("--c2m_enable", action="store_true", help="C2 v6 기동 멤버십 손실(예측 궤적, tail)")
    ap.add_argument("--c2m_vocab", type=str, default="", help="데이터셋 C2 v6 어휘(생성 가이던스와 동일 파일)")
    ap.add_argument("--c2m_margin", type=float, default=-1.0, help="δ. 음수면 어휘 파일의 margin(GT gap q0.10)")
    ap.add_argument("--c2m_rho", type=float, default=0.5, help="λ_M = ρ·‖∂reg/∂ŷ‖/‖∂J/∂ŷ‖")
    ap.add_argument("--c2m_lambda_ema", type=float, default=0.9)
    ap.add_argument("--c2m_lambda_every", type=int, default=50)
    ap.add_argument("--c2m_weight_thresh", type=float, default=1.0, help="tail = 리샘플러 가중치 > 이 값")
    # 2026-09-17 범용 기동 집합 손실(MSL): tail 표본의 후보 집합(pool 모드 디코드)에 커버리지 힌지 + 점수 순위 대조 (predictor/percycle/maneuver_set_loss.py)
    ap.add_argument("--mrisk_enable", action="store_true", help="MRisk 기동 공간 조건부 위험 장(c1cp 대체). 학습 전용")
    ap.add_argument("--mrisk_beta", type=float, default=1.0, help="회피 강도. cls 타깃 softmax(-dist - beta*r)")
    ap.add_argument("--mrisk_width", type=int, default=64)
    ap.add_argument("--mrisk_pool_heads", type=int, default=4, help="ego-query attention head 수(social_decoder 와 동일)")
    ap.add_argument("--mrisk_feat", type=str, default="meanmax", help="cp2d feat — meanmax|max|mean|prof(시점별)")
    ap.add_argument("--mrisk_r_loss", type=str, default="mse", choices=["mse", "mse_rank", "rank"],
                    help="R 적합 손실. r 은 전부 상대 순위로 쓰이는데 MSE 는 값을 맞춘다(C1)")
    ap.add_argument("--mrisk_r_rank_w", type=float, default=1.0, help="mse_rank 에서 순위 항 가중")
    ap.add_argument("--mrisk_r_select", type=str, default="cos", choices=["cos", "gtpct"],
                    help="조기종료·게이트 지표. cos=200 후보 전체 / gtpct=정답 기동 한 점(낮을수록 좋음)")
    ap.add_argument("--mrisk_r_epochs", type=int, default=200, help="R 사전학습 epoch **상한**. 실제 종료는 val 조기종료")
    ap.add_argument("--mrisk_r_patience", type=int, default=25, help="val cos 가 이만큼 연속 미갱신이면 중단하고 최고 시점 복원")
    ap.add_argument("--mrisk_r_ckpt", type=str, default="",
                    help="사전학습된 R 을 불러와 사전학습을 건너뛴다(스윕용). R 은 시드 고정이라 β/τ/λ 와 무관하게 동일하다")
    ap.add_argument("--mrisk_r_lr", type=float, default=2e-3)
    ap.add_argument("--mrisk_warmup", type=int, default=0, help="회피 압력을 넣기 시작하는 epoch")
    ap.add_argument("--mrisk_mechanism", type=str, default="soft_label", choices=["soft_label", "kl"],
                    help="회피 기전. soft_label=cls 타깃 수정(기전1) | kl=KL(q‖softmax(scores))(기전3)")
    ap.add_argument("--mrisk_kl_tau", type=float, default=0.1, help="기전3 q=softmax(−r/tau) 의 온도")
    ap.add_argument("--mrisk_kl_lambda_target", type=float, default=0.10, help="기전3 기울기 균형 목표비(c1s 규약)")
    ap.add_argument("--mrisk_kl_pool", type=int, default=200, help="기전3 KL 대상 후보 수")
    ap.add_argument("--mrisk_kl_detach", type=int, default=0,
                    help="기전3 기울기를 cls_head 로만(ped_feat detach). 인코더에서 cls 와 다투는 것을 막는다")
    ap.add_argument("--mrisk_hinge", action="store_true",
                    help="기전4 — L += lam * mean_t [cp_t(pred) - cp_t(GT)]_+ . R/T 없이 목적함수만 검증")
    ap.add_argument("--mrisk_hinge_rho", type=float, default=0.25, help="무차원 기울기 비율(c2m 과 같은 규약)")
    ap.add_argument("--mrisk_hinge_ema", type=float, default=0.9)
    ap.add_argument("--mrisk_hinge_every", type=int, default=50)
    ap.add_argument("--mrisk_hinge_lam_max", type=float, default=1.0,
                    help="상한 없으면 위반이 드물 때 lam 폭주(09-17 cov 프로브 실측)")
    ap.add_argument("--mrisk_hinge_warmup", type=int, default=0)
    ap.add_argument("--mrisk_rank", action="store_true",
                    help="기전5 — 이중 힌지를 점수 경로에 건다. pool 을 디코딩해 순위를 바꾼다")
    ap.add_argument("--mrisk_rank_pool", type=int, default=20,
                    help="재순위 대상 = score 상위 J. 20~30 이 전환점(실측: GT 포함률 0.905/0.959)")
    ap.add_argument("--mrisk_rank_margin", type=float, default=0.0)
    ap.add_argument("--mrisk_rank_target", type=float, default=0.25, help="무차원 기울기 비율")
    ap.add_argument("--mrisk_rank_ema", type=float, default=0.9)
    ap.add_argument("--mrisk_rank_every", type=int, default=50)
    ap.add_argument("--mrisk_rank_warmup", type=int, default=0)
    ap.add_argument("--mrisk_rank_lam_max", type=float, default=1.0)
    ap.add_argument("--mrisk_mod", action="store_true",
                    help="RHP 4+5 — 위험 격자를 ped_feat 에 cross-attention 주입(h→h'). cls_head 이전이라 순위가 바뀐다")
    ap.add_argument("--mrisk_mod_dim", type=int, default=64)
    ap.add_argument("--mrisk_mod_heads", type=int, default=4)
    ap.add_argument("--mrisk_mod_shape", type=int, default=1,
                    help="RHP 1 — cp2d 의 L,W,s0,al 을 학습. ★ mrisk_mod 와 함께만 안전(단독이면 위험을 0 으로 만드는 퇴화)")
    ap.add_argument("--mrisk_mod_src", type=str, default="cp2d", choices=["cp2d", "orisk", "both", "rhp", "rhp3", "oraw", "rhpraw"],
                    help="변조에 쓸 위험 격자. orisk=RHP 객관적위험(이웃 미래 불필요) | both=둘을 채널로 쌓음")
    ap.add_argument("--mrisk_mod_goals", type=int, default=1,
                    help="RHP ego_goals — 후보 기동 자신의 (x,y,vx,vy) 를 위험과 함께 채널로 넣는다. "
                         "원문 riskembed1 입력 12 = s_risk(4)+o_risk(4)+ego_goals(4) [실행 확인]")
    ap.add_argument("--mrisk_mod_nb", type=str, default="cv", choices=["cv", "gt"],
                    help="위험 격자용 이웃 미래. cv=등속 예측(추론 가능·train/test 일관) | gt=정답(학습 전용)")
    ap.add_argument("--mrisk_mod_gate", type=str, default="field", choices=["field", "none", "calib"],
                    help="변조 게이트. field=field_gate(spread×conf) 로 표본별 변조 세기를 조절(기존 동작). "
                         "none=게이트 없이 전 표본에 같은 세기로 변조(2026-09-21 최적점 탐색용). "
                         "calib=보정 고정 게이트 α(x)=σ((s(x)−τ)/κ) (2026-09-22, 장면 다갈래 R 전용; "
                         "τ·κ 는 R 체크포인트 gate_cal 에서 읽는다)")
    ap.add_argument("--mrisk_mod_rec", type=int, default=0, choices=[0, 1],
                    help="재구성 보조손실(2026-09-22). hor 에서 r_grid 를 복원하는 머리를 달고 "
                         "L_rec=MSE 를 더한다. 0 이면 state_dict 가 기존과 비트 동일이라 기존 arm 불변")
    ap.add_argument("--mrisk_mod_rec_target", type=float, default=0.10,
                    help="λ_rec = target·‖∂(reg+cls)/∂θ‖/‖∂L_rec/∂θ‖ (c1c 규약). 1 회 측정 후 동결")
    ap.add_argument("--mrisk_mod_ln", type=int, default=0, choices=[0, 1],
                    help="r_emb 끝에 LayerNorm(FieldRisk 와 동일 구조). 0 이면 state_dict 가 기존과 "
                         "비트 동일이라 기존 arm 불변. 근거: ‖hor‖ 99.9분위 32.0→173.0 폭주(2026-09-22)")
    ap.add_argument("--mrisk_mod_horq", type=str, default="t1", choices=["t1", "all"],
                    help="시점축 어텐션(RHP 5)의 query. t1=첫 시점 1개(기존) | all=전 시점 self-attn 후 평균. "
                         "MultiheadAttention 은 query 개수와 무관하게 파라미터가 같아 state_dict 는 불변")
    ap.add_argument("--mrisk_mod_horpool", type=str, default="mean", choices=["mean", "gem", "gems", "none"],
                    help="horq=all 의 시점 축약. mean(기존) | gem(표준 GeM, clamp) | gems(부호 보존). "
                         "실측: hor 의 49.7%% 가 음수라 표준 gem 은 절반을 eps 로 뭉갠다. mean 이면 state_dict 불변")
    ap.add_argument("--mrisk_mod_agate", type=int, default=0,
                    help="1 이면 표본별 게이트 α(x)∈[0,1] 를 **학습한다**(제안 4). 위험벡터를 시점·갈래로 "
                         "접은 [B,r_ch] → MLP → sigmoid. reg+cls 로만 학습하며 고정 게이트를 대체한다")
    ap.add_argument("--mrisk_mod_keep_top", type=int, default=0,
                    help="N>0 이면 변조 전 점수 상위 N 개 모드에는 변조를 **걸지 않는다**(제안 2)")
    ap.add_argument("--mrisk_mod_inject", type=str, default="attn", choices=["attn", "concat", "sum"],
                    help="주입 방식. attn(기존) = cross-attention. concat = 위험장을 gems 로 [B,C] 로 접어 "
                         "백본 임베딩에 concat 후 MLP(Linear→ReLU→Linear) 로 되돌린다 "
                         "(2026-09-22 사용자 지시). 장면 모드(--mrisk_scene 1) 전용")
    ap.add_argument("--mrisk_mod_gem_p", type=float, default=3.0,
                    help="GeM 의 p. **고정 상수**(학습하지 않는다). horpool=gem|gems 에서만 쓰인다")
    ap.add_argument("--resamp_boost_mode", type=str, default="add", choices=["add", "ema"],
                    help="tail 부스트 방식(2026-09-23). add=GALTraj 원식 w+=boost. "
                         "ema=w←(1−m)w+m·target 로 유계 수렴(누적 증가 차단)")
    ap.add_argument("--resamp_ema_m", type=float, default=0.3, help="EMA 혼합비")
    ap.add_argument("--resamp_ema_target", type=float, default=3.0, help="tail 표본이 수렴할 목표 가중치")
    ap.add_argument("--mrisk_field_spw", type=float, default=0.0,
                    help="온라인 R 갱신에 **갈래 산포 정합 손실**을 더한다(2026-09-23). 값 = 목표 기울기비(adaptive λ, "
                         "1 회 측정 후 동결, lam_max 1e4 — 사전학습 pretrain_scene_risk.py SPW 와 같은 식). 0 = 기존 동작. "
                         "왜 — 실측(inD val): 온라인 갱신은 CE 만 써서 갈래가 평균으로 수렴한다 — 사전학습 R 대비 갈래간 sd "
                         "0.0314→0.0137(−56%%), GT 분리 −0.0397→−0.0227, α>0.5 장면 55%%→39%%. 적합도(corr·AUC)는 유지된다")
    ap.add_argument("--mrisk_mod_ckpt", type=str, default="",
                    help="★2026-09-23 — 이전 사이클의 mrisk_mod_best.pt 에서 **변조 모듈과 R** 을 이어받는다. "
                         "없으면 기존 동작: 변조는 q_out=0(항등)에서, R 은 --mrisk_field_ckpt(사전학습)에서 매 "
                         "사이클 새로 시작한다(기존 f4rb 3사이클이 그렇다). 근거: SCBRCHGODT 는 변조·L_dir 이 "
                         "100 epoch 에 걸쳐 자라므로 사이클마다 리셋되면 사이클 1 의 이득이 2·3 에 누적되지 않는다. "
                         "ch_mu/ch_sd 버퍼는 state_dict 에 있어 함께 온다. gate_cal(τ·κ)은 사전학습 파일 기준 그대로")
    ap.add_argument("--aux_cp", type=int, default=0,
                    help="1 = 백본 nei_embedding 위에 이웃별 CP 구간 CE 보조 헤드(GT 갈래 1개, R 사전학습과 같은 타깃·경계). "
                         "이웃 궤적은 예측하지 않는다(2026-09-27 (나) 실험). 0 = 기존 동작")
    ap.add_argument("--aux_cp_target", type=float, default=0.25, help="보조 손실 λ 의 목표 기울기비(1 회 측정 후 동결, L_dir 규약)")
    ap.add_argument("--aux_cp_lam_max", type=float, default=1.0, help="보조 손실 λ 상한")
    ap.add_argument("--aux_cp_hidden", type=int, default=128, help="보조 헤드 MLP 은닉 폭")
    ap.add_argument("--rhp_head", type=str, default="", help="(2026-09-30 RHP 위에 ours) sota RHP 헤드 best.pth(['head']). 주면 mode_encoder 출력에 RHP 위험 주입 + goal 손실. 기본 '' = 기존")
    ap.add_argument("--rhp_dt", type=float, default=0.2); ap.add_argument("--rhp_branch", default="highd"); ap.add_argument("--rhp_goal_weight", type=float, default=0.2)
    ap.add_argument("--rhp_freeze", type=int, default=0, help="1 = RHP 헤드 고정(학습 안 함). 0 = RHP 원 학습과 같이 goal 손실로 계속 학습")
    ap.add_argument("--aux_nfut", type=int, default=0, help="(2026-09-30 RHP ③) 1 = 백본 nei_embedding 위 이웃 미래 종점(5 horizon 변위/10 m) 예측 보조 헤드 + smooth L1(이웃 실제 미래). 0 = 기존")
    ap.add_argument("--aux_nfut_lam", type=float, default=1.0, help="(RHP ③) 보조 손실 가중")
    ap.add_argument("--no_resample", type=int, default=0,
                    help="1 = vanilla 가 아닌 method 에서도 GALTraj tail 리샘플러를 끄고 균등 셔플로 학습한다(2026-09-27). 0 = 기존 동작")
    ap.add_argument("--resamp_warmup", type=int, default=0,
                    help="GALTraj tail 리샘플러를 **이 epoch 수만큼 끄고** 균등 표집으로 학습한다(2026-09-23). "
                         "0 = 기존 동작. 왜 — 실측: 리샘플러는 epoch 10 에 포화해 tail 1%(91 표본)가 표집의 "
                         "10.2% 를 가져가고 유효표본수가 9,064→4,920 으로 반감한다. 그 결과 val(overall) 최적점이 "
                         "ep1~8 에 박혀 증강 arm 40 개 중 대부분이 초반 체크포인트를 보고한다(vanilla 는 리샘플러가 "
                         "없어 best_ep 중앙 87). warmup 구간에는 가중치 갱신(채굴)도 건너뛰어 균등 상태를 유지한다")
    ap.add_argument("--mrisk_dir", type=int, default=0, choices=[0, 1],
                    help="GT/후보 대비 방향 손실 L_dir (2026-09-23). maneuver_risk.dir_margin_loss 참조. "
                         "기울기는 변조 모듈로만(feat·cls_head detach). 0 = 기존 동작")
    ap.add_argument("--mrisk_dir_c", type=float, default=0.65,
                    help="margin γ = c · sd(top-pool s⁰). 0.65 = val 위반 크기 |gap|/sd 중앙값(실측 2026-09-23)")
    ap.add_argument("--mrisk_dir_pool", type=int, default=20,
                    help="변조 전 top-pool 안의 후보만 본다. 실측 closest∈top-20 = 96.9%%")
    # (2026-09-29) R_v2(TUTR) — 후보 임베딩 R(SceneRiskV3) 로 상위 M 후보 직접 변조. 빈 값 = 끔(기존 동작)
    ap.add_argument("--rv2_ckpt", type=str, default="", help="R_v2 R 파일(arch rv3). 주면 --mrisk_mod 와 함께 쓰지 않는다")
    ap.add_argument("--rv2_topm", type=int, default=20); ap.add_argument("--rv2_beta0", type=float, default=0.1)
    ap.add_argument("--rv2_lam_dir", type=float, default=1.0); ap.add_argument("--rv2_lr", type=float, default=1e-4)
    ap.add_argument("--rv2_warmup", type=int, default=10); ap.add_argument("--rv2_warm_lr", type=float, default=1e-3)
    ap.add_argument("--rv2_ref", default="mean", choices=["mean", "gt"], help="(2026-09-29) 변조 기준: mean = 후보 평균(기존) | gt = R GT 슬롯 r̂_GT")
    ap.add_argument("--rv2_loss", default="dir", choices=["dir", "traj"], help="(2026-09-29) dir = 점수 방향 CE(기존) | traj = 정답 앵커 궤적 보정(ADE + λ_risk·|CP−CP_GT|), 기울기 → 변조만")
    ap.add_argument("--rv2_lam_risk", type=float, default=1.0, help="(2026-09-29) --rv2_loss traj 의 위험 항 가중")
    ap.add_argument("--rv2u_variant", default="", choices=["", "U1", "U2", "U3", "U4"],
                    help="(2026-09-29) R_v2 범용판(rv2u_tutr.py) U1~U4. 주면 --rv2_ckpt 의 R 로 TutrRV2U 를 만든다(--rv2_ref/--rv2_loss 무시). 기본 '' = 기존")
    ap.add_argument("--rv2u_dim", type=int, default=64); ap.add_argument("--rv2u_e3_lam", type=float, default=0.08)
    ap.add_argument("--rv2u_lossform", default="gt_all", choices=["gt_all", "own"],
                    help="(2026-09-29) gt_all = 상위 M 전부 ADE(GT)+CP(기존, U1~U4 발산) | own = 정답만 ADE(GT) + 각 후보 자기 궤적 유지 + CP→CP_GT")
    ap.add_argument("--rv2u_tokform", default="lin", choices=["lin", "lstm"], help="(2026-09-29 D4L) 토큰 입력: lin = 로짓 30×10 선형 펼침(기본) | lstm = 시점 LSTM")
    ap.add_argument("--rv2u_risk_repr", default="reldist", choices=["reldist", "dist", "point"], help="(2026-10-04 RDRM ablation) 변조 후보 토큰 입력: reldist = [log P_k ; log P_g − log P_k](기존 V8, 기본) | dist = [log P_k ; 0] | point = [log q(C̄_k) ; 0]. 참조 토큰·α·손실 동일")
    ap.add_argument("--rv2u_cap_c", type=float, default=0.0, help="(F1) >0 이면 ‖d‖ ≤ cap_c·‖e‖·clamp(δ̂/delta_s,0,1) 상한(α 곱 대신). 0 = 기존 α 곱")
    ap.add_argument("--rv2u_delta_s", type=float, default=0.05, help="(F1) δ̂ 정규화 척도")
    ap.add_argument("--rv2u_tau", type=float, default=0.0, help="(F2) >0 이면 정답 ADE·CP 항을 실제 δ>tau 인 (표본,후보)만. 0 = 기존")
    ap.add_argument("--rv2u_lam_cp_max", type=float, default=0.0, help="(F3) λ_cp EMA 상한. 0 = 없음(기존)")
    ap.add_argument("--rv2u_score_fix", type=int, default=0, help="(2026-09-30 구멍 B) 1 = 점수 헤드는 변조 전 feat(재순위 없음), 궤적만 변조. 0 = 기존")
    ap.add_argument("--rhp_cp_mode", type=str, default="none", choices=["none", "replace", "concat"], help="(2026-10-01 (i)/(ii)) RHP 위험장 입력에 R 앵커별 CP 를 replace(대체)/concat(병기). --rv2u_variant 필요")
    ap.add_argument("--rhp_in_risk", type=int, default=0, help="(2026-10-01 이식 누락 수정) 1 = 노드별 t0 위험 2채널을 인코더 입력에")
    ap.add_argument("--rhp_cp_ch", type=int, default=2, choices=[2, 4], help="(2026-10-01) cp_feat 채널: 2 = (max·mean E[CP_k]), 4 = + (max E[CP_GT], mean δ̂) — R 을 진위 판별기로")
    ap.add_argument("--rv2u_rhp_gate", type=int, default=0, help="(2026-09-30 γ 게이트) 1 = R_v2 변조가 RHP 주입 항(add_k)을 후보별 γ_k 로 되감음(--rhp_head 필요). 0 = 기존")
    ap.add_argument("--rv2u_resume", type=str, default="", help="(2026-09-30 사이클 이어받기) 이전 사이클 rv2_best.pt — R+변조 state 를 로드(--rv2_ckpt 구조는 그대로)")
    ap.add_argument("--rv2u_ttc_lam", type=float, default=0.0, help="(2026-10-01) >0 이면 변조 손실에 접근형 항 l_ttc(후보×이웃 실제 미래의 soft TTC 위험 vs GT) 추가. 가중 = ttc_lam × EMA(l_acc/l_ttc). 0 = 기존")
    ap.add_argument("--rv2u_ttc_thr", type=float, default=3.0); ap.add_argument("--rv2u_ttc_s", type=float, default=0.5, help="(2026-10-01) soft TTC: s = σ((thr − ttc)/s)")
    ap.add_argument("--rv2u_ttc_dt", type=float, default=0.0, help="(2026-10-01) 데이터셋 dt(초). ttc_lam>0 이면 필수(tutr_cycle 이 spec ds.dt 로 채움)")
    ap.add_argument("--rv2u_risk_onesided", type=int, default=0, help="(2026-10-01) 1 = l_cp·l_ttc 를 relu(r_k − r_GT)(GT 보다 더 위험한 만큼만). 0 = 기존 |·|")
    ap.add_argument("--rv2u_risk_nongt", type=int, default=0, help="(2026-10-01) 1 = l_cp·l_ttc 를 정답 후보 제외·비정답 top-M 만. 0 = 기존")
    ap.add_argument("--rv2u_risk_target", default="gt", choices=["gt", "range", "qhinge"], help="(2026-10-01) range = 변조 위험 항을 GT 슬롯 히스토그램 범위 기대초과량(C-SPF 꼴 φ)로. gt = 기존 |CP−CP_GT|")
    ap.add_argument("--rv2u_rng_r", type=float, default=0.0, help="(2026-10-01) range 의 r(데이터셋별 GT 자신 초과량 분위, 결과 md §7.4)"); ap.add_argument("--rv2u_rng_beta", type=float, default=5.0); ap.add_argument("--rv2u_rng_phi", default="cspf", choices=["cspf", "hinge", "ecdf"], help="(2026-10-02 힌지 대조) 범위 항 φ: cspf=1−exp(−(x/r)^β) | hinge=min(x/r,1) | ecdf=GT 셀 초과량 경험 CDF"); ap.add_argument("--rv2u_rng_ecdf", default="", help="(2026-10-02) ecdf 의 분위 knots .npy")
    ap.add_argument("--load_audit", type=str, default="", help="(2026-10-03 2×2) 워밍업·학습 직전 적재 검증 JSON: 백본·RHP 헤드·R_online·변조를 원본 체크포인트와 대조(최대 차·L2·해시)")
    ap.add_argument("--load_audit_exit", type=int, default=0, help="1 = 적재 검증만 하고 종료(학습 안 함)")
    ap.add_argument("--grad_clip_norm", type=float, default=0.0, help="(2026-10-03 V8 처음부터) >0 이면 역전파 뒤 백본(+학습되는 RHP 헤드) clip_grad_norm_ — RHP 공식 처음부터 학습 설정 10. 0 = 기존(끔). R·변조는 기존 각자 규칙")
    ap.add_argument("--rv2u_nbR", type=str, default="none", choices=["none", "lastframe_k4", "obs_k4", "obs_mk8"], help="(2026-10-03 clean V8) lastframe_k4 = R_online 이웃을 평가기와 같은 규칙(같은 창 다른 focal, 마지막 관측 거리순 4대)으로 — R 입력·자기 전개·R 정답·GT 슬롯·q-hinge CP·val 안전 지표. 백본·RHP 는 엔진 이웃 그대로. 4-요소 pkl(build_tutr_k4_pkl.py) 필요")
    ap.add_argument("--rv2u_fut_mask", type=int, default=0, help="(2026-10-06 obs_k4) 1 = R 정답·GT 슬롯·l_cp 에서 R 이웃 미래 결측 칸 제외 + K4 데이터셋 PAD 보존. 0 = 기존 동작")
    ap.add_argument("--rv2u_lam_fix", type=float, default=0.0, help="(2026-10-06) >0 = L_mod 의 λ_cp 를 이 상수로 고정(EMA·lam_cp_max 무시). 0 = 기존 동작")
    ap.add_argument("--rv2u_nb_src", type=str, default="none", choices=["none", "selfpred", "gtfut"], help="(2026-10-03 v8) selfpred = 학습·검증·워밍업에서 이웃 자기-전개(eval 모드·no_grad·RHP arm) 6모드·π 를 R(cv_src=pred) 입력으로. R 이 cv_src=pred 인데 none 이면 중단")
    ap.add_argument("--rv2u_rng_q", type=float, default=0.9, help="(2026-10-02 검토 ④) qhinge 의 조건부 분위 q"); ap.add_argument("--rv2u_bb_detach", type=int, default=0, help="(2026-10-02 검토 ②) 1 = 백본 reg/cls 손실이 변조 d 로 흐르지 않게 pf 에서 d detach")
    ap.add_argument("--rv2_mod_wd", type=float, default=-1.0, help="(2026-10-02 검토 ③) 변조 모듈 param group 의 weight_decay; <0 = optimizer 기본(AdamW 0.01, 기존)")
    ap.add_argument("--rv2u_no_acc", type=int, default=0, help="(2026-10-01 ②) 1 = 변조 손실에서 l_acc 제거(정답 후보는 백본 L_reg 가 담당), λ_cp 는 EMA 대신 lam_cp_max 상수. 0 = 기존")
    ap.add_argument("--rv2u_own_rng_w", type=int, default=0, help="(2026-10-01) 1 = l_own 가중 w_k = 1 − φmax_k(변조 전 최악 셀 범위 위반) — 범위 밖 후보는 own 해제. 0 = 기존")
    ap.add_argument("--rv2u_diag_grad", type=int, default=0, help="(2026-10-01) 1 = 항별 d_s 기울기 노름·위반 후보 비율·점수 1위 위반 여부 로그(학습 영향 없음)")
    ap.add_argument("--rhp_eval_aux", type=int, default=0, help="(2026-10-05 P3) 1 = 자기 전개·val 검증·R 워밍업 동안 RHP 헤드 eval(주입 dropout 끔). 본 학습 forward 는 그대로. 0 = 옛 동작")
    ap.add_argument("--rv2u_cls_fix", type=int, default=0, help="(2026-10-08 §58 수정) 1 = rv2u_forward 의 두 번째 cls_head 호출 전에 autocast 캐시를 비워 cls_head 가 학습되게 한다(순전파 값 동일). 0 = 기존(cls_head 고정)")
    ap.add_argument("--rv2u_static_thr", type=float, default=0.0, help="(2026-10-08 정지 이웃 마스크) >0 = l_cp·DirectGT 라벨에서 관측 이동(‖x[O−1]−x[0]‖) < thr(m) 인 R 이웃 제외. R 입력·CE_R 불변. 0 = 기존")
    ap.add_argument("--kd_mode", type=str, default="none", choices=["none", "gt", "self", "direct"], help="(2026-10-07 Privileged Candidate-Ranking Distillation) gt = T_obs teacher(이웃 정답 미래 R) · self = 같은 시드 Base teacher(자기-전개) · direct = Base 점수 − γ·CP̃ 타깃(teacher 없음). none = 기존")
    ap.add_argument("--kd_teacher_dir", type=str, default="", help="teacher cycle1/ckpt 디렉터리(last.pth·rv2_last.pt·rhp_head_last.pt). kd_mode != none 이면 필수")
    ap.add_argument("--kd_teacher_prefix", type=str, default="last", choices=["last", "best"], help="(2026-10-11 사용자 '모두 best로') teacher 디렉터리에서 읽을 체크포인트 접두: last(기본 = 옛 동작: last.pth·rv2_last.pt) | best(best.pth·rv2_best.pt)")
    ap.add_argument("--kd_lam", type=float, default=1.0, help="λ_list (loss += λ·τ²·KL(p^T‖p^S)); 0 = KD 항 없음(teacher 는 돌림: K-1 회귀용)")
    ap.add_argument("--kd_tau", type=float, default=1.0, help="KD 온도 τ")
    ap.add_argument("--kd_gamma", type=float, default=0.0, help="direct 모드의 γ(CP̃ 계수; 사전 등록 규칙으로 init 에서 결정)")
    # ── (2026-10-21 ours(1+3) TUTR 이식, 채점표 scorecard_spec.json run_contract) 전부 기본 꺼짐 = 기존 동작 그대로 ──
    ap.add_argument("--o13_run_dir", type=str, default="", help="(2026-10-21 ours13) 실행 폴더 — 주면 run_contract 기록(argv.json·load_audit.json·lora_meta/audit.json·rs_meta.json·rs_resamp.jsonl·val_trainer.jsonl·done.json·status.txt)을 여기에 쓴다. '' = 기존")
    ap.add_argument("--o13_init_rv2", type=str, default="", help="(2026-10-21 ours13 D1) 표 2 체크포인트의 rv2_*.pt — 변조 모듈(mod.*) 상태를 적재(R·edges·gslot_w 는 --rv2_ckpt 그대로). '' = 기존(변조 새로 초기화)")
    ap.add_argument("--o13_lora_r", type=int, default=0, help="(2026-10-21 ours13) >0 = 백본 전부 고정 + 모든 nn.Linear(+nn.MultiheadAttention in_proj q·k·v)에 LoRA r(o13_lora.py = RHP rhp_lora.py 바이트 사본). 백본 옵티마이저 묶음 = LoRA A·B 만. 저장 = W0+ΔW 병합(기존 키) + LoRA 상태 따로. 0 = 기존")
    ap.add_argument("--o13_lora_alpha", type=float, default=2.0, help="(2026-10-21 ours13) LoRA α (ΔW·α/r)")
    ap.add_argument("--o13_save_all", type=int, default=0, help="(2026-10-21 ours13) 1 = 학습 전 상태(ep_init·워밍업 뒤 ep_warm)와 매 epoch(ep{e-1:03d}) 병합 가중치·rv2·LoRA 저장, 트레이너 자체 best 는 trainer_best.pth 로. 0 = 기존")
    ap.add_argument("--o13_data_tag", type=str, default="", help="(2026-10-21 ours13) 데이터 식별자(argv.json 기록용, 동작 무관)")
    ap.add_argument("--o13_lora_init", type=str, default="", help="(2026-12-04 s300 꼬리 전문가 방식 B) 직전 라운드 best 의 <prefix>_lora.pt — LoRA 를 붙인 직후(B=0) 그 A·B 를 그대로 적재해 같은 θ0 위에서 이어서 학습(옵티마이저는 새로). --o13_lora_r > 0 일 때만. '' = 기존(A kaiming·B 0)")
    ap.add_argument("--o13_resample", type=int, default=0, help="(2026-10-22 van13) 1 = --method vanilla 에서도 GALTraj tail 재표집(TailResampler)을 켠다(vanilla + 순수 (1+3)). 0 = 기존(vanilla 는 재표집 없음). vanilla 가 아닌 method 에는 영향 없음")
    ap.add_argument("--cx_val", type=int, default=0, help="(2026-12-06 s300 보완 전문가 v2b-T) 1 = epoch 끝(과 학습 전) val 전체에서 θ0(LoRA 배율 0)·전문가 두 순전파로 r·G·L 등을 <o13_run_dir>/val_cx.jsonl 에 기록. 기본 0 = 기존 동작")
    ap.add_argument("--cx_signal", default="", choices=["", "r"], help="(2026-12-06) r = 재표집 오차를 minADE@mine_num_k 대신 융합 오차 r 로. 기본 '' = 기존")
    ap.add_argument("--cx_slot_loss", type=int, default=0, help="(2026-12-06) 1 = 보완 손실 v2b-T(회귀 앵커 = 점수 s 위 앵커·soft_label 혼합·손해 항). 기본 0 = 기존")
    ap.add_argument("--cx_beta", type=float, default=0.5, help="(2026-12-06) g=1 표본의 soft_label 을 앵커 s 쪽으로 옮기는 비율")
    ap.add_argument("--cx_rho", type=float, default=0.95, help="(2026-12-06) 학습 중 새로움 통과 여유(d(q) >= rho*d(p5)). 평가·채굴은 1.0")
    ap.add_argument("--cx_lamL", type=float, default=1.0, help="(2026-12-06) 손해 항 계수")
    ap.add_argument("--cx_g0", default="base", choices=["base", "none"], help="(2026-12-06) g=0 표본: base = 기존 closest 앵커 회귀 유지(두 번째 순전파), none = 회귀 없음")
    ap.add_argument("--cx_reg", default="s", choices=["s", "closest"], help="(2026-12-06 regC) 회귀 앵커: s = 기존(g=1 표본은 앵커 s) | closest = 전 표본 정답 최근접 앵커(원 손실 그대로), 손해 항만 앵커 s 순전파로 따로 계산")
    ap.add_argument("--cx_sel", default="", choices=["", "star"], help="(2026-12-06 방안 A 선택 teacher) star = β 혼합 대신 L_sel: 통과 후보 집합 안에서 점수가 정답 기준 최선 후보 s* 를 1등으로 두도록(목표 τ ∝ exp(-ADE/T)). 기본 '' = 기존")
    ap.add_argument("--cx_tailw", type=float, default=0.0, help="(2026-12-06 꼬리 편향 목적) 회귀 손실의 표본 가중 w ∝ r^γ (r = 현재 융합 오차, 평균 1 로 정규화, 상한 --cx_tailw_max). 0 = 끔")
    ap.add_argument("--cx_tailw_max", type=float, default=10.0)
    ap.add_argument("--cx_gain_lam", type=float, default=0.0, help="(2026-12-06 이득 겨냥) L_gain = Σ has·σ((a-b)/T)·ADE(q_s) 계수. 0 = 끔")
    ap.add_argument("--cx_gain_T", type=float, default=0.5, help="(2026-12-06) 이득 겨냥 가중 온도(m)")
    ap.add_argument("--cx_m", type=int, default=1, help="(2026-12-06 ①) 전문가 칸 수 m: 학습 손실·재표집 r·val best r 를 추론과 같은 칸 m개 융합으로. 1 = 기존. m>1 이면 손해 항 = 칸 m개 판(λ = --cx_lamL)")
    ap.add_argument("--cx_mharm", type=int, default=0, help="(2026-12-06) M>1 = 전문가 칸 M개 융합의 손해 항(θ0 최선 후보가 밀려날 때만). 0 = 끔")
    ap.add_argument("--cx_mharm_lam", type=float, default=1.0)
    ap.add_argument("--o13_lr", type=float, default=0.0, help="(2026-12-06) LoRA 옵티마이저 학습률. 0 = hp.lr(기존 동작)")
    ap.add_argument("--cx_teachers", default="", help="(2026-12-06 방안 B 궤적 teacher) 쉼표로 나눈 병합 체크포인트 목록. 비면 기존. student 점수 상위 6 앵커마다 teacher 중 정답에 가장 가까운 궤적을 목표로 SmoothL1(가중 w ∝ exp(-ADE/T))")
    ap.add_argument("--cx_traj_lam", type=float, default=1.0, help="(2026-12-06) L_traj 계수")
    ap.add_argument("--cx_traj_T", type=float, default=0.5, help="(2026-12-06) L_traj 앵커 가중 온도")
    ap.add_argument("--cx_sel_mix", type=int, default=0, help="(2026-12-06) --cx_sel star 일 때 1 = β 혼합(onehot(a_s))도 유지. 기본 0 = 혼합 끔(방안 A 원형)")
    ap.add_argument("--cx_sel_T", type=float, default=0.0, help="(2026-12-06) L_sel 목표 온도. 0 = onehot(s*)")
    ap.add_argument("--cx_sel_lam", type=float, default=1.0, help="(2026-12-06) L_sel 계수")
    ap.add_argument("--cx_min_path", type=float, default=0.0, help="(2026-12-06) val 의 dyn 기준(정답 경로 길이 >= 값; 평가기 spec min_path: inD 1.0, LIS 0)")
    ap.add_argument("--rv2u_acc_w", type=float, default=1.0, help="(2026-10-08 L_mod 항 분해) L_mod 의 l_acc 계수. λ_cp 갱신(l_acc/l_cp 비)은 가중 전 값 그대로. 1.0 = 기존")
    ap.add_argument("--rv2u_cp_w", type=float, default=1.0, help="(2026-10-08 L_mod 항 분해) L_mod 의 λ_cp·l_cp 계수. 1.0 = 기존")
    ap.add_argument("--rv2u_own_w", type=float, default=1.0, help="(2026-10-06 l_own ablation) L_mod = l_acc + λ·l_cp + β_own·l_own 의 β_own. 1.0 = 기존")
    ap.add_argument("--rv2u_mod_src", default="risk", choices=["risk", "cand"], help="(2026-10-06 CandMod) 변조 잔차 입력: risk = 기존 RDRM(위험 토큰) | cand = 후보 정보만 MLP([LN(ẽ); τ⁰/10]). 손실 동일")
    ap.add_argument("--rv2u_acc_winner", default="anchor", choices=["anchor", "outset"], help="(2026-10-06 N-A1) l_acc 승자: anchor = 정답 앵커(옛 동작) | outset = 변조 후 점수 상위 5 ∩ 상위 M 중 τ ADE 최소(배정 sg)")
    ap.add_argument("--rv2u_tgt_dec_eval", type=int, default=0, help="(2026-10-05 P2) 1 = CE_c 후보 정답 디코드를 social_decoder eval 모드(dropout 끔)로. 0 = 옛 동작(학습 모드 디코드)")
    ap.add_argument("--rv2u_mod_dec_eval", type=int, default=0, help="(2026-10-05 P1) 1 = L_mod 의 τ·τ0 를 social_decoder eval 모드(dropout 끔)로 디코드. 0 = 옛 동작(학습 모드, τ·τ0 서로 다른 dropout)")
    ap.add_argument("--rv2u_dec_in", type=int, default=0, help="(2026-09-30 RHP 식) 1 = 후보별 위험 토큰을 궤적 디코더 kv 에 더함(궤적 손실로 학습). 0 = 기존")
    ap.add_argument("--attnc", type=int, default=0,
                    help="(2026-09-28 E3) attention 대조 손실: 정답 후보는 GT 갈래(진짜 위험) 토큰을 pred 갈래(가짜 위험)보다 더 보고, "
                         "헷갈리는 오답 후보(점수 top-pool, 정답 제외)는 가짜 위험을 더 보게 한다. 위험 차이 0 인 쌍 제외. 0 = 기존 동작")
    ap.add_argument("--attnc_form", type=str, default="hinge", choices=["hinge", "nce"],
                    help="hinge = [margin − (logA_진짜 − logA_가짜)]₊, margin = min(|Δ위험|표준화, 1) · nce = 이웃별 {진짜, 가짜들} softmax")
    ap.add_argument("--attnc_grad", type=str, default="mod", choices=["mod", "all"],
                    help="mod = 변조 모듈만(특징·과거 detach, L_dir 규약) · all = 백본 특징·과거 임베딩까지")
    ap.add_argument("--attnc_target", type=float, default=0.25, help="λ 목표 기울기비(1회 측정 후 동결)")
    ap.add_argument("--attnc_lam", type=float, default=0.0,
                    help="(2026-09-28) >0 이면 λ 를 이 고정값으로 쓴다(하이퍼파라미터, 자동 측정 안 함). 0 = 기울기비 자동 측정(기존). "
                         "이유: 새 변조는 q_out=0 이라 첫 배치의 예측 손실 기울기가 attention 쪽에 0 → 사이클마다 λ 가 0.078~1.97 로 흔들림")
    ap.add_argument("--attnc_pool", type=int, default=20, help="오답 후보 풀 = 변조 전 점수 top-pool (정답 제외)")
    ap.add_argument("--mrisk_dir_target", type=float, default=0.25,
                    help="λ_dir 의 목표 기울기비(adaptive_lambda_params, 1 회 측정 후 동결 — SPW·rec 규약)")
    ap.add_argument("--mrisk_dir_lam_max", type=float, default=100.0)
    ap.add_argument("--mrisk_dir_alpha", type=int, default=1, choices=[0, 1],
                    help="1 이면 보정 게이트 α(x) 를 표본 가중으로 곱한다(추론 게이트와 같은 장면에 집중)")
    ap.add_argument("--mrisk_mod_lr", type=float, default=0.0,
                    help="변조 모듈 전용 lr (2026-09-22). 0 이면 hp.lr(백본과 동일) — 기존 동작 그대로. "
                         "왜 필요한가 — 실측: GALTraj tail 리샘플러가 epoch 10 에 포화하며 ESS 가 9,064→4,920 "
                         "으로 반감해 val(overall) 최적점이 ep1~8 에 박힌다. q_out 이 0 초기화라 그 시점의 "
                         "체크포인트는 ‖q_out‖≈0(SCBRCHGO ep2 에서 0.049) 이고 변조 기여가 담기지 않는다. "
                         "변조만 lr 을 올려 같은 epoch 안에서 q_out 을 키운다(백본 lr 은 불변)")
    ap.add_argument("--mrisk_mod_hord", type=str, default="time", choices=["time", "branch"],
                    help="위험벡터를 만드는 순서(2026-09-22 사용자 지시). time(기본·기존) = r_emb → "
                         "**시점축** self-attn → 풀링. branch = **gems 로 시점을 먼저 접고** → r_emb → "
                         "GT 잔차 + 역할 임베딩 → **갈래축** self-attn. branch 는 --mrisk_scene_multi 1 "
                         "(갈래 2 개 이상) 전용이고, KV 토큰이 갈래 수만큼 남아 후보별 차등이 유지된다")
    ap.add_argument("--mrisk_mod_gtidx", type=int, default=-1,
                    help="GT 대응 갈래의 인덱스. 질의가 cat([예측 N 개, GT]) 순이라 기본 -1(마지막)이 "
                         "GT 다. hord=branch 에서 GT 잔차의 기준이 된다")
    ap.add_argument("--mrisk_rank_src", type=str, default="cp2d",
                    choices=["cp2d", "cp2d_scalar", "R", "cv", "orisk", "both", "field", "fieldR"],
                    help="위험 v_j 의 출처. cp2d=시점별 정확값 | cp2d_scalar=시간평균 | R=학습된 장(스칼라). "
                         "R 은 스칼라뿐이라 cp2d_scalar 와 비교해야 'R 의 기여' 가 분리된다. "
                         "field=cp_field(이웃 후보 분포를 곱 결합해 적분) — cv 의 등속 단일 가설을 "
                         "백본의 M 가설 분포로 바꾼 것. 이웃 GT 미래를 안 쓰므로 cv 와 같이 추론 가능 | "
                         "fieldR=학습된 R(FieldRisk, --mrisk_mod_field 필요)을 후보 궤적에 질의한다. "
                         "R 이 **손실 항**에 들어가는 유일한 경로다 — 그 외에는 변조 입력으로만 쓰인다")
    ap.add_argument("--mrisk_clip", type=float, default=0.0,
                    help="변조·R 경로 전용 기울기 클리핑(max_norm). 0 = 끔. ★기존 트레이너에는 클리핑이 "
                         "한 군데도 없다 — 이 인자는 새 경로에만 걸리므로 기존 arm 의 동작은 불변이다. "
                         "설계 B 100ep 실측: ep15 까지 정상이다가 ep16 에 loss·field 동시 NaN(발산)")
    ap.add_argument("--mrisk_mod_field", action="store_true",
                    help="변조의 위험원을 **학습되는 장 R(FieldRisk)** 로 쓴다(설계 B). 질의점은 고정 200 "
                         "모드 — 변조가 cls_head 앞이라 그 시점에 디코드된 궤적이 없기 때문이다. "
                         "채널은 (mean, conf, p0) 3개이고 게이트가 자동으로 붙는다")
    ap.add_argument("--mrisk_scene", type=int, default=0, choices=[0, 1],
                    help="장면 조건부 위험장(2026-09-22 사용자 설계). FieldRisk(질의 200모드, [B,K,P,C]) 대신 "
                         "SceneRisk(과거만, [B,P,C])를 쓴다. 0 이면 기존 동작 그대로")
    ap.add_argument("--mrisk_scene_multi", type=int, default=0,
                    help="1 이면 장면 R 이 **조건부 위험장 N=npred+1 개**를 낸다 [B,N,P,bins]. "
                         "i 번째 출력을 i 번째 타깃(ego 예측 k 번째 · 마지막 GT)에 직접 맞춘다 "
                         "(2026-09-22 사용자 설계). 변조는 이 N 개를 KV 토큰으로 받는다")
    ap.add_argument("--mrisk_scene_npred", type=int, default=6,
                    help="장면 타깃에 쓸 ego 디코드 예측 수. 총 질의 = npred + 1(GT)")
    ap.add_argument("--mrisk_npc", type=int, default=0,
                    help="2026-09-24 npc 별 R(SceneRiskNPC) + 7·N 토큰 변조(RiskModulationNPC). "
                         "R 체크포인트 field_cfg.npc 와 일치해야 함. 0 이면 기존 동작 그대로")
    ap.add_argument("--mrisk_mod_man", type=int, default=0,
                    help="2026-09-28 변조 토큰에 R 의 미래 기동(ego φ̂_k, npc φ̂_i)을 더한다(0 초기화 MLP). R 은 arch=v2n 이어야 한다. 0 = 기존")
    ap.add_argument("--mrisk_mod_v", type=int, default=0,
                    help="2026-09-28 C1: 변조 토큰에 R 결합 벡터 v 를 더한다(v_in 0 초기화). R arch=fsum|fcat 필요. 0 = 기존")
    ap.add_argument("--mrisk_mod_qman", type=int, default=0,
                    help="2026-09-28 C3: Query 에 앵커 기동 임베딩(R 의 E_ego, 고정)을 더한다(q_man 0 초기화). 0 = 기존")
    ap.add_argument("--mrisk_branch_shuffle", type=int, default=0,
                    help="2026-09-28 학습 때만 표본마다 7갈래 위험 내용(r_grid 갈래 축) 순서를 무작위로 섞는다(role 은 자리 고정) → "
                         "attention 이 role 자리로 GT 를 찾는 지름길 차단. E3 는 attention 을 원래 순서로 되돌려 계산. 검증·추론은 원래 순서. 0 = 기존")
    ap.add_argument("--mrisk_mod_drvref", type=str, default="", choices=["", "gt", "mean", "none"],
                    help="2026-09-27 변조 기준점. 빈 값 = 기존 규칙(nogt 면 mean, 아니면 gt). none = 기준 대비 차이 항 없음")
    ap.add_argument("--mrisk_mod_past", type=int, default=0,
                    help="1 = npc 변조 토큰에 과거 임베딩 [ego‖이웃 i](백본 nei_embedding, 2E) 를 0 초기화 선형 투영으로 더한다"
                         "(2026-09-27). 기울기가 백본 nei_embedding 으로도 흐른다. 0 = 기존 동작")
    ap.add_argument("--mrisk_mod_past_src", type=str, default="backbone", choices=["backbone", "r"],
                    help="(2026-09-27) --mrisk_mod_past 의 과거 임베딩 출처. backbone = 백본 nei_embedding [ego‖npc_i] (기존) · "
                         "r = R 내부 FiLM 입력 fi [장면 요약‖npc_i 과거‖ego–npc_i 상대운동] (R 에서 끊어 넘김)")
    ap.add_argument("--mrisk_npc_online_init", type=int, default=0,
                    help="2026-09-28 1 = 온라인 npc R 을 무작위가 아니라 --mrisk_field_ckpt(사전학습 R) 에서 시작한다(경계·보정 초기값도 체크포인트). "
                         "기동 R(arch) 이면 R 손실에 ego·npc 기동 손실(표준화, 가중 --mrisk_npc_online_manw)을 더한다. 0 = 기존")
    ap.add_argument("--mrisk_npc_online_manw", type=float, default=1.0)
    ap.add_argument("--mrisk_npc_online", type=int, default=0,
                    help="(2026-09-27) 1 = npc R 을 무작위에서 시작해 학습 중 자기 CE 로 함께 갱신한다(변조 쪽 기울기 차단). "
                         "질의 = 살아있는 백본 top-npred 예측 + GT, 정답 = 이웃별 cp_field_npc. 구간 경계 = GT 갈래 정답으로 1회, "
                         "채널 통계·게이트 보정 = 매 epoch 시작 때 현재 R 로 재측정. --mrisk_field_ckpt 를 주지 않는다")
    ap.add_argument("--mrisk_npc_recal_n", type=int, default=4096, help="매 epoch 재보정에 쓰는 학습 표본 수(셔플 없음, 앞에서부터)")
    ap.add_argument("--mrisk_mod_noself", type=int, default=0,
                    help="2026-09-27 1 이면 변조 토큰끼리의 self-attention 을 건너뛴다. 기본 0 = 기존")
    ap.add_argument("--mrisk_scene_nogt", type=int, default=0,
                    help="2026-09-26 기동 질의 R 에 GT 갈래가 없을 때 1: npc R 의 갈래 수 = npred(+GT 없음), 변조 기준점 = 갈래 평균. 기본 0 = 기존")
    ap.add_argument("--mrisk_npc_tfold", type=str, default="gems", choices=["gems", "lstm"],
                    help="2026-09-24 npc 판 변조의 시점 접기. gems(기존) | lstm. --mrisk_npc 1 일 때만 쓰인다")
    ap.add_argument("--mrisk_phiq", type=str, default="none", choices=["none", "exact", "rep"],
                    help="2026-09-23 φ-질의 R(SceneRiskPhiQ). 갈래 토큰 대신 ego 미래 기동 φ 를 질의로 받고, "
                         "변조에는 전이 선택기 7 개 질의가 들어간다. exact/rep = R 사전학습 질의 방식 "
                         "(체크포인트 field_cfg.phiq 와 일치해야 함). none 이면 기존 SceneRisk 그대로")
    ap.add_argument("--mrisk_mod_resref", type=str, default="gt", choices=["gt", "mean"],
                    help="2026-09-23 hord=branch 잔차 기준. gt(기본·기존) = GT 갈래, mean = 갈래 평균"
                         "(φ-질의 R 은 GT 갈래가 없다). 파라미터 불변")
    ap.add_argument("--mrisk_field_bins", type=int, default=10,
                    help="R 의 구간 수. make_bins_zero 로 0 을 전용 구간 0 에 떼고 나머지를 분위수 등분할한다 "
                         "(cp_field 값의 40.3%% 가 정확히 0 이라 순수 분위수 분할은 경계가 겹쳐 구간이 죽는다)")
    ap.add_argument("--mrisk_field_lr", type=float, default=1e-3, help="R 전용 옵티마이저 lr")
    ap.add_argument("--mrisk_mod_rev", type=int, default=0,
                    help="2026-09-21: 1 이면 변조 주입 어텐션을 뒤집는다 — q=위험 · k,v=모드특징. "
                         "기본 0 은 RHP §1.4 원식(q=모드특징 · k,v=위험)이고, 그 형태는 증분 d 가 "
                         "위험 임베딩이 span 하는 공간에 갇힌다(h 는 조회 키 역할만). 1 이면 d 가 "
                         "모드 특징의 위험 가중 혼합이 된다. 파라미터 수는 같다")
    ap.add_argument("--mrisk_field_qdec", type=int, default=0,
                    help="2026-09-21: >0 이면 R 의 학습 질의에 **백본의 디코드 궤적** 상위 N 개를 섞는다. "
                         "근거(실측): 같은 R 이 학습 질의(200 모드) 위에서는 쌍 순위정확 0.916 · ECE 0.0051 "
                         "인데, 디코드 궤적 위에서는 순위상관 0.53 으로 무너진다. 디코드는 모드에서 "
                         "중앙 1.55 m 벗어나고(reg_head 가 spatial_interaction 으로 이웃을 반영), 힌지·보정은 "
                         "바로 그 디코드 궤적을 질의한다. 타깃은 cp_field 그대로라 장의 정의가 안 깨진다")
    ap.add_argument("--mrisk_field_qdec_w", type=float, default=1.0,
                    help="디코드 질의 CE 의 가중. 1.0 이면 모드 질의와 같은 무게")
    ap.add_argument("--mrisk_field_ord", type=float, default=0.0,
                    help="2026-09-21: >0 이면 R 손실에 **후보 순위 항**(risk_ord_loss)을 더한다. 값은 "
                         "adaptive_lambda_params 의 target(기울기 노름 비, rank 의 0.25 와 같은 규약). "
                         "근거: 구간 CE 는 (k,t) 마다 독립이라 후보 간 순서를 제약하지 않는다 — 실측으로 "
                         "R 의 보정은 ECE 0.0051 인데 후보 20 개 순위상관은 0.43~0.50(cp2d 등속 0.88)이다")
    ap.add_argument("--mrisk_field_ord_tau", type=float, default=0.05,
                    help="순위 항의 온도. R 기대위험의 후보간 산포 실측(0.0253~0.0270) 규모에서 고른다")
    ap.add_argument("--mrisk_field_warmup", type=int, default=0,
                    help="이 에폭 전까지 **변조를 끄고 R 만 학습**한다. 실측 근거: 변조가 처음부터 "
                         "켜져 있으면 RiskModulation 이 아직 아무것도 모르는 R(손실 1.1)의 출력에 "
                         "적응하며 초반을 보내고, 체크포인트 선택기가 그 혼란을 피해 ep1~16 을 집는다. "
                         "워밍업 동안 R 은 계속 학습되고(변조와 무관) 백본은 순정 경로로 돈다")
    ap.add_argument("--mrisk_field_target", type=str, default="pred", choices=["pred", "gt"],
                    help="R 의 정답을 무엇으로 만드는가. pred=백본이 낸 이웃 가설(기본, 기존 동작) / "
                         "gt=**이웃의 실제 미래**. ★gt 는 누설이 아니다 — GT 는 라벨에만 들어가고 R 의 "
                         "입력은 여전히 관측뿐이라 추론이 그대로다(순위 힌지가 GT 를 기준선으로 쓰는 것과 같다). "
                         "pred 는 tutr_nb_hyp 가 model.eval() 로 결정론적이라 **관측만으로 완전히 결정되는 "
                         "대리물**이다 — R 이 백본 함수를 외우면 손실이 내려가지만 진짜 위험을 배운 것이 아니다. "
                         "gt 는 관측이 결정하지 못하는 부분이 잔차로 남고, 그 잔차가 곧 이웃 행동의 불확실성이다")
    ap.add_argument("--mrisk_field_cache", type=int, default=1,
                    help="정답(cp_field)을 표본 index 로 캐시한다. **--mrisk_field_frozen_target 1 일 때만** "
                         "유효하다 — 타깃이 (표본, 동결 백본)의 순수 함수라 매 에폭 같은 값이기 때문이다. "
                         "근사가 아니라 정확히 같은 값이고, 학습 시간이 t_train 6.4s/ep 에서 크게 준다. "
                         "frozen_target=0 이면 타깃이 에폭마다 바뀌므로 자동으로 꺼진다")
    ap.add_argument("--mrisk_field_ckpt", type=str, default="",
                    help="저장된 R 을 불러온다(mrisk_mod_best.pt). bin_centers·경계도 함께 복원해야 "
                         "출력 척도와 게이트가 학습 때와 같아진다")
    ap.add_argument("--mrisk_field_phi", type=int, default=1,
                    help="조건 h 에 **과거 기동** φ=(M,L,V) 를 넣는다 — ego 와 npc 각각. 0 이면 원좌표만. "
                         "ego_emb/nei_emb 가 Linear(20→64) 하나뿐이라 기동 구조를 뽑기 약하다")
    ap.add_argument("--mrisk_field_frozen", type=int, default=0,
                    help="1 이면 R 을 **사전학습 가중치 그대로 동결**한다 — 온라인 CP 공동학습(R 갱신)을 "
                         "하지 않고 백본·변조만 학습한다. --mrisk_field_ckpt 와 같이 써야 의미가 있다 "
                         "(2026-09-22 사용자 지시: 백본과 R 이 서로 반대 방향으로 가는 경합을 끊는다)")
    ap.add_argument("--mrisk_field_frozen_target", type=int, default=1,
                    help="★정답(cp_field) 생성에 **1단계 체크포인트를 동결한 사본**을 쓴다. 0 이면 "
                         "학습 중인 백본을 쓴다 — 실측으로 그 경우 타깃이 매 에폭 이동해 R 이 발산했다"
                         "(기울기 norm 1.1→9763→NaN). 같은 질의점·손실에서 백본만 동결하면 "
                         "AUC 0.9524 · 상관 +0.9250 으로 안정이다")
    ap.add_argument("--mrisk_field_loss", type=str, default="soft", choices=["soft", "hard"],
                    help="R 의 구간 손실. soft=인접 두 구간에 선형 배분(기본) / hard=bucketize. "
                         "★hard 는 실측으로 발산했다 — 타깃이 백본을 따라 매 에폭 움직이는데 경계를 "
                         "넘는 순간 라벨이 통째로 바뀌어 −log p 가 폭주한다(기울기 norm 1.1→716.9→NaN)")
    ap.add_argument("--mrisk_field_bin_batches", type=int, default=20,
                    help="구간 경계를 정할 때 훑는 배치 수. ★경계는 **한 번 정하고 동결**한다 — 백본이 "
                         "에폭마다 다른 궤적을 내 타깃 분포가 움직이는데, 경계를 따라 움직이면 "
                         "bin_centers 가 바뀌어 R 의 출력 척도와 게이트가 같이 흔들린다")
    ap.add_argument("--mrisk_eval_safety", action="store_true",
                    help="매 에폭 **전 표본** 안전 지표(highrisk/falserisk/ttc_q10)를 로그에 남긴다. "
                         "top10%%/top1%% 는 minADE 상위 표본의 평균이라 안전 지표가 아니다")
    ap.add_argument("--mrisk_ttc_thr", type=float, default=3.0,
                    help="안전 지표의 TTC 임계(초). tutr_eval.py 의 --ttc_thr 기본값과 같다")
    ap.add_argument("--mrisk_dt", type=float, default=None,
                    help="안전 지표의 스텝 간격(초). **데이터셋마다 다르다** — spec 의 ds['dt'] 와 "
                         "같은 값을 주어야 한다(inD-dyn 실측 0.2). 생략하면 cp_risk.CP_DT 를 쓰고 "
                         "그 값도 inD 기준이므로 다른 데이터셋에서는 반드시 명시할 것")
    ap.add_argument("--mrisk_n_hyp", type=int, default=6,
                    help="field: 이동 이웃마다 쓸 백본 가설 수. 실측(val, M=6) top-6 집합 중 "
                         "GT 최근접 ADE 중앙 1.848 m vs 등속 1개 3.781 m (77.8%% 우세)")
    ap.add_argument("--mrisk_stop_path", type=float, default=0.10613,
                    help="field: 이웃 정지 판정(관측 경로길이, m). 정지 이웃은 현재 위치 고정 1가설. "
                         "기본값은 inD-dyn val 의 pkl auto eps 실측치(train 0.08829 / val 0.10613)")
    ap.add_argument("--mrisk_hyp_w", type=str, default="uniform", choices=["uniform", "score"],
                    help="field: 가설 가중. 실측으로 백본 점수는 **선택에는 유효하고 가중에는 무정보**"
                         "(GT 최근접 가설 신뢰 0.1703 vs 균등 0.1667, 1/M 초과 51.9%%) → 기본 균등")
    ap.add_argument("--mrisk_n_bins", type=int, default=0,
                    help="0=점추정 | >0=구간 분류. 조건부 p(CP|phi,h) 가 다봉(이봉계수 0.885)이라 분포로 낸다")
    ap.add_argument("--mrisk_reduce", type=str, default="mean", choices=["mean", "cvar", "cvar_conf"],
                    help="회피 압력에 쓸 양. cvar=상위 꼬리 | cvar_conf=확신할 때만")
    ap.add_argument("--mrisk_cvar_alpha", type=float, default=0.8)
    ap.add_argument("--mrisk_center", type=int, default=1, help="타깃 표본 내 중심화(이웃 수 가산 오프셋 제거)")
    ap.add_argument("--mrisk_sample_weight", type=int, default=1, help="표본 내 위험 편차로 가중")
    ap.add_argument("--msl_enable", action="store_true", help="기동 집합 손실(커버리지+순위), tail 표본")
    ap.add_argument("--msl_vocab", type=str, default="", help="데이터셋 C2 v6 어휘(가이던스와 동일)")
    ap.add_argument("--msl_margin", type=float, default=-1.0, help="δ. 음수면 어휘 파일 margin")
    ap.add_argument("--msl_tau_g", type=float, default=0.05, help="커버리지 soft-max 온도")
    ap.add_argument("--msl_tau_s", type=float, default=1.0, help="순위 항 점수 온도")
    ap.add_argument("--msl_cov", type=int, default=1); ap.add_argument("--msl_rank", type=int, default=1)
    ap.add_argument("--msl_pool", type=int, default=200, help="디코드할 후보 모드 수(모션 모드 수 이하)")
    ap.add_argument("--msl_lambda_target", type=float, default=0.1, help="λ = target·‖∂(reg+cls)/∂θ‖/‖∂MSL/∂θ‖")
    ap.add_argument("--msl_lambda_ema", type=float, default=0.9); ap.add_argument("--msl_lambda_every", type=int, default=50)
    ap.add_argument("--msl_weight_thresh", type=float, default=1.0, help="tail = 리샘플러 가중치 > 이 값")
    ap.add_argument("--c2m_grad_reweight", type=int, default=1, help="φ backward 축별 재가중(grad_w, 가이던스와 동일). 0=끔(1차 프로브 재현용)")
    ap.add_argument("--cpcl_theta_quantile", type=float, default=0.0,
                    help="★>0 이면 θp=θn 을 **이 arm 의 CP 주석**에서 계산한다: quantile_q(|CPi−CPj|). "
                         "θ 는 CP 의 절대 단위라 도메인·백본마다 달라야 한다 — 고정 0.33 은 QCNet 처럼 "
                         "CP 폭이 좁은 arm 에서 negative 를 0 으로 만들어 손실을 항등적으로 0 으로 만든다")
    args = ap.parse_args()
    globals()["_RV2U_NB_SRC"] = args.rv2u_nb_src                                       # (2026-10-07) eval_val_minade 가 읽음
    if args.mrisk_dt is None:
        from predictor.percycle.cp_risk import CP_DT as _CPDT
        args.mrisk_dt = _CPDT


    c1_on = bool(_M[args.method].get("c1", False))
    vanilla = args.method == "vanilla"     # 리샘플링·대조 없음(예산 동일 control)
    if vanilla and args.c1_vocab is not None:
        raise SystemExit("[tutr_trainer] vanilla 에 --c1_vocab 가 왔다")
    adaptive = args.c1_lambda_target is not None
    if c1_on and (args.c1_vocab is None or args.c1_warmup is None or args.c1_weight_thresh is None
                  or (not adaptive and args.c1_lambda is None)):
        raise SystemExit("[tutr_trainer] --method wmemstra 는 --c1_vocab/--c1_warmup/--c1_weight_thresh 필수"
                         " (+ --c1_lambda_target 또는 --c1_lambda)")
    if args.c1_version == "v6" and args.c1_target != "score_top1":
        print("[tutr_trainer] ⚠ v6 를 closest 대상에 건다 — v6′ 근거(minADE 상관 0.190 vs 0.027)는 score_top1 기준이다")
    if args.c1_target == "score_top1" and not c1_on:
        raise SystemExit("[tutr_trainer] --c1_target score_top1 은 C1 arm 에서만 의미가 있다")
    if not c1_on and args.c1_vocab is not None:
        raise SystemExit("[tutr_trainer] --method galtraj 에 --c1_vocab 가 왔다 — method 표기 오류")
    _scratch = str(args.init_ckpt) == "none"      # 2026-09-27: --init_ckpt none = 처음부터 학습(가중치 불러오기 생략). 그 외 값은 기존 그대로
    for p, what in ((args.init_ckpt, "init_ckpt"), (args.motion_modes, "motion_modes"), (args.hp_config, "hp_config")):
        if what == "init_ckpt" and _scratch:
            continue
        if not p.is_file():
            raise SystemExit(f"[tutr_trainer] {what} 없음: {p}")

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hp = _load_hp(args.hp_config)
    obs_len, pred_len = args.obs_len, args.pred_len

    sys.path.insert(0, str(args.tutr_dir))
    from dataset import TrajectoryDataset            # type: ignore  (TUTR 엔진)
    from model_feat import TrajectoryModel           # predictor/tutr/model_feat.py
    # ★2026-09-23 — 명시 경로 로드. args.tutr_dir 를 sys.path 맨 앞에 넣기 때문에 그냥
    #   `from galtraj_resampling import ...` 하면 **엔진 사본**(ijat/.../_tutr_patched/)이 우리
    #   predictor/tutr/ 사본을 가린다. 두 파일은 2026-09-23 이전까지 md5 동일(1842655f)이라
    #   기존 결과에는 영향이 없었지만, 우리 쪽만 고치면 그 수정이 조용히 무시된다.
    import importlib.util as _ilu
    _grp = FEND / "predictor" / "tutr" / "galtraj_resampling.py"
    _gsp = _ilu.spec_from_file_location("galtraj_resampling_fend", _grp)
    _gmod = _ilu.module_from_spec(_gsp)
    sys.modules[_gsp.name] = _gmod          # @dataclass 가 sys.modules 로 자기 모듈을 찾는다
    _gsp.loader.exec_module(_gmod)
    ResampleConfig, TailResampler = _gmod.ResampleConfig, _gmod.TailResampler
    mine_minade_per_sample = _gmod.mine_minade_per_sample

    dpath = str(args.data_dir if args.data_dir else args.tutr_dir / "dataset") + "/"
    for sp in ("train", "val"):
        if not (Path(dpath) / f"{args.dataset_name}_{sp}.pkl").exists():
            raise SystemExit(f"[tutr_trainer] pkl 없음: {dpath}{args.dataset_name}_{sp}.pkl (드라이버가 먼저 만든다)")
    kw = dict(translation=True, rotation=True, scaling=True, obs_len=obs_len, dist_threshold=hp.dist_threshold, smooth=False)
    K4 = args.rv2u_nbR in ("lastframe_k4", "obs_k4", "obs_mk8")                                # (2026-10-03 clean V8) R 이웃 = lastframe_k4 · (2026-10-06) obs_k4 = 관측 구간만으로 고른 R 이웃(4-요소 pkl 은 build_tutr_k4_pkl --nb_rule obs_k4)
    _DSC = TrajectoryDataset
    if K4:
        from predictor.percycle.tutr_k4_dataset import TrajectoryDatasetK4 as _DSC
    train_set = _DSC(dpath, args.dataset_name, "train", return_index=True, **kw)
    val_set = _DSC(dpath, args.dataset_name, "val", return_index=False, **kw)
    if K4 and int(args.rv2u_fut_mask):                                               # (2026-10-06 obs_k4) R 이웃 결측 칸 PAD 보존
        train_set.pad_keep = True; val_set.pad_keep = True
    INFER_MULT = 2   # 추론 전용 로더(검증·채굴) 배치 배수 — 결과 불변. ×8 은 LIS 채굴에서 attention 4.9 GiB 할당·프로세스 21.6 GiB 점유로 동시 실행 OOM(2026-09-10 20:02)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=hp.batch_size * INFER_MULT, shuffle=False,
                                             collate_fn=val_set.coll_fn, num_workers=8, pin_memory=True, persistent_workers=True)

    rcfg = ResampleConfig(tail_ratio=args.tail_ratio, mine_num_k=args.mine_num_k, weight_decay=args.weight_decay_resample,
                          tail_boost=args.tail_boost, min_weight=args.min_weight, max_weight=args.max_weight,
                          normalize_mean_to_one=True,
                          boost_mode=str(args.resamp_boost_mode), ema_m=float(args.resamp_ema_m),
                          ema_target=float(args.resamp_ema_target))
    if int(args.no_resample) and c1_on:
        raise SystemExit("[tutr_trainer] --no_resample 1 은 C1(tail 가중치 사용)과 함께 쓸 수 없다")
    resampler = None if ((vanilla and not int(args.o13_resample)) or int(args.no_resample)) else TailResampler(len(train_set), rcfg)   # (2026-10-22 van13) --o13_resample 1 이면 vanilla 도 재표집
    if int(args.no_resample):
        print("[tutr_trainer] ★ --no_resample 1 — tail 리샘플러 끔(균등 셔플, vanilla 와 같은 표집)", flush=True)
    mine_loader = torch.utils.data.DataLoader(train_set, batch_size=hp.batch_size * INFER_MULT, shuffle=False,
                                              collate_fn=(train_set.coll_fn_base if K4 else train_set.coll_fn), num_workers=8, pin_memory=True,
                                              persistent_workers=True)   # 매 epoch 재생성하지 않는다
    # 학습 로더는 **하나**를 persistent 로 유지하고, 리샘플러 가중치는 샘플러 텐서에 in-place 로 복사한다.
    # WeightedRandomSampler 는 epoch 마다 __iter__ 시점의 weights 로 뽑으므로 매 epoch 새 DataLoader 를 만드는 것과 분포가 같다.
    if resampler is not None:
        sampler_w = resampler.weights.clone()
        train_sampler = torch.utils.data.WeightedRandomSampler(sampler_w, num_samples=len(train_set), replacement=True)
        loader = torch.utils.data.DataLoader(train_set, batch_size=hp.batch_size, sampler=train_sampler,
                                             collate_fn=train_set.coll_fn, num_workers=8, pin_memory=True, persistent_workers=True)
    else:
        loader = torch.utils.data.DataLoader(train_set, batch_size=hp.batch_size, shuffle=True,
                                             collate_fn=train_set.coll_fn, num_workers=8, pin_memory=True, persistent_workers=True)

    motion_modes = torch.tensor(pickle.load(open(args.motion_modes, "rb")), dtype=torch.float32, device=device)
    num_k = min(args.num_k, motion_modes.shape[0])
    val_k = min(int(args.val_k) or args.num_k, motion_modes.shape[0])

    model = TrajectoryModel(in_size=2, obs_len=obs_len, pred_len=pred_len, embed_size=hp.model_hidden_dim,
                            enc_num_layers=2, int_num_layers_list=[1, 1], heads=4, forward_expansion=2).to(device)
    if _scratch:
        print("[tutr_trainer] ★ --init_ckpt none — 처음부터 학습(무작위 초기화, seed 고정)", flush=True)
    else:
        model.load_state_dict(torch.load(args.init_ckpt, map_location=device, weights_only=True))
    O13 = Path(args.o13_run_dir) if args.o13_run_dir else None                    # (2026-10-21 ours13) run_contract 기록 폴더(없으면 기존 동작)
    LORA = int(args.o13_lora_r) > 0
    if O13 is not None:
        O13.mkdir(parents=True, exist_ok=True)
    if LORA:                                                                        # (2026-10-21 ours13) 백본 고정 + LoRA(B=0 → 시작 ΔW=0)
        from predictor.percycle import o13_lora as LR
        _LSTD = list(model.state_dict().keys()); _LORIG0 = LR.originals(model)
        _LREP = LR.apply_lora(model, int(args.o13_lora_r), float(args.o13_lora_alpha)); model = model.to(device)
        _lora_ps = LR.lora_params(model)
        _LINIT = None
        if args.o13_lora_init:                                                      # (2026-12-04 s300) 직전 라운드 LoRA A·B 적재(이름·모양 완전 일치만 허용)
            _li = torch.load(args.o13_lora_init, map_location="cpu", weights_only=True)
            _lcur = {n_: p_ for n_, p_ in model.named_parameters() if ".parametrizations." in n_ and not n_.endswith(".original")}
            assert set(_li) == set(_lcur) and all(tuple(_li[k_].shape) == tuple(_lcur[k_].shape) for k_ in _lcur), ("--o13_lora_init 키·모양 불일치", sorted(set(_li) ^ set(_lcur))[:5])
            with torch.no_grad():
                for k_, p_ in _lcur.items(): p_.copy_(_li[k_].to(device=p_.device, dtype=p_.dtype))
            _LINIT = {"path": str(args.o13_lora_init), "n_tensors": len(_li), "max_abs_after_load": max(float((_lcur[k_].detach().cpu() - _li[k_]).abs().max()) for k_ in _lcur)}
            print(f"[tutr_trainer] ★ s300 LoRA A·B 적재 ← {args.o13_lora_init} ({len(_li)} 텐서, 적재 뒤 최대 차 {_LINIT['max_abs_after_load']})", flush=True)
        assert not any(p.requires_grad for n_, p in model.named_parameters() if not (".parametrizations." in n_ and not n_.endswith(".original"))), "LoRA 판: 백본 원본이 학습 대상"
        assert len(_LREP) > 0 and all(p.requires_grad for p in _lora_ps), "LoRA 대상 없음/학습 불가"
        if O13 is not None:
            (O13 / "lora_meta.json").write_text(json.dumps({"r": int(args.o13_lora_r), "alpha": float(args.o13_lora_alpha), "targets": [list(x) for x in _LREP],
                                                            "n_targets": len(_LREP), "n_linear": sum(1 for x in _LREP if x[1] == "linear"), "n_mha_in_proj": sum(1 for x in _LREP if x[1] == "mha_in_proj"),
                                                            "lora_params_total": sum(x[3] for x in _LREP), "frozen_backbone_numel": sum(v.numel() for v in _LORIG0.values()),
                                                            "impl": str(Path(LR.__file__).resolve()), "rule": "W = W0 + (α/r)·B·A, A kaiming_uniform(a=√5), B=0, r_eff = min(r, d_out, d_in)",
                                                            **({"lora_init": _LINIT} if _LINIT is not None else {})}, ensure_ascii=False, indent=1))
        print(f"[tutr_trainer] ★ ours13 LoRA r {args.o13_lora_r} α {args.o13_lora_alpha} — 대상 {len(_LREP)}개 · LoRA 매개변수 {sum(x[3] for x in _LREP)} · 백본 고정", flush=True)
        if float(args.o13_lr) > 0: print(f"[tutr_trainer] ★ LoRA 학습률 {args.o13_lr:g} (hp.lr {hp.lr:g} 대신)", flush=True)
        opt = torch.optim.AdamW(_lora_ps, lr=(float(args.o13_lr) if float(args.o13_lr) > 0 else hp.lr))                                # 백본 묶음 = LoRA A·B 만(AdamW 기본 설정 = 기존 백본 묶음과 같은 처리)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=hp.lr)       # 사이클마다 새로(스케줄 없음: TUTR 원본과 동일)

    def _o13_bb_sd():
        """(2026-10-21 ours13) 저장용 백본 state_dict — LoRA 면 원래 키 그대로 W0+ΔW 병합(평가기 무수정), 아니면 기존 model.state_dict()."""
        return LR.merged_state(model, _LSTD) if LORA else model.state_dict()
    rv2 = None
    if args.rv2_ckpt:                                           # (2026-09-29) R_v2(TUTR)
        if args.mrisk_mod:
            raise SystemExit("[tutr_trainer] --rv2_ckpt 는 --mrisk_mod(기존 변조)와 함께 쓰지 않는다")
        if args.rv2u_variant:                                    # (2026-09-29) 범용판 U1~U4
            from predictor.percycle.rv2u_tutr import TutrRV2U
            rv2 = TutrRV2U(args.rv2_ckpt, D=hp.model_hidden_dim, variant=args.rv2u_variant, topm=args.rv2_topm, dim=args.rv2u_dim,
                           obs_len=args.obs_len, pred_len=args.pred_len, e3_lam=args.rv2u_e3_lam, lossform=args.rv2u_lossform, tokform=args.rv2u_tokform,
                           cap_c=args.rv2u_cap_c, delta_s=args.rv2u_delta_s, tau=args.rv2u_tau, lam_cp_max=args.rv2u_lam_cp_max,
                           score_fix=bool(args.rv2u_score_fix), dec_in=bool(args.rv2u_dec_in), rhp_gate=bool(args.rv2u_rhp_gate),
                           ttc_lam=args.rv2u_ttc_lam, ttc_thr=args.rv2u_ttc_thr, ttc_s=args.rv2u_ttc_s, ttc_dt=args.rv2u_ttc_dt,
                           risk_onesided=bool(args.rv2u_risk_onesided), risk_nongt=bool(args.rv2u_risk_nongt),
                           risk_target=args.rv2u_risk_target, rng_r=args.rv2u_rng_r, rng_beta=args.rv2u_rng_beta,
                           own_rng_w=bool(args.rv2u_own_rng_w), diag_grad=bool(args.rv2u_diag_grad), no_acc=bool(args.rv2u_no_acc), rng_phi=args.rv2u_rng_phi, rng_ecdf=args.rv2u_rng_ecdf, bb_detach=bool(args.rv2u_bb_detach), rng_q=args.rv2u_rng_q, risk_repr=args.rv2u_risk_repr, mod_dec_eval=bool(args.rv2u_mod_dec_eval), tgt_dec_eval=bool(args.rv2u_tgt_dec_eval), acc_winner=args.rv2u_acc_winner, mod_src=args.rv2u_mod_src, own_w=args.rv2u_own_w, fut_mask=bool(args.rv2u_fut_mask), lam_fix=float(args.rv2u_lam_fix)).to(device)
            if args.rv2u_resume:
                _rs = torch.load(args.rv2u_resume, map_location=device, weights_only=False)
                _mi, _un = rv2.load_state_dict(_rs["state"], strict=False)      # (γ 게이트) 이전 ckpt 에 gam_in/g_gam 없으면 0 초기화(γ=1) 그대로
                assert not _un and set(_mi) <= {"mod.gam_in.weight", "mod.gam_in.bias", "mod.g_gam", "mod.r_in.weight", "mod.r_in.bias"}, (_mi, _un)
                print(f"[tutr_trainer] ★ R_v2 이어받기 {args.rv2u_resume} (variant {_rs.get('variant')}, lossform {_rs.get('lossform')})", flush=True)
            if args.o13_init_rv2:                                                    # (2026-10-21 ours13 D1) 변조 모듈 = 표 2 체크포인트, R = --rv2_ckpt(증강6 사전학습) 그대로
                assert not args.rv2u_resume, "--o13_init_rv2 와 --rv2u_resume 는 함께 쓰지 않음"
                _o13k = torch.load(args.o13_init_rv2, map_location=device, weights_only=False)
                _o13m = {k_[len("mod."):]: v_ for k_, v_ in _o13k["state"].items() if k_.startswith("mod.")}
                assert _o13m and all(str(_o13k.get(k_)) == str(v_) for k_, v_ in (("variant", args.rv2u_variant), ("lossform", args.rv2u_lossform), ("tokform", args.rv2u_tokform))), "표 2 rv2 설정 ≠ 현재 인자"
                rv2.mod.load_state_dict(_o13m, strict=True)
                print(f"[tutr_trainer] ★ ours13 변조 모듈 적재 ← {args.o13_init_rv2} ({len(_o13m)} 텐서, g {float(rv2.mod.g):.4f}) · R·edges·gslot_w = {args.rv2_ckpt}", flush=True)
            print(f"[tutr_trainer] ★ R_v2 범용판 {args.rv2u_variant} {rv2.cfg} · 토큰 {args.rv2u_dim}({args.rv2u_tokform}) · E3 λ {args.rv2u_e3_lam} · 손실 {args.rv2u_lossform} "
                  f"· F1 cap {args.rv2u_cap_c}/δ_s {args.rv2u_delta_s} · F2 τ {args.rv2u_tau} · F3 λ_cp≤{args.rv2u_lam_cp_max} · 점수 고정 {args.rv2u_score_fix} · 디코더 입력 {args.rv2u_dec_in} · 위험 표현 {args.rv2u_risk_repr}", flush=True)
        else:
            from predictor.percycle.rv2_tutr import TutrRV2
            rv2 = TutrRV2(args.rv2_ckpt, D=hp.model_hidden_dim, topm=args.rv2_topm, beta0=args.rv2_beta0,
                          obs_len=args.obs_len, pred_len=args.pred_len, ref=args.rv2_ref, loss=args.rv2_loss,
                          lam_risk=args.rv2_lam_risk).to(device)
            print(f"[tutr_trainer] ★ R_v2 기준 {args.rv2_ref} · 손실 {args.rv2_loss} (λ_risk {args.rv2_lam_risk})", flush=True)
        opt.add_param_group({"params": list(rv2.mod.parameters()), **({"weight_decay": float(args.rv2_mod_wd)} if float(args.rv2_mod_wd) >= 0 else {})})   # (2026-10-02 ③)
        opt.add_param_group({"params": list(rv2.R.parameters()), "lr": args.rv2_lr, "weight_decay": 0.0})
        if getattr(rv2, "mod_src", "risk") == "cand":                                          # (2026-10-06 CandMod 2차) 후보 잔차 모듈을 변조 모듈과 같은 설정으로 등록(1차 누락 수정)
            opt.add_param_group({"params": list(rv2.cmod.parameters()), **({"weight_decay": float(args.rv2_mod_wd)} if float(args.rv2_mod_wd) >= 0 else {})})
        _optp = {id(q) for g_ in opt.param_groups for q in g_["params"]}                        # (2026-10-06) 학습 가능한 rv2 매개변수가 전부 옵티마이저에 있어야 한다(누락 시 학습 전 중단)
        _miss = [n_ for n_, q in rv2.named_parameters() if q.requires_grad and id(q) not in _optp]
        assert not _miss, f"[tutr_trainer] 옵티마이저에 없는 rv2 매개변수: {_miss[:8]}"
        print(f"[tutr_trainer] R_v2 매개변수 옵티마이저 등록 확인: {sum(1 for _ in rv2.parameters())}개 전부(mod_src={getattr(rv2, 'mod_src', 'risk')})", flush=True)
        print(f"[tutr_trainer] ★ R_v2 {args.rv2_ckpt} · 상위 {args.rv2_topm} 후보 · β0 {args.rv2_beta0} · λ_dir {args.rv2_lam_dir} "
              f"(기울기 → 변조만) · 온라인 R lr {args.rv2_lr} · 워밍업 {args.rv2_warmup}ep(lr {args.rv2_warm_lr})", flush=True)
    # ── (나) 백본 위험 보조 감독 (2026-09-27): nei_embedding(ego, 이웃) → 이웃별 CP 구간 로짓 [B,N-1,P,nb] ──
    aux_head = None; aux_opt = None; aux_edges = None; aux_lam = 0.0
    attnc_lam = 0.0; _attn_main = None
    if int(args.aux_cp):
        if not args.mrisk_field_ckpt:
            raise SystemExit("[tutr_trainer] --aux_cp 1 은 --mrisk_field_ckpt(구간 경계 field_edges)가 필요하다")
        _ack = torch.load(args.mrisk_field_ckpt, map_location="cpu", weights_only=False)
        aux_edges = _ack["field_edges"].to(device); _anb = int(_ack["field_cfg"]["n_bins"])
        _E = model.nei_embedding.out_features
        aux_head = torch.nn.Sequential(torch.nn.Linear(2 * _E, int(args.aux_cp_hidden)), torch.nn.ReLU(),
                                       torch.nn.Linear(int(args.aux_cp_hidden), pred_len * _anb)).to(device)
        aux_opt = torch.optim.Adam(aux_head.parameters(), lr=hp.lr)
        print(f"[tutr_trainer] ★ aux_cp — 백본 nei_embedding 위 CP 보조 헤드 (E={_E}, nb={_anb}, 경계 {args.mrisk_field_ckpt}) "
              f"목표 기울기비 {args.aux_cp_target} 상한 {args.aux_cp_lam_max}", flush=True)
    # ── (2026-09-30 RHP ③) 이웃 미래 종점 보조 과제 — 백본 nei_embedding 이 "이웃이 갈 곳" 을 담게. 기본 0 = 기존 argv 불변
    aux_nf = None; _NF_IDX = (5, 11, 17, 23, 29); _NF_SCALE = 10.0
    if int(args.aux_nfut):
        _E = model.nei_embedding.out_features
        aux_nf = torch.nn.Sequential(torch.nn.Linear(_E, _E), torch.nn.ReLU(), torch.nn.Linear(_E, 2 * len(_NF_IDX))).to(device)
        opt.add_param_group({"params": list(aux_nf.parameters())})
        print(f"[tutr_trainer] ★ aux_nfut — nei_embedding 위 이웃 종점 보조 헤드(horizon {_NF_IDX}, λ {args.aux_nfut_lam})", flush=True)
    # ── (2026-09-30 RHP 위에 ours) sota RHP 헤드 — 학습·검증·워밍업 forward 앞에 arm(mode_encoder one-shot hook)
    rhp_head = None; pre_fwd = None
    if args.rhp_head:
        import sys as _sys; _sys.path.insert(0, "/media/user/서도현7")
        from sota.rhp import RHPHead as _RHP
        rhp_head = _RHP(hp.model_hidden_dim, motion_modes.detach().cpu(), dt=float(args.rhp_dt), endpoint_time=5, branch=args.rhp_branch, cp_mode=args.rhp_cp_mode, cp_ch=int(args.rhp_cp_ch), in_risk=bool(args.rhp_in_risk)).to(device)
        if str(args.rhp_head) == "scratch":                                            # (2026-10-03 V8 처음부터) RHP 헤드 무작위 초기화(체크포인트 미적재)
            print("[tutr_trainer] ★ --rhp_head scratch — RHP 헤드 무작위 초기화(RHP 처음부터 학습과 같은 생성 인자)", flush=True)
        else:
            rhp_head.load_head_state(torch.load(args.rhp_head, map_location=device, weights_only=False)["head"])
        rhp_head.attach(model)
        if args.rhp_cp_mode != "none":
            assert rv2 is not None and getattr(rv2, "universal", False), "--rhp_cp_mode 는 --rv2u_variant 와 같이"
            from predictor.percycle.maneuver_risk_adapter import tutr_h_parts as _thp
            from predictor.percycle.rv2u_tutr import anchor_cp as _acp
            print(f"[tutr_trainer] ★ RHP 위험장 입력 ← R 앵커별 CP ({args.rhp_cp_mode}; riskembed1 in={rhp_head.riskembed1.net[0].in_features})", flush=True)
        if int(args.rhp_freeze):
            for _q in rhp_head.parameters(): _q.requires_grad_(False)
            rhp_head.eval()
        else:
            opt.add_param_group({"params": list(rhp_head.parameters())})
        _rhp_last = {}
        def pre_fwd(_no, _mk, _ped=None):
            if args.rhp_cp_mode == "none":
                _rhp_last["ro"] = rhp_head.arm(model, _no, _mk); return
            assert _ped is not None
            _, _, _nm = _thp(_no, _mk)
            _rhp_last["ro"] = rhp_head.arm(model, _no, _mk, cp_fn=lambda pf: _acp(rv2, _ped, _no[:, 1:], _nm, pf, rhp_head.ep_idx, with_gt=(rhp_head.cp_ch == 4)))
        print(f"[tutr_trainer] ★ RHP 헤드 {args.rhp_head} (dt {args.rhp_dt}, branch {args.rhp_branch}, goal_w {args.rhp_goal_weight}, freeze {args.rhp_freeze}) 위에 학습", flush=True)
    if K4:
        assert rv2 is not None and getattr(rv2, "universal", False) and args.rv2u_nb_src in ("selfpred", "gtfut"), "--rv2u_nbR lastframe_k4/obs_k4 는 범용판 R + --rv2u_nb_src selfpred|gtfut 와 함께"
        print(f"[tutr_trainer] ★ clean V8: R_online 이웃 = {args.rv2u_nbR} (R 입력·자기 전개·R 정답·GT 슬롯·q-hinge CP·val 안전 지표) · 백본/RHP = 엔진 이웃 · fut_mask={int(args.rv2u_fut_mask)}", flush=True)
    _nbR = (lambda b_: (b_[-2].to(device).float(), b_[-1].to(device))) if K4 else (lambda b_: None)
    nb_fn = None                                                                        # (2026-10-03 v8) 이웃 자기-전개 → R 입력
    if rv2 is not None and getattr(rv2, "universal", False) and getattr(rv2.R, "cv_in", False) and getattr(rv2.R, "cv_src", "cv") == "pred":
        assert args.rv2u_nb_src == "selfpred", "R 이 cv_src=pred 인데 --rv2u_nb_src 가 none(조용한 등속 폴백 금지)"
        assert rhp_head is None or args.rhp_cp_mode == "none", "selfpred 는 rhp_cp_mode none 만 지원"
        from predictor.percycle.self_rollout import rollout_for_R as _rfr
        nb_fn = lambda _p, _n, _m: _rfr(model, _p, _n, _m, motion_modes, rhp_head=rhp_head, rhp_eval=bool(args.rhp_eval_aux))
        print("[tutr_trainer] ★ v8: R 입력 = 이웃 자기-전개 6모드·π(eval 모드·no_grad" + (", RHP arm" if rhp_head is not None else "") + ")", flush=True)
    elif args.rv2u_nb_src == "selfpred":
        raise SystemExit("[tutr_trainer] --rv2u_nb_src selfpred 는 cv_src=pred R 과 함께")
    if rv2 is not None and (float(args.rv2u_acc_w) != 1.0 or float(args.rv2u_cp_w) != 1.0):   # (2026-10-08 L_mod 항 분해)
        rv2.acc_w, rv2.cp_w = float(args.rv2u_acc_w), float(args.rv2u_cp_w); print(f"[tutr_trainer] ★ L_mod 항 가중: acc_w {rv2.acc_w} · cp_w {rv2.cp_w} · own_w {args.rv2u_own_w}", flush=True)
    if rv2 is not None and int(args.rv2u_cls_fix):                                          # (2026-10-08 §58 수정)
        rv2.cls_fix = True; print("[tutr_trainer] ★ cls_head 결함 수정: 두 번째 cls_head 호출 전 autocast 캐시 비움(cls_head 학습됨)", flush=True)
    if rv2 is not None and float(args.rv2u_static_thr) > 0:                                 # (2026-10-08) 정지 이웃 마스크
        assert K4, "--rv2u_static_thr 는 --rv2u_nbR 이웃 규칙과 함께"
        rv2.static_thr = float(args.rv2u_static_thr); print(f"[tutr_trainer] ★ 정지 이웃 마스크: l_cp·DirectGT 라벨에서 관측 이동 < {args.rv2u_static_thr} m 인 R 이웃 제외(CE_R·R 입력 불변)", flush=True)
    kd = None                                                                          # (2026-10-07 KD) Privileged Candidate-Ranking Distillation teacher
    if args.kd_mode != "none":
        assert args.kd_teacher_dir and rv2 is not None and getattr(rv2, "universal", False) and K4, "--kd_mode 는 --kd_teacher_dir + 범용판 R + --rv2u_nbR 와 함께"
        from predictor.percycle.rv2u_kd import KDTeacher
        with torch.random.fork_rng(devices=[device] if str(device).startswith("cuda") else []):      # teacher 구성이 student 의 난수열을 바꾸지 않게(RHP 2단계 K-1 교훈)
            kd = KDTeacher(args.kd_mode, args.kd_teacher_dir, args, hp, motion_modes, device, obs_len, pred_len, TrajectoryModel, tau=args.kd_tau, gamma=args.kd_gamma, prefix=args.kd_teacher_prefix)
        _optp2 = {id(q) for g_ in opt.param_groups for q in g_["params"]}
        assert all(id(q) not in _optp2 and not q.requires_grad for q in kd.parameters()), "KD teacher 매개변수가 옵티마이저에 있거나 학습 가능"
        print(f"[tutr_trainer] ★ KD teacher {args.kd_mode} ← {args.kd_teacher_dir} (τ {args.kd_tau}, λ_list {args.kd_lam}, γ {args.kd_gamma}, R cv_src={getattr(kd.rv2.R, 'cv_src', '?')}) — 고정·eval·no_grad, student top-{rv2.topm} 위에서 채점", flush=True)
        if args.kd_teacher_prefix != "last":                                               # (2026-10-11) 기본(last)이면 로그도 옛 그대로
            print(f"[tutr_trainer] ★ KD teacher 체크포인트 접두 = {args.kd_teacher_prefix} ({args.kd_teacher_prefix}.pth·rv2_{args.kd_teacher_prefix}.pt)", flush=True)
    if args.rv2u_nb_src == "gtfut":                                                     # (2026-10-07 RV2U teacher 관문) 이웃 정답 미래 입력: cv_src=gt R + K4 이웃 필수, 배포 불가
        assert rv2 is not None and getattr(rv2, "universal", False) and getattr(rv2.R, "cv_src", "cv") == "gt" and K4, "--rv2u_nb_src gtfut 는 cv_src=gt R(V4D) + --rv2u_nbR 이웃 규칙과 함께"
        print("[tutr_trainer] ★ teacher: R 입력 = R 이웃 정답 미래(gtfut) — 상한, 배포 불가", flush=True)
    elif getattr(rv2, "R", None) is not None and getattr(rv2.R, "cv_src", "cv") == "gt":
        raise SystemExit("[tutr_trainer] R 이 cv_src=gt 인데 --rv2u_nb_src 가 gtfut 가 아님(조용한 등속 폴백 금지)")
    if int(args.rv2u_rhp_gate):
        assert rv2 is not None and getattr(rv2, "universal", False) and rhp_head is not None, "--rv2u_rhp_gate 1 은 --rv2u_variant 와 --rhp_head 가 같이 있어야 한다"
        object.__setattr__(rv2, "rhp_head", rhp_head)          # 서브모듈 등록 없이 참조만(state_dict·옵티마이저 중복 방지)
        print("[tutr_trainer] ★ γ 게이트: R_v2 변조가 RHP 주입 항을 후보별로 되감음(g_gam·gam_in 0 초기화 = RHP 그대로에서 시작)", flush=True)
    cls_crit = torch.nn.CrossEntropyLoss()

    # ── (2026-12-06 s300 보완 전문가 v2b-T) PLAN_tutr_cx_build_20261206.md S2 ─────────────────────────────────────────────
    CX_VAL = int(args.cx_val); CX_SIG = str(args.cx_signal); CX_SLOT = int(args.cx_slot_loss); CX_ON = bool(CX_VAL or CX_SIG or CX_SLOT)
    if CX_ON:
        assert LORA and vanilla and rv2 is None and not args.mrisk_mod and O13 is not None, "--cx_* 는 --o13_lora_r>0 · --method vanilla · 변조 없음 · --o13_run_dir 전제"
        sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr")
        from tutr_cx_lib import cx_terms_traj, EPS_REL as _CXEPS
        _CXL = [m_ for m_ in model.modules() if isinstance(m_, LR._LoRA)]
        assert len(_CXL) == sum(1 if x_[1] == "linear" else 3 for x_ in _LREP), (len(_CXL), len(_LREP))

        CX_TCH = []                                                                    # (12-06 방안 B) 고정 teacher 들(병합 가중치, eval, 기울기 없음)
        if str(args.cx_teachers):
            assert CX_SLOT and str(args.cx_reg) == "closest", "--cx_teachers 는 --cx_slot_loss 1 --cx_reg closest 와 함께"
            with torch.random.fork_rng(devices=[device] if str(device).startswith("cuda") else []):      # teacher 생성이 student 난수열을 바꾸지 않게
                for _tp in str(args.cx_teachers).split(","):
                    assert Path(_tp).is_file(), _tp
                    _tm = TrajectoryModel(in_size=2, obs_len=obs_len, pred_len=pred_len, embed_size=hp.model_hidden_dim, enc_num_layers=2, int_num_layers_list=[1, 1], heads=4, forward_expansion=2).to(device)
                    _tm.load_state_dict(torch.load(_tp, map_location=device, weights_only=True)); _tm.eval()
                    for _q in _tm.parameters(): _q.requires_grad_(False)
                    CX_TCH.append(_tm)
            print(f"[tutr_trainer] ★ cx 궤적 teacher {len(CX_TCH)}개 ← {args.cx_teachers} (λ {args.cx_traj_lam}, T {args.cx_traj_T}) — 고정·eval·no_grad", flush=True)

        class _CXTh0:                                                                  # θ0 = 같은 모델에서 LoRA 배율을 0 으로(W = W0 + scale·BA)
            def __enter__(self):
                self.s_ = [(m_, m_.scale) for m_ in _CXL]
                for m_ in _CXL: m_.scale = 0.0
            def __exit__(self, *a_):
                for m_, v_ in self.s_: m_.scale = v_

        def cx_cands(po, no, mk, th0):
            was_ = model.training; model.eval()
            try:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    if th0:
                        with _CXTh0(): pt_, sc_ = model(po, no, motion_modes, mk, None, test=True, num_k=6)
                    else:
                        pt_, sc_ = model(po, no, motion_modes, mk, None, test=True, num_k=6)
            finally:
                model.train(was_)
                torch.clear_autocast_cache()      # no_grad 안에서 만든 LoRA A·B 의 bf16 사본이 바깥 학습 autocast 캐시에 남아 기울기를 끊는다(12-06 G3 실측; rv2u_cls_fix 와 같은 종류)
            return pt_.float().reshape(po.shape[0], 6, pred_len, 2), torch.topk(sc_.float(), k=6, dim=-1).indices

        def _t1(x_):
            x_ = np.asarray(x_, dtype=np.float64); return float(x_[x_ >= np.quantile(x_, .99)].mean())

        @torch.no_grad()
        def cx_val_eval():
            acc_ = {k_: [] for k_ in ("r", "e0", "G", "L", "U", "has", "g", "rank", "a5E", "a5_0", "rstar", "hit")}
            for bt_ in val_loader:
                ped_, neis_, mask_ = bt_[0].to(device), bt_[1].to(device), bt_[2].to(device)
                po_, no_ = ped_[:, :obs_len], neis_[:, :, :obs_len]; gt_ = ped_[:, obs_len:obs_len + pred_len].float()
                P_, _ = cx_cands(po_, no_, mask_, True); Q_, _ = cx_cands(po_, no_, mask_, False); t_ = cx_terms_traj(P_, Q_, gt_, m=int(args.cx_m))
                dyn_ = ((gt_[:, 1:] - gt_[:, :-1]).norm(dim=-1).sum(1) >= float(args.cx_min_path))
                a5E_ = (Q_[:, :5] - gt_[:, None]).norm(dim=-1).mean(-1).min(1).values; a50_ = (P_[:, :5] - gt_[:, None]).norm(dim=-1).mean(-1).min(1).values
                for k_ in ("r", "e0", "G", "L", "U", "has", "g", "rank", "rstar", "hit"): acc_[k_].append(t_[k_].float()[dyn_].cpu())
                acc_["a5E"].append(a5E_[dyn_].cpu()); acc_["a5_0"].append(a50_[dyn_].cpu())
            v_ = {k_: torch.cat(x_).numpy() for k_, x_ in acc_.items()}
            return {"n_dyn": int(len(v_["r"])), "val_cx_r": float(v_["r"].mean()), "val_cx_r_top1": _t1(v_["r"]), "val_cx_e0": float(v_["e0"].mean()), "val_cx_e0_top1": _t1(v_["e0"]),
                    "val_cx_G": float(v_["G"].mean()), "val_cx_L": float(v_["L"].mean()), "val_cx_U_frac": float(v_["U"].mean()), "val_cx_used_frac": float(v_["has"].mean()), "val_cx_g_frac": float(v_["g"].mean()),
                    "val_cx_rank_mean": float(v_["rank"][v_["has"] > 0].mean()) if (v_["has"] > 0).any() else float("nan"),
                    "val_minADE5_expert": float(v_["a5E"].mean()), "val_top1at5_expert": _t1(v_["a5E"]), "val_minADE5_theta0": float(v_["a5_0"].mean()),
                    "val_cx_rstar": float(v_["rstar"].mean()), "val_cx_leak": float(v_["r"].mean() - v_["rstar"].mean()),
                    "val_cx_kappa": float(v_["hit"].sum() / max(float((v_["has"] > 0).sum()), 1.0))}

        def cx_log(e_):
            _rs = (torch.get_rng_state(), torch.cuda.get_rng_state_all(), np.random.get_state(), __import__("random").getstate())   # 평가가 학습 난수열을 건드리지 않게(DataLoader 반복이 전역 난수를 씀)
            try:
                r_ = {"epoch": int(e_), "at": time.strftime("%F %T"), **cx_val_eval()}
            finally:
                torch.set_rng_state(_rs[0]); torch.cuda.set_rng_state_all(_rs[1]); np.random.set_state(_rs[2]); __import__("random").setstate(_rs[3])
            with open(O13 / "val_cx.jsonl", "a") as f_: f_.write(json.dumps(r_) + "\n")
            print(f"[tutr_trainer] cx val e{e_}: r {r_['val_cx_r']:.4f} (e0 {r_['val_cx_e0']:.4f}) top1 {r_['val_cx_r_top1']:.3f} G {r_['val_cx_G']:.4f} L {r_['val_cx_L']:.4f} 사용률 {r_['val_cx_used_frac']:.3f}", flush=True)

        @torch.no_grad()
        def cx_mine_r():                                                                # 재표집용 표본별 r (mine_minade_per_sample 과 같은 입출력)
            n_ = len(mine_loader.dataset); er_ = torch.zeros(n_, dtype=torch.float32); sn_ = torch.zeros(n_, dtype=torch.bool)
            for bt_ in mine_loader:
                assert len(bt_) == 4, "cx_mine_r: 배치 (ped, neis, mask, indices) 필요"
                ped_, neis_, mask_, ix_ = bt_[0].to(device), bt_[1].to(device), bt_[2].to(device), bt_[3].long().cpu()
                po_, no_ = ped_[:, :obs_len], neis_[:, :, :obs_len]; gt_ = ped_[:, obs_len:obs_len + pred_len].float()
                P_, _ = cx_cands(po_, no_, mask_, True); Q_, _ = cx_cands(po_, no_, mask_, False)
                er_[ix_] = cx_terms_traj(P_, Q_, gt_, m=int(args.cx_m))["r"].float().cpu(); sn_[ix_] = True
            assert bool(sn_.all()), "cx_mine_r: 못 본 표본"
            return er_
        (O13 / "cx_meta.json").write_text(json.dumps({"cx_val": CX_VAL, "cx_signal": CX_SIG, "cx_slot_loss": CX_SLOT, "beta": float(args.cx_beta), "rho": float(args.cx_rho), "lamL": float(args.cx_lamL), "g0": str(args.cx_g0),
                                                      "min_path": float(args.cx_min_path), "m": int(args.cx_m), "delta": "표본별 d(p5)" if int(args.cx_m) == 1 else f"표본별 d(p{6 - int(args.cx_m)})", "n_lora_modules": len(_CXL), "eps_rel": _CXEPS, "plan": "TB_SCI/PLAN_tutr_cx_build_20261206.md"}, ensure_ascii=False, indent=1))
        print(f"[tutr_trainer] ★ cx(보완 전문가 v2b-T): val {CX_VAL} signal '{CX_SIG}' slot_loss {CX_SLOT} β {args.cx_beta} ρ {args.cx_rho} λL {args.cx_lamL} g0 {args.cx_g0} · LoRA 모듈 {len(_CXL)}", flush=True)

    scope = C1Scope(thresh=args.c1_weight_thresh, scope=args.c1_scope) if c1_on else None
    v6 = args.c1_version == "v6"
    fac_w = None
    if v6 and args.c1_factor_weights:
        fac_w = {k: float(v) for k, v in (kv.split(":") for kv in args.c1_factor_weights.split(","))}
    if c1_on:
        lam_eff = float(args.c1_lambda) if not adaptive else 0.0     # 적응이면 첫 측정 전까지 0
        args.out.mkdir(parents=True, exist_ok=True)      # out 은 아래에서 정의되므로 args.out 을 직접 쓴다
        _sc = next(iter(torch.utils.data.DataLoader(train_set, batch_size=256, shuffle=False, collate_fn=train_set.coll_fn)))
        _sample = _sc[0][:, obs_len:obs_len + pred_len, :2]
        if v6:
            pc = load_vocab_v6(args.c1_vocab, device=device)          # δ=0 · md5 불일치 시 여기서 중단
            if int(pc["meta"]["pred_len"]) != pred_len:
                raise SystemExit(f"[tutr_trainer] 어휘 pred_len={pc['meta']['pred_len']} != {pred_len}")
            pc_gt = assign_trainset_v6(train_set, pc, obs_len, pred_len).to(device)
            print(f"[tutr_trainer] method={args.method} C1 ON (**v6 인수분해**) | "
                  f"λ={'적응 target=' + str(args.c1_lambda_target) if adaptive else args.c1_lambda} "
                  f"대상={args.c1_target} 인수={pc['factors']} 가중={fac_w or '전부 1'} "
                  f"warmup={args.c1_warmup} vocab={args.c1_vocab} md5={pc['md5'][:10]} "
                  f"scope={args.c1_scope}(w>{args.c1_weight_thresh}) "
                  f"δ={ {f: round(pc[f]['delta'], 4) for f in pc['factors']} }")
            c1_check = c1_selfcheck_v6(_sample, pc)
            c1_check.update({"lambda_mode": "adaptive" if adaptive else "fixed",
                             "lambda_target": args.c1_lambda_target, "target": args.c1_target,
                             "factor_weights": fac_w})
        else:
            pc = load_vocab_c1(args.c1_vocab, device=device, name=Path(args.c1_vocab).name)   # 프로브 검증 포함
            if int(pc["pred_len"]) != pred_len:
                raise SystemExit(f"[tutr_trainer] 어휘 pred_len={pc['pred_len']} != {pred_len}")
            pc_gt = assign_trainset(train_set, pc, obs_len, pred_len).to(device)
            print(f"[tutr_trainer] method={args.method} C1 ON (schema5 GMM 사후) | "
                  f"λ={'적응 target=' + str(args.c1_lambda_target) if adaptive else args.c1_lambda} "
                  f"δ={pc['delta']:.4f}(어휘) warmup={args.c1_warmup} K={pc['K']} vocab={args.c1_vocab} "
                  f"md5={pc['md5'][:10]} scope={args.c1_scope}(w>{args.c1_weight_thresh}) "
                  f"min_speed={pc['min_speed']} grad_w={[round(float(v), 4) for v in pc['grad_w']]}")
            c1_check = c1_selfcheck(_sample, pc)
            c1_check.update({"schema": 5, "scorer": "gmm_logpost", "vocab_md5": pc["md5"],
                             "lambda_mode": "adaptive" if adaptive else "fixed",
                             "lambda_target": args.c1_lambda_target, "delta": float(pc["delta"])})
        (args.out / "c1_selfcheck.json").write_text(json.dumps(c1_check, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        print(f"[tutr_trainer] method={args.method} (대조 항 없음{'; 리샘플링 없음' if (vanilla and resampler is None) else ''}{'; ★ van13 --o13_resample 1: vanilla + GALTraj 재표집' if (vanilla and resampler is not None) else ''})")

    # ── C1_c 셋업: 모드가 동결이므로 기동 라벨은 사이클당 1 회만 계산한다 ──
    c1c_on = args.c1c_vocab is not None
    c1c_lam = 0.0
    if c1c_on:
        from predictor.percycle.phi_transform import load_vocab as _lv4
        _, c1c_ck = _lv4(args.c1c_vocab, name="C1_c")
        c1c_remap = build_remap(c1c_ck); c1c_K = len(c1c_remap)
        c1c_mode = mode_clusters(motion_modes.cpu(), c1c_ck, c1c_remap).to(device)
        c1c_scope = C1Scope(thresh=args.c1_weight_thresh if args.c1_weight_thresh is not None else 1.0,
                            scope=args.c1c_scope)
        c1c_lam = float(args.c1c_lambda) if args.c1c_lambda_target is None else 0.0
        args.out.mkdir(parents=True, exist_ok=True)
        _b = next(iter(torch.utils.data.DataLoader(train_set, batch_size=256, shuffle=False,
                                                   collate_fn=train_set.coll_fn)))
        with torch.no_grad():
            _g = c1c_gt(_b[0][:, obs_len:obs_len + pred_len, :2].float(), c1c_ck, c1c_remap)
            _s = model(_b[0][:, :obs_len].to(device), _b[1][:, :, :obs_len].to(device), motion_modes,
                       _b[2].to(device), torch.zeros(len(_b[0]), dtype=torch.long, device=device))[1]
            _chk = c1_score_selfcheck(_s.cpu(), _g, c1c_mode.cpu(), c1c_K, args.num_k)
        print(f"[tutr_trainer] C1_c ON | 어휘={args.c1c_vocab.name} K={c1c_K} scope={args.c1c_scope} "
              f"λ={'적응 target=' + str(args.c1c_lambda_target) if args.c1c_lambda_target else c1c_lam}"
              f"{' (1회 후 동결)' if args.c1c_lambda_freeze else ''}")
        print(f"[tutr_trainer] C1_c selfcheck { {k: (round(v, 4) if isinstance(v, float) else v) for k, v in _chk.items()} }")
        (args.out / "c1c_selfcheck.json").write_text(json.dumps(_chk, ensure_ascii=False, indent=1), encoding="utf-8")

    # ── CP 대조 셋업 (최유민 재현) — 주석은 학습 전에 한 번 정렬하고 동결한다 ──
    cpcl_on = bool(args.cpcl_enable)
    cp_vec = None
    if cpcl_on:
        from predictor.percycle.c1_cp import (assert_cp_regime, build_cp_index,  # noqa: E402
                                              cp_selfcheck, difficulty_contrastive_loss,
                                              theta_from_quantile)
        if args.cpcl_csv is None or args.cpcl_tutr_roots is None:
            raise SystemExit("[tutr_trainer] --cpcl_enable 은 --cpcl_csv 와 --cpcl_tutr_roots 필수")
        cp_vec = build_cp_index(args.cpcl_tutr_roots, str(args.cpcl_csv),
                                n_expected=len(train_set),
                                horizon=obs_len + pred_len,
                                min_path=args.cpcl_min_path)     # 길이 불일치면 여기서 중단
        _thdiag = None
        if args.cpcl_theta_quantile > 0:      # ★도메인 보정: θ = quantile_q(|ΔCP|)
            _th, _thdiag = theta_from_quantile(cp_vec.cpu(), args.cpcl_theta_quantile)
            print(f"[tutr_trainer] θ 도메인 보정 q={args.cpcl_theta_quantile} → θp=θn={_th:.4f} "
                  f"(고정 0.33 대신) | |ΔCP| 중앙 {_thdiag['dCP_median']:.4f} "
                  f"q90 {_thdiag['dCP_q90']:.4f} max {_thdiag['dCP_max']:.4f}")
            args.cpcl_pos_delta = args.cpcl_neg_delta = _th
        _ck = cp_selfcheck(cp_vec, batch_size=hp.batch_size,
                           tau=args.cpcl_tau, pos_delta=args.cpcl_pos_delta,
                           neg_delta=args.cpcl_neg_delta)
        print(f"[tutr_trainer] CP 대조 ON | λ={args.cpcl_lambda} τ={args.cpcl_tau} "
              f"θp={args.cpcl_pos_delta:.4f} θn={args.cpcl_neg_delta:.4f}")
        print(f"[tutr_trainer] CP selfcheck { {k: round(v, 4) for k, v in _ck.items()} }")
        assert_cp_regime(_ck, "tutr_trainer")     # neg≈0 / dead 과다면 여기서 중단(무증상 무효 방지)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "cpcl_selfcheck.json").write_text(
            json.dumps({**_ck, "n": len(cp_vec), "csv": str(args.cpcl_csv),
                        "theta": args.cpcl_pos_delta, "theta_quantile": args.cpcl_theta_quantile,
                        "theta_diag": _thdiag},
                       ensure_ascii=False, indent=1), encoding="utf-8")
        cp_vec = cp_vec.to(device)
        # ── c1_cp_maneuver (2026-09-16): mode!=cp 면 train_set 전 창의 C2 v6 기동 라벨을 한 번 계산(GT 미래, 생성기 assign 과 같은 정의)
        c_vec = None; c2vc = None
        if str(args.cpcl_mode) != "cp":
            from predictor.percycle.c1_cp_maneuver import MODES, load_c2_vocab, maneuver_labels
            if args.cpcl_mode not in MODES:
                raise SystemExit(f"[tutr_trainer] cpcl_mode={args.cpcl_mode!r} ({MODES})")
            if not args.cpcl_vocab:
                raise SystemExit("[tutr_trainer] cpcl_mode != cp 이면 --cpcl_vocab 필수")
            c2vc = load_c2_vocab(args.cpcl_vocab, device=device)
            c_vec = torch.full((len(train_set),), c2vc["K"], dtype=torch.long)
            _ld = torch.utils.data.DataLoader(train_set, batch_size=512, shuffle=False, collate_fn=train_set.coll_fn, num_workers=4)
            for _b in _ld:
                _ped, _idx = _b[0].to(device), _b[3]
                c_vec[_idx.long()] = maneuver_labels(_ped[:, obs_len:obs_len + pred_len, :2].float(), c2vc).cpu()
            _nstat = int((c_vec == c2vc["K"]).sum())
            print(f"[tutr_trainer] c1_cp_maneuver ON | mode={args.cpcl_mode} K={c2vc['K']} γ={args.cpcl_anchor_gamma} "
                  f"| 라벨 N={len(c_vec)} 정지 {_nstat} 군집 {len(set(c_vec.tolist()) - {c2vc['K']})} | vocab={args.cpcl_vocab}", flush=True)
            c_vec = c_vec.to(device)

    # ── C2 v6 기동 멤버십 손실(예측 궤적, tail) 셋업 (2026-09-17) ──
    c2m_on = bool(args.c2m_enable); c2m_lam = 0.0; c2m_step = 0
    if c2m_on:
        from predictor.percycle.c2_membership_loss import (c2m_loss, c2m_selfcheck, grad_balanced_lambda,
                                                            load_c2m_vocab as _load_c2m, maneuver_labels as _c2m_labels)
        if resampler is None:
            raise SystemExit("[tutr_trainer] --c2m_enable 은 리샘플러(tail 가중치)가 있는 method 에서만 쓴다")
        if not args.c2m_vocab:
            raise SystemExit("[tutr_trainer] --c2m_enable 이면 --c2m_vocab 필수")
        c2m_vc = _load_c2m(args.c2m_vocab, device=device)
        c2m_margin = float(args.c2m_margin) if args.c2m_margin >= 0 else float(
            torch.load(args.c2m_vocab, map_location="cpu", weights_only=False).get("margin", 0.05))
        c2m_scope = C1Scope(thresh=args.c2m_weight_thresh, scope="tail_focal")
        # GT 미래의 C2 v6 라벨(학습셋 전체, idx 색인) — 정지 = K 는 손실에서 제외된다
        c2m_lab = torch.full((len(train_set),), c2m_vc["K"], dtype=torch.long); _gt_sample = None
        _ld = torch.utils.data.DataLoader(train_set, batch_size=512, shuffle=False, collate_fn=train_set.coll_fn, num_workers=4)
        for _b in _ld:
            _ped, _idx = _b[0].to(device), _b[3]
            _fut = _ped[:, obs_len:obs_len + pred_len, :2].float()
            c2m_lab[_idx.long()] = _c2m_labels(_fut, c2m_vc).cpu()
            if _gt_sample is None:
                _gt_sample = _fut[:512].clone()
        args.out.mkdir(parents=True, exist_ok=True)
        _sc = c2m_selfcheck(_gt_sample, c2m_vc, c2m_margin)
        (args.out / "c2m_selfcheck.json").write_text(json.dumps({**_sc, "vocab": args.c2m_vocab, "rho": args.c2m_rho,
                                                                   "scope": "tail", "weight_thresh": args.c2m_weight_thresh,
                                                                   "n_train_dynamic": int((c2m_lab != c2m_vc["K"]).sum())},
                                                                  ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[tutr_trainer] c2m ON | K={c2m_vc['K']} δ={c2m_margin:.4f} ρ={args.c2m_rho} scope=tail(w>{args.c2m_weight_thresh}) "
              f"grad_reweight={bool(args.c2m_grad_reweight)} grad_w={[round(float(x), 4) for x in c2m_vc['grad_w']] if c2m_vc.get('grad_w') is not None else None} "
              f"| 라벨 동적 {int((c2m_lab != c2m_vc['K']).sum())}/{len(c2m_lab)} | selfcheck GT 유지율 {_sc['gt']['retention']:.3f} "
              f"거울 {_sc['mirror']['retention']:.3f} 축소 {_sc['shrink']['retention']:.3f} | vocab={args.c2m_vocab}", flush=True)

    # ── 범용 기동 집합 손실(MSL) 셋업 (2026-09-17) ──
    mrisk_on = bool(args.mrisk_enable); mrisk_R = None; mrisk_phi = None; mrisk_lam = 0.0
    if mrisk_on:
        from predictor.percycle.maneuver_risk import ManeuverRisk
        from predictor.percycle.maneuver_risk_adapter import phi_of_modes
        mrisk_phi = phi_of_modes(motion_modes).to(device)
        _nfeat = pred_len if args.mrisk_feat == "prof" else (2 if args.mrisk_feat == "meanmax" else 1)
        mrisk_R = ManeuverRisk(ego_dim=obs_len * 2, nei_dim=obs_len * 2, width=args.mrisk_width,
                               heads=args.mrisk_pool_heads, phi_dim=mrisk_phi.shape[1], n_feat=_nfeat,
                               n_bins=args.mrisk_n_bins, reduce=args.mrisk_reduce,
                               cvar_alpha=args.mrisk_cvar_alpha).to(device)
        mrisk_edges = None
        print(f"[tutr_trainer] MRisk ON | beta={args.mrisk_beta} width={args.mrisk_width} heads={args.mrisk_pool_heads} "
              f"feat={args.mrisk_feat} r_epochs={args.mrisk_r_epochs} | Phi {tuple(mrisk_phi.shape)} "
              f"| R 파라미터 {sum(_p.numel() for _p in mrisk_R.parameters()):,}", flush=True)

    msl_on = bool(args.msl_enable); msl_lam = 0.0; msl_step = 0
    hinge_on = bool(args.mrisk_hinge); hinge_lam = 0.0; hinge_step = 0
    rank_on = bool(args.mrisk_rank); rank_lam = 0.0; rank_step = 0
    rec_lam = 0.0
    dir_lam = 0.0
    sp_lam = 0.0                              # 온라인 R 산포 정합 λ (1 회 측정 후 동결)
    mod_on = bool(args.mrisk_mod); mrisk_mod = None; mrisk_shape = None; opt_mod = None; mod_cfg = None
    mrisk_field = None; opt_field = None; field_edges = None; _field_target = None; ord_lam = 0.0
    _field_of = None
    if mod_on:
        from predictor.percycle.maneuver_risk import RiskModulation, RiskShape
        _rch = {"both": 2, "rhp": 2, "rhp3": 3, "oraw": 2, "rhpraw": 3}.get(args.mrisk_mod_src, 1) \
              + (4 if args.mrisk_mod_goals else 0)
        if args.mrisk_mod_field:
            _rch = 3                       # (mean, conf, p0) — R 이 내는 채널
            if args.mrisk_mod_shape:
                # RiskShape 는 s_risk/o_risk 의 형상 파라미터다. R 을 쓰면 그 두 함수가 **호출되지
                # 않으므로** 파라미터가 기울기 0 인 채로 옵티마이저에 얹힌다 — 조용히 죽는 설정이라
                # 여기서 명시적으로 끈다(무시가 아니라 보고).
                print("[tutr_trainer] --mrisk_mod_field 이므로 --mrisk_mod_shape 를 끕니다 "
                      "(RiskShape 는 s_risk/o_risk 전용이라 R 경로에서 호출되지 않는다)", flush=True)
                args.mrisk_mod_shape = 0
        if args.mrisk_npc:
            # ★2026-09-24 npc 판 — 전제 조건을 코드로 막는다(조용한 폴백 금지)
            _need = dict(scene=args.mrisk_scene, multi=args.mrisk_scene_multi,
                         frozen=(bool(args.mrisk_field_frozen) != bool(args.mrisk_npc_online)),
                         ckpt=((bool(args.mrisk_field_ckpt) != bool(args.mrisk_npc_online))
                               or bool(args.mrisk_npc_online and args.mrisk_npc_online_init and args.mrisk_field_ckpt)), hord=(args.mrisk_mod_hord == "branch"),
                         attn=(args.mrisk_mod_inject == "attn"), rev0=(not args.mrisk_mod_rev),
                         rec0=(not args.mrisk_mod_rec), agate0=(not args.mrisk_mod_agate), phiq0=(args.mrisk_phiq == "none"))
            if not all(bool(v) for v in _need.values()):
                raise SystemExit(f"[mrisk] --mrisk_npc 1 의 전제가 깨졌다: {_need}")
            from predictor.percycle.maneuver_risk_npc import RiskModulationNPC
            mrisk_mod = RiskModulationNPC(hp.model_hidden_dim, args.mrisk_mod_dim, args.mrisk_mod_heads,
                                          n_branch=int(args.mrisk_scene_npred) + (0 if args.mrisk_scene_nogt else 1),
                                          gt_idx=int(args.mrisk_mod_gtidx), ln=bool(args.mrisk_mod_ln),
                                          gem_p=float(args.mrisk_mod_gem_p),
                                          tfold=str(args.mrisk_npc_tfold),
                                          drv_ref=(args.mrisk_mod_drvref or ("mean" if args.mrisk_scene_nogt else "gt")),
                                          self_attn=not bool(args.mrisk_mod_noself),
                                          past_dim=((((3 if args.mrisk_field_phi else 2) * args.mrisk_width + 1 + 2 * args.mrisk_width)
                                                     if args.mrisk_mod_past_src == "r" else 2 * hp.model_hidden_dim)
                                                    if args.mrisk_mod_past else 0),
                                          man=bool(args.mrisk_mod_man),
                                          vdim=(((3 if torch.load(args.mrisk_field_ckpt, map_location="cpu", weights_only=False)["field_cfg"].get("arch") == "fcat" else 1)
                                                 * args.mrisk_width) if args.mrisk_mod_v else 0),       # R 은 아직 없다 → R 파일 arch 로 차원 계산
                                          qman=(args.mrisk_width if args.mrisk_mod_qman else 0)).to(device)
            mrisk_mod.past_src = str(args.mrisk_mod_past_src)
            if args.mrisk_mod_past and args.mrisk_mod_past_src == "r":
                print(f"[tutr_trainer] ★ 변조 토큰 + 과거 임베딩 = R 내부 fi (장면 요약‖npc_i 과거‖상대운동, {mrisk_mod.past_dim}→{args.mrisk_mod_dim}, 0 초기화, R 에서 끊음)", flush=True)
            elif args.mrisk_mod_past:
                print(f"[tutr_trainer] ★ 변조 토큰 + 과거 임베딩(백본 nei_embedding ego‖이웃, {2 * hp.model_hidden_dim}→{args.mrisk_mod_dim}, 0 초기화)", flush=True)
            print(f"[tutr_trainer] ★ npc 판 변조 (RiskModulationNPC, 7·N 토큰, 시점 접기 {args.mrisk_npc_tfold})", flush=True)
        else:
            mrisk_mod = RiskModulation(hp.model_hidden_dim, args.mrisk_mod_dim, args.mrisk_mod_heads,
                                   r_ch=_rch, rev=bool(args.mrisk_mod_rev),
                                   rec_p=(pred_len if args.mrisk_mod_rec else 0),
                                   ln=bool(args.mrisk_mod_ln),
                                   horq=str(args.mrisk_mod_horq),
                                   horpool=str(args.mrisk_mod_horpool),
                                   gem_p=float(args.mrisk_mod_gem_p),
                                   inject=str(args.mrisk_mod_inject),
                                   scene=bool(args.mrisk_scene),
                                   agate=bool(args.mrisk_mod_agate),
                                   hord=str(args.mrisk_mod_hord),
                                   # 갈래 수는 R 의 n_mode 와 같아야 한다 — R 생성부(아래)와 같은 식을 쓴다
                                   n_branch=((int(args.mrisk_scene_npred) + 1)
                                             if args.mrisk_scene_multi else 1),
                                   gt_idx=int(args.mrisk_mod_gtidx),
                                   res_ref=str(args.mrisk_mod_resref)).to(device)
        mrisk_mod.keep_top = int(args.mrisk_mod_keep_top)
        _mp = list(mrisk_mod.parameters())
        if args.mrisk_mod_shape:
            # RHP risk_para — 드론(highD) 분기는 s_risk 형상을 고정하므로 학습 대상은 o_risk 의 4 개다
            if args.mrisk_mod_src not in ("orisk", "both", "rhp", "rhp3"):
                raise SystemExit("[mrisk] --mrisk_mod_shape 는 o_risk 의 _d,_t,_b1,_b2 를 학습한다 "
                                 "— mrisk_mod_src 에 orisk 계열이 필요하다")
            mrisk_shape = RiskShape(11).to(device); _mp += list(mrisk_shape.parameters())
        _mlr = float(args.mrisk_mod_lr) or float(hp.lr)
        opt_mod = torch.optim.Adam(_mp, lr=_mlr)
        if _mlr != float(hp.lr):
            print(f"[tutr_trainer] 변조 전용 lr = {_mlr:g} (백본 {hp.lr:g} 의 {_mlr/float(hp.lr):g}배)", flush=True)
        mod_cfg = dict(src=args.mrisk_mod_src, goals=bool(args.mrisk_mod_goals),
                       shape=mrisk_shape, nb_mode=args.mrisk_mod_nb,
                       gate_mode=args.mrisk_mod_gate)
        if args.mrisk_mod_field:
            # ── 설계 B: 변조의 위험원 = 학습되는 장 R. R 은 cp_field 의 **증류**다.
            #    학습에서는 cp_field 를 계산하고(비쌈) 추론에서는 R 만 돈다(쌈) — 비용을 학습으로 옮긴다.
            from predictor.percycle.cp_risk import cp_field
            from predictor.percycle.maneuver_risk import FieldRisk, SceneRisk, make_bins_zero
            from predictor.percycle.maneuver_risk_adapter import tutr_h_parts, tutr_nb_hyp
            if args.mrisk_scene and args.mrisk_phiq != "none":
                # ★2026-09-23 φ-질의 R — 사전학습 체크포인트에서만 온다(전이 선택 버퍼 포함), 고정 전용
                from predictor.percycle.maneuver_risk_phiq import SceneRiskPhiQ
                if not (args.mrisk_field_ckpt and args.mrisk_field_frozen and args.mrisk_scene_multi):
                    raise SystemExit("[mrisk] --mrisk_phiq 는 --mrisk_field_ckpt · --mrisk_field_frozen 1 · "
                                     "--mrisk_scene_multi 1 을 전제한다(온라인 갱신 블록은 φ 질의를 모른다)")
                _pfc = torch.load(args.mrisk_field_ckpt, map_location="cpu", weights_only=False)["field_cfg"]
                if _pfc.get("phiq") != args.mrisk_phiq:
                    raise SystemExit(f"[mrisk] --mrisk_phiq {args.mrisk_phiq} 인데 R 체크포인트는 phiq={_pfc.get('phiq')}")
                mrisk_field = SceneRiskPhiQ(obs_len, pred_len, width=args.mrisk_width,
                                            heads=args.mrisk_pool_heads, n_bins=args.mrisk_field_bins,
                                            use_phi=bool(args.mrisk_field_phi),
                                            n_query=int(args.mrisk_scene_npred) + 1,
                                            n_past=int(_pfc["n_past"])).to(device)
                print(f"[tutr_trainer] ★ φ-질의 R (SceneRiskPhiQ, 사전학습 {args.mrisk_phiq}) — "
                      f"질의 = 전이 선택기 {mrisk_field.n_mode} 개", flush=True)
            elif args.mrisk_scene and args.mrisk_npc:
                from predictor.percycle.maneuver_risk_npc import SceneRiskNPC
                _pfc = ({"npc": True} if (args.mrisk_npc_online and not args.mrisk_npc_online_init) else
                        torch.load(args.mrisk_field_ckpt, map_location="cpu", weights_only=False)["field_cfg"])
                if not _pfc.get("npc"):
                    raise SystemExit(f"[mrisk] --mrisk_npc 1 인데 R 체크포인트 field_cfg.npc 가 없다: {args.mrisk_field_ckpt}")
                from predictor.percycle.maneuver_risk_npc_man import build_R      # (2026-09-28) arch 로 R 선택(없으면 기존)
                if _pfc.get("arch"):
                    print(f"[tutr_trainer] ★ 미래 기동 R (arch {_pfc.get('arch')})", flush=True)
                elif args.mrisk_mod_man or args.mrisk_mod_v or args.mrisk_mod_qman:
                    raise SystemExit("[mrisk] --mrisk_mod_man/v/qman 은 미래 기동 R 체크포인트(arch)가 필요하다")
                if args.mrisk_mod_v and _pfc.get("arch") not in ("fsum", "fcat"):
                    raise SystemExit("[mrisk] --mrisk_mod_v 1 은 arch=fsum|fcat R 이 필요하다")
                mrisk_field = build_R(_pfc, obs_len=obs_len, pred_len=pred_len, width=args.mrisk_width,
                                      heads=args.mrisk_pool_heads, n_bins=args.mrisk_field_bins,
                                      use_phi=bool(args.mrisk_field_phi),
                                      n_mode=int(args.mrisk_scene_npred) + (0 if args.mrisk_scene_nogt else 1)).to(device)
                if args.mrisk_mod_v:
                    mrisk_field.emit_v = True
                    assert mrisk_mod.vdim == mrisk_field.v_dim, (mrisk_mod.vdim, mrisk_field.v_dim)
                print(f"[tutr_trainer] ★ npc 별 R (SceneRiskNPC) — 출력 [B,{mrisk_field.n_mode},N,{pred_len},"
                      f"{args.mrisk_field_bins}] | 파라미터 {sum(q.numel() for q in mrisk_field.parameters()):,}", flush=True)
            elif args.mrisk_scene:
                _nmode = (int(args.mrisk_scene_npred) + 1) if args.mrisk_scene_multi else 1
                mrisk_field = SceneRisk(obs_len, pred_len, width=args.mrisk_width,
                                        heads=args.mrisk_pool_heads, n_bins=args.mrisk_field_bins,
                                        use_phi=bool(args.mrisk_field_phi), n_mode=_nmode).to(device)
                print(f"[tutr_trainer] ★ 장면 조건부 R (SceneRisk) — 질의 없음, 출력 [B,{pred_len},"
                      f"{args.mrisk_field_bins}] | 파라미터 "
                      f"{sum(q.numel() for q in mrisk_field.parameters()):,}", flush=True)
            else:
                mrisk_field = FieldRisk(obs_len, pred_len, width=args.mrisk_width,
                                        heads=args.mrisk_pool_heads, n_bins=args.mrisk_field_bins,
                                        use_phi=bool(args.mrisk_field_phi)).to(device)
            opt_field = torch.optim.Adam(mrisk_field.parameters(), lr=args.mrisk_field_lr)
            # ★ 정답 생성용 백본 — 학습 중인 model 을 쓰면 타깃이 매 에폭 이동해 R 이 발산한다
            import copy as _copy
            tgt_model = model
            if args.mrisk_field_frozen_target:
                tgt_model = _copy.deepcopy(model).to(device).eval()
                for _q in tgt_model.parameters():
                    _q.requires_grad_(False)

            field_cache_on = bool(args.mrisk_field_cache) and bool(args.mrisk_field_frozen_target)
            field_cache = field_cache_ok = None
            if field_cache_on:
                _nc = len(train_set)
                field_cache = torch.zeros(_nc, motion_modes.shape[0], pred_len, device=device)
                field_cache_ok = torch.zeros(_nc, dtype=torch.bool, device=device)
                print(f"[tutr_trainer] 타깃 캐시 ON | {_nc}×{motion_modes.shape[0]}×{pred_len} "
                      f"= {field_cache.numel() * 4 / 2**20:.0f} MiB", flush=True)

            def _nb_of(_neis, _mask):
                """이웃 미래 가설 (hf, hw, hv) — **질의와 무관한 부분**. 질의를 바꿔도 이건 같다."""
                if args.mrisk_field_target == "gt":
                    # 이웃의 **실제 미래** 1 가설(w=1). 부재 프레임은 센티넬이라 cp≈0 으로 흡수된다
                    # (실측: 프레임 마스킹 대비 순위 rho +0.9968).
                    from predictor.percycle.maneuver_risk_adapter import tutr_h_parts as _thp
                    _hf = _neis[:, 1:, obs_len:obs_len + pred_len, :2].float()[:, :, None]
                    _hw = _hf.new_ones(_hf.shape[0], _hf.shape[1], 1)
                    _, _, _hv = _thp(_neis[:, :, :obs_len], _mask)
                    return _hf, _hw, _hv
                return tutr_nb_hyp(tgt_model, _neis.float(), _mask, motion_modes, obs_len,
                                   pred_len, args.mrisk_stop_path,
                                   n_hyp=args.mrisk_n_hyp, w_mode=args.mrisk_hyp_w)

            def _field_of(_neis, _mask, _q):
                """**임의 질의** _q [B,Kq,P,2] 의 cp_field [B,Kq,P]. 이웃 미래는 _nb_of 가 정한다."""
                _B, _K = _q.shape[0], _q.shape[1]
                with torch.no_grad(), torch.autocast("cuda", enabled=False):
                    _hf, _hw, _hv = _nb_of(_neis, _mask)
                    _cd = _q.reshape(_B * _K, pred_len, 2)
                    _ex = lambda x: x[:, None].expand(-1, _K, *([-1] * (x.dim() - 1))).reshape(_B * _K, *x.shape[1:])
                    return cp_field(_cd, _ex(_hf), _ex(_hw), _ex(_hv), obs_len=obs_len,
                                    pred_len=pred_len).reshape(_B, _K, pred_len)

            def _field_raw(_neis, _mask):
                """고정 200 모드 각각의 cp_field [B,K,P]. 질의점이 모드인 이유는 변조가 cls_head 앞이라서다."""
                return _field_of(_neis, _mask, motion_modes[None].expand(_neis.shape[0], -1, -1, -1))

            def _field_target(_neis, _mask, _idx=None):
                """캐시 경유. _idx 가 없거나 캐시 off 면 그대로 계산한다(구간 경계 적합 등)."""
                if not field_cache_on or _idx is None:
                    return _field_raw(_neis, _mask)
                _ix = _idx.to(device).long()
                _miss = ~field_cache_ok[_ix]
                if bool(_miss.any()):
                    _v = _field_raw(_neis[_miss], _mask[_miss])
                    field_cache[_ix[_miss]] = _v
                    field_cache_ok[_ix[_miss]] = True
                return field_cache[_ix]

            # ★ 구간 경계는 여기서 **한 번** 정하고 동결한다 (--mrisk_field_bin_batches)
            _acc = []
            for _bi, _b in enumerate(loader):
                if _bi >= args.mrisk_field_bin_batches:
                    break
                _acc.append(_field_target(_b[1].to(device), _b[2].to(device)).reshape(-1).cpu())
            if field_cache_on:
                # ★ 캐시가 근사가 아님을 코드로 증명한다 — 채운 뒤 다시 꺼낸 값이 새로 계산한 값과
                #   **비트 동일**해야 한다. 아니면 즉시 중단한다(조용히 틀린 타깃으로 학습하는 것보다 낫다).
                _vb = next(iter(loader))
                _vn, _vm, _vi = _vb[1].to(device), _vb[2].to(device), _vb[3]
                _a = _field_target(_vn, _vm, _vi)          # 미스 → 채움
                _b2 = _field_target(_vn, _vm, _vi)         # 히트
                _c = _field_raw(_vn, _vm)                  # 직접 계산
                if not (torch.equal(_a, _b2) and torch.equal(_b2, _c)):
                    raise SystemExit(f"[mrisk] 타깃 캐시 불일치 — 채움/히트 {torch.equal(_a, _b2)} "
                                     f"히트/직접 {torch.equal(_b2, _c)} 최대차 {float((_b2 - _c).abs().max()):.3e}")
                print(f"[tutr_trainer] 타깃 캐시 자체검사 통과 (채움=히트=직접계산, 비트 동일)", flush=True)
            _ed, _ctr = make_bins_zero(torch.cat(_acc), args.mrisk_field_bins)
            mrisk_field.bin_centers.copy_(_ctr.to(device))
            field_edges = _ed.to(device)
            if args.mrisk_npc_online and args.mrisk_npc_online_init:
                print("[mrisk] ★ 온라인 npc R — 사전학습 R 에서 시작(경계·보정·채널 통계는 체크포인트 값으로 시작, 매 epoch 재보정)", flush=True)
            elif args.mrisk_npc_online:
                # (2026-09-27) 온라인 npc R: 경계 = **GT 갈래 정답**(ego GT 미래 vs 이웃 GT 미래, 이웃별 cp) 분포로 1 회. 모델 무관.
                from predictor.percycle.maneuver_risk_npc import cp_field_npc as _cfn
                from predictor.percycle.maneuver_risk_adapter import tutr_h_parts as _thp0
                _acc2 = []
                for _bi, _b in enumerate(loader):
                    if _bi >= args.mrisk_field_bin_batches:
                        break
                    _p0, _n0, _m0 = _b[0].to(device).float(), _b[1].to(device).float(), _b[2].to(device)
                    _, _, _nm0 = _thp0(_n0[:, :, :obs_len], _m0)
                    if _nm0.shape[1] == 0:
                        continue
                    _t0 = _cfn(_p0[:, obs_len:obs_len + pred_len], _n0[:, 1:, obs_len:obs_len + pred_len, :2], _nm0, obs_len, pred_len)
                    _acc2.append(_t0[_nm0].reshape(-1).cpu())
                _ed, _ctr = make_bins_zero(torch.cat(_acc2), args.mrisk_field_bins)
                mrisk_field.bin_centers.copy_(_ctr.to(device)); field_edges = _ed.to(device)
                print(f"[mrisk] ★ 온라인 npc R — 무작위 초기화 · 경계(GT 갈래 이웃별 cp, {int(torch.cat(_acc2).numel()):,}값) "
                      f"{[float('%.3g' % x) for x in _ed.tolist()]}", flush=True)
            if args.mrisk_mod_past and args.mrisk_mod_past_src == "r":
                mrisk_field.emit_fi = True
                object.__setattr__(mrisk_mod, "_r_ref", mrisk_field)          # 하위 모듈로 등록하지 않는다(state_dict 중복 방지)
                assert mrisk_field.film_npc[0].in_features == mrisk_mod.past_dim, (mrisk_field.film_npc[0].in_features, mrisk_mod.past_dim)
            if args.mrisk_field_ckpt:
                _ck = torch.load(args.mrisk_field_ckpt, map_location=device, weights_only=False)
                if _ck.get("field") is None:
                    raise SystemExit(f"[mrisk] {args.mrisk_field_ckpt} 에 'field' 가 없다 — R 이 아닌 체크포인트다")
                mrisk_field.load_state_dict(_ck["field"])
                _man_stats = _ck.get("man_stats")                 # (2026-09-28) 온라인 기동 손실 표준화용
                if _ck.get("field_edges") is not None:
                    field_edges = _ck["field_edges"].to(device)   # 척도·게이트를 학습 때와 일치시킨다
                print(f"[mrisk] R 복원: {args.mrisk_field_ckpt} (경계도 함께)", flush=True)
                # ★2026-09-22 — hord=branch 의 채널 표준화 통계. R 사전학습이 학습 분포에서
                #   1 회 재어 저장한 값이라 학습·추론에서 같고, 표본별 sd 붕괴(scene 모드에서
                #   60.8% 가 sd<1e-3)를 겪지 않는다. 없으면 항등(0/1)이라 기존 동작 그대로다.
                if args.mrisk_mod_gate == "calib":
                    if _ck.get("gate_cal") is None:
                        raise SystemExit("[mrisk] --mrisk_mod_gate calib 인데 R 체크포인트에 'gate_cal' 이 없다 "
                                         "— pretrain_scene_risk.py 를 다시 돌려 보정값을 저장해야 한다")
                    mod_cfg["gate_cal"] = {k: float(v) for k, v in _ck["gate_cal"].items()}
                    print(f"[mrisk] 보정 게이트 적용 {mod_cfg['gate_cal']}", flush=True)
                if _ck.get("ch_stats") is not None and hasattr(mrisk_mod, "ch_mu"):
                    _cs = _ck["ch_stats"]
                    mrisk_mod.ch_mu.copy_(_cs["mu"].to(device))
                    mrisk_mod.ch_sd.copy_(_cs["sd"].to(device))
                    print(f"[mrisk] 채널 통계 적용 mu={_cs['mu'].tolist()} sd={_cs['sd'].tolist()}", flush=True)
                elif hasattr(mrisk_mod, "ch_mu"):
                    raise SystemExit("[mrisk] --mrisk_mod_hord branch 인데 R 체크포인트에 "
                                     "'ch_stats' 가 없다 — pretrain_scene_risk.py 를 다시 돌려 "
                                     "채널 통계를 저장해야 한다(표준화 없이 돌리면 상수 채널이 "
                                     "입력을 지배한다: mean 0.0109 vs conf 0.8732 실측)")
                if args.mrisk_mod_qman:                          # (2026-09-28 C3) 앵커 기동 임베딩 = R 의 고정 E_ego(표준화 앵커 φ)
                    from predictor.percycle.maneuver_risk_npc_man import anchor_man_emb
                    mrisk_mod.anc_e = anchor_man_emb(mrisk_field, motion_modes, _ck["man_stats"]).to(device)
                    print(f"[mrisk] ★ 앵커 기동 임베딩 {tuple(mrisk_mod.anc_e.shape)} ‖·‖ 평균 {float(mrisk_mod.anc_e.norm(dim=-1).mean()):.3f}", flush=True)
            if args.mrisk_mod_ckpt:
                # ── 사이클 이어받기 (2026-09-23) — 사전학습 R 복원 **뒤**에 덮어쓴다 ─────────────
                _mk = torch.load(args.mrisk_mod_ckpt, map_location=device, weights_only=False)
                if _mk.get("mod") is None or _mk.get("field") is None:
                    raise SystemExit(f"[mrisk] {args.mrisk_mod_ckpt} 에 mod/field 가 없다 — 변조 체크포인트가 아니다")
                _miss, _unexp = mrisk_mod.load_state_dict(_mk["mod"], strict=True), None
                mrisk_field.load_state_dict(_mk["field"])
                if _mk.get("field_edges") is not None:
                    field_edges = _mk["field_edges"].to(device)
                print(f"[mrisk] ★ 사이클 이어받기: {args.mrisk_mod_ckpt} — 변조(‖q_out‖="
                      f"{mrisk_mod.q_out.weight.norm():.4f})·R 복원", flush=True)
            if args.mrisk_field_frozen:
                if not args.mrisk_field_ckpt:
                    raise SystemExit("[mrisk] --mrisk_field_frozen 1 은 --mrisk_field_ckpt 없이 무의미하다 "
                                     "(무작위 초기 R 을 동결하게 된다)")
                mrisk_field.eval()
                for _q in mrisk_field.parameters():
                    _q.requires_grad_(False)
                print(f"[tutr_trainer] ★ R 동결 — 온라인 갱신 없음. 사전학습 가중치 그대로 사용", flush=True)
            mod_cfg["field"] = mrisk_field
            print(f"[tutr_trainer] 장 R ON | bins={args.mrisk_field_bins} lr={args.mrisk_field_lr} "
                  f"0비율 {float((torch.cat(_acc) == 0).float().mean()) * 100:.1f}% "
                  f"경계 {[round(float(x), 5) for x in _ed[:4]]}… | 파라미터 "
                  f"{sum(q.numel() for q in mrisk_field.parameters()):,}", flush=True)
    if args.mrisk_rank and args.mrisk_rank_src == "fieldR" and mrisk_field is None:
        raise SystemExit("[mrisk] --mrisk_rank_src fieldR 는 학습된 R 이 필요하다 — "
                         "--mrisk_mod --mrisk_mod_field 를 함께 주어야 한다")
    if mod_on:
        _srcdesc = ("field(R) — src/goals/nb 는 R 경로에서 사용되지 않음" if args.mrisk_mod_field else
                    f"src={args.mrisk_mod_src} goals={bool(args.mrisk_mod_goals)} nb={args.mrisk_mod_nb}")
        print(f"[tutr_trainer] RHP 변조 ON | dim={args.mrisk_mod_dim} heads={args.mrisk_mod_heads} "
              f"shape={bool(args.mrisk_mod_shape)} {_srcdesc} ch={_rch} "
              f"| 파라미터 {sum(q.numel() for q in _mp):,}", flush=True)
    if rank_on:
        print(f"[tutr_trainer] 순위 힌지 ON | pool={args.mrisk_rank_pool} margin={args.mrisk_rank_margin} "
              f"target={args.mrisk_rank_target} ema={args.mrisk_rank_ema}", flush=True)
    if hinge_on:
        print(f"[tutr_trainer] 힌지 ON | rho={args.mrisk_hinge_rho} ema={args.mrisk_hinge_ema} "
              f"every={args.mrisk_hinge_every} lam_max={args.mrisk_hinge_lam_max} warmup={args.mrisk_hinge_warmup}", flush=True)
    if msl_on:
        from predictor.percycle.maneuver_set_loss import (maneuver_set_loss, adaptive_lambda_params,
                                                          load_c2m_vocab as _load_msl, maneuver_labels as _msl_labels)
        from predictor.percycle.c2_membership_loss import c2m_selfcheck as _msl_selfcheck
        if resampler is None:
            raise SystemExit("[tutr_trainer] --msl_enable 은 리샘플러(tail 가중치)가 있는 method 에서만 쓴다")
        if not args.msl_vocab:
            raise SystemExit("[tutr_trainer] --msl_enable 이면 --msl_vocab 필수")
        msl_vc = _load_msl(args.msl_vocab, device=device)
        msl_margin = float(args.msl_margin) if args.msl_margin >= 0 else float(msl_vc["margin"])
        msl_scope = C1Scope(thresh=args.msl_weight_thresh, scope="tail_focal")
        msl_pool = min(int(args.msl_pool), int(motion_modes.shape[0]))
        msl_lab = torch.full((len(train_set),), msl_vc["K"], dtype=torch.long); _gt_sample = None
        _ld = torch.utils.data.DataLoader(train_set, batch_size=512, shuffle=False, collate_fn=train_set.coll_fn, num_workers=4)
        for _b in _ld:
            _ped, _idx = _b[0].to(device), _b[3]
            _fut = _ped[:, obs_len:obs_len + pred_len, :2].float()
            msl_lab[_idx.long()] = _msl_labels(_fut, msl_vc).cpu()
            if _gt_sample is None:
                _gt_sample = _fut[:512].clone()
        args.out.mkdir(parents=True, exist_ok=True)
        _sc = _msl_selfcheck(_gt_sample, msl_vc, msl_margin)
        (args.out / "msl_selfcheck.json").write_text(json.dumps({**_sc, "vocab": args.msl_vocab, "pool": msl_pool, "cov": bool(args.msl_cov),
                                                                   "rank": bool(args.msl_rank), "lambda_target": args.msl_lambda_target,
                                                                   "tau_g": args.msl_tau_g, "tau_s": args.msl_tau_s, "scope": "tail",
                                                                   "n_train_dynamic": int((msl_lab != msl_vc["K"]).sum())}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[tutr_trainer] MSL ON | K={msl_vc['K']} δ={msl_margin:.4f} pool={msl_pool} cov={bool(args.msl_cov)} rank={bool(args.msl_rank)} "
              f"λ_target={args.msl_lambda_target} scope=tail(w>{args.msl_weight_thresh}) | 라벨 동적 {int((msl_lab != msl_vc['K']).sum())}/{len(msl_lab)} "
              f"| selfcheck GT 유지율 {_sc['gt']['retention']:.3f} 거울 {_sc['mirror']['retention']:.3f} | vocab={args.msl_vocab}", flush=True)

    # ── C1_s 셋업 ──
    c1s_on = bool(args.c1s_enable)
    c1s_lam = 0.0
    if c1s_on:
        if args.c1s_dt is None:
            raise SystemExit("[tutr_trainer] --c1s_enable 은 --c1s_dt 필수 (S 계산에 dt 가 들어간다)")
        c1s_K = int(args.c1s_pool or args.num_k)
        c1s_scope = C1Scope(thresh=args.c1_weight_thresh if args.c1_weight_thresh is not None else 1.0,
                            scope=args.c1s_scope)
        c1s_lam = float(args.c1s_lambda) if args.c1s_lambda_target is None else 0.0
        args.out.mkdir(parents=True, exist_ok=True)
        _b = next(iter(torch.utils.data.DataLoader(train_set, batch_size=256, shuffle=False,
                                                   collate_fn=train_set.coll_fn)))
        with torch.no_grad():
            _po, _gt, _no = (_b[0][:, :obs_len].to(device), _b[0][:, obs_len:obs_len + pred_len, :2].to(device),
                             _b[1][:, :, :obs_len].to(device))
            _tr, _sc = model(_po, _no, motion_modes, _b[2].to(device), None, test=True, num_k=c1s_K)
            _tr = _tr.reshape(len(_gt), c1s_K, pred_len, 2)
            _chk = c1_safe_selfcheck(_sc.topk(c1s_K, -1).values.cpu(), _tr.cpu(), _gt.cpu(),
                                     args.c1s_dt, args.c1s_tau, args.c1s_agg)
        print(f"[tutr_trainer] C1_s ON | agg={args.c1s_agg} τ={args.c1s_tau} dt={args.c1s_dt} "
              f"pool={c1s_K} scope={args.c1s_scope} "
              f"λ={'적응 target=' + str(args.c1s_lambda_target) if args.c1s_lambda_target else c1s_lam}"
              f"{' (1회 후 동결)' if args.c1s_lambda_freeze else ''}")
        print(f"[tutr_trainer] C1_s selfcheck { {k: (round(v, 4) if isinstance(v, float) else v) for k, v in _chk.items()} }")
        (args.out / "c1s_selfcheck.json").write_text(json.dumps(_chk, ensure_ascii=False, indent=1), encoding="utf-8")
        if not (_chk["oracle_간극_회수"] > 5.0):
            raise SystemExit(f"[C1_s] 타깃이 신호가 없다 (oracle 회수 {_chk['oracle_간극_회수']:.1f}% ≤ 5%). "
                             f"LIS 에서 실측 −0.5% 였다 — 이 도메인엔 켜지 마라")

    def _rv2_payload():
        """(2026-10-21 ours13) rv2_best.pt 와 같은 형식(평가기·KD teacher 가 읽는 dict)."""
        return {"state": rv2.state_dict(), "rck": rv2.rck, "topm": rv2.topm, "D": hp.model_hidden_dim, "ref": rv2.ref, "loss": rv2.loss, "variant": getattr(rv2, "variant", ""), "dim": args.rv2u_dim, "lossform": getattr(rv2, "lossform", ""), "tokform": getattr(rv2, "tokform", "lin"), "cap_c": getattr(rv2, "cap_c", 0.0), "delta_s": getattr(rv2, "delta_s", 0.05), "score_fix": getattr(rv2, "score_fix", False), "dec_in": getattr(rv2, "dec_in", False), "rhp_gate": int(getattr(rv2, "rhp_gate", False)), "risk_repr": getattr(rv2, "risk_repr", "reldist"), "mod_src": getattr(rv2, "mod_src", "risk"), "own_w": float(getattr(rv2, "own_w", 1.0))}

    def _o13_save(prefix):
        """(2026-10-21 ours13 --o13_save_all) <out>/<prefix>.pth(병합 백본, 기존 키) · rv2_<prefix>.pt · <prefix>_lora.pt(LoRA A·B)."""
        torch.save(_o13_bb_sd(), args.out / f"{prefix}.pth")
        if rv2 is not None:
            torch.save(_rv2_payload(), args.out / f"rv2_{prefix}.pt")
        if LORA:
            torch.save(LR.lora_state(model), args.out / f"{prefix}_lora.pt")

    O13_NAN = [0]
    if O13 is not None:                                                              # (2026-10-21 ours13) run_contract: 옵티마이저 assert · argv.json · load_audit.json · rs_meta.json
        import hashlib as _hl13
        _sha13 = lambda p: _hl13.sha256(open(p, "rb").read()).hexdigest()
        _named = list(model.named_parameters()) + ([("rv2." + n_, q) for n_, q in rv2.named_parameters()] if rv2 is not None else [])
        _id2n = {id(q): n_ for n_, q in _named}
        _optn = [_id2n.get(id(q), "?") for g_ in opt.param_groups for q in g_["params"]]
        assert "?" not in _optn and len(_optn) == len(set(_optn)), ("옵티마이저에 모델·rv2 밖 매개변수 또는 중복", [n_ for n_ in _optn if n_ == "?"][:3])
        _req = sorted(n_ for n_, q in _named if q.requires_grad)
        assert sorted(_optn) == _req, ("옵티마이저 등록 ≠ 학습 가능 매개변수", sorted(set(_req) - set(_optn))[:5], sorted(set(_optn) - set(_req))[:5])
        _bbn = [n_ for n_ in _optn if not n_.startswith("rv2.")]
        if LORA:
            assert _bbn and all(".parametrizations." in n_ and not n_.endswith(".original") for n_ in _bbn), "LoRA 판 백본 묶음에 LoRA 밖 매개변수"
            assert len(_bbn) == sum(1 for _ in LR.lora_params(model)), "LoRA A·B 누락"
        O13_OPTN = _optn
        print(f"[tutr_trainer] ★ ours13 옵티마이저 assert 통과: 백본 {len(_bbn)}{'(LoRA A·B)' if LORA else ''} · rv2 {len(_optn) - len(_bbn)} · 묶음 {len(opt.param_groups)}", flush=True)
        _dp = Path(dpath)
        _data = {"data_dir": str(args.data_dir), "dataset_name": args.dataset_name, "n_train": len(train_set), "n_val": len(val_set), "o13_data_tag": args.o13_data_tag,
                 "train_pkl": str(_dp / f"{args.dataset_name}_train.pkl"), "train_pkl_sha256": _sha13(_dp / f"{args.dataset_name}_train.pkl"),
                 "val_pkl": str((_dp / f"{args.dataset_name}_val.pkl").resolve()), "val_pkl_sha256": _sha13(_dp / f"{args.dataset_name}_val.pkl")}
        (O13 / "argv.json").write_text(json.dumps({**{k_: (str(v_) if isinstance(v_, Path) else v_) for k_, v_ in vars(args).items()}, "_argv": sys.argv, "_data": _data,
                                                   "_kd_slot": "index (TUTR KDTeacher: student top-M 앵커 index 를 teacher 에 top_override 로 넘김)",
                                                   "_resamp_effective": (None if resampler is None else vars(rcfg))}, ensure_ascii=False, indent=1, default=str))
        _mx = lambda a_, b_: max((float((a_[k_].detach().float().cpu() - b_[k_].detach().float().cpu()).abs().max()) for k_ in b_ if k_ in a_ and b_[k_].numel()), default=float("nan"))
        _isd = torch.load(args.init_ckpt, map_location="cpu", weights_only=True); _msd0 = _o13_bb_sd()
        _aud13 = {"init_ckpt": str(args.init_ckpt), "init_ckpt_sha256": _sha13(args.init_ckpt), "backbone_keys_equal": sorted(_msd0.keys()) == sorted(_isd.keys()),
                  "backbone_vs_init_max_abs": _mx(_msd0, _isd), "rv2_ckpt": args.rv2_ckpt}
        if rv2 is not None:
            _rf = torch.load(args.rv2_ckpt, map_location="cpu", weights_only=False)["field"]; _rs_ = rv2.R.state_dict()
            _aud13.update(R_vs_file_max_abs=_mx(_rs_, _rf), R_missing_from_file=sorted(k_ for k_ in _rs_ if k_ not in _rf), rv2_ckpt_sha256=_sha13(args.rv2_ckpt))
            if args.o13_init_rv2:
                _ms0 = {k_[4:]: v_ for k_, v_ in torch.load(args.o13_init_rv2, map_location="cpu", weights_only=False)["state"].items() if k_.startswith("mod.")}
                _aud13.update(o13_init_rv2=args.o13_init_rv2, o13_init_rv2_sha256=_sha13(args.o13_init_rv2), mod_vs_init_rv2_max_abs=_mx(rv2.mod.state_dict(), _ms0), mod_n_tensors=len(_ms0))
        if kd is not None:
            _tsd = kd.model.state_dict()
            _aud13.update(kd_teacher_dir=args.kd_teacher_dir, kd_teacher_prefix=args.kd_teacher_prefix, teacher_backbone_vs_init_max_abs=_mx(_tsd, _isd),
                          teacher_ckpt_sha256=_sha13(Path(args.kd_teacher_dir) / f"{args.kd_teacher_prefix}.pth"))
        if LORA:
            _aud13["lora_delta_max_abs_at_start"] = max(float((v_.float().cpu() - _isd[k_].float()).abs().max()) for k_, v_ in _msd0.items())
        (O13 / "load_audit.json").write_text(json.dumps(_aud13, ensure_ascii=False, indent=1, default=str))
        print(f"[tutr_trainer] ★ ours13 적재 검증 {json.dumps({k_: v_ for k_, v_ in _aud13.items() if 'max_abs' in k_}, ensure_ascii=False)}", flush=True)
        if resampler is not None:
            (O13 / "rs_meta.json").write_text(json.dumps({"resamp": {**vars(rcfg)}, "n_ego": len(train_set), "warmup_epochs": int(args.resamp_warmup),
                                                          "rule": "GALTraj 재표집(galtraj_resampling.TailResampler): 매 epoch 끝 현재 모델로 학습 표본 전체 minADE@mine_num_k 채굴 → 가중치 갱신, WeightedRandomSampler(복원 추출, 표본 수만큼), 첫 epoch 균등",
                                                          "impl": str(_grp)}, ensure_ascii=False, indent=1, default=str))

    out = args.out; out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train_log.jsonl", "a", encoding="utf-8")
    sel_idx = {"overall": 0, "tail10": 1, "tail1": 2}.get(args.val_select, 0)
    sel_safe = args.val_select if args.val_select in ("falserisk", "highrisk") else None
    sel_last = args.val_select == "last"
    sel_band = args.val_select == "safe_band"                      # (2026-10-02) 동률 범위 안 안전 최소 — 온라인 근사(아래 주석)
    band_hist = []                                                  # (epoch, val minADE, 안전 지표)
    band_sel = None                                                 # 현재 채택 (epoch, vo, safe)
    if sel_safe and not args.mrisk_eval_safety:
        raise SystemExit(f"[tutr_trainer] --val_select {sel_safe} 는 --mrisk_eval_safety 가 필요하다")
    best_val, best_ep = float("inf"), -1
    gstep = 0
    params = [p for p in model.parameters() if p.requires_grad]
    t0 = time.time()
    print(f"[tutr_trainer] N={len(train_set)} val={len(val_set)} bs={hp.batch_size} lr={hp.lr} epochs={args.epochs} "
          f"seed={args.seed} init={args.init_ckpt}", flush=True)

    if mrisk_on:
        # R 사전학습 후 동결(설계 D2). 예측기와 gradient 가 섞이지 않는다 — 타깃은 이웃 GT 미래(학습 전용)
        from predictor.percycle.maneuver_risk import (risk_targets, prepare_target, risk_fit_loss,
                                                      risk_fit_loss_binned, make_bins, selfcheck,
                                                      pairwise_rank_loss)
        from predictor.percycle.maneuver_risk_adapter import tutr_parts
        if args.mrisk_r_ckpt:
            _miss, _unex = mrisk_R.load_state_dict(torch.load(args.mrisk_r_ckpt, map_location=device), strict=False)
            # 구간 분류(n_bins) 이전 ckpt 에는 bin_centers 버퍼가 없다 — n_bins=0 이면 미사용이라 허용
            if list(_miss) not in ([], ["bin_centers"]) or _unex:
                raise SystemExit(f"[mrisk] R ckpt 불일치 missing={list(_miss)} unexpected={list(_unex)}")
            if "bin_centers" in list(_miss) and args.mrisk_n_bins > 0:
                raise SystemExit("[mrisk] n_bins>0 인데 ckpt 에 bin_centers 가 없다 — 구간 경계 없이 못 쓴다")
            for _p in mrisk_R.parameters():
                _p.requires_grad_(False)
            mrisk_R.eval()
            _vc0 = mrisk_val_cos(mrisk_R, mrisk_phi, motion_modes, val_loader, device, obs_len, pred_len, args)
            print(f"[mrisk] R 불러옴(사전학습 생략): {args.mrisk_r_ckpt} | cos(val) {_vc0:+.4f}", flush=True)
            if abs(_vc0) < 0.05:
                raise SystemExit(f"[mrisk] ★불러온 R 이 이 데이터에서 무효다 — cos(val) {_vc0:.4f} < 0.05")
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "mrisk_selfcheck.json").write_text(json.dumps(
                {"cos_val": _vc0, "loaded_from": args.mrisk_r_ckpt, "beta": args.mrisk_beta,
                 "mechanism": args.mrisk_mechanism, "kl_tau": args.mrisk_kl_tau,
                 "kl_lambda_target": args.mrisk_kl_lambda_target, "kl_detach": bool(args.mrisk_kl_detach)},
                ensure_ascii=False, indent=1), encoding="utf-8")
        else:
            _opt_r = torch.optim.Adam(mrisk_R.parameters(), lr=args.mrisk_r_lr)
            _cand = motion_modes.unsqueeze(0)
            if args.mrisk_n_bins > 0:
                _acc_t = []
                for _bi, _b in enumerate(loader):
                    _ped, _neis, _mk = _b[0].to(device), _b[1].to(device), _b[2].to(device)
                    _, _, _, _nf = tutr_parts(_ped, _neis, _mk, obs_len)
                    with torch.no_grad():
                        _t2 = risk_targets(_cand.expand(_ped.shape[0], -1, -1, -1), _nf, obs_len, pred_len, args.mrisk_feat)
                        _t2, _ = prepare_target(_t2, bool(args.mrisk_center), bool(args.mrisk_sample_weight))
                    _acc_t.append(_t2.reshape(-1).float().cpu())
                    if _bi >= 9:
                        break
                _ed, _ctr = make_bins(torch.cat(_acc_t), args.mrisk_n_bins)
                mrisk_edges = _ed.to(device)
                mrisk_R.bin_centers.copy_(_ctr.to(device))
                print(f"[mrisk] 구간 {args.mrisk_n_bins}개 reduce={args.mrisk_reduce} "
                      f"cvar_alpha={args.mrisk_cvar_alpha} | 중심 [{_ctr[0]:+.4f}, {_ctr[-1]:+.4f}]", flush=True)
            _t0r = time.time()
            _best_cos, _best_state, _best_ep, _bad, _sc_best = -1.0, None, -1, 0, None
            for _rep in range(args.mrisk_r_epochs):
                _acc, _nb = 0.0, 0; _sc = None
                for _b in loader:
                    _ped, _neis, _mk = _b[0].to(device), _b[1].to(device), _b[2].to(device)
                    _ego, _nei, _nm, _nf = tutr_parts(_ped, _neis, _mk, obs_len)
                    with torch.no_grad():
                        _tg = risk_targets(_cand.expand(_ped.shape[0], -1, -1, -1), _nf, obs_len, pred_len, args.mrisk_feat)
                        _tg, _sw = prepare_target(_tg, bool(args.mrisk_center), bool(args.mrisk_sample_weight))
                    _opt_r.zero_grad()
                    _r, _dg = mrisk_R(mrisk_phi, _ego, _nei, _nm)
                    if args.mrisk_n_bins > 0:
                        _l = risk_fit_loss_binned(_dg["logits"], _tg, mrisk_edges, _sw)
                    else:
                        _l = risk_fit_loss(_dg["r2"], _tg, _sw) if args.mrisk_r_loss != "rank" else 0.0 * _r.sum()
                        if args.mrisk_r_loss in ("mse_rank", "rank"):
                            # 순위 항은 접힌 r 과 타깃 평균 위에서 — selfcheck·회피 압력이 쓰는 바로 그 양
                            _l = _l + args.mrisk_r_rank_w * pairwise_rank_loss(_r, _tg.mean(-1))
                    _l.backward(); _opt_r.step()
                    _acc += float(_l); _nb += 1; _sc = selfcheck(_r.detach(), _tg)
                _vc, _vp = mrisk_val_cos(mrisk_R, mrisk_phi, motion_modes, val_loader, device,
                                         obs_len, pred_len, args, full=True)
                _sc["cos_val"] = _vc; _sc["gt_pct"] = _vp
                # 선택 지표: cos 은 클수록, gtpct 는 **작을수록** 좋다 → 부호를 맞춰 하나로 비교한다
                _sel = _vc if args.mrisk_r_select == "cos" else (0.5 - _vp)
                if _sel > _best_cos + 1e-4:
                    _best_cos, _best_ep, _bad = _sel, _rep + 1, 0
                    _best_state = {_k: _v.detach().clone() for _k, _v in mrisk_R.state_dict().items()}
                    _sc_best = dict(_sc)
                else:
                    _bad += 1
                print(f"[mrisk] R ep {_rep+1}/{args.mrisk_r_epochs} loss {_acc/max(_nb,1):.5f} "
                      f"cos(train) {_sc['cos']:+.4f} cos(val) {_vc:+.4f} "
                      f"r_spread {_sc['r_spread']:.4f} tgt_spread {_sc['tgt_spread']:.4f} "
                      f"gtpct {_sc['gt_pct']:.4f} sel({args.mrisk_r_select}) {_sel:+.4f} "
                      f"best {_best_cos:+.4f}@{_best_ep} bad {_bad}/{args.mrisk_r_patience} "
                      f"({time.time()-_t0r:.0f}s)", flush=True)
                if _bad >= args.mrisk_r_patience:
                    print(f"[mrisk] val 조기종료 — ep {_rep+1} 중단, 최고 시점 ep {_best_ep} 로 복원", flush=True)
                    break
            if _best_state is not None:
                mrisk_R.load_state_dict(_best_state)
                _sc = _sc_best
            for _p in mrisk_R.parameters():
                _p.requires_grad_(False)
            mrisk_R.eval()
            _js = {"cos": _sc["cos"], "cos_val": _sc.get("cos_val"), "r_spread": _sc["r_spread"], "tgt_spread": _sc["tgt_spread"],
                   "loss": _acc/max(_nb,1), "r_epochs": args.mrisk_r_epochs, "beta": args.mrisk_beta,
                   "best_epoch": _best_ep, "best_cos_val": _best_cos, "r_patience": args.mrisk_r_patience,
                   "feat": args.mrisk_feat, "width": args.mrisk_width, "heads": args.mrisk_pool_heads,
                   "center": bool(args.mrisk_center), "sample_weight": bool(args.mrisk_sample_weight)}
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "mrisk_selfcheck.json").write_text(json.dumps(_js, ensure_ascii=False, indent=1), encoding="utf-8")
            torch.save(mrisk_R.state_dict(), args.out / "mrisk_R.pt")
            _gate = _sc.get("cos_val", _sc["cos"])
            if abs(_gate) < 0.05:
                raise SystemExit(f"[mrisk] ★R 이 아무것도 배우지 못했다 — held-out 표본 내 순위 cos {_gate:.4f} < 0.05. "
                                 f"회피 압력이 잡음이 되므로 학습을 시작하지 않는다(무증상 무효 방지)")
            print(f"[mrisk] R 동결. cos(train) {_sc['cos']:+.4f} cos(val) {_gate:+.4f} → {args.out/'mrisk_selfcheck.json'}", flush=True)

    def _mod_payload():
        """변조 체크포인트 dict — best/last 저장이 같은 내용을 쓰도록 한 곳에서 만든다."""
        return {"mod": mrisk_mod.state_dict(),
                "shape": (mrisk_shape.state_dict() if mrisk_shape is not None else None),
                "field": (mrisk_field.state_dict() if mrisk_field is not None else None),
                "field_edges": (field_edges.cpu() if field_edges is not None else None),
                "field_cfg": (None if mrisk_field is None else
                              {"obs_len": obs_len, "pred_len": pred_len,
                               "width": args.mrisk_width, "heads": args.mrisk_pool_heads,
                               "n_bins": args.mrisk_field_bins,
                               "use_phi": bool(args.mrisk_field_phi),
                               "scene": bool(args.mrisk_scene),
                               "n_mode": int(getattr(mrisk_field, "n_mode", 1)),
                               **({"phiq": args.mrisk_phiq, "n_past": int(mrisk_field.n_past)}
                                  if args.mrisk_phiq != "none" else {}),
                               **({"npc": True} if args.mrisk_npc else {}),
                               **({"arch": mrisk_field.arch} if getattr(mrisk_field, "arch", None) else {})}),   # (2026-09-28) 미래 기동 R
                "cfg": {**{k: v for k, v in mod_cfg.items() if k not in ("shape", "field")},
                        "rev": bool(args.mrisk_mod_rev),
                        "horq": str(args.mrisk_mod_horq),
                        "horpool": str(args.mrisk_mod_horpool),
                        "inject": str(args.mrisk_mod_inject),
                        "agate": bool(args.mrisk_mod_agate),
                        "keep_top": int(args.mrisk_mod_keep_top),
                        "hord": str(args.mrisk_mod_hord),
                        **({"tfold": str(args.mrisk_npc_tfold)} if args.mrisk_npc else {}),
                        **({"drv_ref": (args.mrisk_mod_drvref or "mean")} if (args.mrisk_scene_nogt or args.mrisk_mod_drvref) else {}),
                        **({"self_attn": False} if args.mrisk_mod_noself else {}),
                        **({"man": True} if args.mrisk_mod_man else {}),
                        **({"vdim": int(mrisk_mod.vdim)} if args.mrisk_mod_v else {}),
                        **({"qman": int(mrisk_mod.qman)} if args.mrisk_mod_qman else {}),
                        **({"past_dim": int(mrisk_mod.past_dim), "past_src": str(args.mrisk_mod_past_src)} if args.mrisk_mod_past else {}),
                        **({"npc_online": 1} if args.mrisk_npc_online else {}),
                        "mod_lr": float(args.mrisk_mod_lr),
                        "dir": int(args.mrisk_dir), "dir_c": float(args.mrisk_dir_c),
                        "dir_pool": int(args.mrisk_dir_pool), "dir_alpha": int(args.mrisk_dir_alpha),
                        "gtidx": int(args.mrisk_mod_gtidx),
                        **({"resref": str(args.mrisk_mod_resref)} if args.mrisk_mod_resref != "gt" else {}),
                        "ln": bool(args.mrisk_mod_ln)}}

    _rs_warm = int(args.resamp_warmup)
    if resampler is not None and _rs_warm > 0:
        print(f"[tutr_trainer] 리샘플러 warmup {_rs_warm} epoch — 그 동안 균등 표집(vanilla 와 같은 조건)", flush=True)
    def _npc_recal():
        """(2026-09-27) 온라인 npc R — 채널 통계(ch_mu/sd)·게이트 보정(τ·κ)을 **현재 R·현재 백본**으로 다시 잰다.
        식은 pretrain_scene_risk_npc.py 의 chan_stats · gate_calib 와 같다(질의 = 백본 top-npred + GT)."""
        from predictor.percycle.maneuver_risk_npc import cp_field_npc as _cfn, gate_spread_npc as _gsn, _gems_t
        from predictor.percycle.maneuver_risk_adapter import tutr_h_parts as _thp2
        _wt, _rw = model.training, mrisk_field.training
        model.eval(); mrisk_field.eval()
        RV, MS, NM, LB = [], [], [], []; _n = 0; _Ns = int(args.mrisk_scene_npred)
        with torch.no_grad():
            for _b in mine_loader:
                if _n >= int(args.mrisk_npc_recal_n):
                    break
                _pd, _nd, _md = _b[0].to(device).float(), _b[1].to(device).float(), _b[2].to(device)
                _n += _pd.shape[0]
                _, _, _nm = _thp2(_nd[:, :, :obs_len], _md)
                if _nm.shape[1] == 0 or not bool(_nm.any()):
                    continue
                _, _dg = mrisk_field(_nd[:, 0, :obs_len], _nd[:, 1:, :obs_len], _nm)
                _rv = _gems_t(torch.stack([_dg["mean"], _dg["conf"], _dg["p0"]], -1), 3.0)          # [B,M,N,3]
                RV.append(_rv[_nm[:, None].expand(-1, _rv.shape[1], -1)].cpu())
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _ps, _ = model(_pd[:, :obs_len], _nd[:, :, :obs_len], motion_modes, _md, None, test=True, num_k=_Ns)
                _B = _pd.shape[0]; _qs = torch.cat([_ps.float().reshape(_B, _Ns, pred_len, 2), _pd[:, None, obs_len:obs_len + pred_len]], 1)
                _K7 = _qs.shape[1]; _Nn = _nm.shape[1]; _hf = _nd[:, 1:, obs_len:obs_len + pred_len, :2]
                _ex = lambda x: x[:, None].expand(-1, _K7, *([-1] * (x.dim() - 1))).reshape(_B * _K7, *x.shape[1:])
                _tm = _cfn(_qs.reshape(_B * _K7, pred_len, 2), _ex(_hf), _ex(_nm), obs_len, pred_len).reshape(_B, _K7, _Nn, pred_len).mean(-1)
                LB.append((((_tm[:, -1] - _tm[:, :-1].mean(1)).abs() > 1e-3) & _nm).any(1).cpu())
                MS.append(_dg["mean"].cpu()); NM.append(_nm.cpu())
        x = torch.cat(RV); mu, sd = x.mean(0), x.std(0).clamp(min=1e-6)
        mrisk_mod.ch_mu.copy_(mu.to(device)); mrisk_mod.ch_sd.copy_(sd.to(device))
        S = []
        for _m, _nm in zip(MS, NM):
            _s = _gsn({"mean": _m, "nmask": _nm}, float(mu[0]), float(sd[0]))
            S.append(_s[_nm.any(1)])
        L = [l[nm.any(1)] for l, nm in zip(LB, NM)]
        s_, l_ = torch.cat(S), torch.cat(L); rate = float(l_.float().mean())
        tau = float(torch.quantile(s_, 1.0 - rate)) if 0.0 < rate < 1.0 else float(s_.median())
        kappa = max((float(torch.quantile(s_, 0.95)) - tau) / 3.0, 1e-3)
        mod_cfg["gate_cal"] = {"tau": tau, "kappa": kappa, "mu0": float(mu[0]), "sd0": float(sd[0]),
                               "rate": rate, "thr": 1e-3, "n": int(len(s_))}
        a_ = torch.sigmoid((s_ - tau) / kappa)
        if _wt:
            model.train()
        if _rw:
            mrisk_field.train()
        return {"ch_mu": [round(float(v), 5) for v in mu], "ch_sd": [round(float(v), 5) for v in sd],
                "tau": round(tau, 5), "kappa": round(kappa, 5), "rate": round(rate, 4), "alpha_mean": round(float(a_.mean()), 4), "n": int(len(s_))}

    if args.load_audit:                                         # (2026-10-03 2×2) 적재 검증 — 워밍업·학습 전 파라미터를 원본 체크포인트와 대조
        import json as _json, hashlib as _hl
        def _cmp(cur, src, pc="", ps=""):
            ks = [k for k in cur if k.startswith(pc)]; m = {ps + k[len(pc):]: k for k in ks}
            com = [q for q in m if q in src]; same = [q for q in com if tuple(cur[m[q]].shape) == tuple(src[q].shape)]
            out = {"n_cur": len(ks), "n_src": len([q for q in src if q.startswith(ps)]), "n_common": len(com), "shape_mismatch": len(com) - len(same)}
            if same:
                out["max_abs_diff"] = max(float((cur[m[q]].detach().float().cpu() - src[q].detach().float().cpu()).abs().max()) for q in same)
                out["l2_cur"] = round(float(sum(float(cur[m[q]].detach().float().norm()) ** 2 for q in same) ** 0.5), 6)
                out["l2_src"] = round(float(sum(float(src[q].detach().float().norm()) ** 2 for q in same) ** 0.5), 6)
                out["md5_cur"] = _hl.md5(b"".join(cur[m[q]].detach().float().cpu().numpy().tobytes() for q in sorted(same))).hexdigest()[:12]
            return out
        _l2 = lambda sd, pc="": round(float(sum(float(v.detach().float().norm()) ** 2 for k, v in sd.items() if k.startswith(pc) and v.is_floating_point()) ** 0.5), 6)
        _aud = {"argv": sys.argv, "init_ckpt": str(args.init_ckpt), "rhp_head": str(args.rhp_head), "rv2_ckpt": str(args.rv2_ckpt), "rv2u_resume": str(args.rv2u_resume)}
        _msd = model.state_dict(); _aud["backbone_l2"] = _l2(_msd)
        _aud["backbone_vs_init_ckpt"] = "scratch" if _scratch else _cmp(_msd, torch.load(args.init_ckpt, map_location="cpu", weights_only=True))
        if rhp_head is not None:
            _hsd = rhp_head.state_dict(); _aud["rhp_head_l2"] = _l2(_hsd)
            _aud["rhp_head_vs_file"] = "scratch" if str(args.rhp_head) == "scratch" else _cmp(_hsd, torch.load(args.rhp_head, map_location="cpu", weights_only=False)["head"])
        if rv2 is not None:
            _rsd = rv2.state_dict(); _aud["R_l2"] = _l2(_rsd, "R."); _aud["mod_l2"] = _l2(_rsd, "mod.")
            _aud["R_vs_pretrained_rv2_ckpt"] = _cmp(_rsd, torch.load(args.rv2_ckpt, map_location="cpu", weights_only=False)["field"], "R.", "")
            if args.rv2u_resume:
                _rs0 = torch.load(args.rv2u_resume, map_location="cpu", weights_only=False)["state"]
                _aud["R_vs_resume"] = _cmp(_rsd, _rs0, "R.", "R."); _aud["mod_vs_resume"] = _cmp(_rsd, _rs0, "mod.", "mod.")
        Path(args.load_audit).parent.mkdir(parents=True, exist_ok=True); _json.dump(_aud, open(args.load_audit, "w"), indent=1, ensure_ascii=False, default=str)
        _sm = lambda v: v if isinstance(v, str) else f"max|Δ| {v.get('max_abs_diff')} · 공통 {v.get('n_common')}/{v.get('n_cur')} · 모양불일치 {v.get('shape_mismatch')}"
        print("[tutr_trainer] ★ 적재 검증 → " + args.load_audit + " | 백본: " + _sm(_aud["backbone_vs_init_ckpt"])
              + (" | RHP 헤드: " + _sm(_aud["rhp_head_vs_file"]) if "rhp_head_vs_file" in _aud else "")
              + (" | R vs 사전학습: " + _sm(_aud["R_vs_pretrained_rv2_ckpt"]) if "R_vs_pretrained_rv2_ckpt" in _aud else "")
              + (" | R vs 이어받기: " + _sm(_aud["R_vs_resume"]) + " | 변조 vs 이어받기: " + _sm(_aud["mod_vs_resume"]) if "R_vs_resume" in _aud else "")
              + f" | L2 백본 {_aud['backbone_l2']} · 헤드 {_aud.get('rhp_head_l2')} · R {_aud.get('R_l2')} · 변조 {_aud.get('mod_l2')}", flush=True)
        if int(args.load_audit_exit):
            print("[tutr_trainer] ★ --load_audit_exit 1 → 학습 없이 종료", flush=True); sys.exit(0)
    if int(args.o13_save_all):                                  # (2026-10-21 ours13) epoch 0 = 학습 전 시작 상태(워밍업 전: 백본·변조 = 표 2, R = 증강6 파일, ΔW=0)
        _o13_save("ep_init")
    if CX_VAL: cx_log(0)                                                         # (2026-12-06) 학습 전(라운드 ≥ 2 는 직전 best LoRA 적재 직후)
    if rv2 is not None and args.rv2_warmup > 0:                # (2026-09-29) R_v2 워밍업: 백본·변조 고정, R 만
        from predictor.percycle.rv2_tutr import rv2_warmup
        from predictor.percycle.rv2u_tutr import rv2u_warmup
        if getattr(rv2, "universal", False):
            rv2u_warmup(model, rv2, loader, motion_modes, device, args.rv2_warmup, args.rv2_warm_lr, obs_len, pre_fwd=pre_fwd, nb_fn=nb_fn, k4=K4, rhp_head=(rhp_head if int(args.rhp_eval_aux) else None), nb_src=args.rv2u_nb_src)
        else:
            rv2_warmup(model, rv2, loader, motion_modes, device, args.rv2_warmup, args.rv2_warm_lr, obs_len)
    if int(args.o13_save_all):                                  # (2026-10-21 ours13) R 워밍업 뒤(학습 전) 상태
        _o13_save("ep_warm")
    for ep in range(args.epochs):
        if args.mrisk_npc_online and mrisk_field is not None and mrisk_mod is not None:
            _rc = _npc_recal()
            last_recal = _rc
            if ep < 3 or (ep + 1) % 50 == 0:
                print(f"[mrisk] ep{ep + 1} 재보정 {_rc}", flush=True)
        # ★ warmup 구간에는 가중치를 반영하지 않는다 — resampler.weights 는 1 로 초기화되어 있고
        #   아래 채굴도 건너뛰므로 균등(1.0) 상태가 유지된다.
        if resampler is not None and ep >= _rs_warm:
            sampler_w.copy_(resampler.weights)                  # 직전 epoch 채굴 결과 반영(in-place)
        model.train(); last = {"loss": 0.0, "c1": 0.0, "n_tail": 0, "lam": 0.0, "c1c": 0.0, "c1c_lam": 0.0, "n_c1c": 0,
                               "rec": 0.0, "rec_lam": 0.0,
                "c1s": 0.0, "c1s_lam": 0.0, "n_c1s": 0}
        cp_sum, cp_n = 0.0, 0          # cpcl 은 마지막 배치 값이 아니라 epoch 평균으로 기록(2026-09-17; 유효 쌍 없는 배치가 0 으로 찍히던 문제)
        c2m_acc = {"loss": 0.0, "ret": 0.0, "n": 0, "b": 0}
        msl_acc = {"cov": 0.0, "rank": 0.0, "cov_rate": 0.0, "top1": 0.0, "n": 0, "b": 0}
        # 워밍업 중에는 변조를 끈다 — **검증도 같이** 꺼야 train/test 가 어긋나지 않는다
        mod_live = mod_on and (mrisk_field is None or ep >= args.mrisk_field_warmup)
        t_ep = time.time(); t_wait = 0.0; t_last = time.time()
        for batch in loader:
            t_wait += time.time() - t_last
            ped, neis, mask, idx = batch[0].to(device), batch[1].to(device), batch[2].to(device), batch[3]
            ped_obs, gt, neis_obs = ped[:, :obs_len], ped[:, obs_len:], neis[:, :, :obs_len]
            _R = _nbR(batch)                                                             # (clean V8) (neis_R 전체 궤적 ego 포함, mask_R) 또는 None
            with torch.no_grad():
                soft_label, closest = get_cls_label(gt, motion_modes)
                if mrisk_on and args.mrisk_mechanism == "soft_label" and ep >= args.mrisk_warmup:
                    # 기전1: 타깃을 "GT 에 가깝고 동시에 안전한 모드"로 바꾼다. 손실 항은 늘지 않는다
                    from predictor.percycle.maneuver_risk import avoid_soft_label
                    from predictor.percycle.maneuver_risk_adapter import tutr_cls_dist, tutr_parts
                    _e, _n, _nm, _ = tutr_parts(ped, neis, mask, obs_len)
                    _rk, _ = mrisk_R(mrisk_phi, _e, _n, _nm)
                    soft_label = avoid_soft_label(tutr_cls_dist(gt, motion_modes), _rk, args.mrisk_beta)
                    last["mrisk_r"] = float(_rk.std(1).mean())
            opt.zero_grad()
            if aux_opt is not None:
                aux_opt.zero_grad()
            if opt_mod is not None:
                opt_mod.zero_grad()
            if mrisk_field is not None and not args.mrisk_field_frozen:
                # ── R 갱신 — cp_field(정답) 에 구간 분류로 맞춘다. 백본은 동결된 채로 타깃만 낸다.
                #    ★ 아래 변조에서 R 의 출력을 **detach** 한다. 예측 손실이 R 까지 밀면 R 이
                #      cp_field 근사기이기를 그만두고 임의의 특징 추출기가 된다 — 그러면 "증류"
                #      주장이 깨지고 추론 때 R 이 내는 값이 장과 달라진다. 기존 격자(cp2d 등)도
                #      상수였으므로 동작 규약도 같다.
                from predictor.percycle.maneuver_risk import (risk_fit_loss_binned,
                                                              risk_fit_loss_soft)
                from predictor.percycle.maneuver_risk_adapter import tutr_parts as _tp_f
                with torch.autocast("cuda", enabled=False):
                    if args.mrisk_npc_online:
                        # ── (2026-09-27) 온라인 npc R: 질의 = 살아있는 백본 top-npred + GT, 정답 = 이웃별 cp, 구간 CE ──
                        from predictor.percycle.maneuver_risk_npc import cp_field_npc as _cfn
                        from predictor.percycle.maneuver_risk_adapter import tutr_h_parts as _thp1
                        _Ns = int(args.mrisk_scene_npred); _Bq = ped_obs.shape[0]
                        _, _, _nmo = _thp1(neis_obs, mask)
                        with torch.no_grad():
                            _wt = model.training; model.eval()
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                _ps, _ = model(ped_obs, neis_obs, motion_modes, mask, None, test=True, num_k=_Ns)
                            if _wt:
                                model.train()
                            _qs = torch.cat([_ps.float().reshape(_Bq, _Ns, pred_len, 2),
                                             gt.float().reshape(_Bq, 1, pred_len, 2)], 1)                    # [B,7,P,2]
                        _Nn = _nmo.shape[1]; _flo = None
                        if _Nn > 0 and bool(_nmo.any()):
                            with torch.no_grad():
                                _K7 = _qs.shape[1]; _hf = neis[:, 1:, obs_len:obs_len + pred_len, :2].float()
                                _ex = lambda x: x[:, None].expand(-1, _K7, *([-1] * (x.dim() - 1))).reshape(_Bq * _K7, *x.shape[1:])
                                _ft = _cfn(_qs.reshape(_Bq * _K7, pred_len, 2), _ex(_hf), _ex(_nmo), obs_len, pred_len).reshape(_Bq, _K7, _Nn, pred_len)
                                _lab = torch.bucketize(_ft, field_edges).clamp(max=args.mrisk_field_bins - 1)
                            mrisk_field.train()
                            _flg, _dgs = mrisk_field(neis[:, 0, :obs_len].float(), neis[:, 1:, :obs_len].float(), _nmo)   # [B,7,N,P,nb]
                            _ce = F.cross_entropy(_flg.reshape(-1, _flg.shape[-1]).float(), _lab.reshape(-1), reduction="none").reshape(_ft.shape)
                            _w = _nmo[:, None, :, None].expand_as(_ce).to(_ce.dtype)
                            _fl = (_ce * _w).sum() / _w.sum().clamp(min=1.0)
                            if args.mrisk_npc_online_init and "phi_ego" in _dgs:
                                # (2026-09-28) 기동 손실 — ego 정답 = 질의 7 개(살아있는 백본 top-6 + GT)의 기동, npc 정답 = 실제 미래 기동
                                from predictor.percycle.maneuver_risk_adapter import phi_of as _phi_of
                                with torch.no_grad():
                                    _ze = (_phi_of(_qs.reshape(_Bq * _K7, pred_len, 2)).reshape(_Bq, _K7, 3) - _man_stats["ego_mu"].to(device)) / _man_stats["ego_sd"].to(device)
                                    _okn = _nmo & (_hf.abs().amax((-1, -2)) < 1e3)
                                    _zn = (torch.nan_to_num(_phi_of(_hf.reshape(_Bq * _Nn, pred_len, 2)), nan=0.0, posinf=0.0, neginf=0.0).reshape(_Bq, _Nn, 3)
                                           - _man_stats["npc_mu"].to(device)) / _man_stats["npc_sd"].to(device)
                                _le = F.smooth_l1_loss(_dgs["phi_ego"].float(), _ze)
                                _en = F.smooth_l1_loss(_dgs["phi_npc"].float(), _zn, reduction="none").mean(-1)
                                _ln = (_en * _okn).sum() / _okn.sum().clamp(min=1)
                                _fl = _fl + float(args.mrisk_npc_online_manw) * (_le + _ln)
                                last["r_man_ego"] = float(_le); last["r_man_npc"] = float(_ln)
                        else:
                            _fl = sum(q.sum() * 0.0 for q in mrisk_field.parameters())
                            _ft = torch.zeros(_Bq, _Ns + 1, 1, pred_len, device=device)
                            _flg = torch.zeros(_Bq, _Ns + 1, 1, pred_len, args.mrisk_field_bins, device=device)
                    elif args.mrisk_scene:
                        # ── 장면 조건부 R (2026-09-22 사용자 설계) ───────────────────────
                        #   질의 = 살아있는 백본의 디코드 예측 N 개 + GT = N+1 개
                        #   타깃 = 각 질의의 cp_field(질의, npc **실제 미래**)  [B,N+1,P]
                        #   손실 = 그 N+1 개 CE 의 **평균** → softmax 가 "그럴듯한 미래들에 걸친
                        #          위험 분포" 로 수렴한다(질의 하나에 타깃 하나가 아니다).
                        #   ★ no_grad — R 학습이 백본으로 새면 안 된다(mrisk_grid 와 같은 규약).
                        _Ns = int(args.mrisk_scene_npred)
                        with torch.no_grad():
                            _wt = model.training; model.eval()
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                _ps, _ = model(ped_obs, neis_obs, motion_modes, mask, None,
                                               test=True, num_k=_Ns)
                            if _wt:
                                model.train()
                            _qs = _ps.float().reshape(ped_obs.shape[0], _Ns, pred_len, 2)
                            _qs = torch.cat([_qs, gt.float()[:, None]], dim=1)      # +GT → [B,N+1,P,2]
                        _ft = _field_of(neis, mask, _qs)                            # [B,N+1,P]
                        _flg, _dgs = mrisk_field(neis[:, 0, :obs_len].float(),
                                                 neis[:, 1:, :obs_len].float(),
                                                 _tp_f(ped, neis, mask, obs_len)[2])   # [B,P,nb]
                        _Bq, _Nq = _ft.shape[0], _ft.shape[1]
                        # ★ n_mode>1 — R 이 갈래 N 개를 내므로 i 번째 출력을 i 번째 타깃에
                        #   **직접** 대응시킨다(복사·평균 없음). n_mode=1 이면 기존처럼 복사한다.
                        _lgx = (_flg if mrisk_field.n_mode > 1 else
                                _flg[:, None].expand(_Bq, _Nq, pred_len, mrisk_field.n_bins))
                        assert _lgx.shape[1] == _Nq, f"갈래 {_lgx.shape[1]} != 타깃 {_Nq}"
                        _fl = (risk_fit_loss_soft(_lgx, _ft, mrisk_field.bin_centers,
                                                  torch.ones(_Bq, device=device))
                               if args.mrisk_field_loss == "soft" else
                               risk_fit_loss_binned(_lgx, _ft, field_edges,
                                                    torch.ones(_Bq, device=device)))
                        _flo = None
                        # ── 갈래 산포 정합 (2026-09-23) — 사전학습 SPW 와 같은 식 ────────────────
                        #   s(x) = std_i( mean_t x[i,t] ).  L_sp = smooth_l1( s(R), s(타깃) ).
                        #   CE 만으로는 7 갈래가 평균으로 수렴해도 손해가 없어 온라인 갱신에서 분화가 풀린다(실측).
                        if mrisk_field.n_mode > 1 and float(args.mrisk_field_spw) > 0:
                            _pmx = (_flg.softmax(-1) * mrisk_field.bin_centers).sum(-1)     # [B,N,P] 기대 위험
                            _spx = _pmx.mean(-1).std(dim=1)                                  # [B]
                            _stx = _ft.mean(-1).std(dim=1)                                   # [B]
                            _lsp = F.smooth_l1_loss(_spx, _stx)
                            if sp_lam == 0.0:
                                from predictor.percycle.maneuver_set_loss import adaptive_lambda_params as _alp
                                sp_lam = _alp(_fl, _lsp, list(mrisk_field.parameters()),
                                              float(args.mrisk_field_spw), lam_max=1e4)
                                print(f"[mrisk] 온라인 R 산포 정합 λ 동결 = {sp_lam:.4f} (ep{ep}, 목표 기울기비 {args.mrisk_field_spw})", flush=True)
                            _fl = _fl + sp_lam * _lsp
                            last["field_sp"] = float(_lsp); last["field_sp_lam"] = float(sp_lam)
                        # ── 체크리스트 진단 ──────────────────────────────────────────
                        with torch.no_grad():
                            last["sc_mean"] = float(_dgs["mean"].mean())
                            last["sc_conf"] = float(_dgs["conf"].mean())
                            #  GT 질의의 CP − 예측 질의들의 평균 CP (음수면 GT 가 더 안전)
                            last["sc_gtgap"] = float((_ft[:, -1] - _ft[:, :-1].mean(1)).mean())
                            # ④ K=1 이라 시점 30 개만으로 sd 를 추정한다 — 안정성 감시
                            _rg3 = torch.stack([_dgs["mean"], _dgs["conf"], _dgs["p0"]], -1)  # [B,P,3]
                            _sdv = _rg3.std(dim=1)                                    # [B,3]
                            last["sc_sdmin"] = float(_sdv.min())
                            last["sc_sdmed"] = float(_sdv.median())
                            last["sc_sdlow"] = float((_sdv < 1e-3).float().mean())
                    else:
                        _ft = _field_target(neis, mask, idx)
                        _flg, _ = mrisk_field(motion_modes[None].expand(_ft.shape[0], -1, -1, -1),
                                              neis[:, 0, :obs_len].float(),
                                              neis[:, 1:, :obs_len].float(),
                                              _tp_f(ped, neis, mask, obs_len)[2])
                        _fl = (risk_fit_loss_soft(_flg, _ft, mrisk_field.bin_centers,
                                                  torch.ones(_ft.shape[0], device=device))
                               if args.mrisk_field_loss == "soft" else
                               risk_fit_loss_binned(_flg, _ft, field_edges,
                                                    torch.ones(_ft.shape[0], device=device)))
                        if args.mrisk_field_qdec > 0:
                            # ★ 질의 분포 정렬 — 힌지·보정이 묻는 곳(디코드 궤적)에서도 학습한다.
                            #   질의는 **살아있는 백본**으로 디코드한다(쓸 때 묻는 것이 그것이므로).
                            #   타깃 생성용 이웃 가설은 _nb_of 가 그대로 정한다 → 장의 정의 불변.
                            #   no_grad — R 학습이 백본으로 새면 안 된다(mrisk_grid:117 과 같은 규약).
                            _Jq = min(int(args.mrisk_field_qdec), motion_modes.shape[0])
                            with torch.no_grad():
                                _wt = model.training; model.eval()
                                with torch.autocast("cuda", dtype=torch.bfloat16):
                                    _paq, _ = model(ped_obs, neis_obs, motion_modes, mask, None,
                                                    test=True, num_k=_Jq)
                                if _wt:
                                    model.train()
                                _qd = _paq.float().reshape(ped_obs.shape[0], _Jq, pred_len, 2)
                            _ftd = _field_of(neis, mask, _qd)
                            _flgd, _ = mrisk_field(_qd, neis[:, 0, :obs_len].float(),
                                                   neis[:, 1:, :obs_len].float(),
                                                   _tp_f(ped, neis, mask, obs_len)[2])
                            _fld = (risk_fit_loss_soft(_flgd, _ftd, mrisk_field.bin_centers,
                                                       torch.ones(_ftd.shape[0], device=device))
                                    if args.mrisk_field_loss == "soft" else
                                    risk_fit_loss_binned(_flgd, _ftd, field_edges,
                                                         torch.ones(_ftd.shape[0], device=device)))
                            last["field_dec"] = float(_fld)
                            last["ftd_zero"] = float((_ftd == 0).float().mean())
                            _fl = _fl + float(args.mrisk_field_qdec_w) * _fld
                        _flo = None
                        if args.mrisk_field_ord > 0:
                            from predictor.percycle.maneuver_risk import risk_ord_loss
                            _flo, _dord = risk_ord_loss(_flg, _ft, mrisk_field.bin_centers,
                                                        tau=args.mrisk_field_ord_tau)
                            last["ord"] = float(_flo); last["ord_acc"] = _dord["acc"]
                            last["ord_pair"] = _dord["n_pair"]
                last["ft_mean"] = float(_ft.mean()); last["ft_std"] = float(_ft.std())
                # ★2026-09-22 — 타깃 7 개가 서로 **얼마나 다른가**. 조건부 위험장 N 개가
                #   의미를 가지려면 이 값이 0 이 아니어야 한다(0 이면 배울 갈래가 없다).
                if _ft.dim() == 3 and _ft.shape[1] > 1:
                    last["ft_mspread"] = float(_ft.std(dim=1).mean())
                last["ft_max"] = float(_ft.max()); last["ft_zero"] = float((_ft == 0).float().mean())
                last["fl_lgmax"] = float(_flg.detach().abs().max())
                with torch.no_grad():
                    _pp = _flg.detach().float().softmax(-1)
                    last["fl_pmax"] = float(_pp.amax(-1).mean())
                    last["fl_pm"] = float((_pp * mrisk_field.bin_centers).sum(-1).mean())
                opt_field.zero_grad()
                if _flo is not None:
                    from predictor.percycle.maneuver_set_loss import adaptive_lambda_params
                    _fp = [q for q in mrisk_field.parameters() if q.requires_grad]
                    _new = adaptive_lambda_params(_fl, _flo, _fp, args.mrisk_field_ord, lam_max=10.0)
                    ord_lam = _new if ord_lam == 0.0 else 0.9 * ord_lam + 0.1 * _new
                    last["ord_lam"] = ord_lam
                    (_fl + ord_lam * _flo).backward()
                else:
                    _fl.backward()
                if args.mrisk_clip > 0:
                    last["field_gn"] = float(torch.nn.utils.clip_grad_norm_(
                        mrisk_field.parameters(), args.mrisk_clip))
                opt_field.step()
                last["field"] = float(_fl)
            _recd = None      # ★2026-09-23 — 변조 OFF arm 에서 아래 `if _recd:` 가 미정의로 죽던 문제(09-22 재구성 손실 추가 이후)
            _nbk = {}
            if args.rv2u_nb_src == "gtfut" and _R is not None:                                  # (2026-10-07 RV2U teacher 관문) R 입력 = R 이웃(neis_R)의 정답 미래 슬라이스 — 상한/teacher 전용
                _nbk = {"nb_fut": _R[0][:, 1:, obs_len:obs_len + rv2.P], "neis_R": (_R[0][:, :, :obs_len], _R[1])}
            if nb_fn is not None:                                                            # (2026-10-03 v8) 이웃 자기-전개(RHP 주입 소모 → 아래 pre_fwd 가 다시 arm)
                _np_, _pi_, _ = nb_fn(ped_obs, *((_R[0][:, :, :obs_len], _R[1]) if _R is not None else (neis_obs, mask))); _nbk = {"nb_pred": _np_, "nb_pi": _pi_}
                if _R is not None: _nbk["neis_R"] = (_R[0][:, :, :obs_len], _R[1])
                if _R is not None and not globals().get("_K4_SHAPE_PRINTED"):
                    globals()["_K4_SHAPE_PRINTED"] = True
                    _vR = (_R[1][:, 0, 1:] > 0)
                    print(f"[tutr_trainer] ★ clean V8 shape: ped {tuple(ped.shape)} · 엔진 neis {tuple(neis.shape)} · neis_R {tuple(_R[0].shape)} · mask_R {tuple(_R[1].shape)} · R 이웃 수 평균 {float(_vR.sum(1).float().mean()):.2f} · nb_pred {tuple(_np_.shape)} · nb_pi {tuple(_pi_.shape)} · ego 행 일치 {bool(torch.allclose(_R[0][:, 0], ped, atol=1e-4))}", flush=True)
            if pre_fwd is not None:
                pre_fwd(neis_obs, mask, ped_obs)                                         # (RHP 위에 ours) 이번 forward 에 RHP 주입(자기-전개 뒤에 와야 함)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if mod_live:
                    # RHP 1+4+5 — 학습·검증이 mrisk_grid / mrisk_forward 를 **공유**한다.
                    #   (검증에서 변조를 빼면 train/test 불일치로 best_ep 이 3~8 에 박힌다 — 실측)
                    with torch.autocast("cuda", enabled=False):
                        _rg, _gt = mrisk_grid(motion_modes, neis, obs_len, pred_len, mask=mask, **mod_cfg)
                        if _gt is not None:
                            last["mod_gate"] = float(_gt.mean())
                        last["mod_rg"] = float(_rg.abs().max())
                        # ★2026-09-22 — 변조 세기 추적. q_out 은 0 초기화라 ‖q_out‖ 이 곧 변조 크기다.
                        #   best 체크포인트가 이른 epoch 에 뽑힐 때 변조가 담겼는지 사후 확인용.
                        last["mod_q"] = float(mrisk_mod.q_out.weight.norm())
                    _recd = {} if (mrisk_mod is not None and mrisk_mod.rec_head is not None) else None
                    _auxd = {} if (args.mrisk_dir or args.attnc) else None
                    if args.attnc:
                        mrisk_mod.keep_attn = True
                    _perm = None; _rg_in = _rg
                    if args.mrisk_branch_shuffle and _rg.shape[2] > 0:
                        assert not args.mrisk_dir, "--mrisk_branch_shuffle 은 L_dir(--mrisk_dir) 와 함께 쓰지 않는다(L_dir 은 원래 순서 r_grid 를 쓴다)"
                        # (2026-09-28) 표본마다 갈래 순서 섞기: 자리 j 에 원래 갈래 _perm[b,j] 의 내용
                        _perm = torch.rand(_rg.shape[0], _rg.shape[1], device=_rg.device).argsort(1)          # [B,M]
                        _rg_in = _rg.gather(1, _perm[:, :, None, None, None].expand_as(_rg))
                    pred, scores, z_bn = mrisk_forward(model, ped_obs, neis_obs, mask, motion_modes,
                                                       mrisk_mod, _rg_in, closest=closest, gate=_gt,
                                                       rec=_recd, aux=_auxd)
                    _attn_main = getattr(mrisk_mod, "_attn", None) if args.attnc else None
                elif rv2 is not None:           # (2026-09-29) R_v2(TUTR)
                    from predictor.percycle.rv2_tutr import rv2_forward, rv2_losses
                    from predictor.percycle.rv2u_tutr import rv2u_forward, rv2u_losses
                    if getattr(rv2, "universal", False):
                        rv2_forward, rv2_losses = rv2u_forward, rv2u_losses
                    _rv2c = {}
                    pred, scores, z_bn = rv2_forward(model, ped_obs, neis_obs, mask, motion_modes, rv2, closest=closest,
                                                     ctx=_rv2c, grad_R=True, **(_nbk if getattr(rv2, "universal", False) else {}))
                else:
                    if CX_SLOT:                                                           # (2026-12-06 v2b-T) 융합이 쓰는 앵커 s 로 회귀·점수 목표·손해 항
                        _cxP, _ = cx_cands(ped_obs, neis_obs, mask, True); _cxQ, _cxti = cx_cands(ped_obs, neis_obs, mask, False)
                        _ct = cx_terms_traj(_cxP, _cxQ, gt.float(), rho=float(args.cx_rho), m=int(args.cx_m))
                        _as = _cxti.gather(1, _ct["s"][:, None]).squeeze(1); _has = _ct["has"]; _gm = _ct["g"]
                        _cl = torch.where(_has, _as, closest)
                        _oh = F.one_hot(_as, soft_label.shape[1]).to(soft_label.dtype)
                        if str(args.cx_sel) != "star" or int(args.cx_sel_mix):                                                # 방안 A 에서는 β 혼합을 쓰지 않는다(L_sel 이 대체)
                            soft_label = torch.where(_gm[:, None], (1.0 - float(args.cx_beta)) * soft_label + float(args.cx_beta) * _oh, soft_label)
                        pred, scores, z_bn = model(ped_obs, neis_obs, motion_modes, mask, closest if str(args.cx_reg) == "closest" else _cl, return_feat=True)
                    else:
                        pred, scores, z_bn = model(ped_obs, neis_obs, motion_modes, mask, closest, return_feat=True)
                if CX_SLOT and str(args.cx_reg) == "closest":                                     # (12-06 regC) 회귀 = 원 손실(전 표본 closest 앵커), 손해 항만 앵커 s 궤적으로
                    _B = pred.shape[0]
                    if float(args.cx_tailw) > 0:                                                      # (12-06 꼬리 편향) 융합 오차가 큰 표본의 회귀를 더 세게
                        _tw = _ct["r"].float().clamp(min=1e-3).pow(float(args.cx_tailw)); _tw = (_tw / _tw.mean()).clamp(max=float(args.cx_tailw_max)); _tw = (_tw / _tw.mean()).detach()
                        reg = (_tw * F.smooth_l1_loss(pred.float(), gt.reshape(pred.shape).float(), reduction="none").mean(-1)).sum() / _B
                        last["cx_tw_max"] = float(_tw.max()); last["cx_tw_top10share"] = float(_tw.topk(max(1, _B // 10)).values.sum() / _tw.sum())
                    else:
                        reg = F.smooth_l1_loss(pred, gt.reshape(pred.shape))
                    assert bool((closest == closest).all()) and pred.shape[0] == closest.shape[0]
                    _pS, _, _ = model(ped_obs, neis_obs, motion_modes, mask, _cl, return_feat=True)
                    _ade = (_pS.float().reshape(_B, pred_len, 2) - gt.float()).norm(dim=-1).mean(-1)
                    if int(args.cx_m) == 1:                                                           # (12-06 ①) m>1 이면 아래 칸 m개 손해 항이 대신한다
                        _Lm = (_has & (_ct["c"] < _ct["a"])).float()
                        _lL = (F.relu(_ade - _ct["c"]) * _Lm).sum() / _B
                        reg = reg + float(args.cx_lamL) * _lL
                    else:
                        _lL = torch.zeros((), device=_ade.device)
                    last["cx_g"] = float(_gm.float().mean()); last["cx_has"] = float(_has.float().mean()); last["cx_lossL"] = float(_lL.detach())
                    if float(args.cx_gain_lam) > 0:                                                   # (12-06 이득 겨냥) r = a - (a-b)^+ → 칸 s 궤적 회귀를 "a 를 이길 수 있는 표본"에 집중
                        _wg = torch.sigmoid((_ct["a"] - _ade.detach()) / float(args.cx_gain_T)) * _has.float()
                        _lg = (_wg * _ade).sum() / _B
                        reg = reg + float(args.cx_gain_lam) * _lg; last["cx_lgain"] = float(_lg.detach()); last["cx_wgain"] = float(_wg.mean())
                    assert not (int(args.cx_m) > 1 and int(args.cx_mharm) > 1), "--cx_m 과 --cx_mharm 동시 사용 금지"
                    if int(args.cx_m) > 1:                                                            # (12-06 ① 수리) 칸 m개 손해 항 — 추론과 같은 칸별 순차 융합의 칸 배정(_ct["sel"])
                        _M = int(args.cx_m); _sel = _ct["sel"]; _yf = gt.float()
                        with torch.no_grad():
                            _aP = (_cxP.float() - _yf[:, None]).norm(dim=-1).mean(-1); _Hm = (_ct["c"] < _ct["a"]).float()
                        _sl = []
                        for _i in range(_M):
                            _hi = _sel[:, _i] >= 0; _at = torch.where(_hi, _cxti.gather(1, _sel[:, _i].clamp(min=0)[:, None]).squeeze(1), closest)
                            _pt = model(ped_obs, neis_obs, motion_modes, mask, _at, return_feat=True)[0].float().reshape(_B, pred_len, 2)
                            _sl.append(torch.where(_hi, (_pt - _yf).norm(dim=-1).mean(-1), _aP[:, 5 - _M + _i]))
                        _lm = (F.relu(torch.stack(_sl, 1).min(1).values - _ct["c"]) * _Hm).sum() / _B
                        reg = reg + float(args.cx_lamL) * _lm; last["cx_lmharm"] = float(_lm.detach()); last["cx_mharm_frac"] = float(_Hm.mean())
                        last["cx_slots_filled"] = float((_sel >= 0).float().sum(1).mean())
                    if int(args.cx_mharm) > 1:                                                        # (12-06) 칸 M개 융합의 손해 항: θ0 상위 5 의 최선이 밀려나는 표본에서만
                        _M = int(args.cx_mharm); assert 2 <= _M <= 4
                        with torch.no_grad():
                            _Pf, _Qf, _yf = _cxP.float(), _cxQ.float(), gt.float(); _aP = (_Pf - _yf[:, None]).norm(dim=-1).mean(-1)
                            _ke = _Pf[:, :5 - _M, -1]; _th = (_Pf[:, 5 - _M, -1, None] - _ke).norm(dim=-1).min(-1).values
                            _okm = (_Qf[:, :, -1, None] - _ke[:, None]).norm(dim=-1).min(-1).values >= _th[:, None] * (1.0 - _CXEPS); _rk = torch.cumsum(_okm.long(), 1) * _okm.long()
                            _ed = _aP[:, 5 - _M:5].min(1).values; _aM = _aP[:, :5 - _M].min(1).values; _Hm = (_ed < _aM).float()
                        _sl = []
                        for _t in range(1, _M + 1):
                            _ht = (_rk == _t).any(1); _jt = (_rk == _t).float().argmax(1); _at = torch.where(_ht, _cxti.gather(1, _jt[:, None]).squeeze(1), closest)
                            _pt = model(ped_obs, neis_obs, motion_modes, mask, _at, return_feat=True)[0].float().reshape(_B, pred_len, 2)
                            _sl.append(torch.where(_ht, (_pt - _yf).norm(dim=-1).mean(-1), _aP[:, 5 - _t]))
                        _lm = (F.relu(torch.stack(_sl, 1).min(1).values - _ed) * _Hm).sum() / _B
                        reg = reg + float(args.cx_mharm_lam) * _lm; last["cx_lmharm"] = float(_lm.detach()); last["cx_mharm_frac"] = float(_Hm.mean())
                    if CX_TCH:                                                                        # (12-06 방안 B) L_traj = Σ_j w_j SmoothL1(f_φ(x, a_j), t_j), t_j = teacher 중 정답 최근접 궤적
                        _ar = torch.arange(_B, device=pred.device); _tt, _ta = [], []
                        with torch.no_grad():
                            for _j in range(_cxti.shape[1]):
                                _cd = torch.stack([_m(ped_obs, neis_obs, motion_modes, mask, _cxti[:, _j], return_feat=True)[0].float().reshape(_B, pred_len, 2) for _m in CX_TCH], 1)   # [B,nT,T,2]
                                _ad = (_cd - gt.float()[:, None]).norm(dim=-1).mean(-1); _mi = _ad.argmin(1)
                                _tt.append(_cd[_ar, _mi]); _ta.append(_ad[_ar, _mi])
                            _ta = torch.stack(_ta, 1); _w = torch.softmax(-_ta / float(args.cx_traj_T), dim=1)                     # [B,6]
                        _lt = pred.new_zeros((), dtype=torch.float32)
                        for _j in range(_cxti.shape[1]):
                            _pj = model(ped_obs, neis_obs, motion_modes, mask, _cxti[:, _j], return_feat=True)[0].float().reshape(_B, pred_len, 2)
                            _lt = _lt + (_w[:, _j] * F.smooth_l1_loss(_pj, _tt[_j], reduction="none").mean(dim=(-1, -2))).sum() / _B
                        assert bool(torch.isfinite(_lt)) and _lt.requires_grad, "L_traj 비유한 또는 기울기 없음"
                        reg = reg + float(args.cx_traj_lam) * _lt
                        last["cx_ltraj"] = float(_lt.detach()); last["cx_tade"] = float((_w * _ta).sum(1).mean())
                elif CX_SLOT:
                    assert int(args.cx_m) == 1, "--cx_m > 1 은 --cx_reg closest 경로만 구현"
                    _B = pred.shape[0]
                    _per = F.smooth_l1_loss(pred.float(), gt.reshape(pred.shape).float(), reduction="none").mean(-1)
                    reg = (_per * _gm.float()).sum() / _B                                             # G 통로: g=1 표본의 앵커 s 궤적 → 정답
                    if str(args.cx_g0) == "base":                                                     # g=0 표본: 기존대로 closest 앵커 회귀(두 번째 순전파)
                        _p2, _, _ = model(ped_obs, neis_obs, motion_modes, mask, closest, return_feat=True)
                        _per2 = F.smooth_l1_loss(_p2.float(), gt.reshape(_p2.shape).float(), reduction="none").mean(-1)
                        reg = reg + (_per2 * (~_gm).float()).sum() / _B
                    _ade = (pred.float().reshape(_B, pred_len, 2) - gt.float()).norm(dim=-1).mean(-1)
                    _Lm = (_has & (_ct["c"] < _ct["a"])).float()
                    _lL = (F.relu(_ade - _ct["c"]) * _Lm).sum() / _B                                  # 손해 통로: c < a 인 표본에서 q_s 가 p5 보다 나쁘면 벌점
                    reg = reg + float(args.cx_lamL) * _lL
                    last["cx_g"] = float(_gm.float().mean()); last["cx_has"] = float(_has.float().mean()); last["cx_lossL"] = float(_lL.detach())
                else:
                    reg = F.smooth_l1_loss(pred, gt.reshape(pred.shape))
                cls = cls_crit(scores.reshape(scores.shape[0], -1) if CX_ON else scores.squeeze(), soft_label)   # (12-06) 배치 크기 1 이면 squeeze 가 배치 축까지 지움
                loss = reg + cls
                if CX_SLOT and str(args.cx_sel) == "star":                                        # (12-06 방안 A) L_sel = -Σ_{j∈통과} τ_j log softmax_통과(z_{a_j}); 기울기는 점수로만(후보·τ 는 no_grad)
                    _z = scores.float().reshape(scores.shape[0], -1).gather(1, _cxti)             # [B,6] 후보 j 가 쓰는 앵커의 학습 순전파 점수
                    _ok = _ct["ok"]; _zm = _z.masked_fill(~_ok, float("-inf"))
                    _lp = torch.log_softmax(_zm, dim=1).masked_fill(~_ok, 0.0)
                    if float(args.cx_sel_T) > 0:
                        _tau = torch.softmax((-_ct["aQ"] / float(args.cx_sel_T)).masked_fill(~_ok, float("-inf")), dim=1).masked_fill(~_ok, 0.0)
                    else:
                        _tau = F.one_hot(_ct["sstar"], _z.shape[1]).float()
                    _tau = torch.nan_to_num(_tau, nan=0.0) * _has[:, None].float()
                    _lsel = -(_tau * torch.nan_to_num(_lp, nan=0.0, neginf=0.0)).sum(1).sum() / scores.shape[0]
                    assert bool(torch.isfinite(_lsel)), "L_sel 비유한"
                    loss = loss + float(args.cx_sel_lam) * _lsel
                    last["cx_lsel"] = float(_lsel.detach()); last["cx_hit"] = float(_ct["hit"].float().sum() / _has.float().sum().clamp(min=1))
                if rhp_head is not None and not int(args.rhp_freeze):                    # RHP goal 손실(원 학습과 같은 식)
                    with torch.autocast("cuda", enabled=False):
                        _ro = _rhp_last["ro"]
                        _lg = rhp_head.coarse_loss(_ro["goal"].float(), neis.float(), obs_len, _ro["nei_valid"])
                    loss = loss + float(args.rhp_goal_weight) * _lg; last["rhp_goal"] = float(_lg)
                if aux_nf is not None:                                   # (RHP ③) 이웃 종점 보조 손실
                    from predictor.percycle.maneuver_risk_adapter import tutr_h_parts as _thp
                    _, _, _nmk = _thp(neis_obs, mask)
                    if _nmk.shape[1] > 0 and bool(_nmk.any()):
                        with torch.autocast("cuda", enabled=False):
                            _nb = neis[:, 1:].float(); _Bn, _Nn = _nb.shape[:2]
                            _ne = model.nei_embedding(_nb[:, :, :obs_len].reshape(_Bn, _Nn, -1).to(next(model.parameters()).dtype)).float()
                            _pn = aux_nf(_ne)                                                                     # [B,N,2·Te]
                            _idx = torch.tensor(_NF_IDX, device=device) + obs_len
                            _tg = ((_nb[:, :, _idx] - _nb[:, :, obs_len - 1:obs_len]) / _NF_SCALE).reshape(_Bn, _Nn, -1)
                            _ok = _nmk & (_nb.abs().amax((-1, -2)) < 1e3)
                            _lnf = (F.smooth_l1_loss(_pn, _tg, reduction="none").mean(-1) * _ok.float()).sum() / _ok.float().sum().clamp(min=1)
                        loss = loss + float(args.aux_nfut_lam) * _lnf
                        last["aux_nfut"] = float(_lnf)
                if rv2 is not None:
                    _cer, _ldir, _lg = rv2_losses(model, rv2, _rv2c, neis, mask, closest, gt=gt, **({"neis_R": _R[0]} if _R is not None else {}))
                    loss = loss + _cer + (args.rv2_lam_dir * _ldir if _ldir is not None else 0.0)
                    loss = loss + 0.0 * sum(q.sum() for q in rv2.parameters())
                    for _k, _v in _lg.items():
                        last[_k] = last[_k] * 0.9 + 0.1 * _v if _k in last else _v
                if kd is not None:                                                              # (2026-10-07 KD) L_list = τ²·KL(p^T‖p^S) on student top-M
                    with torch.autocast("cuda", enabled=False):
                        _lkd = kd.loss(scores, _rv2c, ped_obs, neis_obs, mask, closest, _R, rv2)
                    if float(args.kd_lam) > 0: loss = loss + float(args.kd_lam) * _lkd
                    for _k, _v in kd.last.items():
                        last[_k] = last[_k] * 0.9 + 0.1 * _v if _k in last else _v
                # ── (나) 보조 CP 손실: 타깃 = ego GT 미래 vs 이웃 GT 미래 CP(R 사전학습 target 과 동일), 구간 CE ──
                if aux_head is not None:
                    from predictor.percycle.maneuver_risk_npc import cp_field_npc
                    from predictor.percycle.maneuver_risk_adapter import tutr_h_parts
                    _, _, _anmk = tutr_h_parts(neis_obs, mask)                                     # [B,N-1]
                    if _anmk.shape[1] > 0 and bool(_anmk.any()):
                        with torch.no_grad():
                            _atg = cp_field_npc(gt.float().reshape(gt.shape[0], pred_len, 2),
                                                neis[:, 1:, obs_len:obs_len + pred_len, :2].float(), _anmk,
                                                obs_len, pred_len)                                    # [B,N-1,P]
                            _alab = torch.bucketize(_atg, aux_edges).clamp(max=aux_edges.numel())
                        _ane = model.nei_embedding(neis_obs.reshape(neis_obs.shape[0], neis_obs.shape[1], -1)).float()  # [B,N,E]
                        _ain = torch.cat([_ane[:, :1].expand(-1, _ane.shape[1] - 1, -1), _ane[:, 1:]], -1)        # [B,N-1,2E]
                        _alg = aux_head(_ain).reshape(_ain.shape[0], _ain.shape[1], pred_len, -1)                  # [B,N-1,P,nb]
                        _ace = F.cross_entropy(_alg.reshape(-1, _alg.shape[-1]), _alab.reshape(-1), reduction="none").reshape(_atg.shape)
                        _aw = _anmk[:, :, None].expand_as(_ace).to(_ace.dtype)
                        _laux = (_ace * _aw).sum() / _aw.sum().clamp(min=1.0)
                        if aux_lam == 0.0:
                            from predictor.percycle.maneuver_set_loss import adaptive_lambda_params as _alp
                            aux_lam = _alp(reg + cls, _laux, [q for q in model.parameters() if q.requires_grad],
                                           args.aux_cp_target, lam_max=float(args.aux_cp_lam_max))
                            print(f"[tutr_trainer] aux_cp λ 동결 = {aux_lam:.4f} (ep{ep}, 목표 기울기비 {args.aux_cp_target})", flush=True)
                        loss = loss + aux_lam * _laux
                        last["aux"] = float(_laux); last["aux_lam"] = float(aux_lam); last["aux_n"] = float(_aw.sum())
                # ── L_dir: GT/후보 대비 방향 손실 (2026-09-23) ────────────────────────────
                #   기울기 고립: feat.detach() 를 변조에 넣고, cls_head 가중치를 detach 한 F.linear 로
                #   점수를 내면 기울기는 변조 모듈(_mp)로만 흐른다. R 은 mrisk_grid 안에서 이미 no_grad.
                if args.mrisk_dir and mod_live and _auxd is not None and "feat" in _auxd:
                    from predictor.percycle.maneuver_risk import dir_margin_loss
                    from predictor.percycle.maneuver_set_loss import adaptive_lambda_params
                    _f0 = _auxd["feat"].detach()
                    _pf1 = mrisk_mod(_f0, _rg.to(torch.float32), gate=_gt,
                                     **({"past": _auxd["past"].detach()} if _auxd.get("past") is not None else {}))
                    _W, _b = model.cls_head.weight.detach(), model.cls_head.bias.detach()
                    _s1 = F.linear(_pf1.float(), _W.float(), _b.float()).squeeze(-1)
                    with torch.no_grad():
                        _s0 = F.linear(_f0.float(), _W.float(), _b.float()).squeeze(-1)
                        _cp200 = _field_raw(neis, mask)                                     # [B,200,P]
                        _cpg = _field_of(neis, mask, gt.float().reshape(gt.shape[0], 1, pred_len, 2))[:, 0]
                        _v = torch.relu(_cp200 - _cpg[:, None]).mean(-1)                    # [B,200]
                    _ldir, _sd = dir_margin_loss(_s1, _s0, _v, closest.long(),
                                                 alpha=(_gt if (args.mrisk_dir_alpha and _gt is not None) else None),
                                                 c=args.mrisk_dir_c, pool=args.mrisk_dir_pool)
                    if float(_ldir) > 0:
                        if dir_lam == 0.0:                      # 1 회 측정 후 동결(SPW·rec 규약)
                            dir_lam = adaptive_lambda_params(reg + cls, _ldir, _mp, args.mrisk_dir_target,
                                                             lam_max=float(args.mrisk_dir_lam_max))
                            print(f"[tutr_trainer] L_dir λ 동결 = {dir_lam:.4f} (ep{ep}, 목표 기울기비 {args.mrisk_dir_target})", flush=True)
                        loss = loss + dir_lam * _ldir
                    last["dir"] = float(_ldir); last["dir_lam"] = float(dir_lam)
                    last["dir_rate"] = _sd["rate"]; last["dir_nvb"] = _sd["n_vb"]; last["dir_mag"] = _sd["mag"]
                # ── (2026-09-28 E3) attention 대조 손실 ─────────────────────────────────────────────
                if args.attnc and mod_live and _auxd is not None and "feat" in _auxd and _attn_main is not None:
                    from predictor.percycle.maneuver_risk_npc import _gems_t as _gt3
                    _B = _rg.shape[0]; _M, _N = _rg.shape[1], _rg.shape[2]
                    if _N > 0:
                        if args.attnc_grad == "mod":
                            _pd = _auxd.get("past"); _pd = _pd.detach() if _pd is not None else None
                            mrisk_mod(_auxd["feat"].detach(), _rg_in.to(torch.float32), gate=_gt, **({"past": _pd} if _pd is not None else {}))
                            _A = mrisk_mod._attn
                        else:
                            _A = _attn_main
                        _A = _A.float().reshape(_B, -1, _M, _N)                                        # [B,K,7,N]
                        if _perm is not None:
                            # 섞인 자리 j 의 attention → 원래 갈래 _perm[b,j] 로 되돌린다(GT 는 다시 마지막 = 아래 손실 식 그대로)
                            _A = torch.zeros_like(_A).scatter(2, _perm[:, None, :, None].expand_as(_A), _A)
                        _L = torch.log(_A.clamp(min=1e-8))
                        with torch.no_grad():
                            _rv = _gt3(_rg[..., :3].float(), 3.0)[..., 0]                               # [B,7,N] mean 채널 gems
                            _rv = (_rv - mrisk_mod.ch_mu[0]) / mrisk_mod.ch_sd[0].clamp(min=1e-6)
                            _dl = (_rv[:, :-1] - _rv[:, -1:]).abs()                                     # [B,6,N] |가짜 − 진짜|
                            _vn = _rg[:, 0, :, 0, 3] > 0.5                                              # [B,N]
                            _pm = (_dl > 1e-6) & _vn[:, None]                                           # [B,6,N] 유효 쌍
                            _mg = _dl.clamp(max=1.0)
                            _s0 = model.cls_head(_auxd["feat"].detach()).squeeze(-1).float()            # [B,K]
                            _pool = _s0.topk(min(int(args.attnc_pool), _s0.shape[1]), dim=-1).indices   # [B,P]
                            _neg = _pool != closest.long()[:, None]                                     # [B,P]
                        _bi = torch.arange(_B, device=device)
                        _Lp = _L[_bi, closest.long()]                                                   # [B,7,N] 정답 후보
                        _Ln = _L[_bi[:, None], _pool]                                                   # [B,P,7,N] 오답 풀
                        _pmf = _pm.float()
                        if args.attnc_form == "hinge":
                            _tp = torch.relu(_mg - (_Lp[:, -1:] - _Lp[:, :-1])) * _pmf                  # 진짜 > 가짜
                            _tn = torch.relu(_mg[:, None] - (_Ln[:, :, :-1] - _Ln[:, :, -1:])) * _pmf[:, None] * _neg[:, :, None, None].float()
                            _lp = _tp.sum() / _pmf.sum().clamp(min=1.0)
                            _ln = _tn.sum() / (_pmf[:, None] * _neg[:, :, None, None].float()).sum().clamp(min=1.0)
                        else:
                            _mask = torch.cat([_pm, _pm.any(1, keepdim=True)], 1)                      # [B,7,N] (GT 는 가짜가 하나라도 있을 때만)
                            _ok = _pm.any(1)                                                            # [B,N]
                            _lgp = _Lp.masked_fill(~_mask, -1e4).log_softmax(1)                         # 갈래 축 softmax
                            _lp = -(_lgp[:, -1] * _ok.float()).sum() / _ok.float().sum().clamp(min=1.0)
                            _lgn = _Ln.masked_fill(~_mask[:, None], -1e4).log_softmax(2)                # [B,P,7,N]
                            _pf = (1.0 - _lgn[:, :, -1].exp()).clamp(min=1e-6).log()                    # log P(가짜 집합)
                            _wn = _ok[:, None].float() * _neg[:, :, None].float()
                            _ln = -(_pf * _wn).sum() / _wn.sum().clamp(min=1.0)
                        _lac = _lp + _ln
                        if float(_lac) > 0:
                            if attnc_lam == 0.0 and float(args.attnc_lam) > 0:
                                attnc_lam = float(args.attnc_lam)
                                print(f"[tutr_trainer] attnc λ 고정 = {attnc_lam:.4f} (하이퍼파라미터, form {args.attnc_form}, grad {args.attnc_grad})", flush=True)
                            if attnc_lam == 0.0:
                                from predictor.percycle.maneuver_set_loss import adaptive_lambda_params as _alp3
                                _prm = (_mp if args.attnc_grad == "mod" else _mp + [q for q in model.parameters() if q.requires_grad])
                                attnc_lam = _alp3(reg + cls, _lac, _prm, args.attnc_target, lam_max=float(args.mrisk_dir_lam_max))
                                print(f"[tutr_trainer] attnc λ 동결 = {attnc_lam:.4f} (ep{ep}, form {args.attnc_form}, grad {args.attnc_grad}, 목표 기울기비 {args.attnc_target})", flush=True)
                            loss = loss + attnc_lam * _lac
                        last["attnc_p"] = float(_lp); last["attnc_n"] = float(_ln); last["attnc_lam"] = float(attnc_lam)
                        with torch.no_grad():
                            _sh = _A[_bi, closest.long(), -1].sum(-1) / _A[_bi, closest.long()].sum((-1, -2)).clamp(min=1e-12)
                            last["attnc_gtshare_cl"] = float(_sh[_vn.any(1)].mean())
                # ── 재구성 보조손실 (2026-09-22 사용자 결정, 균등 가중) ─────────────────
                #   L_rec = mean( D(hor) − r̃ )² ,  r̃ = norm_in 표준화된 r_grid (detach)
                #   근거: hor → r_grid 선형 복원 R² 가 LIS 0.617 / inD 0.523 로 64차원 병목
                #   상한(0.996~1.000) 대비 52~62% 에 그쳤다(probe_decode, 표본 153,600).
                if _recd:
                    _h, _rn = _recd["hor"], _recd["rn"].detach()
                    _Bq, _Kq, _Pq, _Cq = _rn.shape
                    _rp = mrisk_mod.rec_head(_h).reshape(_Bq, _Kq, _Pq, _Cq)
                    l_rec = F.mse_loss(_rp, _rn)
                    if not (rec_lam > 0):          # 1 회만 측정하고 동결(c1c 규약)
                        _gm = torch.autograd.grad(reg + cls, _mp, retain_graph=True, allow_unused=True)
                        _ga = torch.autograd.grad(l_rec, _mp, retain_graph=True, allow_unused=True)
                        _f2 = lambda gs: torch.cat([g.flatten() for g in gs if g is not None])
                        rec_lam = adaptive_lambda(_f2(_gm), _f2(_ga), args.mrisk_mod_rec_target)
                        print(f"[tutr_trainer] 재구성 λ 동결 = {rec_lam:.6f} (ep{ep})", flush=True)
                    loss = loss + rec_lam * l_rec
                    last["rec"] = float(l_rec.item()); last["rec_lam"] = float(rec_lam)
                if c1_on and ep >= args.c1_warmup:
                    tail_mask = scope.mask_from_weights(resampler.weights[idx.cpu()].float()).to(device)
                    if int(tail_mask.sum()) > 0:
                        gi = idx.to(device)
                        if args.c1_target == "score_top1":
                            # ★실제 배포되는 예측(score 1위 모드의 디코드)에 손실을 건다.
                            #   teacher-forced closest 는 추론에 쓰이지 않으므로 minADE 와 상관이 거의 없다
                            #   (실측 0.027/0.012 vs score_top1 0.190/0.422).
                            #   tail 부분집합만 재디코드 → 추가 비용 ≈ |tail|/B.
                            sel = tail_mask.nonzero(as_tuple=True)[0]
                            top1 = scores.detach().argmax(dim=-1)[sel]
                            p1, _, _ = model(ped_obs[sel], neis_obs[sel], motion_modes, mask[sel],
                                             top1, return_feat=True)
                            c1_traj = p1.reshape(len(sel), pred_len, 2)
                            c1_lab = pc_gt[gi][sel]
                            c1_m = torch.ones(len(sel), dtype=torch.bool, device=device)
                        else:
                            c1_traj = pred.reshape(pred.shape[0], pred_len, 2)
                            c1_lab, c1_m = pc_gt[gi], tail_mask
                        c1, n_used = (c1_margin_v6(c1_traj, c1_lab, pc, c1_m, fac_w) if v6
                                      else c1_margin(c1_traj, c1_lab, pc, c1_m))
                        if n_used > 0:
                            if adaptive and (gstep % args.c1_lambda_every == 0) and not (
                                    args.c1_lambda_freeze and lam_eff != 0.0):
                                # λ_eff 재측정: 회귀·C1 각각의 파라미터 gradient 노름 비 (detach 된 스칼라)
                                g_reg = torch.autograd.grad(reg, params, retain_graph=True, allow_unused=True)
                                g_c1 = torch.autograd.grad(c1, params, retain_graph=True, allow_unused=True)
                                fl = lambda gs: torch.cat([g.flatten() for g in gs if g is not None])
                                new = adaptive_lambda(fl(g_reg), fl(g_c1), args.c1_lambda_target)
                                lam_eff = new if lam_eff == 0.0 else (args.c1_lambda_ema * lam_eff
                                                                      + (1 - args.c1_lambda_ema) * new)
                                if args.c1_lambda_freeze:
                                    print(f"[tutr_trainer] λ 동결 = {lam_eff:.5f} "
                                          f"(target={args.c1_lambda_target}, ep{ep} step{gstep})", flush=True)
                            loss = loss + lam_eff * c1
                            last["c1"] = float(c1.item()); last["n_tail"] += n_used
                            last["lam"] = float(lam_eff)
                    gstep += 1
                if c1c_on:
                    m = c1c_scope.mask_from_weights(resampler.weights[idx.cpu()].float()).to(device) \
                        if resampler is not None else torch.ones(len(gt), dtype=torch.bool, device=device)
                    gcl = c1c_gt(gt[:, :, :2].float(), c1c_ck, c1c_remap).to(device)
                    lc, nc = c1_score_loss(scores, gcl, c1c_mode, c1c_K, m)
                    if nc > 0:
                        if args.c1c_lambda_target is not None and not (args.c1c_lambda_freeze and c1c_lam > 0):
                            g_r = torch.autograd.grad(reg, params, retain_graph=True, allow_unused=True)
                            g_c = torch.autograd.grad(lc, params, retain_graph=True, allow_unused=True)
                            fl2 = lambda gs: torch.cat([g.flatten() for g in gs if g is not None])
                            c1c_lam = adaptive_lambda(fl2(g_r), fl2(g_c), args.c1c_lambda_target)
                            if args.c1c_lambda_freeze:
                                print(f"[tutr_trainer] C1_c λ 동결 = {c1c_lam:.6f} (ep{ep})", flush=True)
                        loss = loss + c1c_lam * lc
                        last["c1c"] = float(lc.item()); last["c1c_lam"] = float(c1c_lam); last["n_c1c"] = nc
                if c1s_on:
                    ms = c1s_scope.mask_from_weights(resampler.weights[idx.cpu()].float()).to(device) \
                        if resampler is not None else torch.ones(len(gt), dtype=torch.bool, device=device)
                    ss = ms.nonzero(as_tuple=True)[0]
                    if len(ss) > 0:
                        tK = scores.detach()[ss].topk(c1s_K, dim=-1).indices        # [n,K]
                        with torch.no_grad():   # 후보는 타깃 계산용 — gradient 를 궤적으로 보내지 않는다
                            cand = torch.stack([
                                model(ped_obs[ss], neis_obs[ss], motion_modes, mask[ss], tK[:, j],
                                      return_feat=True)[0].reshape(len(ss), pred_len, 2)
                                for j in range(c1s_K)], dim=1)
                        ls, ns = c1_safe_loss(scores[ss].gather(1, tK), cand, gt[ss, :, :2].float(),
                                              args.c1s_dt, None, args.c1s_tau, args.c1s_agg)
                        if ns > 0:
                            if args.c1s_lambda_target is not None and not (args.c1s_lambda_freeze and c1s_lam > 0):
                                g_r = torch.autograd.grad(reg, params, retain_graph=True, allow_unused=True)
                                g_s = torch.autograd.grad(ls, params, retain_graph=True, allow_unused=True)
                                fl3 = lambda gs: torch.cat([g.flatten() for g in gs if g is not None])
                                c1s_lam = adaptive_lambda(fl3(g_r), fl3(g_s), args.c1s_lambda_target)
                                if args.c1s_lambda_freeze:
                                    print(f"[tutr_trainer] C1_s λ 동결 = {c1s_lam:.6f} (ep{ep})", flush=True)
                            loss = loss + c1s_lam * ls
                            last["c1s"] = float(ls.item()); last["c1s_lam"] = float(c1s_lam); last["n_c1s"] = ns
                if cpcl_on:      # 최유민: reg + cls + λ·L(z, CP). 전 표본, warmup·스케줄 없음(원본과 동일)
                    # ★fp32 로 올려 계산한다 — 원본은 fp32 이고, bf16(가수 8비트)에서 exp/log 를
                    #   타면 손실에 ~1e-2 상대오차가 섞인다(감사 2026-09-14 [낮음]).
                    with torch.autocast("cuda", enabled=False):
                        if str(args.cpcl_mode) == "cp":
                            lcp = difficulty_contrastive_loss(
                                z_bn.float(), cp_vec[idx.to(device)], tau=args.cpcl_tau,
                                pos_delta=args.cpcl_pos_delta, neg_delta=args.cpcl_neg_delta)
                        else:
                            from predictor.percycle.c1_cp_maneuver import cp_maneuver_loss
                            lcp, _st = cp_maneuver_loss(z_bn.float(), cp_vec[idx.to(device)], c_vec[idx.to(device)], c2vc["K"],
                                                        args.cpcl_mode, tau=args.cpcl_tau, theta=args.cpcl_pos_delta,
                                                        anchor_gamma=args.cpcl_anchor_gamma, lambda_m=args.cpcl_lambda_m)
                            for _k in ("pos_per_anchor", "neg_per_anchor", "valid_rate", "neg_valid_rate", "ignored_pair_rate"):
                                if _k in _st:
                                    last["cpcl_" + _k] = float(_st[_k])
                    loss = loss + args.cpcl_lambda * lcp
                    cp_sum += float(lcp.item()); cp_n += 1
            if c2m_on:
                # 예측 궤적(GT 최근접 모드의 회귀 출력, reg 와 같은 텐서)에 기동 멤버십 힌지. tail 표본·동적만
                c2m_mask = c2m_scope.mask_from_weights(resampler.weights[idx.cpu()].float()).to(device)
                jm, _cs = c2m_loss(pred.float().reshape(pred.shape[0], pred_len, 2), c2m_lab[idx.long()].to(device),
                                   c2m_vc, c2m_margin, c2m_mask, grad_reweight=bool(args.c2m_grad_reweight))
                if _cs["n_used"] > 0:
                    if c2m_step % args.c2m_lambda_every == 0:
                        _new = grad_balanced_lambda(reg.float(), jm, pred, args.c2m_rho)
                        c2m_lam = _new if c2m_lam == 0.0 else args.c2m_lambda_ema * c2m_lam + (1 - args.c2m_lambda_ema) * _new
                    loss = loss + c2m_lam * jm
                    c2m_acc["loss"] += float(jm.item()); c2m_acc["ret"] += _cs["retention"] * _cs["n_used"]
                    c2m_acc["n"] += _cs["n_used"]; c2m_acc["b"] += 1
                c2m_step += 1
            if mrisk_on and args.mrisk_mechanism == "kl" and ep >= args.mrisk_warmup:
                # 기전3: L = KL(q ‖ softmax(scores)),  q = softmax(−r/tau).  score 헤드만 학습
                #   pool 을 넓혀 재디코드한다 — C1_s 는 pool 6 에 갇혀 있었고, 재정렬 여지는 풀이 클수록 크다
                from predictor.percycle.maneuver_risk import avoid_kl_loss
                from predictor.percycle.maneuver_risk_adapter import tutr_parts as _tp
                _kp = min(args.mrisk_kl_pool, motion_modes.shape[0])
                with torch.no_grad():
                    _e2, _n2, _nm2, _ = _tp(ped, neis, mask, obs_len)
                    _r2, _ = mrisk_R(mrisk_phi, _e2, _n2, _nm2)
                # scores 는 학습 경로에서 이미 나왔다 — model_feat.py:89 가 test 분기(:122) 이전이라
                # 두 경로의 scores 는 **같은 텐서**다. test=True 재호출은 불필요하다(spatial_interaction 낭비).
                if args.mrisk_kl_detach:
                    # 기울기를 cls_head 로만 보낸다 — 인코더에서 cls 와 다투는 것을 막는다.
                    #   실측(2026-09-19 층별 cos): cls_head +0.44 / mode_encoder −0.23 / embedding −0.33
                    #   C1_s 가 "후보를 detach 해 gradient 를 score 로만 보낸다"고 한 것과 같은 처방
                    _pe = _mrisk_ped_feat(model, ped_obs, motion_modes)
                    _sk = model.cls_head(_pe).squeeze(-1).float()
                else:
                    _sk = scores.float()
                _topi = _sk.detach().topk(_kp, dim=-1).indices
                with torch.autocast("cuda", enabled=False):
                    _lkl, _nkl = avoid_kl_loss(_sk.gather(1, _topi), _r2.gather(1, _topi), args.mrisk_kl_tau)
                if _nkl > 0 and float(_lkl) > 0:
                    if gstep % 50 == 0:
                        from predictor.percycle.maneuver_set_loss import adaptive_lambda_params as _alp
                        mrisk_lam = _alp(reg + cls, _lkl, params, args.mrisk_kl_lambda_target)
                    loss = loss + mrisk_lam * _lkl
                    last["mrisk_kl"] = float(_lkl); last["mrisk_kl_lam"] = float(mrisk_lam); last["mrisk_kl_n"] = _nkl
            if msl_on:
                # tail·동적 표본만 pool 모드 전부 디코드(test 경로, grad 유지) → 후보 집합 + 점수(topk 순서 = 디코드 순서)
                _lab_b = msl_lab[idx.long()].to(device)
                _sel = (msl_scope.mask_from_weights(resampler.weights[idx.cpu()].float()).to(device) & (_lab_b != msl_vc["K"])).nonzero(as_tuple=True)[0]
                if len(_sel) > 0:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        _pa, _sa = model(ped_obs[_sel], neis_obs[_sel], motion_modes, mask[_sel], None, test=True, num_k=msl_pool)
                    _trajs = _pa.float().reshape(len(_sel), msl_pool, pred_len, 2)
                    _scores = _sa.float().topk(msl_pool, dim=-1).values
                    with torch.autocast("cuda", enabled=False):
                        _lc, _lr, _st = maneuver_set_loss(_trajs, _scores, _lab_b[_sel], msl_vc, msl_margin, None,
                                                          tau_g=args.msl_tau_g, tau_s=args.msl_tau_s,
                                                          use_cov=bool(args.msl_cov), use_rank=bool(args.msl_rank))
                    _aux = _lc + _lr
                    if _st["n_used"] > 0 and float(_aux) > 0:
                        if msl_step % args.msl_lambda_every == 0:
                            _new = adaptive_lambda_params(reg + cls, _aux, params, args.msl_lambda_target)
                            msl_lam = _new if msl_lam == 0.0 else args.msl_lambda_ema * msl_lam + (1 - args.msl_lambda_ema) * _new
                        loss = loss + msl_lam * _aux
                        msl_acc["cov"] += float(_lc); msl_acc["rank"] += float(_lr); msl_acc["cov_rate"] += _st["cov_rate"] * _st["n_used"]
                        msl_acc["top1"] += (_st["top1_rate"] if _st["top1_rate"] == _st["top1_rate"] else 0.0) * _st["n_used"]
                        msl_acc["n"] += _st["n_used"]; msl_acc["b"] += 1
                    msl_step += 1
            if hinge_on and ep >= args.mrisk_hinge_warmup:
                # 기전4 — cp2d 는 erf/logsumexp 라 bf16 에서 정밀도가 깨진다(cpcl 과 같은 처방)
                from predictor.percycle.maneuver_risk import hinge_risk_loss
                from predictor.percycle.cp_risk import cp2d
                from predictor.percycle.c2_membership_loss import grad_balanced_lambda   # c2m off 여도 필요
                with torch.autocast("cuda", enabled=False):
                    _yp = pred.float().reshape(pred.shape[0], pred_len, 2)
                    _cp = cp2d(_yp, neis.float(), obs_len=obs_len, pred_len=pred_len, feat="prof")
                    with torch.no_grad():
                        _cg = cp2d(gt.float(), neis.float(), obs_len=obs_len, pred_len=pred_len, feat="prof")
                    _lh, _sh = hinge_risk_loss(_cp, _cg)
                    if _sh["n"] > 0 and float(_lh) > 0:
                        if hinge_step % args.mrisk_hinge_every == 0:
                            _raw = grad_balanced_lambda(reg.float(), _lh, pred, args.mrisk_hinge_rho)
                            last["hinge_lam_raw"] = float(_raw)      # 상한 전 값 — 상한이 묶고 있는지 본다
                            _new = min(float(args.mrisk_hinge_lam_max), _raw)
                            hinge_lam = _new if hinge_lam == 0.0 else args.mrisk_hinge_ema * hinge_lam + (1 - args.mrisk_hinge_ema) * _new
                        loss = loss + hinge_lam * _lh
                        last["hinge"] = float(_lh); last["hinge_lam"] = float(hinge_lam)
                        last["hinge_rate"] = _sh["rate"]; last["hinge_mag"] = _sh["mag"]
                hinge_step += 1
            if rank_on and ep >= args.mrisk_rank_warmup:
                # 기전5 — pool 을 test 경로로 디코딩(grad 유지). msl 과 같은 패턴
                from predictor.percycle.maneuver_risk import hinge_rank_loss
                from predictor.percycle.cp_risk import cp2d, o_risk2d
                from predictor.percycle.maneuver_set_loss import adaptive_lambda_params   # msl off 여도 필요
                _J = min(args.mrisk_rank_pool, motion_modes.shape[0])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _pa, _sa = model(ped_obs, neis_obs, motion_modes, mask, None, test=True, num_k=_J)
                _B = ped_obs.shape[0]
                with torch.autocast("cuda", enabled=False):
                    _tj = _pa.float().reshape(_B, _J, pred_len, 2)
                    _sp = _sa.float().topk(_J, dim=-1).values                   # 디코드 순서와 같다
                    _sg = _sa.float().gather(1, closest.long()[:, None]).squeeze(1)
                    _nbJ = neis.float()[:, None].expand(-1, _J, -1, -1, -1).reshape(_B * _J, *neis.shape[1:])
                    if args.mrisk_rank_src in ("orisk", "both"):
                        # RHP 객관적 위험 — 최소거리·도달시간. **이웃 미래가 필요 없다**(등속 가정 내장).
                        #   실측(2026-09-19, 이동 표본): GT 기동 분위 0.2078(cp2d 0.3374),
                        #   argmin 도로이탈 0.4452(cp2d 0.6406), 이웃출처 견고성 0.9094(cp2d 0.8204).
                        #   cp2d 와의 순위 상관 +0.3615 — 상보적이라 'both' 는 합으로 쓴다
                        _cpJ = o_risk2d(_tj.reshape(_B * _J, pred_len, 2), _nbJ, obs_len=obs_len,
                                        pred_len=pred_len, nb_mode="cv", feat="prof").reshape(_B, _J, pred_len)
                        with torch.no_grad():
                            _cgJ = o_risk2d(gt.float(), neis.float(), obs_len=obs_len, pred_len=pred_len,
                                            nb_mode="cv", feat="prof")
                        if args.mrisk_rank_src == "both":
                            _c2 = cp2d(_tj.reshape(_B * _J, pred_len, 2), _nbJ, obs_len=obs_len,
                                       pred_len=pred_len, feat="prof").reshape(_B, _J, pred_len)
                            with torch.no_grad():
                                _g2 = cp2d(gt.float(), neis.float(), obs_len=obs_len, pred_len=pred_len, feat="prof")
                            # 두 위험은 척도가 다르다(실측 표본내 sd 비 1.71배, sum 이식 후 더 커짐).
                            # 정규화 없이 더하면 큰 쪽이 지배한다 → 후보축 표준편차로 각각 나눈 뒤 합한다.
                            _s1 = _cpJ.std(dim=1, keepdim=True).clamp(min=1e-6)
                            _s2 = _c2.std(dim=1, keepdim=True).clamp(min=1e-6)
                            _cpJ, _cgJ = _cpJ / _s1 + _c2 / _s2, _cgJ / _s1.mean(1) + _g2 / _s2.mean(1)
                    elif args.mrisk_rank_src == "cv":
                        # RHP 구조 — 이웃 GT 미래 대신 **등속 외삽 예측**을 넣고 같은 기하를 돌린다.
                        #   실측(2026-09-19): 디코딩 후보 순위 일치 cp2d(GT이웃) 대비 +0.8463
                        #   (블랙박스 R 은 +0.1047). 부재 프레임은 센티넬로 보존한다
                        from predictor.percycle.maneuver_risk import NeighborForecast, nb_swap_future
                        _nfut = NeighborForecast.const_vel(neis[:, 1:, :obs_len].float(), pred_len)
                        _nh = nb_swap_future(neis.float(), _nfut, obs_len, pred_len)
                        _nbh = _nh[:, None].expand(-1, _J, -1, -1, -1).reshape(_B * _J, *_nh.shape[1:])
                        _cpJ = cp2d(_tj.reshape(_B * _J, pred_len, 2), _nbh, obs_len=obs_len,
                                    pred_len=pred_len, feat="prof").reshape(_B, _J, pred_len)
                        with torch.no_grad():
                            _cgJ = cp2d(gt.float(), _nh, obs_len=obs_len, pred_len=pred_len, feat="prof")
                    elif args.mrisk_rank_src == "field":
                        # cp_field — 이웃 미래 **하나**가 아니라 백본이 낸 **가설 분포**를 적분한다.
                        #   P_coll(t) = 1 − Π_{i,m} (1 − w_im · cp_im(t))   (독립 가정, 곱 결합)
                        #   cp2d 의 이웃축 logsumexp(β_nb) 는 '가장 위험한 이웃 고르기'라 가중을
                        #   넣을 자리가 없고 [0,1] 도 벗어난다(실측 이웃 4대 cp=0.95 → 1.089).
                        #   실측(val): 출력이 [0,1] 안에 머물고, 정지 이웃(64~80%)은 w=1 단일 가설.
                        from predictor.percycle.cp_risk import cp_field
                        from predictor.percycle.maneuver_risk_adapter import tutr_nb_hyp
                        _hf, _hw, _hv = tutr_nb_hyp(model, neis.float(), mask, motion_modes, obs_len,
                                                    pred_len, args.mrisk_stop_path,
                                                    n_hyp=args.mrisk_n_hyp, w_mode=args.mrisk_hyp_w)
                        _cpJ = torch.stack([cp_field(_tj[:, j], _hf, _hw, _hv, obs_len=obs_len,
                                                     pred_len=pred_len) for j in range(_J)], 1)
                        with torch.no_grad():
                            _cgJ = cp_field(gt.float(), _hf, _hw, _hv, obs_len=obs_len, pred_len=pred_len)
                    elif args.mrisk_rank_src == "fieldR":
                        # 학습된 R(FieldRisk)로 후보 위험을 낸다 — R 이 **손실 항**에 들어가는 경로.
                        #   그 외 경로에서 R 은 변조의 입력 격자로만 쓰이고, 거기서는 예측 손실이
                        #   "minADE 를 낮춰라"뿐이라 위험을 낮추라는 신호가 없다(실측: 변조 ON/OFF
                        #   MR_CP 6.98% vs 6.97%, mod_g 1.0218 로 항등 근처).
                        # ★ no_grad — `mrisk_grid`(117줄) 와 같은 규약. 예측 손실이 R 로 흐르면 R 이
                        #   cp_field 근사기이기를 그만두고 임의의 특징 추출기가 된다. 따라서 v_j 는
                        #   **상수 가중**이고 기울기는 g=[s_j−s_GT+margin]₊ 경로로만 흐른다
                        #   (= "위험한 후보의 점수를 낮춰라"). cv/field 분기는 v 로도 기울기가 흐르므로
                        #   이 점이 다르다.
                        # ★ 한계(미해결) — R 의 학습 질의는 고정 200 모드인데 여기 질의는 **디코드 궤적**
                        #   이라 분포가 어긋난다. 실측으로 격자(분포 밖)에서 R 은 6 초에 등속 외삽 자리에
                        #   위험을 2.25 배 더 걸었다.
                        from predictor.percycle.maneuver_risk_adapter import tutr_parts as _tpFR
                        _, _, _nmFR, _ = _tpFR(ped, neis, mask, obs_len)
                        _eoF = neis[:, 0, :obs_len].float()
                        _noF = neis[:, 1:, :obs_len].float()
                        with torch.no_grad():
                            _cpJ = mrisk_field(_tj.detach(), _eoF, _noF, _nmFR)[1]["mean"]       # [B,J,P]
                            _cgJ = mrisk_field(gt.float()[:, None], _eoF, _noF, _nmFR)[1]["mean"][:, 0]
                    elif args.mrisk_rank_src == "R":
                        # 학습된 장으로 위험을 낸다 — cp2d 와 달리 **이웃 GT 미래를 안 쓴다**(history 만)
                        from predictor.percycle.maneuver_risk_adapter import phi_of, tutr_parts as _tpR
                        _eR, _nR, _nmR, _ = _tpR(ped, neis, mask, obs_len)
                        _phJ = phi_of(_tj.reshape(_B * _J, pred_len, 2)).reshape(_B, _J, 3)
                        _cpJ = mrisk_R(_phJ, _eR, _nR, _nmR)[0][..., None]          # [B,J,1]
                        _cgJ = mrisk_R(phi_of(gt.float())[:, None, :], _eR, _nR, _nmR)[0]   # [B,1]
                    else:
                        _cpJ = cp2d(_tj.reshape(_B * _J, pred_len, 2), _nbJ, obs_len=obs_len,
                                    pred_len=pred_len, feat="prof").reshape(_B, _J, pred_len)
                        with torch.no_grad():
                            _cgJ = cp2d(gt.float(), neis.float(), obs_len=obs_len, pred_len=pred_len, feat="prof")
                        if args.mrisk_rank_src == "cp2d_scalar":                    # R 과 같은 해상도로 맞춘다
                            _cpJ = _cpJ.mean(-1, keepdim=True); _cgJ = _cgJ.mean(-1, keepdim=True)
                    _lr, _sr = hinge_rank_loss(_cpJ, _cgJ, _sp, _sg, args.mrisk_rank_margin)
                    if float(_lr) > 0:
                        if rank_step % args.mrisk_rank_every == 0:
                            _new = adaptive_lambda_params(reg + cls, _lr, params, args.mrisk_rank_target,
                                                          lam_max=float(args.mrisk_rank_lam_max))
                            last["rank_lam_raw"] = float(adaptive_lambda_params(reg + cls, _lr, params,
                                                                               args.mrisk_rank_target, lam_max=1e9))
                            rank_lam = _new if rank_lam == 0.0 else args.mrisk_rank_ema * rank_lam + (1 - args.mrisk_rank_ema) * _new
                        loss = loss + rank_lam * _lr
                        last["rank"] = float(_lr); last["rank_lam"] = float(rank_lam)
                        last["rank_rate"] = _sr["rate"]; last["rank_vrate"] = _sr["v_rate"]; last["rank_mag"] = _sr["mag"]
                rank_step += 1
            if O13 is not None and not bool(torch.isfinite(loss.detach())):                # (2026-10-21 ours13) NaN/Inf 단계 수(기록만, 동작 불변)
                O13_NAN[0] += 1
            loss.backward()
            if float(args.grad_clip_norm) > 0:                                           # (2026-10-03 V8 처음부터) RHP 공식 clip_grad_norm_(10) — 백본 + 학습되는 RHP 헤드
                _cp = list(model.parameters()) + (list(rhp_head.parameters()) if (rhp_head is not None and not int(args.rhp_freeze)) else [])
                last["bb_gn"] = float(torch.nn.utils.clip_grad_norm_([q for q in _cp if q.grad is not None], float(args.grad_clip_norm)))
            if rv2 is not None:
                last["rv2_R_gn"] = float(torch.nn.utils.clip_grad_norm_(rv2.R.parameters(), 1.0))
            opt.step()
            if aux_opt is not None:
                aux_opt.step()
            if opt_mod is not None:
                if args.mrisk_clip > 0:
                    last["mod_gn"] = float(torch.nn.utils.clip_grad_norm_(_mp, args.mrisk_clip))
                opt_mod.step()
                last["mod_g"] = float(mrisk_mod.g.detach())
            last["loss"] = float(loss.item()); t_last = time.time()
        if cp_n:
            last["cpcl"] = cp_sum / cp_n
        if msl_on and msl_acc["b"]:
            last["msl_cov"] = msl_acc["cov"] / msl_acc["b"]; last["msl_rank"] = msl_acc["rank"] / msl_acc["b"]
            last["msl_cov_rate"] = msl_acc["cov_rate"] / max(msl_acc["n"], 1); last["msl_top1_rate"] = msl_acc["top1"] / max(msl_acc["n"], 1)
            last["msl_lam"] = float(msl_lam); last["msl_n"] = int(msl_acc["n"])
        if c2m_on and c2m_acc["b"]:
            last["c2m"] = c2m_acc["loss"] / c2m_acc["b"]; last["c2m_retention"] = c2m_acc["ret"] / max(c2m_acc["n"], 1)
            last["c2m_lam"] = float(c2m_lam); last["c2m_n"] = int(c2m_acc["n"])
        t_train = time.time() - t_ep
        # GALTraj §3.5: epoch 끝 full-pass 채굴 → 다음 epoch 가중치 (vanilla 는 생략)
        thr = float("nan")
        if resampler is not None and ep >= _rs_warm - 1:
            # ep == _rs_warm - 1 에서 한 번 채굴해 두면 warmup 직후 epoch 이 곧바로 tail 가중치를 쓴다.
            with torch.autocast("cuda", dtype=torch.bfloat16):
                errors = cx_mine_r() if CX_SIG == 'r' else mine_minade_per_sample(model, mine_loader, motion_modes, obs_len, pred_len, num_k=args.mine_num_k, device=device)
            tail_idx, thr = resampler.update_from_errors(errors)
            # ★2026-09-23 리샘플러 진단 — val 악화의 원인이 "1% 과집중"인지 "tail 집합 순환"인지 가른다.
            #   rs_ess   유효표본수 (Σw)²/Σw²  : 낮을수록 소수 표본에 집중
            #   rs_top1  상위 1% 표본이 가져가는 표집 질량 비율
            #   rs_wmax/wmed/wlow  가중치 최대·중앙·(<0.2 비율)
            #   rs_ov    직전 epoch tail 집합과의 겹침률(1=고착, 0=완전 순환)
            #   rs_seen  지금까지 한 번이라도 tail 로 뽑힌 표본의 누적 비율
            _w = resampler.weights.double()
            _ti = set(tail_idx.tolist())
            _prev = globals().get("_RS_PREV_TAIL")
            _seen = globals().get("_RS_SEEN") or set()
            _seen |= _ti; globals()["_RS_SEEN"] = _seen
            last["rs_ess"] = float(_w.sum() ** 2 / (_w ** 2).sum())
            _k = max(1, int(0.01 * _w.numel()))
            last["rs_top1"] = float(_w.topk(_k).values.sum() / _w.sum())
            last["rs_wmax"] = float(_w.max()); last["rs_wmed"] = float(_w.median())
            last["rs_wlow"] = float((_w < 0.2).float().mean())
            last["rs_ov"] = (len(_ti & _prev) / max(len(_ti), 1)) if _prev else float("nan")
            last["rs_seen"] = len(_seen) / _w.numel()
            globals()["_RS_PREV_TAIL"] = _ti
            if O13 is not None:                                                     # (2026-10-21 ours13) 재표집 기록(epoch 끝 채굴 1회 = 1줄, 다음 epoch 표집에 쓰임)
                _er = torch.as_tensor(errors).float()
                with open(O13 / "rs_resamp.jsonl", "a") as _f13:
                    _f13.write(json.dumps({"epoch": ep + 1, "n": int(_w.numel()), "n_tail": len(_ti), "tail_thr_m": float(thr), "err_mean_m": float(_er.mean()), "err_nonfinite": int((~torch.isfinite(_er)).sum()),
                                           "w_mean": float(_w.mean()), "w_max": float(_w.max()), "w_min": float(_w.min()), "w_med": float(_w.median()), "ess": last["rs_ess"],
                                           "tail_overlap_prev": (None if last["rs_ov"] != last["rs_ov"] else last["rs_ov"]), "seen_frac": last["rs_seen"]}) + "\n")
        _mv = mrisk_mod if mod_live else None
        _so = {} if sel_band else None
        vo, v10, v1 = eval_val_minade(model, val_loader, motion_modes, obs_len, pred_len, device, val_k,
                                      mod=_mv, mod_cfg=mod_cfg, rv2=rv2, pre_fwd=pre_fwd, safe_out=_so, nb_fn=nb_fn, nbR_on=K4, rhp_head=(rhp_head if int(args.rhp_eval_aux) else None))
        if CX_VAL: cx_log(ep + 1)
        if sel_band:
            if not _so.get("phimax"):
                raise SystemExit("[tutr_trainer] --val_select safe_band 는 rv2 범용판(R 범위) 이 있어야 한다")
            _ph = torch.cat(_so["phimax"]); _cm = torch.cat(_so["cpmax"])
            last["val_range_out"] = float((_ph > 0.5).float().mean()); last["val_phimax_mean"] = float(_ph.mean()); last["val_cpmax_mean"] = float(_cm.mean()); last["val_n_nb"] = int(_ph.numel())
            v_safe = last["val_range_out"] if args.val_safe_metric == "range" else last["val_cpmax_mean"]
        # 안전 지표는 minADE 꼬리와 **다른 것**을 잰다 — top10%/top1% 는 minADE 상위 표본의 평균이다.
        # 에폭 간 진동이 미측정이라(minADE 는 후반 30 에폭에서 폭 0.134) 매 에폭 기록해 둔다.
        if args.mrisk_eval_safety:
            _sf = eval_val_safety(model, val_loader, motion_modes, obs_len, pred_len, device, num_k,
                                  float(args.mrisk_dt), ttc_thr=args.mrisk_ttc_thr,
                                  mod=_mv, mod_cfg=mod_cfg)
            last.update({("sf_" + k): v for k, v in _sf.items()})
        last["mod_live"] = int(mod_live)
        vsel = -float(ep) if sel_last else (last[f"sf_{sel_safe}"] if sel_safe else (vo, v10, v1)[sel_idx])
        mark = ""
        # ★ 워밍업 구간(변조 OFF)은 설계 B 의 산출물이 아니다 — 저장 대상에서 뺀다.
        #   실측: --val_select falserisk 가 ep27(워밍업 중)을 골라, 서로 다른 두 arm 의 best.pth 가
        #   비트 동일해졌다(md5 일치). 그 구간엔 q_out 이 0 초기화 그대로라 변조가 **항등**이다.
        if mod_on and not mod_live:
            vsel = float("inf")

        take = vsel < best_val
        if sel_band and not (mod_on and not mod_live):
            # 온라인 근사: 창 = [min vo, min vo + band]. 창 안이고 (채택 없음 or 채택이 창 밖으로 밀림 or 안전 지표가 더 좋음) 이면 채택.
            #   정확한 소급 선택(모든 epoch 체크포인트 보관)은 파일 수 한계(NTFS MFT)로 하지 않는다. minADE 최소 epoch 도 함께 기록(best_minade_ep).
            band_hist.append((ep + 1, vo, v_safe)); _vmin = min(h[1] for h in band_hist)
            _inwin = vo <= _vmin + args.val_band
            _sel_invalid = band_sel is None or band_sel[1] > _vmin + args.val_band
            take = _inwin and (_sel_invalid or v_safe < band_sel[2] or (v_safe == band_sel[2] and vo < band_sel[1]))
            if vo < best_val:
                best_val = vo; last["best_minade_ep"] = ep + 1
            if take:
                band_sel = (ep + 1, vo, v_safe); best_ep = ep + 1
                last["sel_safe"] = v_safe; last["sel_vo"] = vo
        if take:
            if not sel_band:
                best_val, best_ep = vsel, ep + 1
            torch.save(_o13_bb_sd(), out / ("trainer_best.pth" if int(args.o13_save_all) else "best.pth")); mark = " ← best" + (f"(safe_band {v_safe:.4f})" if sel_band else "")   # (2026-10-21 ours13) LoRA 면 병합 저장, --o13_save_all 이면 이름 trainer_best(공식 best = 평가기 val)
            if aux_head is not None:
                torch.save(aux_head.state_dict(), out / "aux_cp_head_best.pt")
            if mrisk_mod is not None:      # 변조는 추론에도 필요하다 — 모델과 같이 저장
                torch.save(_mod_payload(), out / "mrisk_mod_best.pt")
            if rv2 is not None:
                torch.save({"state": rv2.state_dict(), "rck": rv2.rck, "topm": rv2.topm, "D": hp.model_hidden_dim, "ref": rv2.ref, "loss": rv2.loss, "variant": getattr(rv2, "variant", ""), "dim": args.rv2u_dim, "lossform": getattr(rv2, "lossform", ""), "tokform": getattr(rv2, "tokform", "lin"), "cap_c": getattr(rv2, "cap_c", 0.0), "delta_s": getattr(rv2, "delta_s", 0.05), "score_fix": getattr(rv2, "score_fix", False), "dec_in": getattr(rv2, "dec_in", False), "rhp_gate": int(getattr(rv2, "rhp_gate", False)), "risk_repr": getattr(rv2, "risk_repr", "reldist"), "mod_src": getattr(rv2, "mod_src", "risk"), "own_w": float(getattr(rv2, "own_w", 1.0))}, out / ("rv2_trainer_best.pt" if int(args.o13_save_all) else "rv2_best.pt"))   # (2026-10-21 ours13) --o13_save_all 이면 이름만 trainer_best
            if rhp_head is not None:
                torch.save({"head": rhp_head.state_dict(), "cp_mode": rhp_head.cp_mode, "cp_ch": rhp_head.cp_ch, "in_risk": int(rhp_head.in_risk)}, out / "rhp_head_best.pt")
        el = time.time() - t0; eta = el / (ep + 1) * (args.epochs - ep - 1)
        print(f"epoch {ep + 1}/{args.epochs} [{el / 60:.0f}m ETA {eta / 60:.0f}m] loss={last['loss']:.4f} "
              f"c1={last['c1']:.4f} n_tail={last['n_tail']} tail@{args.mine_num_k}>={thr:.3f} | "
              f"val minADE@{val_k}={vo:.4f} top10%={v10:.4f} top1%={v1:.4f}{mark}", flush=True)
        log.write(json.dumps({"epoch": ep + 1, **last, "tail_thr": thr, "val": vo, "val_top10": v10, "val_top1": v1,
                              "best_ep": best_ep, "lr": opt.param_groups[0]["lr"], "rs_warm": int(_rs_warm),
                              "t_train_s": round(t_train, 1), "t_data_wait_s": round(t_wait, 1), "t_epoch_total_s": round(time.time() - t_ep, 1)}) + "\n"); log.flush()
        if int(args.o13_save_all):                                                       # (2026-10-21 ours13) 매 epoch 저장(ep{e-1:03d}) — 공식 val 은 평가기로 따로(o13_val.py)
            _o13_save(f"ep{ep:03d}")
        if O13 is not None:
            with open(O13 / "val_trainer.jsonl", "a") as _f13:
                _f13.write(json.dumps({"epoch": ep + 1, "val_pkl_minADE@k": vo, "val_k": val_k, "val_pkl_top10": v10, "val_pkl_top1": v1, "nonfinite": int(not (vo == vo and abs(vo) < float("inf"))),
                                       "nan_steps_cum": O13_NAN[0], "note": "트레이너 pkl val(기존 식, 전 표본). 공식 val.jsonl = 평가기(dyn)"}) + "\n")
            (O13 / "status.txt").write_text(f"{args.dataset_name} epoch {ep + 1}/{args.epochs} val_pkl {vo:.4f} nan_steps {O13_NAN[0]} 경과 {el / 60:.1f}분 ETA {eta / 60:.1f}분\n")
    torch.save(_o13_bb_sd(), out / "last.pth")                                       # (2026-10-21 ours13) LoRA 면 병합 저장(기존 키), 아니면 model.state_dict() 그대로
    if rhp_head is not None:                                                                 # (2026-10-01 ①) 마지막 epoch RHP 헤드 — last.pth·rv2_last.pt 와 짝으로 마지막 epoch 평가용
        torch.save({"head": rhp_head.state_dict(), "cp_mode": rhp_head.cp_mode, "cp_ch": rhp_head.cp_ch, "in_risk": int(rhp_head.in_risk)}, out / "rhp_head_last.pt")
    if rv2 is not None:
        torch.save({"state": rv2.state_dict(), "rck": rv2.rck, "topm": rv2.topm, "D": hp.model_hidden_dim, "ref": rv2.ref, "loss": rv2.loss, "variant": getattr(rv2, "variant", ""), "dim": args.rv2u_dim, "lossform": getattr(rv2, "lossform", ""), "tokform": getattr(rv2, "tokform", "lin"), "cap_c": getattr(rv2, "cap_c", 0.0), "delta_s": getattr(rv2, "delta_s", 0.05), "score_fix": getattr(rv2, "score_fix", False), "dec_in": getattr(rv2, "dec_in", False), "rhp_gate": int(getattr(rv2, "rhp_gate", False)), "risk_repr": getattr(rv2, "risk_repr", "reldist"), "mod_src": getattr(rv2, "mod_src", "risk"), "own_w": float(getattr(rv2, "own_w", 1.0))}, out / "rv2_last.pt")
    if mrisk_mod is not None:      # ★2026-09-22 — best 만 저장하면 마지막 epoch 변조를 검증할 수 없다
        torch.save(_mod_payload(), out / "mrisk_mod_last.pt")
    _selname = ("last_epoch" if sel_last else
                (f"val_{args.val_select}%" if sel_safe else f"val_minADE@{val_k}[{args.val_select}]"))
    _bv = (band_sel[1] if (sel_band and band_sel) else best_val)
    (out / "best_ckpt.txt").write_text(f"{out / 'best.pth'}\n{_selname}={_bv:.6f}\nepoch={best_ep}\n" + (f"safe_band: metric={args.val_safe_metric} band={args.val_band} safe={band_sel[2]:.6f} minade_best={best_val:.6f}\n" if (sel_band and band_sel) else ""))
    print(f"[tutr_trainer] best.pth = epoch {best_ep} (val {best_val:.4f}) → {out}  [{(time.time() - t0) / 60:.0f}m]")
    if O13 is not None:                                                                  # (2026-10-21 ours13) lora_audit.json · done.json
        import hashlib as _hl13b
        if LORA:
            _now = LR.originals(model)
            _same = set(_now) == set(_LORIG0) and all(torch.equal(_now[k_], _LORIG0[k_]) for k_ in _LORIG0)
            _lst13 = LR.lora_state(model); _bn = {k_: float(v_.float().norm()) for k_, v_ in _lst13.items() if k_.endswith(".B")}
            (O13 / "lora_audit.json").write_text(json.dumps({"frozen_bit_identical": bool(_same), "n_frozen_tensors": len(_LORIG0), "B_fro_norm": _bn, "B_fro_norm_min": min(_bn.values()),
                                                             "B_nonzero_modules": sum(v_ > 0 for v_ in _bn.values()), "n_B": len(_bn),
                                                             "opt_names_sha256": _hl13b.sha256("\n".join(O13_OPTN).encode()).hexdigest(), "opt_names": O13_OPTN}, ensure_ascii=False, indent=1))
        (O13 / "done.json").write_text(json.dumps({"nan_steps": O13_NAN[0], "epochs": int(args.epochs), "trainer_best_epoch": best_ep, "trainer_best_val_pkl": best_val,
                                                   "finished": time.strftime("%F %T"), "minutes": round((time.time() - t0) / 60, 1)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
