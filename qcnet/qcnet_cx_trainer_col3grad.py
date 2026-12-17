"""(2026-12-04, QCNet) 보완 전문가(complement expert) 래퍼 — PLAN_complement_expert_20261204.md 단계 A·B.
qcnet_s300_trainer.py(→ qcnet_vanilla_const_trainer.py)를 **고치지 않고** import 해서 아래 옵션만 덧붙인다. 전부 기본 꺼짐 = s300 경로 그대로.

정의(표본 = 규칙 agent 1대, m = 1, δ(x) = d(p5)):
  p1..p6 = θ0 후보(π0 내림차순), q1..q6 = 전문가 후보(π 내림차순).  d(u) = min_{k≤4} ‖u_T − p_{k,T}‖.
  a = min_{k≤4} ADE(p_k), c = ADE(p5), s = 첫 j with d(q_j) ≥ d(p5), b = ADE(q_s) (없으면 c), r = min(a, b).
  U = { D ≥ d(p5) }, D = min_{k≤4} ‖y_T − p_{k,T}‖.   g = U ∧ (s 있음).
  θ0 출력 = 같은 모델에서 LoRA 배율을 0 으로 둔 순전파(eval, no_grad). W0 고정이라 정확히 θ0.

옵션:
  --cx_val 1        : val 행에 cx_r·cx_e0(θ0 minADE@5)·U·사용률을 더해 val.jsonl 에 val_cx_* 기록(선정은 체인이 val.jsonl 로).
  --cx_signal r     : 재표집 오차를 전문가 단독 minADE@K 대신 focal agent 의 r 로(갱신 식·콜백은 그대로).
  --cx_slot_loss 1  : g=1 인 규칙 agent 는 회귀 손실을 "가장 가까운 후보" 대신 융합이 쓸 칸 s 에 건다. 나머지·분류 손실은 그대로.
  --cx_check 1      : 첫 학습 배치에서 "슬롯 끔 손실 == 원 training_step 손실" 대조(같은 난수) 후 cx_check.json 기록.
사용: python qcnet_cx_trainer.py <qcnet_s300_trainer.py 인자 그대로> [--cx_*]
"""
import json
import sys
import time
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qcnet_s300_trainer as S                                                                # noqa: E402  (무수정 import)

W = S.W
QT = W.QT


# ── θ0 모드: LoRA 배율 0 (W0 + 0·BA = W0, 비트 동일) ─────────────────────────────────────────
def _lora_mods(model):
    return [m for m in model.modules() if type(m).__name__ == "_LoRA"]


@contextmanager
def theta0_mode(model):
    ms = _lora_mods(model); assert ms, "LoRA 모듈 없음(--vc_lora_r > 0 필요)"
    sc = [m.scale for m in ms]; was = model.training
    for m in ms:
        m.scale = 0.0
    model.eval()
    try:
        yield
    finally:
        for m, s in zip(ms, sc):
            m.scale = s
        model.train(was)


@torch.no_grad()
def theta0_forward(model, data):
    with theta0_mode(model):
        return W._QCNetCycle.forward(model, data.clone())


EPS_REL = 1e-4


# ── 보완 항 ────────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def cx_terms(pred0, predE, target, rm, em, rho=1.0):
    """em [N] bool 로 고른 agent n 대. target [N,F,≥2], rm [n,F] 유효 칸(float). 반환은 전부 [n].
    rho (12-07 ours_v1 이식): 1.0 = 기존 판정(d(q) ≥ (1−EPS_REL)·d(p5)), < 1 = 학습 중 통과 여유 d(q) ≥ rho·d(p5) (TUTR --cx_rho 와 같은 식)."""
    tr0 = pred0['loc_refine_pos'][em][..., :2].float(); trE = predE['loc_refine_pos'][em][..., :2].float(); g = target[em][..., :2].float()
    o0 = pred0['pi'][em].float().argsort(dim=-1, descending=True, stable=True); oE = predE['pi'][em].float().argsort(dim=-1, descending=True, stable=True)
    den = rm.sum(-1).clamp(min=1)[:, None]
    a0 = (((tr0 - g[:, None]).norm(dim=-1) * rm[:, None]).sum(-1) / den).gather(1, o0)       # [n,6] π0 순 ADE
    aE = (((trE - g[:, None]).norm(dim=-1) * rm[:, None]).sum(-1) / den).gather(1, oE)       # [n,6] π 순 ADE
    e0 = tr0[:, :, -1].gather(1, o0[:, :, None].expand(-1, -1, 2)); eE = trE[:, :, -1].gather(1, oE[:, :, None].expand(-1, -1, 2))   # 종점(순위 순)
    top4 = e0[:, :4]
    d5 = (e0[:, 4, None] - top4).norm(dim=-1).min(-1).values                                  # δ(x)
    dq = (eE[:, :, None] - top4[:, None]).norm(dim=-1).min(-1).values                         # [n,6]
    ok = (dq >= d5[:, None] * (1.0 - EPS_REL)) if rho >= 1.0 else (dq >= d5[:, None] * float(rho)); has = ok.any(1); first = ok.float().argmax(1)   # EPS_REL: B=0 일 때 q5 = p5 가 반올림으로 탈락하지 않게(그때 s=5, r=e0)
    a = a0[:, :4].min(1).values; c = a0[:, 4]
    b = torch.where(has, aE.gather(1, first[:, None]).squeeze(1), c)
    D = (g[:, -1, None] - top4).norm(dim=-1).min(-1).values
    U = D >= d5
    return {"r": torch.minimum(a, b), "a": a, "b": b, "c": c, "e0": torch.minimum(a, c), "has": has, "U": U, "g": U & has,
            "s_orig": oE.gather(1, first[:, None]).squeeze(1), "rank": first + 1, "d5": d5}


def main():
    ap = ArgumentParser(add_help=False)
    ap.add_argument("--cx_val", type=int, default=0)
    ap.add_argument("--cx_signal", default="", choices=["", "r"])
    ap.add_argument("--cx_slot_loss", type=int, default=0)
    ap.add_argument("--cx_check", type=int, default=0)
    # (12-07) TUTR ours_v1(regC) 이식 — 전부 기본값이면 v1 과 같다
    ap.add_argument("--cx_reg", default="s", choices=["s", "closest"], help="s = v1(g=1 agent 회귀 = 칸 s) · closest = 회귀는 원 손실(정답 최근접 모드) 그대로")
    ap.add_argument("--cx_beta", type=float, default=0.0, help="g=1 agent 의 분류 손실 = (1−β)·원 NLL + β·CE(π, s). 0 = 끔")
    ap.add_argument("--cx_lamL", type=float, default=0.0, help="손해 항 λL·1{has, c<a}·(ADE(q_s) − c)⁺ (q_s 로만 기울기). 0 = 끔")
    ap.add_argument("--cx_rho", type=float, default=1.0, help="학습 손실의 통과 여유(평가·채굴은 1.0 그대로)")
    ap.add_argument("--cx_colL", type=float, default=0.0, help="(2026-12-15) 충돌 항 계수. 0 = 끔"); ap.add_argument("--cx_cold", type=float, default=2.5)
    ap.add_argument("--cx_colgrad", default="", help="(2026-12-16 stage 2) json path: gradient statistics of one epoch at lr 0")
    ap.add_argument("--cx_colkind", default="hinge", choices=["hinge", "box"], help="(2026-12-16) box = 상자를 덮는 초타원 손실"); ap.add_argument("--cx_colb", type=float, default=4.0); ap.add_argument("--cx_cole", type=float, default=0.1)
    cx, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    on = int(cx.cx_val) or bool(cx.cx_signal) or int(cx.cx_slot_loss) or int(cx.cx_check)
    if not on:
        return S.main()
    assert "--vc_lora_r" in rest and int(rest[rest.index("--vc_lora_r") + 1]) > 0 and "--vc_o13" in rest and int(rest[rest.index("--vc_o13") + 1]) == 1, "--cx_* 는 --vc_lora_r > 0 · --vc_o13 1 전제"
    C = W.QCNetVanillaConst
    Batch = QT.Batch

    # ── (A4) val: cx 행 추가 ──────────────────────────────────────────────────────────────
    if int(cx.cx_val):
        _rows = C._van_rows

        @torch.no_grad()
        def _van_rows(self, data):
            r = _rows(self, data)
            if r is None:
                return None
            b2 = data.clone(); self._apply_dynamic(b2); em = b2['agent']['category'] == 3
            H = self.num_historical_steps
            predE = W._QCNetCycle.forward(self, data.clone()); pred0 = theta0_forward(self, data)
            t = cx_terms(pred0, predE, b2['agent']['target'], b2['agent']['predict_mask'][em][:, H:].float(), em)
            r.update({"cx_r": t["r"].cpu(), "cx_e0": t["e0"].cpu(), "cx_a": t["a"].cpu(), "cx_U": t["U"].cpu(), "cx_has": t["has"].cpu(), "cx_g": t["g"].cpu(), "cx_rank": t["rank"].cpu()})
            return r

        def _o13_metrics(buf, min_path, _metrics=None):
            out = _metrics(buf, min_path)
            if buf and "cx_r" in buf[0]:
                c = {k: torch.cat([b[k] for b in buf]) for k in buf[0] if k.startswith("cx_") or k == "pl"}
                dyn = (c["pl"] >= float(min_path)).numpy()
                e = c["cx_r"].numpy().astype(np.float32)[dyn]; e0 = c["cx_e0"].numpy().astype(np.float32)[dyn]; a = c["cx_a"].numpy().astype(np.float32)[dyn]
                t1 = lambda x: float(x[x >= np.quantile(x, .99)].mean())
                G = np.clip(e0 - e, 0, None); L = np.clip(e - e0, 0, None)
                out.update({"val_cx_r": float(e.mean()), "val_cx_r_top1": t1(e), "val_cx_e0": float(e0.mean()), "val_cx_e0_top1": t1(e0), "val_cx_a4": float(a.mean()),
                            "val_cx_G": float(G.mean()), "val_cx_L": float(L.mean()), "val_cx_U_frac": float(c["cx_U"].numpy()[dyn].mean()),
                            "val_cx_used_frac": float(c["cx_has"].numpy()[dyn].mean()), "val_cx_g_frac": float(c["cx_g"].numpy()[dyn].mean()),
                            "val_cx_rank_mean": float(c["cx_rank"].numpy()[dyn][c["cx_has"].numpy()[dyn]].mean()) if c["cx_has"].numpy()[dyn].any() else None})
            return out

        C._van_rows = _van_rows                                                               # _o13_metrics 는 post_load 에서(그때 W._V7MOD 가 import 돼 있다)

    # ── (A2) 재표집 오차 = focal agent 의 r ────────────────────────────────────────────────
    if cx.cx_signal == "r":
        import galtraj_resampling as GR                                                       # 엔진 dir (launch.sh 의 PYTHONPATH)
        _MINE_CACHE = {}

        @torch.no_grad()
        def mine_r(model, dataset, num_k=6, batch_size=4, device=None, num_workers=16):
            from torch_geometric.loader import DataLoader
            was = model.training; model.eval()
            device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
            n_total = len(dataset); errors = torch.zeros(n_total, dtype=torch.float32)
            loader = _MINE_CACHE.get(id(dataset))
            if loader is None or loader.batch_size != batch_size:
                loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=num_workers > 0, persistent_workers=num_workers > 0)
                _MINE_CACHE[id(dataset)] = loader
            cursor = 0; n_has = 0; n_foc = 0
            for batch in loader:
                batch = batch.to(device)
                predE = W._QCNetCycle.forward(model, batch.clone()); pred0 = theta0_forward(model, batch)
                gt = batch["agent"]["target"]; F = gt.shape[1]
                valid = batch["agent"]["valid_mask"][:, -F:]
                ptr = batch["agent"]["ptr"]; av = batch["agent"]["av_index"]; B = ptr.numel() - 1
                idx = av + ptr[:-1]
                em = torch.zeros(gt.shape[0], dtype=torch.bool, device=gt.device); em[idx] = True
                assert int(em.sum()) == B, "focal 중복"
                t = cx_terms(pred0, predE, gt, valid[em].float(), em)                         # em 순서 = idx 오름차순 = 장면 순서(ptr 단조)
                r = t["r"].float().cpu(); ok = (valid[em].sum(-1) > 0).cpu()
                errors[cursor:cursor + B] = torch.where(ok, r, torch.zeros_like(r))            # 유효 미래 없는 focal = 0 (원 식과 같음)
                n_has += int(t["has"].sum()); n_foc += B; cursor += B
            if cursor != n_total:
                raise RuntimeError(f"mining saw {cursor} samples but dataset has {n_total}")
            model.train(was)
            print(f"[cx] 재표집 오차 = r (focal {n_foc}, 전문가 칸 사용 {n_has / max(n_foc, 1) * 100:.1f} %, 평균 r {float(errors.mean()):.4f})", flush=True)
            return errors

        GR.mine_minade_per_sample_qcnet = mine_r

    # ── (B1) 보완 손실 + 대조 ─────────────────────────────────────────────────────────────
    if int(cx.cx_slot_loss) or int(cx.cx_check):
        _ts = C.training_step
        wam = QT.weighted_agent_mean

        def _cx_step(self, data, slot):
            """QCNetCycle.training_step 671~732행과 같은 식(c=None 경로). slot 이면 g=1 agent 의 best_mode 만 s 로 교체."""
            assert not (self.cpcl_on or self.mrisk_on or self.c1_on) and self.tail_agent_weight != "sampler", "cx 손실은 galtraj 기본 경로만"
            if isinstance(data, Batch):
                data['agent']['av_index'] += data['agent']['ptr'][:-1]
            self._apply_dynamic(data)
            H = self.num_historical_steps
            reg_mask = data['agent']['predict_mask'][:, H:]; cls_mask = data['agent']['predict_mask'][:, -1]
            pred = self(data)
            od = self.output_dim
            if self.output_head:
                tp = torch.cat([pred['loc_propose_pos'][..., :od], pred['loc_propose_head'], pred['scale_propose_pos'][..., :od], pred['conc_propose_head']], dim=-1)
                trf = torch.cat([pred['loc_refine_pos'][..., :od], pred['loc_refine_head'], pred['scale_refine_pos'][..., :od], pred['conc_refine_head']], dim=-1)
            else:
                tp = torch.cat([pred['loc_propose_pos'][..., :od], pred['scale_propose_pos'][..., :od]], dim=-1)
                trf = torch.cat([pred['loc_refine_pos'][..., :od], pred['scale_refine_pos'][..., :od]], dim=-1)
            pi = pred['pi']
            gt = torch.cat([data['agent']['target'][..., :od], data['agent']['target'][..., -1:]], dim=-1)
            l2 = (torch.norm(tp[..., :od] - gt[..., :od].unsqueeze(1), p=2, dim=-1) * reg_mask.unsqueeze(1)).sum(dim=-1)
            best_mode = l2.argmin(dim=-1)
            st = None
            if slot:
                with torch.no_grad():
                    em = data['agent']['category'] == 3
                    if bool(em.any()):
                        pred0 = theta0_forward(self, data)
                        t = cx_terms(pred0, {"loc_refine_pos": pred['loc_refine_pos'].detach(), "pi": pred['pi'].detach()}, data['agent']['target'], reg_mask[em].float(), em, rho=float(cx.cx_rho))
                        idx = em.nonzero(as_tuple=True)[0][t["g"]]
                        nearest_is_slot = (best_mode[idx] == t["s_orig"][t["g"]]).float().mean() if idx.numel() else torch.tensor(float("nan"))
                        if cx.cx_reg == "s":
                            best_mode = best_mode.clone(); best_mode[idx] = t["s_orig"][t["g"]]
                        st = {"g_frac": t["g"].float().mean(), "U_frac": t["U"].float().mean(), "r": t["r"].mean(), "e0": t["e0"].mean(), "nearest_is_slot": nearest_is_slot, "n_g": int(idx.numel())}
            ar = torch.arange(tp.size(0), device=tp.device)
            tpb, trb = tp[ar, best_mode], trf[ar, best_mode]
            rlp = wam(self.reg_loss(tpb, gt[..., :od + self.output_head]).sum(dim=-1) * reg_mask, reg_mask, None)
            rlr = wam(self.reg_loss(trb, gt[..., :od + self.output_head]).sum(dim=-1) * reg_mask, reg_mask, None)
            cl = self.cls_loss(pred=trf[:, :, -1:].detach(), target=gt[:, -1:, :od + self.output_head], prob=pi, mask=reg_mask[:, -1:]) * cls_mask
            lL = None
            if st is not None and float(cx.cx_beta) > 0 and idx.numel():                     # (12-07) 점수 목표 혼합: g=1 agent 만 (1−β)·NLL + β·CE(π, s)
                assert cl.dim() == 1 and cl.shape[0] == pi.shape[0], cl.shape
                ce = -torch.log_softmax(pi[idx], dim=-1).gather(1, t["s_orig"][t["g"]][:, None]).squeeze(1)
                cl = cl.clone(); cl[idx] = (1.0 - float(cx.cx_beta)) * cl[idx] + float(cx.cx_beta) * ce * cls_mask[idx]
            cl = cl.sum() / cls_mask.sum().clamp_(min=1)
            if st is not None and float(cx.cx_lamL) > 0:                                     # (12-07) 손해 항: has 이고 c < a 인 agent, 칸 s 궤적(기울기) 의 ADE 가 c 보다 나쁜 만큼
                rmE = reg_mask[em].float(); den = rmE.sum(-1).clamp(min=1)
                qs = pred['loc_refine_pos'][em][..., :2].float().gather(1, t["s_orig"][:, None, None, None].expand(-1, 1, rmE.shape[1], 2)).squeeze(1)
                ade = ((qs - data['agent']['target'][em][..., :2].float()).norm(dim=-1) * rmE).sum(-1) / den
                Lm = (t["has"] & (t["c"] < t["a"])).float()
                lL = (torch.relu(ade - t["c"]) * Lm).sum() / max(int(em.sum()), 1)
                st["lossL"] = lL.detach(); st["Lm_frac"] = Lm.mean()
            lC = None
            if st is not None and float(cx.cx_colL) > 0:                                      # (12-15) 충돌 항: 칸 s 궤적(세계 좌표)이 같은 장면 이웃의 정답 미래에 d0 안으로 들어간 만큼
                A_ = data['agent']; d0 = float(cx.cx_cold); Fn = reg_mask.shape[1]
                org = A_['position'][:, H - 1, :2].float(); th_ = A_['heading'][:, H - 1].float(); c_, s_ = th_.cos(), th_.sin()
                Rm = torch.stack([torch.stack([c_, -s_], -1), torch.stack([s_, c_], -1)], -2)                 # target = (세계 − org) @ Rm
                G = A_['position'][:, H:, :2].float()
                if not getattr(self, "_cx_colchk", False):
                    self._cx_colchk = True
                    rec_ = torch.bmm(A_['target'][..., :2].float(), Rm.transpose(1, 2)) + org[:, None]
                    dmx = float(((rec_ - G).norm(dim=-1) * reg_mask.float()).max()); print(f"[cx] ★ 충돌 항 좌표 복원 대조: 최대 차 {dmx:.3g} m (λC {cx.cx_colL}, d0 {d0})", flush=True)
                    assert dmx < 1e-2, ("target → 세계 복원 불일치", dmx)
                rmC = reg_mask[em].float()
                qs_ = pred['loc_refine_pos'][em][..., :2].float().gather(1, t["s_orig"][:, None, None, None].expand(-1, 1, Fn, 2)).squeeze(1)
                qg = torch.bmm(qs_, Rm[em].transpose(1, 2)) + org[em][:, None]                               # [n,F,2]
                ei = em.nonzero(as_tuple=True)[0]; bt = A_['batch']
                same = (bt[ei][:, None] == bt[None, :]) & (ei[:, None] != torch.arange(bt.numel(), device=bt.device)[None])
                use = same[..., None] & A_['valid_mask'][:, H:][None] & ((G[ei][:, None] - G[None]).norm(dim=-1) >= d0)
                pen = (torch.relu(d0 - (qg[:, None] - G[None]).norm(dim=-1)) * use.float()).sum(1)            # [n,F]
                lC = (((pen * rmC).sum(-1) / rmC.sum(-1).clamp(min=1)) * t["has"].float()).sum() / max(int(em.sum()), 1)
                if str(cx.cx_colkind) == "box":                                                       # (12-16) 상자 충돌 손실: 표적 = 같은 장면 평가 agent 의 θ0 1순위 예측(세계 좌표), 정답끼리 겹치는 쌍 제외
                    import sys as _sy; ("/media/user/서도현7/TB_SCI/s300/analysis_col_20261216" in _sy.path) or _sy.path.insert(0, "/media/user/서도현7/TB_SCI/s300/analysis_col_20261216"); import cx_colbox as _CB
                    p0_ = pred0['loc_refine_pos'][em][..., :2].float(); tp0_ = pred0['pi'][em].float().argmax(-1); nE = int(ei.numel())
                    p1g = torch.bmm(p0_.gather(1, tp0_[:, None, None, None].expand(-1, 1, Fn, 2)).squeeze(1), Rm[em].transpose(1, 2)) + org[em][:, None]
                    sm_ = (bt[ei][:, None] == bt[ei][None, :]) & ~torch.eye(nE, dtype=torch.bool, device=bt.device)
                    vE = A_['valid_mask'][em][:, H:]; Ge = G[em]
                    skp = _CB.gt_skip(Ge, Ge[None].expand(nE, -1, -1, -1), vE, vE[None].expand(nE, -1, -1))
                    lr_, ht_ = _CB.loss_rows(qg, p1g[None].expand(nE, -1, -1, -1), sm_ & ~skp, beta=float(cx.cx_colb), eps=float(cx.cx_cole))
                    lC = (lr_ * t["has"].float()).sum() / max(int(em.sum()), 1); st["colhit"] = (ht_ & t["has"]).float().sum() / t["has"].float().sum().clamp(min=1)
                if str(cx.cx_colkind) == "box" and cx.cx_colgrad:                                     # (12-16 stage 2) 재정의한 표적: 자기 정답에서 손실이 양수인 쌍도 제외
                    zz_ = p1g[None].expand(nE, -1, -1, -1)
                    gp_ = (torch.relu(1.0 + float(cx.cx_cole) - _CB.gauge(Ge[:, None], _CB.heading(Ge)[:, None], zz_, _CB.heading(zz_), float(cx.cx_colb))) * vE[:, None].float()).amax(-1) > 0
                    lm_, _ = _CB.loss_rows(qg, zz_, sm_ & ~skp & ~gp_, beta=float(cx.cx_colb), eps=float(cx.cx_cole))
                    self._cg_cur = (lC, (lm_ * t["has"].float()).sum() / max(int(em.sum()), 1), int(((lr_ > 0) & t["has"]).sum()), int(((lm_ > 0) & t["has"]).sum()))
                st["lossC"] = lC.detach()
            tot = rlp + rlr + cl + (float(cx.cx_lamL) * lL if lL is not None else 0.0) + ((0.0 if cx.cx_colgrad else float(cx.cx_colL)) * lC if lC is not None else 0.0)
            return tot, (rlp, rlr, cl), st

        def training_step(self, data, batch_idx):
            if int(cx.cx_check) and not getattr(self, "_cx_checked", False):                  # 첫 배치: 슬롯 끔 == 원 식 (같은 난수·같은 입력 사본)
                self._cx_checked = True
                st = W._rng_get(); was = self.training; self.eval()                           # eval(드롭아웃 끔)에서 대조 — 난수 의존 제거. 원 식을 두 번 불러 실행 간 흔들림도 잰다
                try:
                    l_ref = W._QCNetCycle.training_step(self, data.clone(), batch_idx).detach()   # QT.QCNetCycle 은 main 이 공장 함수로 바꿔 둠 → import 시점 클래스 사용
                    l_ref2 = W._QCNetCycle.training_step(self, data.clone(), batch_idx).detach()
                    l_cx = _cx_step(self, data.clone(), False)[0].detach()
                    # 엄격 대조: 같은 순전파 출력을 두 식에 그대로 넣는다(순전파 흔들림 제거) → 손실 식만 비교
                    with torch.no_grad():
                        _d0 = data.clone()
                        if isinstance(_d0, Batch):
                            _d0['agent']['av_index'] += _d0['agent']['ptr'][:-1]
                        self._apply_dynamic(_d0); _pred = W._QCNetCycle.forward(self, _d0)
                    self.forward = lambda _x: _pred                                           # 인스턴스 속성으로 잠깐 덮음
                    try:
                        with torch.no_grad():
                            s_ref = W._QCNetCycle.training_step(self, data.clone(), batch_idx).detach(); s_cx = _cx_step(self, data.clone(), False)[0].detach()
                    finally:
                        del self.forward
                finally:
                    self.train(was); W._rng_set(st)
                d = float((l_ref - l_cx).abs()); d0 = float((l_ref - l_ref2).abs()); ds = float((s_ref - s_cx).abs())
                rec = {"mode": "eval", "loss_ref": float(l_ref), "loss_ref_again": float(l_ref2), "loss_cx_slot_off": float(l_cx), "abs_diff": d, "ref_self_diff": d0,
                       "same_forward_loss_ref": float(s_ref), "same_forward_loss_cx": float(s_cx), "same_forward_abs_diff": ds,
                       "aux_bound": 1e-3 * max(1.0, abs(float(l_ref))), "pass": bool(ds <= 1e-6 and d <= 1e-3 * max(1.0, abs(float(l_ref)))), "rule": "same_forward_abs_diff <= 1e-6 (판정 본체: 손실 식 동일) 그리고 abs_diff <= 1e-3 * max(1, |loss_ref|) (12-05 LIS-NY r2: 손실 5.3 에서 흔들림 1.46e-3 → 절대 상한을 손실 크기 비례로; 순전파 흔들림 실측 1e-4~9e-4 의 상한; 12-05 r1 스모크에서 2*재실행차 규칙이 흔들림끼리 비교라 오판)", "at": time.strftime("%F %T")}
                (Path(self.vc_dir) / "cx_check.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
                print(f"[cx] ★ 대조(eval): 원 손실 {float(l_ref):.8f} (재실행 차 {d0:.3g}) vs cx(슬롯 끔) {float(l_cx):.8f} 차 {d:.3g} · 같은 순전파 출력으로 {float(s_ref):.8f} vs {float(s_cx):.8f} 차 {ds:.3g}", flush=True)
                if not rec["pass"]:
                    raise SystemExit(f"[cx] ★ 슬롯 끔 손실이 원 training_step 과 다르다: {d} (원 식 재실행 차 {d0})")
            if not int(cx.cx_slot_loss):
                return _ts(self, data, batch_idx)
            loss, (rlp, rlr, cl), st = _cx_step(self, data, True)
            if cx.cx_colgrad and getattr(self, "_cg_cur", None) is not None:                       # (12-16 stage 2) 기울기 통계. lr 0 이라 매개변수는 바뀌지 않음
                cu_ = self._cg_cur; self._cg_cur = None; ps_ = [q_ for q_ in self.parameters() if q_.requires_grad]
                def gv_(l_):
                    if not (torch.is_tensor(l_) and l_.requires_grad): return torch.zeros(sum(q_.numel() for q_ in ps_), device=loss.device)
                    return torch.cat([(g_ if g_ is not None else torch.zeros_like(q_)).flatten().float() for g_, q_ in zip(torch.autograd.grad(l_, ps_, retain_graph=True, allow_unused=True), ps_)])
                G3_ = torch.stack([gv_(loss), gv_(cu_[0]), gv_(cu_[1])]).double(); cs_ = lambda a_, b_: float((a_ * b_).sum() / (a_.norm() * b_.norm()).clamp(min=1e-30))
                cg_ = self.__dict__.setdefault("_cg", {"ao": 0, "am": 0, "rec": [], "S": None}); cg_["ao"] += cu_[2]; cg_["am"] += cu_[3]
                cg_["rec"].append({"loss": float(loss.detach()), "lC_orig": float(cu_[0]), "lC_mask": float(cu_[1]), "g_rest": float(G3_[0].norm()), "g_orig": float(G3_[1].norm()), "g_mask": float(G3_[2].norm()),
                                   "cos_orig": cs_(G3_[0], G3_[1]), "cos_mask": cs_(G3_[0], G3_[2])})
                cg_["S"] = G3_ if cg_["S"] is None else cg_["S"] + G3_
                loss = loss * 0.0                                                                    # 갱신에 쓰이는 손실 = 0 (기울기 0 → Adam 갱신 0; 학습기의 lr 고정 검사 때문에 lr 은 그대로)
            self.log('train_reg_loss_propose', rlp, on_step=True, on_epoch=True, batch_size=1)
            self.log('train_reg_loss_refine', rlr, on_step=True, on_epoch=True, batch_size=1)
            self.log('train_cls_loss', cl, on_step=True, on_epoch=True, batch_size=1)
            if st is not None:
                for k in ("g_frac", "U_frac", "r", "e0", "nearest_is_slot", "lossL", "Lm_frac", "lossC"):
                    if k not in st: continue
                    if bool(torch.isfinite(st[k])):
                        self.log(f"train_cx_{k}", st[k], on_step=False, on_epoch=True, batch_size=1)
                self._cx_ng = getattr(self, "_cx_ng", 0) + st["n_g"]
            if self.vc_o13 and not bool(torch.isfinite(loss.detach())):
                self._van_nan = getattr(self, "_van_nan", 0) + 1
            return loss

        C.training_step = training_step

        _ote = C.on_train_epoch_end

        def on_train_epoch_end(self):
            _ote(self)
            if cx.cx_colgrad and self.__dict__.get("_cg") and self.trainer.is_global_zero:               # (12-16 stage 2)
                import numpy as _np
                cg_ = self._cg; rc_ = cg_["rec"]; S_ = cg_["S"] / len(rc_); mn_ = lambda k_: float(_np.mean([x_[k_] for x_ in rc_])); nz_ = [x_ for x_ in rc_ if x_["g_mask"] > 0]; no_ = [x_ for x_ in rc_ if x_["g_orig"] > 0]
                cs_ = lambda a_, b_: float((a_ * b_).sum() / (a_.norm() * b_.norm()).clamp(min=1e-30))
                o_ = {"steps": len(rc_), "n_trainable": int(S_.shape[1]), "rows_active_orig": cg_["ao"], "rows_active_mask": cg_["am"], "calls_per_step": 1,
                      "mean_loss": mn_("loss"), "mean_lC_orig": mn_("lC_orig"), "mean_lC_mask": mn_("lC_mask"),
                      "step_mean_g_rest": mn_("g_rest"), "step_mean_g_orig": mn_("g_orig"), "step_mean_g_mask": mn_("g_mask"), "steps_with_g_orig": len(no_), "steps_with_g_mask": len(nz_),
                      "step_mean_cos_orig": float(_np.mean([x_["cos_orig"] for x_ in no_])) if no_ else None, "step_mean_cos_mask": float(_np.mean([x_["cos_mask"] for x_ in nz_])) if nz_ else None,
                      "epoch_g_rest": float(S_[0].norm()), "epoch_g_orig": float(S_[1].norm()), "epoch_g_mask": float(S_[2].norm()),
                      "epoch_cos_orig": cs_(S_[0], S_[1]), "epoch_cos_mask": cs_(S_[0], S_[2]), "epoch_cos_orig_mask": cs_(S_[1], S_[2]), "beta": float(cx.cx_colb), "eps": float(cx.cx_cole)}
                json.dump(o_, open(str(cx.cx_colgrad), "w"), indent=1); print("[stage2]", json.dumps(o_), flush=True)
            if int(cx.cx_slot_loss) and self.trainer.is_global_zero:
                m = {k: float(v) for k, v in self.trainer.callback_metrics.items() if k.startswith("train_cx_") and k.endswith("_epoch") or k in ("train_cx_g_frac", "train_cx_U_frac", "train_cx_r", "train_cx_e0", "train_cx_nearest_is_slot", "train_cx_lossL", "train_cx_Lm_frac")}
                rec = {"epoch": int(self.current_epoch) + 1, "n_slot_agents": int(getattr(self, "_cx_ng", 0)), **m, "at": time.strftime("%F %T")}; self._cx_ng = 0
                with open(Path(self.vc_dir) / "cx_train.jsonl", "a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                assert rec["n_slot_agents"] > 0, "[cx] 이 epoch 에 슬롯 손실이 걸린 agent 가 0 — 보완 손실이 작동하지 않음"

        C.on_train_epoch_end = on_train_epoch_end

    _post = W._van_post_load

    def post_load(model, ckpt, orig_load):
        _post(model, ckpt, orig_load)
        if int(cx.cx_val) and not getattr(W._V7MOD, "_cx_patched", False):
            import functools
            W._V7MOD._o13_metrics = functools.partial(_o13_metrics, _metrics=W._V7MOD._o13_metrics); W._V7MOD._cx_patched = True
        (Path(model.vc_dir) / "cx_meta.json").write_text(json.dumps({"cx_val": int(cx.cx_val), "cx_signal": cx.cx_signal, "cx_slot_loss": int(cx.cx_slot_loss), "cx_check": int(cx.cx_check),
                                                                      "m": 1, "delta": "표본별 d(p5)", "reg": cx.cx_reg, "beta": float(cx.cx_beta), "lamL": float(cx.cx_lamL), "rho": float(cx.cx_rho), "n_lora_modules": len(_lora_mods(model)), "plan": "TB_SCI/PLAN_complement_expert_20261204.md"}, ensure_ascii=False, indent=1))

    W._van_post_load = post_load
    print(f"[cx] 보완 전문가 옵션: val {cx.cx_val} · signal {cx.cx_signal or '(원)'} · slot_loss {cx.cx_slot_loss} · check {cx.cx_check} · reg {cx.cx_reg} · β {cx.cx_beta} · λL {cx.cx_lamL} · ρ {cx.cx_rho}", flush=True)
    S.main()


if __name__ == "__main__":
    main()
