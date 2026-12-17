"""(2026-12-06, TUTR 보완 전문가 v2b-T) r·G·L·U 계산 — 순수 함수. PLAN_tutr_cx_build_20261206.md S1.
QCNet qcnet_cx_trainer.cx_terms 와 같은 정의(EPS_REL, δ(x)=d(p5), 종점 새로움 d, m=1). 후보는 점수 내림차순으로 이미 정렬된 것을 받는다(TUTR top-k 는 정렬되어 나옴).
입력: P [N,K,T,2] θ0 후보, Q [N,K,T,2] 전문가 후보, y [N,T,2]. K ≥ 5. 반환은 전부 [N] 텐서(기울기 없음)."""
import torch

EPS_REL = 1e-4


@torch.no_grad()
def cx_fuse_traj(P, Q, m, rho=1.0):
    """(12-06 ① 칸 m개) msel.fuse_m 과 같은 융합. θ0 상위 5−m 유지, 문턱 = θ0 후보 #(5−m+1) 종점의 유지 집합까지 거리,
    통과한 전문가 후보를 점수 순으로 뒤 칸부터(5번째 칸 ← 첫 통과) 채움, 못 채운 칸은 θ0 후보 유지. 반환 F [N,5,T,2], ok [N,K], rk [N,K]."""
    P, Q = P.float(), Q.float(); N = P.shape[0]; ar = torch.arange(N, device=P.device)
    kp = P[:, :5 - m]; ke = kp[:, :, -1]
    d0 = (P[:, 5 - m, -1, None] - ke).norm(dim=-1).min(-1).values
    dq = (Q[:, :, -1, None] - ke[:, None]).norm(dim=-1).min(-1).values
    ok = dq >= d0[:, None] * (rho * (1.0 - EPS_REL)); rk = torch.cumsum(ok.long(), 1) * ok.long()
    fill = [P[:, 5 - m + i] for i in range(m)]
    for t in range(1, m + 1):
        ht = (rk == t).any(1); jt = (rk == t).float().argmax(1)
        fill[m - t] = torch.where(ht[:, None, None], Q[ar, jt], fill[m - t])
    return torch.cat([kp, torch.stack(fill, 1)], 1), ok, rk, d0


@torch.no_grad()
def cx_fuse_seq(P, Q, m, rho=1.0):
    """(12-06 ① 수리) msel.fuse_seq 와 같은 칸별 순차 융합. 반환 F [N,5,T,2], sel [N,m](칸에 들어간 전문가 후보 번호, θ0 유지면 -1), ok0 [N,K](첫 칸 통과), th0 [N]."""
    P, Q = P.float(), Q.float(); N, K = P.shape[0], Q.shape[1]; ar = torch.arange(N, device=P.device)
    S = [P[:, k] for k in range(5 - m)]; used = torch.zeros(N, K, dtype=torch.bool, device=P.device); sel = []; ok0 = th0 = None
    for i in range(m):
        E = torch.stack([x[:, -1] for x in S], 1); pi = P[:, 5 - m + i]
        th = (pi[:, -1, None] - E).norm(dim=-1).min(-1).values
        dq = (Q[:, :, -1, None] - E[:, None]).norm(dim=-1).min(-1).values
        ok = (dq >= th[:, None] * (rho * (1.0 - EPS_REL))) & ~used; has = ok.any(1); j = ok.float().argmax(1)
        if i == 0: ok0, th0 = ok, th
        used = used | (F_onehot(j, K).bool() & has[:, None]); sel.append(torch.where(has, j, torch.full_like(j, -1)))
        S.append(torch.where(has[:, None, None], Q[ar, j], pi))
    return torch.stack(S, 1), torch.stack(sel, 1), ok0, th0


def F_onehot(j, K):
    return torch.nn.functional.one_hot(j, K)


@torch.no_grad()
def cx_terms_traj(P, Q, y, rho=1.0, m=1):
    """rho = 통과 여유(학습 손실의 ρ; 평가·채굴·융합은 1.0). 통과 조건 d(q_j) ≥ rho·(1-EPS_REL)·d(p5).
    m = 전문가 칸 수(12-06 ①). m=1 은 아래 기존 식 그대로, m>1 은 cx_terms_traj_m."""
    if int(m) > 1:
        return cx_terms_traj_m(P, Q, y, rho=rho, m=int(m))
    P, Q, y = P.float(), Q.float(), y.float()
    N = P.shape[0]
    aP = (P - y[:, None]).norm(dim=-1).mean(-1); aQ = (Q - y[:, None]).norm(dim=-1).mean(-1)         # [N,K] ADE
    top4 = P[:, :4, -1]                                                                              # [N,4,2] 종점
    d5 = (P[:, 4, -1, None] - top4).norm(dim=-1).min(-1).values                                      # δ(x)
    dq = (Q[:, :, -1, None] - top4[:, None]).norm(dim=-1).min(-1).values                             # [N,K]
    ok = dq >= d5[:, None] * (rho * (1.0 - EPS_REL)); has = ok.any(1); first = ok.float().argmax(1)
    a = aP[:, :4].min(1).values; c = aP[:, 4]
    b = torch.where(has, aQ.gather(1, first[:, None]).squeeze(1), c)
    r = torch.minimum(a, b); e0 = torch.minimum(a, c)
    D = (y[:, -1, None] - top4).norm(dim=-1).min(-1).values; U = D >= d5
    aQm = torch.where(ok, aQ, torch.full_like(aQ, float("inf"))); sstar = aQm.argmin(1)                # (12-06 방안 A) 통과 후보 중 정답 기준 최선
    bstar = torch.where(has, aQ.gather(1, sstar[:, None]).squeeze(1), c)
    return {"r": r, "a": a, "b": b, "c": c, "e0": e0, "G": (e0 - b).clamp(min=0), "L": (r - e0).clamp(min=0), "has": has, "U": U, "g": U & has,
            "s": first, "rank": first + 1, "d5": d5, "D": D, "ok": ok, "aQ": aQ, "sstar": sstar, "rstar": torch.minimum(a, bstar), "hit": (first == sstar) & has}


@torch.no_grad()
def cx_terms_traj_m(P, Q, y, rho=1.0, m=2):
    """(12-06 ①) 칸 m개 판. a = 유지 θ0(상위 5−m) 최소, c = 밀려난 θ0(하위 m) 최소, b = 융합 m칸(전문가 또는 못 채워 남은 θ0) 최소.
    s = 첫 통과 전문가 후보(5번째 칸에 들어감), U = 정답 종점이 유지 집합에서 d0 이상 떨어짐. 키는 m=1 판과 같다."""
    assert 2 <= m <= 4, m
    P, Q, y = P.float(), Q.float(), y.float()
    F, sel, ok, d0 = cx_fuse_seq(P, Q, m, rho=rho)                                                     # (12-06 ① 수리) 칸별 순차 규칙
    rk = None
    aP = (P - y[:, None]).norm(dim=-1).mean(-1); aQ = (Q - y[:, None]).norm(dim=-1).mean(-1); aF = (F - y[:, None]).norm(dim=-1).mean(-1)
    has = (sel >= 0).any(1); first = torch.where(sel[:, 0] >= 0, sel[:, 0], ok.float().argmax(1))     # s = 첫 칸(θ0 p_{6-m} 자리)에 들어간 전문가 후보
    a = aP[:, :5 - m].min(1).values; c = aP[:, 5 - m:5].min(1).values; b = aF[:, 5 - m:5].min(1).values
    r = torch.minimum(a, b); e0 = torch.minimum(a, c)
    ke = P[:, :5 - m, -1]; D = (y[:, -1, None] - ke).norm(dim=-1).min(-1).values; U = D >= d0
    aQm = torch.where(ok, aQ, torch.full_like(aQ, float("inf"))); sstar = aQm.argmin(1)
    bstar = torch.where(has, aQ.gather(1, sstar[:, None]).squeeze(1), c)
    return {"r": r, "a": a, "b": b, "c": c, "e0": e0, "G": (e0 - b).clamp(min=0), "L": (r - e0).clamp(min=0), "has": has, "U": U, "g": U & has,
            "s": first, "rank": first + 1, "d5": d0, "D": D, "ok": ok, "aQ": aQ, "sstar": sstar, "rstar": torch.minimum(a, bstar), "hit": (first == sstar) & has,
            "F": F, "sel": sel, "m": m}
