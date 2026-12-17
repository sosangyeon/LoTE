"""(2026-10-21 사용자 "LoRA r=2·4 를 증강 6 + 재표집으로") RHP 백본용 LoRA (Hu et al. 2021, arXiv 2106.09685 §4.1).
W = W0 + (α/r)·B·A, A ~ kaiming_uniform(a=√5)(loralib 와 같은 식), B = 0 → 시작 시 ΔW = 0.
대상: 모든 nn.Linear(.weight) · nn.MultiheadAttention 의 in_proj_weight(q·k·v 조각마다 따로 B·A) — out_proj 는 Linear 라서 Linear 쪽에서 처리.
제외(고정): LSTM·임베딩·LayerNorm·bias·그 밖 매개변수 전부. r 은 min(d_out, d_in) 을 넘지 않게 자른다(예: 출력 1 차원 층).
구현 = torch.nn.utils.parametrize(원본 W0 = parametrizations.weight.original, requires_grad False).
병합 저장 = 원래 state_dict 키 그대로 W0 + ΔW 를 넣은 사전 → 기존 평가기·load_backbone 이 그대로 읽음."""
import math
import torch
import torch.nn as nn
from torch.nn.utils import parametrize


class _LoRA(nn.Module):
    def __init__(self, d_out, d_in, r, alpha, device=None):
        super().__init__()
        self.r = int(min(r, d_out, d_in)); self.scale = float(alpha) / float(r)
        self.A = nn.Parameter(torch.empty(self.r, d_in, device=device)); self.B = nn.Parameter(torch.zeros(d_out, self.r, device=device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def delta(self):
        return self.scale * (self.B @ self.A)

    def forward(self, W):
        return W + self.delta().to(W.dtype)


class _LoRAQKV(nn.Module):
    """in_proj_weight [3E, E] → q·k·v 조각마다 따로 B·A."""
    def __init__(self, E, r, alpha, device=None):
        super().__init__()
        self.q, self.k, self.v = (_LoRA(E, E, r, alpha, device) for _ in range(3))

    def forward(self, W):
        return W + torch.cat([self.q.delta(), self.k.delta(), self.v.delta()], 0).to(W.dtype)


def apply_lora(module, r, alpha):
    """module 의 매개변수를 전부 고정한 뒤 LoRA 를 붙인다. 반환 = [(이름, 종류, r_eff, LoRA 매개변수 수)]."""
    for p in module.parameters(): p.requires_grad_(False)
    targets = []
    for name, m in module.named_modules():
        if isinstance(m, nn.Linear): targets.append((name, m, "linear"))
        elif isinstance(m, nn.MultiheadAttention):
            assert m._qkv_same_embed_dim and m.in_proj_weight is not None, name
            targets.append((name, m, "mha_in_proj"))
    rep = []
    for name, m, kind in targets:
        if kind == "linear":
            d_out, d_in = m.weight.shape; p = _LoRA(d_out, d_in, r, alpha, m.weight.device); parametrize.register_parametrization(m, "weight", p)
            rep.append((name + ".weight", kind, p.r, sum(q.numel() for q in p.parameters())))
        else:
            E = m.embed_dim; p = _LoRAQKV(E, r, alpha, m.in_proj_weight.device); parametrize.register_parametrization(m, "in_proj_weight", p)
            rep.append((name + ".in_proj_weight", kind, p.q.r, sum(q.numel() for q in p.parameters())))
    return rep


def lora_params(module):
    return [p for n, p in module.named_parameters() if ".parametrizations." in n and not n.endswith(".original")]


def lora_state(module):
    return {n: p.detach().cpu().clone() for n, p in module.named_parameters() if ".parametrizations." in n and not n.endswith(".original")}


def _rget(obj, dotted):
    for a in dotted.split("."): obj = getattr(obj, a)
    return obj


def merged_state(module, std_keys):
    """원래 state_dict 키 순서 그대로, 매개변수화된 가중치는 W0 + ΔW 로 계산한 값."""
    with torch.no_grad():
        return {k: _rget(module, k).detach().clone() for k in std_keys}


def originals(module):
    """고정 원본 W0(매개변수화된 것) + 그 밖 고정 매개변수·버퍼 — 비트 동일 검사용."""
    out = {}
    for n, t in list(module.named_parameters()) + list(module.named_buffers()):
        if ".parametrizations." in n and not n.endswith(".original"): continue
        if ".parametrizations." in n: n = n.replace(".parametrizations.", ".")[: -len(".original")]   # 원래 이름으로(적용 전 스냅숏과 같은 키)
        elif n.startswith("parametrizations."): n = n[len("parametrizations."):][: -len(".original")]
        out[n] = t.detach().cpu().clone()
    return out
