"""(2026-10-10 RHP_ours_v7 이식 S5·S7) RHP × ours_v7 학습 루프 — QCNet_ours_v7 QCNetV7.training_step·on_train_start(R 워밍업)·configure_optimizers·QCNetKD 와 같은 절차의 RHP 판.
백본 손실 = 공식 train_shrp2 의 loss_g = lnll + (lcls−1.2)·100 + lg1 + lgoal/2 (NLLLoss_score·MSELoss2·MSELoss_goal 원 함수) — ego 표본만(vanilla RHP 학습과 같은 표본 집합)
+ CE_R + rv2_lam_dir·L_mod (rv2u_losses) [+ kd_lam·L_DirectGT (KDTeacher.loss)] + 0·Σ rv2 매개변수
옵티마이저 = Adam(백본 3 모듈 lr = --rhp_lr) + 변조 묶음(기본값 = 백본과 같은 lr·wd 0) + R 묶음(lr rv2_lr·wd 0). clip: 백본 모듈마다 10(공식) · R 1.0(참조)
R 워밍업(rv2_warmup epoch): 백본·변조 고정, R 사본만 Adam(rv2_warm_lr), 후보 + GT 슬롯 CE, clip 1.0, 끝나면 복사 (QCNet on_train_start 와 같은 식)
best = val minADE@6 (ego, 변조 켬, revive ValMinADE6 와 같은 식). 저장 = best_*/last_* (gda·f·g·rv2) + v7.json
사용: python rhp_v7_train.py --ds <ds> --arm <Base|Tobs|DirectGT> --out <dir> --epochs N --init_dir <revive_v600 ckpt> [참조 --rv2*/--kd_* 인자] [--kd_slot index] [--max_batches n]"""
import sys, json, time, math, random, argparse
from pathlib import Path
from argparse import Namespace
RQ = Path("/media/user/서도현7/RHP_ours_v7"); sys.path.insert(0, str(RQ / "run"))
import rhp_v7_core as C                                                                            # noqa: E402
import numpy as np                                                                                 # noqa: E402
import torch                                                                                       # noqa: E402
import torch.nn.functional as F                                                                    # noqa: E402
TS = C.TS

ap = argparse.ArgumentParser(add_help=False)
for act in C.ref_arg_actions():
    ap._add_action(act)
ap.add_argument("--ds", required=True); ap.add_argument("--arm", required=True, choices=["Base", "Tobs", "DirectGT", "Van"]); ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, required=True); ap.add_argument("--init_dir", required=True); ap.add_argument("--rhp_lr", type=float, default=1e-4)
ap.add_argument("--seed", type=int, default=2024); ap.add_argument("--kd_slot", default="", choices=["", "index"]); ap.add_argument("--max_batches", type=int, default=0)
ap.add_argument("--ego_bs", type=int, default=128)
ap.add_argument("--item_cache", type=int, default=0, help="(2026-10-11) 1 = 공식 로더 출력 저장본 사용(0 = 옛 동작)")
ap.add_argument("--threads", type=int, default=0, help="(2026-10-11) >0 이면 torch CPU 스레드 수 제한")
ap.add_argument("--extra_best", type=int, default=0, help="(2026-10-11 사용자 'minade6·ade1·top1% 기준 베스트·last 4개로 베스트 기준을 정하자') 1 = val ADE@1(π 1위)·Top1%@5 기준 best 도 따로 저장(best_ade1_*·best_top1_*). 0 = 옛 동작")
ap.add_argument("--v7_g_fixed", type=int, default=0, help="(2026-10-17 사용자 RHP B·N2) 1 = RV2U 잔차 계수 g 를 1.0 고정(학습 끔·옵티마이저 제외). 기본 0 = 기존")
ap.add_argument("--v7_sel_best", type=int, default=0, help="(2026-10-17 RHP N2) 1 = 매 epoch 선정 데이터 동적 표본 ADE@1(selc_ADE1_dyn) 최소 epoch 을 ckpt/bestsel_* 로 저장(동률 → 이른 epoch). 선정 데이터 = val(+ --v7_sel_scene 이 있으면 그 장면, n_dyn 가중). 기본 0 = 기존")
ap.add_argument("--v7_sel_scene", default="", help="(2026-10-17 RHP N2) 장면 pkl(사용자 10-17: remain 은 LIS_ny 에서만 → data_p50/lis_ny/scene_remain.pkl 만) — 매 epoch 이 장면들의 ADE@1·minADE@5(π 순서) 를 val.jsonl 에 sel_* 로 기록. 빈 값 = 기존")
ap.add_argument("--v7_save_all", type=int, default=0, help="(2026-10-17 RHP N2) 1 = 매 epoch 체크포인트 저장(ep<epoch>_*). 기본 0 = 기존")
ap.add_argument("--v7_resamp", type=int, default=0, help="(2026-10-19 사용자 '표 2 판 + 재표집만', 장면 가중 A안) 1 = GALTraj RHP 재표집(train_rhp_gal.py GAL_RESAMP=1 과 같은 TailResampler·method.yaml resamp): 매 epoch 끝 현재 모델로 학습 ego 전체 minADE@6(m) → 가중치 갱신, 장면 가중 = 장면 안 ego 가중치 평균, 장면 수만큼 복원 추출(첫 epoch 균등). R 워밍업은 그대로. 기본 0 = 기존")
ap.add_argument("--v7_rs_max_weight", type=float, default=None, help="(2026-10-20 사용자 RHP LIS_ny A1) 재표집 최대 가중치 덮어쓰기. 기본 None = spec(method.yaml resamp.max_weight) 그대로")
ap.add_argument("--v7_lora_r", type=int, default=0, help="(2026-10-21 사용자 LoRA) >0 = 백본(gda·gen·foe) 전부 고정 + 모든 nn.Linear·MultiheadAttention in_proj(q·k·v 따로)에 LoRA(rank r, run/rhp_lora.py). 백본 옵티마이저 묶음 = LoRA A·B 만. 저장 = W0+ΔW 병합(기존 키) + <prefix>_lora.pt. 기본 0 = 기존")
ap.add_argument("--v7_lora_parts", default="g,f,gda", help="(2026-12-08) LoRA 붙일 부분(쉼표, g·f·gda). 기본 = 셋 다(기존). 나머지 부분은 고정만")
ap.add_argument("--v7_lora_alpha", type=float, default=2.0, help="(2026-10-21) LoRA 배율 α (ΔW·α/r). --v7_lora_r 0 이면 쓰지 않음")
ap.add_argument("--kd_teacher_prefix", default="last", choices=["last", "best"], help="(2026-10-11 사용자 'teacher best model') DirectGT teacher 로 읽을 Base 체크포인트(기본 last = 옛 동작)")
ap.add_argument("--v7_tw", type=float, default=0.0, help="(2026-10-21 사용자 '꼬리 표본만 손실 가중 + 나머지는 teacher 에 묶기') >0 = 꼬리 가중 모드: 매 epoch 현재 모델로 학습 ego minADE@6 상위 spec tail_ratio(재표집 채굴과 같은 식, 첫 epoch = 시작 모델) → 꼬리 ego 의 공식 회귀 손실 × w · KD 끔, 나머지 ego 회귀 × 1 · KD 켬. 표집은 균등. 기본 0 = 기존")
ap.add_argument("--v7_traj_kd", type=float, default=0.0, help="(2026-10-21 사용자 '궤적 좌표를 teacher 에 묶기') >0 = --v7_tw 와 함께: 꼬리 아닌 ego 의 예측 궤적(모드 번호 대응, xy, 미래 유효 구간)을 고정 teacher 궤적에 L2 거리로 묶는 항 × λ_traj 를 손실에 더함. 기본 0 = 기존")
ap.add_argument("--v7_tw_check", type=int, default=0, help="(2026-10-21) >0 = 꼬리 가중 모드에서 처음 n 배치마다 원 손실 vs 가중 손실(w 전부 1)·kd.loss vs kd_rows 평균 차이를 tw_check.jsonl 에 기록(검증용). 기본 0")
ap.add_argument("--v7_van", type=int, default=0, help="(2026-10-22 사용자 'vanilla 위 순수 (1+3)') 1 = vanilla 모드(--arm Van 과 함께): 위험 모듈 R·변조(rv2/rv2u)·R 워밍업·KD 없음 — RHPV7(cache_only, 이웃 자기예측 끔) 순전파 = 공식 vanilla 순전파, 손실 = 공식 loss_g 만, 옵티마이저 = 백본(LoRA 면 A·B)만, 저장에 rv2 없음, val.jsonl epoch 0 에도 π 지표 + 평가기 dyn 표본 지표(*_dyn), data.json(데이터 식별자). 기본 0 = 기존")
ap.add_argument("--v7_lora_init", default="", help="(2026-12-04 s300 SPEC 3) 직전 라운드 LoRA 상태 파일(<prefix>_lora.pt). 주면 같은 θ0 위에 LoRA 를 붙인 직후 A·B 를 이 파일 값으로 덮어 이어서 학습(키·모양 전부 일치 assert). 빈 값 = 기존(B=0 시작)")
ap.add_argument("--v7_best_dyn", type=int, default=0, help="(2026-12-04 s300 SPEC 0) 1 = best 기준을 val_minADE5_dyn(평가기와 같은 dyn 표본: 미래 경로 >= MINP)으로. --v7_van 1·RHP_BEST=minade5 와 함께. 기본 0 = 기존(val ego 전부)")
ap.add_argument("--v7_best_e0", type=int, default=0, help="(2026-12-04 s300 SPEC 0) 1 = 학습 전 상태(epoch 0)도 best 후보: 학습 전 val 기록으로 best 를 초기화하고 ckpt/best_* 저장. 기본 0 = 기존")
ap.add_argument("--cx", type=int, default=0, help="(2026-12-07) 1 = ours_v1 보완 전문가(손실 β·λL·ρ, val r, best = val_cx_r, 재표집 오차 = r). 0 = 원본과 같음")
ap.add_argument("--cx_beta", type=float, default=0.5); ap.add_argument("--cx_lamL", type=float, default=1.0); ap.add_argument("--cx_rho", type=float, default=0.95)
ap.add_argument("--v7_save_lora_all", type=int, default=0, help="(2026-12-04 s300, NTFS 파일 수 절약) 1 = 매 epoch LoRA 상태만 저장(ckpt/ep<epoch>_lora.pt, 병합 가중치는 best·last 만). 기본 0 = 기존")
v7 = ap.parse_args()
_S300_KEYS = ("v7_lora_init", "v7_best_dyn", "v7_best_e0", "v7_save_lora_all")                      # (2026-12-04) 기본값이면 v7.json 에 안 넣음(기존과 같은 내용)
VAN = int(v7.v7_van) > 0                                                                            # (2026-10-22) 기본 0 = 기존 경로 그대로
assert VAN == (v7.arm == "Van"), "--v7_van 1 ⇔ --arm Van"
assert not (v7.v7_lora_init or int(v7.v7_save_lora_all)) or int(v7.v7_lora_r) > 0, "--v7_lora_init·--v7_save_lora_all 은 --v7_lora_r > 0 과 함께"
assert not (int(v7.v7_best_dyn) or int(v7.v7_best_e0)) or VAN, "--v7_best_dyn·--v7_best_e0 는 van 모드 전용"
if VAN: assert not v7.rv2_ckpt and v7.kd_mode in ("none", "") and not int(v7.v7_g_fixed) and float(v7.v7_tw) == 0 and float(v7.v7_traj_kd) == 0 and not int(v7.v7_sel_best) and not v7.v7_sel_scene, "van 모드: R·KD·꼬리 가중·g 고정·T_obs 선정 인자 금지"
if v7.threads > 0: torch.set_num_threads(v7.threads)
if v7.kd_mode not in ("none", ""): assert v7.kd_slot == "index", "DirectGT 모드 대응 = index (사용자 결정 D8 과 같은 뜻, RHP 는 측정 후 결정)"
OUT = Path(v7.out); (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
random.seed(v7.seed); np.random.seed(v7.seed); torch.manual_seed(v7.seed)
dev = torch.device("cuda")
model = C.RHPV7(v7.ds, v7=v7, device=dev, cache_only=VAN); model.load_backbone(v7.init_dir); model = model.to(dev)
if VAN: model.nb_src = "none"                                                                       # (2026-10-22) R 이 없으니 이웃 자기예측(추가 순전파)도 끔 — 훅은 rv2 None 이면 d 없이 원 forward
rv2 = model.rv2
if int(v7.v7_g_fixed):                                                                             # (2026-10-17) QCNet --v7_g_fixed 와 같은 처리
    rv2.mod.g.data.fill_(1.0); rv2.mod.g.requires_grad_(False); print(f"[rhp-v7] ★ g 고정(v7_g_fixed) — rv2.mod.g = {float(rv2.mod.g):.4f}, requires_grad {rv2.mod.g.requires_grad}", flush=True)
# 적재 검증: 백본 = init · R = 사전학습 파일
_rk = torch.load(v7.rv2_ckpt, map_location="cpu", weights_only=False)["field"] if not VAN else None
AUD = {"init_dir": v7.init_dir, "rv2_ckpt": v7.rv2_ckpt,
       "R_vs_file_max_abs": max(float((rv2.R.state_dict()[k].float().cpu() - v.float()).abs().max()) for k, v in _rk.items() if k in rv2.R.state_dict() and v.numel()) if not VAN else None,
       "R_missing_from_file": sorted(k for k in rv2.R.state_dict() if k not in _rk) if not VAN else None}
if VAN: AUD["van"] = "R·변조 없음(vanilla 모드) — R 항목 NA"
for mm, s in ((model.gen, "g"), (model.foe, "f"), (model.gda, "gda")):
    sd0 = torch.load(Path(v7.init_dir) / f"best_{s}.tar", map_location="cpu")
    AUD[f"bb_{s}_vs_init_max_abs"] = max(float((mm.state_dict()[k].float().cpu() - v.float()).abs().max()) for k, v in sd0.items() if v.numel())
(OUT / "load_audit.json").write_text(json.dumps(AUD, ensure_ascii=False, indent=1)); print(f"[rhp-v7] 적재 검증 {AUD}", flush=True)
LORA = int(v7.v7_lora_r) > 0                                                                       # (2026-10-21 사용자 LoRA) 기본 끔 = 기존 경로 그대로
if LORA:
    import rhp_lora as LR                                                                          # noqa: E402
    LSTD = {s: list(m_.state_dict().keys()) for m_, s in ((model.gen, "g"), (model.foe, "f"), (model.gda, "gda"))}
    LORIG0 = {s: LR.originals(m_) for m_, s in ((model.gen, "g"), (model.foe, "f"), (model.gda, "gda"))}
    LPARTS = tuple(x for x in v7.v7_lora_parts.split(",") if x); assert LPARTS and set(LPARTS) <= {"g", "f", "gda"}, v7.v7_lora_parts   # (2026-12-08) 기본 = 셋 다
    assert not v7.v7_lora_init or set(LPARTS) == {"g", "f", "gda"}, "--v7_lora_init 은 전체 부분 전제"
    for m_, s in ((model.gen, "g"), (model.foe, "f"), (model.gda, "gda")):
        if s not in LPARTS:
            for q_ in m_.parameters(): q_.requires_grad_(False)                             # LoRA 안 붙는 부분 = 고정만
    LREP = {s: LR.apply_lora(m_, int(v7.v7_lora_r), float(v7.v7_lora_alpha)) for m_, s in ((model.gen, "g"), (model.foe, "f"), (model.gda, "gda")) if s in LPARTS}
    model = model.to(dev)
    _ln = {s: sum(x[3] for x in r_) for s, r_ in LREP.items()}; _bn = sum(q.numel() for v_ in LORIG0.values() for q in v_.values())
    _LINIT = {}
    if v7.v7_lora_init:                                                                            # (2026-12-04 s300 SPEC 3) 직전 라운드 LoRA A·B 적재(같은 θ0 위) — 키·모양 전부 일치, 적재 뒤 값 비트 동일 확인
        _li = torch.load(v7.v7_lora_init, map_location="cpu"); assert set(_li) == {"g", "f", "gda"}, set(_li)
        for m_, s in ((model.gen, "g"), (model.foe, "f"), (model.gda, "gda")):
            _cur = {n_: p for n_, p in m_.named_parameters() if ".parametrizations." in n_ and not n_.endswith(".original")}
            assert set(_cur) == set(_li[s]), (s, sorted(set(_cur) ^ set(_li[s]))[:5])
            with torch.no_grad():
                for n_, p in _cur.items():
                    assert p.shape == _li[s][n_].shape, (s, n_, tuple(p.shape), tuple(_li[s][n_].shape)); p.copy_(_li[s][n_].to(p.device, p.dtype))
            assert all(torch.equal(v_, _li[s][k_]) for k_, v_ in LR.lora_state(m_).items()), s
        _LINIT = {"lora_init": str(v7.v7_lora_init), "lora_init_sha256": __import__("hashlib").sha256(open(v7.v7_lora_init, "rb").read()).hexdigest(),
                  "lora_init_B_fro_norm": {s: float(sum(float(v_.float().norm() ** 2) for k_, v_ in _li[s].items() if k_.endswith(".B")) ** 0.5) for s in ("g", "f", "gda")}}
        print(f"[rhp-v7] ★ LoRA 상태 적재(v7_lora_init) {v7.v7_lora_init} — B 노름 {_LINIT['lora_init_B_fro_norm']}", flush=True)
    (OUT / "lora_meta.json").write_text(json.dumps({"r": int(v7.v7_lora_r), "alpha": float(v7.v7_lora_alpha), "parts": list(LPARTS), "lora_params": _ln, "lora_params_total": sum(_ln.values()), "frozen_backbone_numel": _bn,
                                                    "targets": {s: [list(x) for x in r_] for s, r_ in LREP.items()}, **_LINIT}, ensure_ascii=False, indent=1))
    print(f"[rhp-v7] ★ LoRA r {v7.v7_lora_r} α {v7.v7_lora_alpha} — 대상 {sum(len(r_) for r_ in LREP.values())}개 · LoRA 매개변수 {_ln} (합 {sum(_ln.values())}) · 백본 고정", flush=True)

# DirectGT teacher
kd = None
if v7.kd_mode == "direct":
    class RHPKD(C.KDTeacher):
        def __init__(self, tdir, tau, gamma):
            self.mode, self.tau, self.gamma = "direct", float(tau), float(gamma); self.O, self.P, self.mm, self.slot = C.H, C.P, None, "index"
            tv = Namespace(**{**json.loads((Path(tdir) / "v7.json").read_text()), "kd_mode": "none", "kd_teacher_dir": ""})
            t = C.RHPV7(v7.ds, v7=tv, device=dev); t.load_backbone(Path(tdir) / "ckpt", v7.kd_teacher_prefix)                       # tdir = Base 실행 폴더(v7.json·ckpt/last_*)
            t.rv2.load_state_dict(torch.load(Path(tdir) / f"ckpt/{v7.kd_teacher_prefix}_rv2.pt", map_location="cpu"))
            for p_ in t.parameters(): p_.requires_grad_(False)
            self.model = t.to(dev).eval(); assert self.model.nb_src == "selfpred", "teacher = Base(selfpred)"
            self.rv2, self.head, self.rk = self.model.rv2, None, {"ckpt": str(tdir)}; self.rhp_eval, self.n_fwd, self._sctx = False, 0, None
            print(f"[rhp-v7] DirectGT teacher = {tdir} {v7.kd_teacher_prefix} (고정·eval) · γ {gamma} · τ {tau} · 모드 대응 index", flush=True)

        @torch.no_grad()
        def scores(self, data, _n, _m, closest, R, top):
            batch, gidx, sd = data; self.model.eval()
            out = self.model(batch, gidx, sd); tc = self.model._last; self.model._last = None
            assert tc is not None and torch.equal(tc["idx"], self._sctx["idx"]), "teacher·student ego 행 불일치"
            self.n_fwd += 1; self.last_top = top
            if float(v7.v7_traj_kd) > 0: self.last_traj = out["predicted_trajectory"][tc["idx"]][..., 0:2].float()   # (2026-10-21 --v7_traj_kd) teacher 궤적(고정, no grad)
            return out["logit"][tc["idx"]].float().gather(1, top)
    kd = RHPKD(v7.kd_teacher_dir, v7.kd_tau, v7.kd_gamma)

bb = [p for m_ in (model.gda, model.foe, model.gen) for p in m_.parameters()] if not LORA else [p for m_ in (model.gda, model.foe, model.gen) for p in LR.lora_params(m_)]
if LORA: assert not any(p.requires_grad for m_ in (model.gda, model.foe, model.gen) for n_, p in m_.named_parameters() if not (".parametrizations." in n_ and not n_.endswith(".original"))), "LoRA 판: 백본 원본이 학습 대상"
groups = [{"params": bb}, {"params": [q for q in rv2.mod.parameters() if q.requires_grad]}, {"params": list(rv2.R.parameters()), "lr": float(v7.rv2_lr), "weight_decay": 0.0}] if not VAN else [{"params": bb}]
opt = torch.optim.Adam(groups, lr=float(v7.rhp_lr))
_optp = {id(q) for g_ in opt.param_groups for q in g_["params"]}
_miss = [n_ for n_, q in model.named_parameters() if q.requires_grad and id(q) not in _optp]
assert not _miss, f"옵티마이저에 없는 매개변수: {_miss[:8]}"
if not VAN: print(f"[rhp-v7] 옵티마이저 등록: 백본 {len(bb)} · 변조 {len(groups[1]['params'])} · R {len(groups[2]['params'])} (전 매개변수 포함 확인) · lr {v7.rhp_lr} 고정", flush=True)
else:                                                                                               # (2026-10-22 van) 옵티마이저 = 백본 묶음 하나뿐(LoRA 면 A·B 만) — 이름 목록 assert·sha 기록
    _OPTN = sorted(n_ for n_, q in model.named_parameters() if id(q) in _optp)
    assert len(_OPTN) == len(_optp) == len(bb), (len(_OPTN), len(_optp), len(bb))
    if LORA: assert all(".parametrizations." in n_ and n_.rsplit(".", 1)[-1] in ("A", "B") for n_ in _OPTN), [n_ for n_ in _OPTN if not n_.endswith((".A", ".B"))][:5]
    print(f"[rhp-v7] (van) 옵티마이저 등록: 백본 묶음 {len(bb)}개{' = LoRA A·B 만' if LORA else ''} (R·변조 없음, 전 학습 매개변수 포함 확인) · lr {v7.rhp_lr} 고정", flush=True)

sd_tr = C.SceneData(RQ / f"{C.DATA}/{v7.ds}/scene_train.pkl", v7.ego_bs); sd_va = C.SceneData(RQ / f"{C.DATA}/{v7.ds}/scene_val.pkl", v7.ego_bs)
sd_sel = C.SceneData(Path(v7.v7_sel_scene), v7.ego_bs) if v7.v7_sel_scene else None
assert sd_sel is None or int(v7.v7_sel_best), "--v7_sel_scene 은 --v7_sel_best 1 과 함께"
if v7.item_cache:                                                                                 # (2026-10-11 사용자 (a)) 공식 로더 출력 저장본(비트 동일 KPI: kpi/kpi_rhp_v7_cache.json)
    C.build_item_cache(sd_tr, RQ / f"{C.DATA}/{v7.ds}/scene_train_items.pkl"); C.build_item_cache(sd_va, RQ / f"{C.DATA}/{v7.ds}/scene_val_items.pkl")
    if sd_sel is not None: C.build_item_cache(sd_sel, Path(str(v7.v7_sel_scene)[:-4] + "_items.pkl"))
LOG = open(OUT / "steps.jsonl", "a"); VAL = open(OUT / "val.jsonl", "a")
(OUT / "v7.json").write_text(json.dumps({k: v for k, v in vars(v7).items() if (VAN or k != "v7_van") and (k not in _S300_KEYS or v not in ("", 0))}, ensure_ascii=False, indent=1))   # (2026-10-22) 기본 판 v7.json 은 v7_van 키 없이(기존과 같은 내용)
if VAN:                                                                                            # (2026-10-22 van) 데이터 식별자(v7.json 은 인자만 — ① vs 전문가 argv 차이 = out 만 유지)
    _sp = {s: RQ / f"{C.DATA}/{v7.ds}/scene_{s}.pkl" for s in ("train", "val")}
    (OUT / "data.json").write_text(json.dumps({"RHP_DATA": C.DATA, **{f"scene_{s}": {"path": str(p), "realpath": str(p.resolve()), "bytes": p.stat().st_size, "mtime": time.strftime("%F %T", time.localtime(p.stat().st_mtime))} for s, p in _sp.items()},
                                               "n_train_ego": int(sd_tr.role.sum()), "n_train_scene": len(sd_tr.scenes), "n_val_ego": int(sd_va.role.sum())}, ensure_ascii=False, indent=1))

RSM = None                                                                                          # (2026-10-19) --v7_resamp 1 일 때만: ego 가중치·장면 대응
if int(v7.v7_resamp):
    sys.path.insert(0, str(RQ / "FEND_GALTraj"))
    from predictor.tutr.galtraj_resampling import TailResampler, ResampleConfig                   # noqa: E402  (train_rhp_gal.py 와 같은 파일·같은 spec 값)
    from predictor.percycle.spec import load_spec                                                  # noqa: E402
    _rs = load_spec().m["resamp"]; assert str(_rs.get("boost_mode", "add")) == "add", _rs
    _rcfg = ResampleConfig(tail_ratio=_rs["tail_ratio"], mine_num_k=_rs["mine_num_k"], weight_decay=_rs["weight_decay"], tail_boost=_rs["tail_boost"],
                           min_weight=_rs["min_weight"], max_weight=(_rs["max_weight"] if v7.v7_rs_max_weight is None else float(v7.v7_rs_max_weight)), normalize_mean_to_one=True)
    _eg = sd_tr.role.nonzero(as_tuple=False).squeeze(-1); _epos = torch.full((len(sd_tr.role),), -1, dtype=torch.long); _epos[_eg] = torch.arange(len(_eg))
    _sce = [[int(_epos[i]) for i in s if int(sd_tr.role[i]) == 1] for s in sd_tr.scenes]
    assert all(len(e) > 0 for e in _sce), "ego 없는 장면"
    RSM = {"res": TailResampler(len(_eg), _rcfg), "epos": _epos, "sce": _sce, "prev": None, "seen": set()}
    RSM["sw"] = lambda: torch.tensor([float(RSM["res"].weights[e].mean()) for e in RSM["sce"]], dtype=torch.double)
    (OUT / "rs_meta.json").write_text(json.dumps({"resamp": vars(_rcfg), "n_ego": len(_eg), "n_scene": len(_sce), "scene_ego_hist": {str(k): sum(len(e) == k for e in _sce) for k in sorted({len(e) for e in _sce})},
                                                  "scene_rule": "A = 장면 안 ego 가중치 평균, 장면 수만큼 복원 추출, 첫 epoch 균등", "spec": str(RQ / "FEND_GALTraj/experiments/spec/method.yaml")}, ensure_ascii=False, indent=1))
    print(f"[rhp-v7] ★ 재표집 켬(v7_resamp) — ego {len(_eg)} · 장면 {len(_sce)} · {vars(_rcfg)}", flush=True)

TWS = None                                                                                          # (2026-10-21) --v7_tw > 0 일 때만: 꼬리 ego 집합(매 epoch 채굴)
assert float(v7.v7_traj_kd) == 0 or float(v7.v7_tw) > 0, "--v7_traj_kd 는 --v7_tw 와 함께(꼬리 ego 제외 집합이 필요)"
if float(v7.v7_tw) > 0:
    assert not int(v7.v7_resamp), "--v7_tw 와 --v7_resamp 는 함께 쓰지 않음(가중 중복)"
    assert kd is not None, "--v7_tw 는 DirectGT(KD) 와 함께"
    sys.path.insert(0, str(RQ / "FEND_GALTraj"))
    from predictor.percycle.spec import load_spec as _ls                                           # noqa: E402
    import rhp_tw_loss as TW                                                                       # noqa: E402
    _tr = float(_ls().m["resamp"]["tail_ratio"])
    _eg = sd_tr.role.nonzero(as_tuple=False).squeeze(-1); _epos = torch.full((len(sd_tr.role),), -1, dtype=torch.long); _epos[_eg] = torch.arange(len(_eg))
    TWS = {"epos": _epos, "n": len(_eg), "k": max(1, int(math.ceil(_tr * len(_eg)))), "ratio": _tr, "mask": torch.zeros(len(_eg), dtype=torch.bool), "prev": None, "seen": set()}
    (OUT / "tw_meta.json").write_text(json.dumps({"w": float(v7.v7_tw), "tail_ratio": _tr, "n_ego": TWS["n"], "k": TWS["k"], "rule": "꼬리 = 현재 모델 학습 ego minADE@6 상위 k(TailResampler.update_from_errors 와 같은 topk), 첫 epoch = 시작 모델. 꼬리: 회귀×w·KD 끔 / 나머지: 회귀×1·KD 켬. 분모 = 원본 그대로"}, ensure_ascii=False, indent=1))
    print(f"[rhp-v7] ★ 꼬리 가중(v7_tw) w {v7.v7_tw} — ego {TWS['n']} · 꼬리 k {TWS['k']} (tail_ratio {_tr})", flush=True)


@torch.no_grad()
def tw_mine(tag):
    """(2026-10-21) rs_mine 과 같은 오차 식(학습 ego 전체 minADE@6, m) → 상위 k = 꼬리 집합(다음 epoch 손실 가중에 씀)."""
    t0 = time.time(); model.eval(); err = torch.full((TWS["n"],), float("nan"))
    for gidx, batch in C.make_loader(sd_tr, False, 0, workers=8):
        out = model(batch, gidx, sd_tr); c = model._last; model._last = None
        if c is None: continue
        ic = c["idx"].cpu(); fut, mask = batch[1][ic].to(dev).float(), batch[2][ic].to(dev).float()
        d = (out["predicted_trajectory"][c["idx"]][..., 0:2] - fut[:, None]).norm(dim=-1) * C.FT
        err[TWS["epos"][gidx[ic]]] = ((d * mask[:, None]).sum(-1) / mask.sum(-1)[:, None]).min(1)[0].float().cpu()
    model.train()
    assert bool(torch.isfinite(err).all()), "꼬리 채굴 오차에 비유한/누락 ego"
    topk = torch.topk(err, k=TWS["k"], largest=True); ti = set(topk.indices.tolist())
    TWS["mask"] = torch.zeros(TWS["n"], dtype=torch.bool); TWS["mask"][topk.indices] = True
    prev = TWS["prev"]; TWS["seen"] |= ti; TWS["prev"] = ti
    rec = {"tag": tag, "n": TWS["n"], "n_tail": len(ti), "tail_frac": len(ti) / TWS["n"], "tail_thr_m": float(topk.values.min()), "tail_err_mean_m": float(topk.values.mean()), "err_mean_m": float(err.mean()),
           "tail_overlap_prev": (len(ti & prev) / max(len(ti), 1)) if prev else None, "seen_frac": len(TWS["seen"]) / TWS["n"], "sec": round(time.time() - t0, 1)}
    with open(OUT / "tw_tail.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
    print(f"[rhp-v7] 꼬리 채굴 {tag} tail {len(ti)} ({rec['tail_frac']*100:.2f}%) thr {rec['tail_thr_m']:.3f} m · 꼬리 평균 {rec['tail_err_mean_m']:.3f} m ({rec['sec']}s)", flush=True)


@torch.no_grad()
def rs_mine(epoch):
    """(2026-10-19) train_rhp_gal.galtraj_mine 과 같은 식: 방금 끝난 epoch 의 모델(=last)로 학습 ego 전체 minADE@6(m, 6 모드 최소·mask 평균) → TailResampler 갱신."""
    t0 = time.time(); model.eval(); err = torch.full((len(RSM["res"].weights),), float("nan"))
    for gidx, batch in C.make_loader(sd_tr, False, 0, workers=8):
        out = model(batch, gidx, sd_tr); c = model._last; model._last = None
        if c is None: continue
        ic = c["idx"].cpu(); fut, mask = batch[1][ic].to(dev).float(), batch[2][ic].to(dev).float()
        if CX:                                                                                          # (12-07) 재표집 오차 = r (TUTR --cx_signal r 과 같음, 판정 ρ=1)
            _t0 = cx_theta0(batch, gidx, sd_tr); assert torch.equal(_t0[2], c["idx"]); model.eval()
            err[RSM["epos"][gidx[ic]]] = cx_terms(_t0[0], _t0[1], out["predicted_trajectory"][c["idx"]].float(), out["predicted_probability"][c["idx"]].float(), fut[..., 0:2], mask, rho=1.0)["r"].float().cpu()
            continue
        d = (out["predicted_trajectory"][c["idx"]][..., 0:2] - fut[:, None]).norm(dim=-1) * C.FT
        err[RSM["epos"][gidx[ic]]] = ((d * mask[:, None]).sum(-1) / mask.sum(-1)[:, None]).min(1)[0].float().cpu()
    model.train()
    assert bool(torch.isfinite(err).all()), "채굴 오차에 비유한/누락 ego"
    order = getattr(sd_tr, "last_order", None); sw_used = RSM["sw"]().numpy()
    dr = np.bincount(np.asarray(order), minlength=len(sw_used)) if order is not None else None
    corr = float(np.corrcoef(dr, sw_used)[0, 1]) if dr is not None and sw_used.std() > 0 else None
    tail_idx, thr = RSM["res"].update_from_errors(err)
    w = RSM["res"].weights.double(); ti = set(tail_idx.tolist()); prev = RSM["prev"]; RSM["seen"] |= ti; RSM["prev"] = ti; sw = RSM["sw"]()
    rec = {"epoch": epoch + 1, "n": int(w.numel()), "n_tail": len(ti), "tail_thr_m": float(thr), "err_mean_m": float(err.mean()), "ess": float(w.sum() ** 2 / (w ** 2).sum()),
           "w_max": float(w.max()), "w_med": float(w.median()), "w_mean": float(w.mean()), "tail_overlap_prev": (len(ti & prev) / max(len(ti), 1)) if prev else None, "seen_frac": len(RSM["seen"]) / w.numel(),
           "scene_w_max": float(sw.max()), "scene_w_min": float(sw.min()), "scene_ess": float(sw.sum() ** 2 / (sw ** 2).sum()), "draw_n": int(dr.sum()) if dr is not None else None,
           "draw_unique": int((dr > 0).sum()) if dr is not None else None, "draw_sw_corr": corr, "sec": round(time.time() - t0, 1)}
    with open(OUT / "rs_resamp.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
    np.save(OUT / "rs_weights_last.npy", RSM["res"].weights.float().numpy())
    print(f"[rhp-v7] 재표집 epoch {epoch + 1} tail {len(ti)} thr {thr:.3f} m · w_max {rec['w_max']:.2f} · 장면 w_max {rec['scene_w_max']:.2f} · ({rec['sec']}s)", flush=True)


def ego_t(x, idx):
    return x[idx.cpu()] if isinstance(x, torch.Tensor) else x


def official_loss(out, batch, idx, epoch):
    hist, fut, mask, gf, adj, dsId, vehId, fr, ego_cur, v_fut, foe_future, foe_truth, man = batch
    ic = idx.cpu()
    fut_, mask_, v_fut_, ff_, adj_ = fut[ic].to(dev), mask[ic].to(dev), v_fut[ic].to(dev), foe_future[ic].to(dev), adj[ic].to(dev)
    loss_goal = TS.MSELoss_goal(out["foe_goal"][idx], ff_[:, :, 1:, 0:4], adj_)
    lnll, lcls, pred_near, near = TS.NLLLoss_score(out["predicted_probability"][idx], out["predicted_trajectory"][idx], fut_, mask_, np.zeros(len(ic), int), epoch)
    _, _, lg1 = TS.MSELoss2(pred_near, fut_, mask_, v_fut_)
    return lnll + (lcls - 1.2) * 100 + lg1 + loss_goal / 2, {"lnll": float(lnll), "lcls": float(lcls), "lg1": float(lg1), "lgoal": float(loss_goal)}


def official_loss_w(out, batch, idx, epoch, w):
    """(2026-10-21 --v7_tw) official_loss 와 같은 식, 표본별 가중 w [n] (rhp_tw_loss 사본 함수). w 전부 1 → official_loss 와 같은 값."""
    hist, fut, mask, gf, adj, dsId, vehId, fr, ego_cur, v_fut, foe_future, foe_truth, man = batch
    ic = idx.cpu()
    fut_, mask_, v_fut_, ff_, adj_ = fut[ic].to(dev), mask[ic].to(dev), v_fut[ic].to(dev), foe_future[ic].to(dev), adj[ic].to(dev)
    loss_goal = TW.MSELoss_goal_w(out["foe_goal"][idx], ff_[:, :, 1:, 0:4], adj_, w)
    lnll, lcls, pred_near, near, nll_row = TW.NLLLoss_score_w(out["predicted_probability"][idx], out["predicted_trajectory"][idx], fut_, mask_, np.zeros(len(ic), int), epoch, w)
    _, _, lg1 = TW.MSELoss2_w(pred_near, fut_, mask_, v_fut_, w)
    return lnll + (lcls - 1.2) * 100 + lg1 + loss_goal / 2, {"lnll": float(lnll), "lcls": float(lcls), "lg1": float(lg1), "lgoal": float(loss_goal)}, nll_row


def closest_mode(c):
    ct = c["cand_traj"].float(); top = c["top"]
    cm = torch.empty_like(ct).scatter_(1, top[:, :, None, None].expand_as(ct), ct)               # 후보 순서 → 모드 번호
    return (cm - c["gt"][:, None]).norm(dim=-1).sum(-1).argmin(-1)



# ── (2026-12-07) ours_v1 보완 전문가 이식(TB_SCI/PLAN_port_ours_v1_qcnet_rhp_20261207.md) — --cx 0 이면 원본 rhp_v7_train.py 와 같은 경로 ──
CX = int(v7.cx) > 0
def _cx_lora():
    return [m_ for m_ in model.modules() if type(m_).__name__ == "_LoRA"]
@torch.no_grad()
def cx_theta0(batch, gidx, sd_):
    """θ0 출력 = 같은 모델에서 LoRA 배율 0(W0 + 0·BA = W0), eval·no_grad. 반환 (궤적 [n,6,T,≥2], 확률 [n,6], ctx idx)."""
    ms = _cx_lora(); assert ms, "LoRA 모듈 없음"; sc = [m_.scale for m_ in ms]; was = model.training; model.eval()
    try:
        for m_ in ms: m_.scale = 0.0
        o = model(batch, gidx, sd_); c_ = model._last; model._last = None
    finally:
        for m_, v_ in zip(ms, sc): m_.scale = v_
        model.train(was)
    if c_ is None: return None
    return o["predicted_trajectory"][c_["idx"]].float(), o["predicted_probability"][c_["idx"]].float(), c_["idx"]
CX_EPS = 1e-4
def cx_terms(tP, pP, tQ, pQ, fut, mask, rho=1.0):
    """QCNet qcnet_cx_trainer.cx_terms 와 같은 정의(m=1, δ=d(p5)). tP/tQ [n,6,T,≥2](피트), p* [n,6], fut [n,T,2], mask [n,T]. 오차는 m(×FT). rho≥1 → 기존 판정."""
    oP = torch.sort(pP, dim=-1, descending=True, stable=True).indices; oQ = torch.sort(pQ, dim=-1, descending=True, stable=True).indices
    den = mask.sum(-1).clamp(min=1)[:, None]
    adeP = (((tP[..., 0:2] - fut[:, None]).norm(dim=-1) * mask[:, None]).sum(-1) / den * C.FT).gather(1, oP)
    adeQ = (((tQ[..., 0:2] - fut[:, None]).norm(dim=-1) * mask[:, None]).sum(-1) / den * C.FT).gather(1, oQ)
    last = (mask.cumsum(-1) * mask).argmax(-1)                                                    # 마지막 유효 시점
    endP = tP[..., 0:2].gather(2, last[:, None, None, None].expand(-1, tP.shape[1], 1, 2)).squeeze(2).gather(1, oP[:, :, None].expand(-1, -1, 2))
    endQ = tQ[..., 0:2].gather(2, last[:, None, None, None].expand(-1, tQ.shape[1], 1, 2)).squeeze(2).gather(1, oQ[:, :, None].expand(-1, -1, 2))
    top4 = endP[:, :4]; d5 = (endP[:, 4, None] - top4).norm(dim=-1).min(-1).values
    dq = (endQ[:, :, None] - top4[:, None]).norm(dim=-1).min(-1).values
    ok = (dq >= d5[:, None] * (1.0 - CX_EPS)) if rho >= 1.0 else (dq >= d5[:, None] * float(rho)); has = ok.any(1); first = ok.float().argmax(1)
    a = adeP[:, :4].min(1).values; c = adeP[:, 4]; b = torch.where(has, adeQ.gather(1, first[:, None]).squeeze(1), c)
    yT = fut.gather(1, last[:, None, None].expand(-1, 1, 2)).squeeze(1); D = (yT[:, None] - top4).norm(dim=-1).min(-1).values; U = D >= d5
    return {"r": torch.minimum(a, b), "a": a, "b": b, "c": c, "e0": torch.minimum(a, c), "has": has, "U": U, "g": U & has, "s_orig": oQ.gather(1, first[:, None]).squeeze(1)}
_VX = {"a1": [], "a5": [], "pl": [], "last": {}, "cx": []}
# (2026-10-17 RHP N2) 동적 표본 = 미래 정답 경로 ≥ spec min_path(평가기 cp_select_eval_diag 993·1096행과 같은 식: inD 1.0 m, LIS 0 → 전부) — T_obs 선정 ADE@1 을 평가기 정의에 맞춤
MINP = {"ind_dyn": 1.0, "lis_multi": 0.0, "lis_ny": 0.0}[v7.ds]
# (2026-10-15 사용자: vanilla 이후 best = val minADE@5) RHP_BEST=minade5 → best 기준 val_minADE5(π 상위 5 중 최소 ADE), 기본 = 기존 val_minADE6
BEST_KEY = {"minade6": "val_minADE6", "minade5": "val_minADE5"}[__import__("os").environ.get("RHP_BEST", "minade6")]
PI_METRICS = bool(v7.extra_best) or BEST_KEY == "val_minADE5" or bool(v7.v7_sel_best)
assert not VAN or BEST_KEY == "val_minADE5", "van 모드: best = val minADE5 (RHP_BEST=minade5)"
if int(v7.v7_best_dyn): BEST_KEY = "val_minADE5_dyn"                                                # (2026-12-04 s300 SPEC 0) 평가기와 같은 dyn 표본. 기본 0 = 기존
if CX:
    assert VAN and int(v7.v7_lora_r) > 0 and PI_METRICS, "--cx 1 은 --v7_van 1 · LoRA · π 지표 전제"; BEST_KEY = "val_cx_r"            # (12-07) best = val r(dyn) 최소, epoch 0 포함


@torch.no_grad()
def validate(sd_=None):
    sd_ = sd_va if sd_ is None else sd_
    model.eval(); ade = []
    for gidx, batch in C.make_loader(sd_, False, 0, workers=8):
        out = model(batch, gidx, sd_); c = model._last; model._last = None
        if c is None: continue
        ic = c["idx"].cpu(); fut, mask = batch[1][ic].to(dev).float(), batch[2][ic].to(dev).float()
        d = (out["predicted_trajectory"][c["idx"]][..., 0:2] - fut[:, None]).norm(dim=-1) * C.FT
        A_ = ((d * mask[:, None]).sum(-1) / mask.sum(-1)[:, None])                                    # [n,6] 모드별 ADE(m)
        ade.append(A_.min(1)[0].cpu())
        if PI_METRICS:                                                                                  # (2026-10-11) π 순서 지표: ADE@1 = π 1위 · minADE@5 = π 상위 5 중 최소(평가기 err[:, :5].min 과 같은 뜻)
            pi_ = out["predicted_probability"][c["idx"]].float(); o_ = pi_.argsort(-1, descending=True)
            As_ = A_.gather(1, o_); _VX["a1"].append(As_[:, 0].cpu()); _VX["a5"].append(As_[:, :5].min(1)[0].cpu())
            _VX["pl"].append(((fut[:, 1:, 0:2] - fut[:, :-1, 0:2]).norm(dim=-1) * C.FT).sum(-1).cpu())
            if CX:                                                                                      # (12-07) θ0 순전파 → r·e0 (평가 판정 ρ=1)
                _t0 = cx_theta0(batch, gidx, sd_); assert _t0 is not None and torch.equal(_t0[2], c["idx"]), "θ0·전문가 ego 불일치"
                _t = cx_terms(_t0[0], _t0[1], out["predicted_trajectory"][c["idx"]].float(), pi_, fut[..., 0:2], mask, rho=1.0)
                _VX["cx"].append(torch.stack([_t["r"], _t["e0"], _t["a"], _t["U"].float(), _t["has"].float(), _t["g"].float()], 1).cpu())
    model.train(); a = torch.cat(ade)
    if PI_METRICS:
        a1 = torch.cat(_VX["a1"]); a5 = torch.cat(_VX["a5"]); q = torch.quantile(a5, 0.99)
        _VX["last"] = {"val_ADE1": float(a1.mean()), "val_minADE5": float(a5.mean()), "val_top1at5": float(a5[a5 >= q].mean())}   # top1@5 = 평가기 1117행과 같은 식(단 표본 = val ego 전부, 평가기는 동적 표본만)
        _dy = torch.cat(_VX["pl"]) >= MINP; _VX["last"].update(val_ADE1_dyn=float(a1[_dy].mean()), val_n_dyn=int(_dy.sum()))
        if VAN:                                                                                         # (2026-10-22 van) 같은 식을 dyn 표본(미래 경로 ≥ MINP)에서도 — 평가기 dyn 기준 비교용
            _a5d = a5[_dy]; _VX["last"].update(val_minADE5_dyn=float(_a5d.mean()), val_top1at5_dyn=float(_a5d[_a5d >= torch.quantile(_a5d, 0.99)].mean()))
        if CX:
            _cx = torch.cat(_VX["cx"])[_dy]; _r, _e0 = _cx[:, 0], _cx[:, 1]; t1_ = lambda x: float(x[x >= torch.quantile(x, .99)].mean())
            _VX["last"].update(val_cx_r=float(_r.mean()), val_cx_r_top1=t1_(_r), val_cx_e0=float(_e0.mean()), val_cx_e0_top1=t1_(_e0), val_cx_G=float((_e0 - _r).clamp(min=0).mean()),
                               val_cx_L=float((_r - _e0).clamp(min=0).mean()), val_cx_U_frac=float(_cx[:, 3].mean()), val_cx_used_frac=float(_cx[:, 4].mean()), val_cx_g_frac=float(_cx[:, 5].mean()))
            _VX["cx"] = []
        _VX["a1"], _VX["a5"], _VX["pl"] = [], [], []
    return float(a.mean()), int(a.numel()), int((~torch.isfinite(a)).sum())


def save(prefix):
    if LORA:                                                                                        # (2026-10-21) 병합 저장(기존 키) + LoRA A·B 따로
        for m_, s in ((model.gen, "g"), (model.foe, "f"), (model.gda, "gda")): torch.save(LR.merged_state(m_, LSTD[s]), OUT / f"ckpt/{prefix}_{s}.tar")
        torch.save({s: LR.lora_state(m_) for m_, s in ((model.gen, "g"), (model.foe, "f"), (model.gda, "gda"))}, OUT / f"ckpt/{prefix}_lora.pt")
    else:
        for m_, s in ((model.gen, "g"), (model.foe, "f"), (model.gda, "gda")): torch.save(m_.state_dict(), OUT / f"ckpt/{prefix}_{s}.tar")
    if not VAN: torch.save(rv2.state_dict(), OUT / f"ckpt/{prefix}_rv2.pt")


# ── R 워밍업 (QCNet on_train_start 와 같은 절차) ──
if int(v7.rv2_warmup) > 0 and not VAN:                                                              # (2026-10-22) van 모드는 R 이 없어 워밍업 없음
    Rw = __import__("copy").deepcopy(rv2.R).train(); wopt = torch.optim.Adam(Rw.parameters(), lr=float(v7.rv2_warm_lr)); model.eval(); gn = torch.tensor(0.0)
    for ep in range(int(v7.rv2_warmup)):
        tot, n, t0 = 0.0, 0, time.time()
        for bi, (gidx, batch) in enumerate(C.make_loader(sd_tr, True, v7.seed + 1000 + ep, workers=8)):
            with torch.no_grad():
                model(batch, gidx, sd_tr); ctx = model._last; model._last = None
                if ctx is None: continue
                model._tv.ctx = ctx; rows = torch.arange(ctx["idx"].numel(), device=dev)
                tgt = C.rv2_targets(model._tv, rv2, ctx, ctx["neis_R"], rows, nfut=ctx["neis_R"]); tg = C.rv2_gt_target(rv2, ctx, ctx["neis_R"], ctx["gt"]); model._tv.ctx = None
            nm = ctx["nm"]
            if not bool(nm.any()): continue
            nR = ctx["neis_R"]
            lg, _ = Rw(nR[:, 0, :C.H], nR[:, 1:, :C.H], nm, ctx["e"].detach().float(), cand_traj=ctx.get("cand_traj"), nb_pred=ctx.get("nb_pred"), nb_pi=ctx.get("nb_pi"), nb_fut=ctx.get("nb_fut"))
            lg, lg_g = (lg, None) if getattr(rv2, "no_ref", False) else (lg[:, :-1], lg[:, -1])
            _mc, _mg = nm[:, None, :, None].expand_as(tgt), nm[:, :, None].expand_as(tg)
            if getattr(rv2, "fut_mask", False):
                _fv = (nR[:, 1:, C.H:C.H + rv2.P].abs().amax(-1) < 1e8); _mc = _mc & _fv[:, None]; _mg = _mg & _fv
            loss = C._ce(lg, tgt, _mc, rv2.edges) + (C._ce(lg_g, tg, _mg, rv2.edges, bw=getattr(rv2, "gslot_w", None)) if lg_g is not None else 0.0)
            wopt.zero_grad(); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(Rw.parameters(), 1.0); wopt.step()
            tot += float(loss); n += 1
            if v7.max_batches and bi + 1 >= v7.max_batches: break
        print(f"[rhp-v7] 워밍업 {ep + 1}/{v7.rv2_warmup} R CE(후보+GT) {tot / max(n, 1):.4f} · 마지막 기울기 norm {float(gn):.3f} ({time.time() - t0:.0f}s)", flush=True)
    with torch.no_grad(): rv2.R.load_state_dict(Rw.state_dict())
    del Rw, wopt; rv2.R.zero_grad(set_to_none=True)

va0, nv0, nf0 = validate(); _E0X = dict(_VX["last"])                                                # (KPI) 학습 전 val = 시작점 val(변조 q_out 0 초기화 → 출력 불변)·평가 코드 동등성
VAL.write(json.dumps({"epoch": 0, "val_minADE6": va0, "n": nv0, "nonfinite": nf0, "note": "학습 전(워밍업 뒤)",
                      **({**_VX["last"], "note_van": "van: 워밍업 없음(시작 체크포인트 그대로). val_minADE5·val_top1at5 = val ego 전부(n), π 상위 5 중 최소 ADE·그 상위 1% 평균(평가기 top1@5 식) / *_dyn = 미래 경로 ≥ MINP 표본(n_dyn)"} if VAN else {})}, ensure_ascii=False) + "\n"); VAL.flush()
print(f"[rhp-v7] 학습 전 val minADE@6 {va0:.4f} (n {nv0})", flush=True)
if TWS is not None: tw_mine("start")                                                              # (2026-10-21) 첫 epoch 꼬리 = 시작 모델(워밍업 뒤)로 채굴
twc = 0
model.train(); best = None; nan_steps = 0; t_start = time.time()
if int(v7.v7_best_e0):                                                                              # (2026-12-04 s300 SPEC 0) 학습 전 상태(epoch 0)도 best 후보
    best = {"epoch": 0, "val_minADE6": va0, "n": nv0, "nonfinite": nf0, **_E0X, "best_key": BEST_KEY}; assert BEST_KEY in best, BEST_KEY
    save("best"); (OUT / "best.json").write_text(json.dumps(best, ensure_ascii=False, indent=1))
    print(f"[rhp-v7] ★ epoch 0 을 best 후보로(v7_best_e0) — {BEST_KEY} {best[BEST_KEY]:.4f}", flush=True)
for epoch in range(v7.epochs):
    agg, n, t0 = {}, 0, time.time()
    if TWS is not None: TWS["ep"] = {"rows": 0, "tail_rows": 0, "kd_nontail_sum": 0.0, "kd_tail_raw_sum": 0.0, "kd_tail_contrib_abs": 0.0, "nll_tail_sum": 0.0, "nll_nontail_sum": 0.0}
    if TWS is not None and float(v7.v7_traj_kd) > 0: TWS["tt"] = {"n": 0, "ltraj_sum": 0.0, "ltraj_w_sum": 0.0, "reg_sum": 0.0, "total_sum": 0.0, "ltraj_m_sum": 0.0}
    for bi, (gidx, batch) in enumerate(C.make_loader(sd_tr, True, v7.seed + epoch, workers=8, scene_w=RSM["sw"]() if RSM is not None else None)):
        out = model(batch, gidx, sd_tr); c = model._last; model._last = None
        if c is None: continue
        idx = c["idx"]
        if TWS is None:
            loss, lg = official_loss(out, batch, idx, epoch)
            if CX:                                                                                      # (12-07) ours_v1: 회귀 = 원 손실 그대로(최근접 모드), 점수 목표 β 혼합(g=1), 손해 항 λL
                _t0 = cx_theta0(batch, gidx, sd_tr); assert torch.equal(_t0[2], idx), "θ0·전문가 ego 불일치"
                _ic = idx.cpu(); _fut = batch[1][_ic].to(dev).float(); _mk = batch[2][_ic].to(dev).float()
                _tQ = out["predicted_trajectory"][idx]; _pQ = out["predicted_probability"][idx]
                with torch.no_grad(): _t = cx_terms(_t0[0], _t0[1], _tQ.detach().float(), _pQ.detach().float(), _fut[..., 0:2], _mk, rho=float(v7.cx_rho))
                _den = _mk[:, 0].sum().clamp(min=1)                                                    # 공식 lcls 분모(TS.NLLLoss_score: sum(mask[:,0]))
                _near = (((_tQ[..., 0:2].detach() - _fut[:, None, :, 0:2]).norm(dim=-1)) * _mk[:, None]).sum(-1).argmin(-1)   # 공식 nearest_mode_idxs 와 같은 식
                _gm = _t["g"]
                if float(v7.cx_beta) > 0 and bool(_gm.any()):                                           # 공식 lcls 행 = (1−β)·CE(near) + β·CE(s), 공식과 같은 ×100
                    _ce_s = F.cross_entropy(_pQ[_gm], _t["s_orig"][_gm], reduction="none"); _ce_n = F.cross_entropy(_pQ[_gm], _near[_gm], reduction="none")
                    _lb = float(v7.cx_beta) * (_ce_s - _ce_n).sum() / _den; loss = loss + 100.0 * _lb; lg["cx_beta_term"] = float(_lb)
                _Lm = (_t["has"] & (_t["c"] < _t["a"])).float()
                _qs = _tQ[torch.arange(_tQ.shape[0], device=dev), _t["s_orig"]][..., 0:2].float()
                _ade = ((_qs - _fut[..., 0:2]).norm(dim=-1) * _mk).sum(-1) / _mk.sum(-1).clamp(min=1) * C.FT
                _lL = (torch.relu(_ade - _t["c"]) * _Lm).sum() / max(int(_Lm.numel()), 1); loss = loss + float(v7.cx_lamL) * _lL
                lg.update(cx_lossL=float(_lL), cx_g=float(_gm.float().mean()), cx_has=float(_t["has"].float().mean()), cx_Lm=float(_Lm.mean()), cx_r=float(_t["r"].mean()), cx_e0=float(_t["e0"].mean()))
        else:                                                                                       # (2026-10-21 --v7_tw) 꼬리 ego 회귀 × w
            _tail = TWS["mask"][TWS["epos"][gidx[idx.cpu()]]].to(dev)
            _w = 1.0 + (float(v7.v7_tw) - 1.0) * _tail.float()
            loss, lg, _nllr = official_loss_w(out, batch, idx, epoch, _w)
            if twc < int(v7.v7_tw_check):
                with torch.no_grad():
                    _lr, _ = official_loss(out, batch, idx, epoch); _l1, _, _ = official_loss_w(out, batch, idx, epoch, torch.ones_like(_w))
                TWS["chk"] = {"step": twc, "epoch": epoch, "loss_orig": float(_lr), "loss_w1": float(_l1), "abs_diff_w1": float((_lr - _l1).abs()), "n_rows": int(_tail.numel()), "n_tail_rows": int(_tail.sum())}
            TWS["ep"]["rows"] += int(_tail.numel()); TWS["ep"]["tail_rows"] += int(_tail.sum())
            TWS["ep"]["nll_tail_sum"] += float(_nllr[_tail].sum()); TWS["ep"]["nll_nontail_sum"] += float(_nllr[~_tail].sum())
        if not VAN:                                                                                     # (2026-10-22) van 모드 = 공식 loss_g 만(R·변조 손실 없음)
            bm = closest_mode(c); rows = torch.arange(idx.numel(), device=dev)
            model._tv.ctx = c
            _cer, _ldir, _lgr = C.rv2u_losses(model._tv, rv2, c, c["neis_R"], rows, bm, gt=c["gt"], neis_R=c["neis_R"])
            loss = loss + _cer + (float(v7.rv2_lam_dir) * _ldir if _ldir is not None else 0.0); lg.update({k: float(v) for k, v in _lgr.items()})
        if kd is not None:
            with torch.autocast("cuda", enabled=False):
                kd._sctx = c
                if TWS is None:
                    _lkd = kd.loss(out["logit"][idx], c, (batch, gidx, sd_tr), None, None, bm, (c["neis_R"], c["mask_R"]), rv2)
                else:                                                                               # (2026-10-21 --v7_tw) 꼬리 ego KD 끔, 분모 = 배치 행 수(원본 평균과 같음)
                    _kr = TW.kd_rows(kd, out["logit"][idx], c, (batch, gidx, sd_tr), None, None, bm, (c["neis_R"], c["mask_R"]), rv2)
                    _keep = (~_tail).float(); _kmask = _kr * _keep; _lkd = _kmask.sum() / _kr.numel()
                    TWS["ep"]["kd_nontail_sum"] += float(_kr.detach()[~_tail].sum()); TWS["ep"]["kd_tail_raw_sum"] += float(_kr.detach()[_tail].sum()); TWS["ep"]["kd_tail_contrib_abs"] += float(_kmask.detach()[_tail].abs().sum())
                    if twc < int(v7.v7_tw_check):
                        with torch.no_grad():
                            kd._sctx = c; _kref = kd.loss(out["logit"][idx], c, (batch, gidx, sd_tr), None, None, bm, (c["neis_R"], c["mask_R"]), rv2)
                        TWS["chk"].update(kd_orig=float(_kref), kd_rows_mean=float(_kr.mean()), kd_abs_diff=float((_kref - _kr.mean()).abs()), kd_tail_contrib_abs=float(_kmask.detach()[_tail].abs().sum()))
                        with open(OUT / "tw_check.jsonl", "a") as f_: f_.write(json.dumps(TWS["chk"]) + "\n")
                        twc += 1
            if float(v7.kd_lam) > 0: loss = loss + float(v7.kd_lam) * _lkd
            lg.update({k: float(v) for k, v in kd.last.items()})
            if TWS is not None and float(v7.v7_traj_kd) > 0:                                            # (2026-10-21 --v7_traj_kd) 꼬리 아닌 ego 궤적을 teacher 궤적에 묶음(모드 번호 대응·xy·미래 유효 구간 평균 L2)
                _ys = out["predicted_trajectory"][idx][..., 0:2].float(); _yt = kd.last_traj
                assert _ys.shape == _yt.shape, (tuple(_ys.shape), tuple(_yt.shape))
                _mk = batch[2][idx.cpu()].to(dev).float()
                _row = ((_ys - _yt).norm(dim=-1) * _mk[:, None, :]).sum((1, 2)) / (_ys.shape[1] * _mk.sum(-1)).clamp_min(1.0)
                _nt = (~_tail).float(); _ltraj = (_row * _nt).sum() / _nt.sum().clamp_min(1.0)
                _reg = float(lg["lnll"]) + (float(lg["lcls"]) - 1.2) * 100 + float(lg["lg1"]) + float(lg["lgoal"]) / 2
                loss = loss + float(v7.v7_traj_kd) * _ltraj
                _tt = TWS["tt"]; _tt["n"] += 1; _tt["ltraj_sum"] += float(_ltraj); _tt["ltraj_w_sum"] += float(v7.v7_traj_kd) * float(_ltraj); _tt["reg_sum"] += _reg; _tt["total_sum"] += float(loss); _tt["ltraj_m_sum"] += float(_ltraj) * C.FT
                lg.update(ltraj=float(_ltraj), ltraj_w=float(v7.v7_traj_kd) * float(_ltraj))
                if _tt["n"] <= 3:
                    with open(OUT / "tt_check.jsonl", "a") as f_: f_.write(json.dumps({"epoch": epoch, "step": bi, "ltraj": float(_ltraj), "ltraj_m": float(_ltraj) * C.FT, "ltraj_tail_rows_raw": float(_row.detach()[_tail].sum()), "n_tail": int(_tail.sum()), "n_rows": int(_tail.numel()), "reg": _reg, "total": float(loss)}) + "\n")
        model._tv.ctx = None
        if not VAN: loss = loss + 0.0 * sum(q.sum() for q in rv2.parameters())
        if not math.isfinite(float(loss)):
            nan_steps += 1; LOG.write(json.dumps({"epoch": epoch, "step": bi, "nonfinite": True, **lg}) + "\n"); LOG.flush()
            raise SystemExit(f"[rhp-v7] 비유한 손실 epoch {epoch} step {bi} — 중단(기록 steps.jsonl)")
        opt.zero_grad(); loss.backward()
        gns = {s: float(torch.nn.utils.clip_grad_norm_(m_.parameters(), 10)) for m_, s in ((model.gen, "g"), (model.foe, "f"), (model.gda, "gda"))}
        if not VAN: gns["R"] = float(torch.nn.utils.clip_grad_norm_(rv2.R.parameters(), 1.0))
        opt.step()
        LOG.write(json.dumps({"epoch": epoch, "step": bi, "loss": float(loss), **lg, **{f"gn_{k}": v for k, v in gns.items()}}) + "\n")
        for k, v in lg.items(): agg[k] = agg.get(k, 0.0) + v
        n += 1
        if v7.max_batches and bi + 1 >= v7.max_batches: break
    LOG.flush()
    va, nv, nf = validate()
    _vx_val = dict(_VX["last"])
    if sd_sel is not None:
        _sa, _sn, _sf = validate(sd_sel); _SX = dict(_VX["last"]); _VX["last"] = _vx_val
        _VX["last"].update(sel_minADE6=_sa, sel_n=_sn, sel_ADE1=_SX.get("val_ADE1"), sel_minADE5=_SX.get("val_minADE5"), sel_ADE1_dyn=_SX.get("val_ADE1_dyn"), sel_n_dyn=_SX.get("val_n_dyn"))
    r = {"epoch": epoch + 1, "val_minADE6": va, "n": nv, "nonfinite": nf, "lr": float(opt.param_groups[0]["lr"]), "sec": round(time.time() - t0, 1), **{k: v / max(n, 1) for k, v in agg.items()}}
    r.update(_VX["last"])
    if int(v7.v7_sel_best) and sd_sel is not None:                                                     # (2026-10-17 RHP N2) 선정 데이터 = val ∪ remain(LIS_ny 만), 동적 표본 수 가중(QCNet run_N2IL.sh tobs_select 와 같은 식)
        r["selc_src"] = "val+sel"; r["selc_n_dyn"] = r["val_n_dyn"] + r["sel_n_dyn"]; r["selc_ADE1_dyn"] = (r["val_ADE1_dyn"] * r["val_n_dyn"] + r["sel_ADE1_dyn"] * r["sel_n_dyn"]) / r["selc_n_dyn"]
    elif int(v7.v7_sel_best):                                                                           # (2026-10-17 사용자 "Lis ny 에서만 remain") inD·LIS_ss = val 만
        r["selc_src"] = "val"; r["selc_n_dyn"] = r["val_n_dyn"]; r["selc_ADE1_dyn"] = r["val_ADE1_dyn"]
    VAL.write(json.dumps(r, ensure_ascii=False) + "\n"); VAL.flush()
    save("last")
    if int(v7.v7_save_all): save(f"ep{epoch:03d}")
    if int(v7.v7_save_lora_all): torch.save({s: LR.lora_state(m_) for m_, s in ((model.gen, "g"), (model.foe, "f"), (model.gda, "gda"))}, OUT / f"ckpt/ep{epoch:03d}_lora.pt")   # (2026-12-04 s300) LoRA 상태만
    if int(v7.v7_sel_best):                                                                             # (2026-10-17 RHP N2) T_obs = 선정 데이터 top-1 ADE 최소 epoch(동률 → 이른 epoch) → ckpt/bestsel_*
        jf = OUT / "best_sel.json"; prev = json.loads(jf.read_text()) if jf.is_file() else None
        if prev is None or r["selc_ADE1_dyn"] < prev["selc_ADE1_dyn"]: save("bestsel"); jf.write_text(json.dumps(r, ensure_ascii=False, indent=1))
    if BEST_KEY != "val_minADE6": r["best_key"] = BEST_KEY
    if best is None or r[BEST_KEY] < best[BEST_KEY]:
        best = r; save("best"); (OUT / "best.json").write_text(json.dumps(best, ensure_ascii=False, indent=1))
    if v7.extra_best:                                                                                   # (2026-10-11) 기준별 best: ADE@1 · Top1%@5 (작을수록 좋음)
        for key, pfx in (("val_ADE1", "best_ade1"), ("val_top1at5", "best_top1")):
            jf = OUT / f"{pfx}.json"; prev = json.loads(jf.read_text()) if jf.is_file() else None
            if prev is None or r[key] < prev[key]: save(pfx); jf.write_text(json.dumps(r, ensure_ascii=False, indent=1))
    if RSM is not None: rs_mine(epoch)                                                                 # (2026-10-19) GAL ③ 과 같은 순서: val·저장 뒤 채굴 → 다음 epoch 가중치
    if TWS is not None:                                                                                 # (2026-10-21 --v7_tw) epoch 통계 기록 → 다음 epoch 꼬리 재채굴(현재 모델)
        e_ = TWS["ep"]; nt_, nn_ = e_["tail_rows"], e_["rows"] - e_["tail_rows"]
        with open(OUT / "tw_epoch.jsonl", "a") as f_:
            f_.write(json.dumps({"epoch": epoch + 1, "rows": e_["rows"], "tail_rows": nt_, "tail_row_frac": nt_ / max(e_["rows"], 1), "kd_nontail_mean": e_["kd_nontail_sum"] / max(nn_, 1),
                                 "kd_tail_raw_mean": e_["kd_tail_raw_sum"] / max(nt_, 1), "kd_tail_contrib_abs": e_["kd_tail_contrib_abs"], "nll_tail_mean": e_["nll_tail_sum"] / max(nt_, 1),
                                 "nll_nontail_mean": e_["nll_nontail_sum"] / max(nn_, 1)}) + "\n")
        if float(v7.v7_traj_kd) > 0:
            _tt = TWS["tt"]; _n = max(_tt["n"], 1)
            with open(OUT / "tt_epoch.jsonl", "a") as f_: f_.write(json.dumps({"epoch": epoch + 1, "steps": _tt["n"], "ltraj_mean": _tt["ltraj_sum"] / _n, "ltraj_m_mean": _tt["ltraj_m_sum"] / _n, "ltraj_w_mean": _tt["ltraj_w_sum"] / _n, "reg_mean": _tt["reg_sum"] / _n, "total_mean": _tt["total_sum"] / _n, "ltraj_w_over_total": (_tt["ltraj_w_sum"] / max(abs(_tt["total_sum"]), 1e-12))}) + "\n")
        tw_mine(f"after_e{epoch + 1}")
    el = time.time() - t_start
    (OUT / "status.txt").write_text(f"{v7.ds} {v7.arm} epoch {epoch + 1}/{v7.epochs} val {va:.4f} best e{best['epoch']} {best['val_minADE6']:.4f} 경과 {el/60:.1f}분 ETA {el/(epoch+1)*(v7.epochs-epoch-1)/60:.1f}분\n")
    print(f"[rhp-v7] {v7.ds} {v7.arm} epoch {epoch + 1}/{v7.epochs} val minADE@6 {va:.4f} (best e{best['epoch']} {best['val_minADE6']:.4f}) · "
          + " ".join(f"{k} {r[k]:.4g}" for k in ("lnll", "lcls", "lg1", "rv2_ce", "rv2_acc", "rv2_own", "rv2_risk", "kd") if k in r) + f" ({r['sec']}s)", flush=True)
if LORA:                                                                                            # (2026-10-21) 검증 3: 고정 원본 비트 동일 · LoRA B 가 0 이 아님
    _now = {s: LR.originals(m_) for m_, s in ((model.gen, "g"), (model.foe, "f"), (model.gda, "gda"))}
    _same = all(torch.equal(_now[s][k], LORIG0[s][k]) for s in LORIG0 for k in LORIG0[s]) and all(set(_now[s]) == set(LORIG0[s]) for s in LORIG0)
    _bnorm = {s: float(sum(float(v.float().norm() ** 2) for k, v in LR.lora_state(m_).items() if k.endswith(".B")) ** 0.5) for m_, s in ((model.gen, "g"), (model.foe, "f"), (model.gda, "gda"))}
    (OUT / "lora_audit.json").write_text(json.dumps({"frozen_bit_identical": bool(_same), "B_fro_norm": _bnorm, "n_frozen_tensors": {s: len(v) for s, v in LORIG0.items()},
                                                     **({"opt_param_names_n": len(_OPTN), "opt_param_names_sha256": __import__("hashlib").sha256("\n".join(_OPTN).encode()).hexdigest(), "opt_only_lora_AB": True} if VAN else {}), **_LINIT}, ensure_ascii=False, indent=1))
    print(f"[rhp-v7] LoRA 검사: 고정 원본 비트 동일 {_same} · B 노름 {_bnorm}", flush=True)
(OUT / "done.json").write_text(json.dumps({"nan_steps": nan_steps, "best": best, "finished": time.strftime("%F %T")}, ensure_ascii=False, indent=1))
