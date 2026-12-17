"""(2026-12-04 s300 스모크, CPU) 출력 수준 확인 — run/van13/smoke_a_van_identity.py 와 같은 방식(val 3 배치).
  A  = QCNet.load_from_checkpoint(θ0)                       (평가기와 같은 적재)
  B  = 학습기 경로: QCNetVanillaConst + 원 _load_weights_only + _van_post_load(LoRA r4 α2)   → A 와 출력 최대차 ≤ 1e-6  (LoRA 붙인 직후 = θ0)
  (선택) B 에 <lora_state.pt> 적재 → C = QCNet.load_from_checkpoint(<병합 체크포인트>) 와 출력 최대차 ≤ 1e-5        (라운드 2 시작 = 라운드 1 best 병합)
         + 적재 뒤 출력이 θ0 와 다른지(0 아님) 기록
사용: python s300_smoke_identity.py <ds> <out.json> [<lora_state.pt> <merged.ckpt>]"""
import sys, json, copy
from pathlib import Path
import torch
RQ = "/media/user/서도현7/QCNet_ours_v7"; QM = f"{RQ}/FEND_GALTraj/experiments/_code/qcnet_machine"; sys.path.insert(0, QM)
_A = list(sys.argv)
import qcnet_vanilla_const_trainer as VC                                                            # noqa: E402
import qcnet_v7_trainer as V7                                                                      # noqa: E402
sys.argv[:] = _A
VC._V7MOD = V7
sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/qcnet")
import s300_qc_lib as L                                                                            # noqa: E402
import yaml                                                                                        # noqa: E402
from predictor.percycle.spec import load_spec                                                      # noqa: E402
from predictors import QCNet                                                                       # noqa: E402
import datasets as _D                                                                              # noqa: E402
from datasets.lis_dataset_topo import LISDatasetTopo, InDDatasetTopo                               # noqa: E402
_D.LISDataset, _D.InDDataset = LISDatasetTopo, InDDatasetTopo

DS, OUT = sys.argv[1], Path(sys.argv[2]); LS, MC = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("", "")
ck = L.theta0(DS)
spec = load_spec().dataset(DS); qc = yaml.safe_load(open(spec.qcnet_config)); sys.path.insert(0, qc["paths"]["qcnet_dir"])
from _dataset_factory import make_dataset                                                          # noqa: E402
from torch_geometric.loader import DataLoader                                                      # noqa: E402
VAL = {"ind_dyn": "/media/user/서도현7/FEND_GALTraj/ind/data/splits/val/AV2", "lis_multi": "/media/user/서도현7/ijat/data/splits/LIS_multi/val/AV2", "lis_ny": "/media/user/서도현7/ijat/data/splits/LIS_ny/val/AV2"}[DS]
qd = make_dataset(qc, Path(VAL), split="test", min_focal=spec.min_focal, min_path=float(spec.min_path), pair_radius=float(spec.pair_radius))   # split 인자는 처리 방식 이름일 뿐, 데이터는 val 폴더
batches = [b for i, b in zip(range(3), DataLoader(qd, batch_size=32, shuffle=False, num_workers=0))]
hp = torch.load(ck, map_location="cpu", weights_only=False)["hyper_parameters"]
D = OUT.parent / (OUT.stem + "_work"); D.mkdir(parents=True, exist_ok=True)
import os
DEV = os.environ.get("S3_DEV", "cpu")                                                                  # (진단) 학습과 같은 장치(cuda)에서도 재 볼 수 있게


@torch.no_grad()
def outs(m):
    r = []
    for b in batches:
        o = m.to(DEV)(copy.deepcopy(b).to(DEV))
        r.append({k: o[k].detach().float().cpu() for k in ("loc_refine_pos", "pi", "loc_propose_pos", "scale_refine_pos")})
    return r


def mdiff(x, y):
    return {k: max(float((a[k] - b[k]).abs().max()) for a, b in zip(x, y)) for k in x[0]}


A = QCNet.load_from_checkpoint(ck, map_location="cpu").eval(); oA = outs(A); oA2 = outs(A)
VC.QCNetVanillaConst.vc_dir = str(D); VC.QCNetVanillaConst.vc_lora_r = 4; VC.QCNetVanillaConst.vc_lora_alpha = 2.0
Bm = VC.QCNetVanillaConst(**hp); VC._van_post_load(Bm, ck, VC.QT._load_weights_only); Bm = Bm.eval(); oB = outs(Bm)
trn = [n for n, p in Bm.named_parameters() if p.requires_grad]
res = {"ds": DS, "theta0": ck, "n_batches": len(batches), "n_agents": sum(int(b["agent"]["num_nodes"]) for b in batches),
       "maxdiff_lora_start_vs_theta0": mdiff(oA, oB), "maxdiff_theta0_rerun(잡음 기준)": mdiff(oA, oA2),
       "trainable_only_lora_AB": bool(trn) and all(".parametrizations." in n and n.split(".")[-1] in ("A", "B") for n in trn), "n_trainable": len(trn)}
res["pass_start"] = max(res["maxdiff_lora_start_vs_theta0"].values()) <= 1e-6 and res["trainable_only_lora_AB"]
ok = res["pass_start"]
if LS:
    st = torch.load(LS, map_location="cpu", weights_only=False); cur = {n: p for n, p in Bm.named_parameters() if ".parametrizations." in n and not n.endswith(".original")}
    assert set(st) == set(cur)
    with torch.no_grad():
        for n, p in cur.items(): p.copy_(st[n])
    oL = outs(Bm); C = QCNet.load_from_checkpoint(MC, map_location="cpu").eval(); oC = outs(C)
    merged_here, _ = V7._o13_merged_state(Bm, Bm.state_dict()); Q = QCNet.load_from_checkpoint(ck, map_location="cpu"); Q.load_state_dict({k: v.cpu() for k, v in merged_here.items()}, strict=True); oQ = outs(Q.eval())
    ref = torch.load(MC, map_location="cpu", weights_only=False)["state_dict"]
    res.update({"device": DEV, "maxdiff_theta0_plus_lora_vs_merged_recomputed_on_this_device": mdiff(oL, oQ),
                "weights_merged_here_vs_merged_ckpt_max_abs": max(float((merged_here[k].cpu().float() - ref[k].float()).abs().max()) for k in ref if ref[k].numel()),
                "maxdiff_merged_ckpt_rerun(잡음 기준)": mdiff(oC, outs(C))})
    res.update({"lora_state": LS, "merged_ckpt": MC, "maxdiff_theta0_plus_lora_vs_merged_ckpt": mdiff(oL, oC), "maxdiff_loaded_vs_theta0(0 이면 LoRA 가 0)": mdiff(oL, oA)})
    res["pass_round2"] = max(res["maxdiff_theta0_plus_lora_vs_merged_ckpt"].values()) <= 1e-5
    ok = ok and res["pass_round2"]
res["pass"] = bool(ok); OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False))
sys.exit(0 if ok else 1)
