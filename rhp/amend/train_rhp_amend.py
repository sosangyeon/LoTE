"""(2026-12-13 s300 AMEND, RHP) one AMEND expert on RHP. Runs RHP_ours_v7/run/train_rhp_gal.py unchanged (GAL_RESAMP off) and rebinds names, like train_rhp_fend.py:
  * train loader  -> remembers the per-sample weight of the current batch: (1+alpha) own cluster / (1-alpha) other clusters
  * NLLLoss_score, MSELoss2, MSELoss_goal -> the same formulas with the per-sample weight in the numerator (denominators unchanged)
  * Evaluate      -> before the base evaluator, cluster-weighted val minADE5 (dyn samples) of this epoch; smallest one is kept as amend_ckpt/best_{g,f,gda}.tar
                     (epoch 0 = theta0 included through RHP_E0=1). The base evaluator and its best_* files are left as they are.
env: AMEND_LABELS (cluster.npz with lab_train, lab_val) · AMEND_C · AMEND_ALPHA (0.5) + the usual RHP_DATA, RHP_BEST=minade5dyn, RHP_E0=1, RHP_KEEP=bestlast, RHP_LR, RHP_LR_GAMMA, RHP_INIT
use: python train_rhp_amend.py <ds> <out_dir> <epochs> [max_batches]"""
import sys, os, json, time, shutil
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
BASE = Path("/media/user/서도현7/RHP_ours_v7/run/train_rhp_gal.py")
assert os.environ.get("GAL_RESAMP", "0") != "1" and os.environ.get("RHP_BEST") == "minade5dyn" and os.environ.get("RHP_E0") == "1" and os.environ.get("RHP_KEEP") == "bestlast"
G = {"__name__": "rhp_amend_base", "__file__": str(BASE)}
exec(compile(BASE.read_text(), str(BASE), "exec"), G)
sys.path.insert(0, str(HERE)); import amend_rhp_common as AC                                       # noqa: E402
TS, torch, ST, OUT, DEV, _DL = G["TS"], G["torch"], G["ST"], G["OUT"], G["DEV"], G["_DL"]
F = torch.nn.functional
LAB = np.load(os.environ["AMEND_LABELS"]); C_ = int(os.environ["AMEND_C"]); AL = float(os.environ.get("AMEND_ALPHA", "0.5"))
WT = torch.tensor(np.where(LAB["lab_train"] == C_, 1 + AL, 1 - AL), dtype=torch.float32, device=DEV); LV = LAB["lab_val"]; WV = np.where(LV == C_, 1 + AL, 1 - AL)
CUR = {"w": None}; AB = {"best": None}

_Cap = TS.DataLoader
class _DLa(_Cap):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); assert len(a[0]) == len(WT), (len(a[0]), len(WT))
    def __iter__(self):
        for b in super().__iter__():
            CUR["w"] = WT[torch.as_tensor([int(x) - 1 for x in b[5]], dtype=torch.long, device=DEV)]; yield b
TS.DataLoader = _DLa

_nll, _mse2rec, _goal = TS.NLLLoss_score, TS.MSELoss2, TS.MSELoss_goal; _mse2 = G["_mse2"]
def _nll_w(ps, pred, target, mask, *a, **k):
    w = CUR["w"]; m = mask.float(); m0 = m[:, 0]
    r = _nll(ps, pred, target, m * w[:, None], *a, **k)                                              # numerator weighted, divided by sum(w * m0); nearest mode unchanged (w > 0)
    nll = r[0] * (w * m0).sum() / m0.sum()                                                           # -> sum_i w_i l_i / sum(m0)
    cls = (F.cross_entropy(input=ps, target=r[3], reduction="none") * w).sum() / m0.sum()
    return nll, cls, r[2], r[3]
def _mse2_w(g_out, fut, mask, v_fut):
    r = _mse2rec(g_out, fut, mask, v_fut); m = mask.float()
    return r[0], r[1], _mse2(g_out, fut, m * CUR["w"][:, None], v_fut)[0] / m.sum()
def _goal_w(fp, fg, adj):
    sw = CUR["w"].sqrt().view(-1, *[1] * (fp.dim() - 1)); return _goal(fp * sw, fg * sw, adj)
TS.NLLLoss_score, TS.MSELoss2, TS.MSELoss_goal = _nll_w, _mse2_w, _goal_w

_Eval = TS.Evaluate
class _EvalA(_Eval):
    def main(self, name, val, writer):
        a = TS.args; ck = Path(a["path"]); ms = []
        for cls, s in ((TS.GDEncoder_all, "gda"), (TS.FoePredict_risky_time, "f"), (TS.Risk_Decoder_auto_time, "g")):
            m = cls(a).to(DEV); m.load_state_dict(torch.load(ck / f"epoch{name}_{s}.tar", map_location=DEV)); m.eval(); ms.append(m)
        R = AC.persample(TS, _DL, DEV, self.ds, *ms); dy = R["plen"] >= G["MINP"]; A = R["a5"]; assert len(A) == len(WV)
        v = {"epoch": int(name), "val_w": float((A[dy] * WV[dy]).sum() / WV[dy].sum()), "val_all": float(A[dy].mean()), "val_own": float(A[dy & (LV == C_)].mean()) if (dy & (LV == C_)).any() else None, "n_dyn": int(dy.sum())}
        isb = AB["best"] is None or v["val_w"] < AB["best"]["val_w"]
        if isb:
            AB["best"] = v; (OUT / "amend_ckpt").mkdir(exist_ok=True)
            for s in ("g", "f", "gda"): shutil.copyfile(ck / f"epoch{name}_{s}.tar", OUT / "amend_ckpt" / f"best_{s}.tar")
            (OUT / "amend_best.json").write_text(json.dumps(v, indent=1))
        with open(OUT / "amend_val.jsonl", "a") as f: f.write(json.dumps({**v, "best": isb}) + "\n")
        del ms; super().main(name, val, writer)
TS.Evaluate = _EvalA

if __name__ == "__main__":
    print(f"[rhp-amend] expert {C_} alpha {AL} labels {os.environ['AMEND_LABELS']} train own {int((LAB['lab_train'] == C_).sum())}/{len(WT)} val own {int((LV == C_).sum())}/{len(LV)}", flush=True)
    (OUT / "run_meta.json").write_text(json.dumps({"ds": G["DS"], "epochs": G["EPOCHS"], "max_batches": G["MAXB"], "argv": sys.argv, "args": {k: str(v) for k, v in TS.args.items()},
                                                   "lr": TS.learning_rate, "lr_gamma": G["GAMMA"], "keep": G["KEEP"], "init": G["INIT"], "started": time.strftime("%F %T"),
                                                   "wrapper": "train_rhp_amend.py (train_rhp_gal.py + AMEND expert weights)", "amend": {"c": C_, "alpha": AL, "labels": os.environ["AMEND_LABELS"]}}, ensure_ascii=False, indent=1))
    TS.main()
    assert G["_ELR_SEEN"] == [0.6, 0.6, 0.6], G["_ELR_SEEN"]
    assert sorted(G["_INIT_DONE"]) == ["f", "g", "gda"], G["_INIT_DONE"]
    G["LOG"].close()
    (OUT / "done.json").write_text(json.dumps({"nan_steps": ST["nan"], "amend_best": AB["best"], "base_best": json.loads((OUT / "best.json").read_text()), "finished": time.strftime("%F %T")}, ensure_ascii=False, indent=1))
