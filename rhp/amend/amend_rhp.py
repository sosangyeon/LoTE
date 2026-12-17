"""(2026-12-13 s300 AMEND, RHP) cluster and router stages. Experts are trained by train_rhp_amend.py. The test split is read only by the route stage.
  cluster <ds> <out>            K-means (C=3, n_init 10, seed 2024) on the theta0 encoder latent (ego node, last observed step) of init.pkl; labels for init and val -> <out>/cluster.npz
  router  <ds> <out> [epochs]   target = argmin over experts of rank(minADE5) + rank(minFDE5); router = copy of the theta0 encoder + Linear(64,232)-ReLU-Linear(232,C), cross-entropy,
                                Adam lr 1e-4, batch = RHP batch size; kept epoch = smallest val minADE5 (dyn samples) of the routed output -> router.pth, router_choice.npz (val), router_best.json
  route   <ds> <out> <split>    the kept router applied to one split (val | test) -> router_choice_<split>.npz (choice, prob, keys). No error is computed.
Runs train_rhp_gal.py only to get the same module setup (args, device, SDPA setting); its main is not called."""
import sys, os, json, time, copy
from pathlib import Path
import numpy as np
STAGE, DS_, OUT_ = sys.argv[1], sys.argv[2], Path(sys.argv[3]); EP = int(sys.argv[4]) if len(sys.argv) > 4 and STAGE != "route" else 100; SP = sys.argv[4] if STAGE == "route" else None
C_ = int(os.environ.get("AMEND_NC", "3")); SEED = 2024
HERE = Path(__file__).resolve().parent; BASE = Path("/media/user/서도현7/RHP_ours_v7/run/train_rhp_gal.py"); S = Path("/media/user/서도현7/TB_SCI/s300")
assert os.environ.get("RHP_DATA") == "data_p50" and not os.environ.get("RHP_INIT")
OUT_.mkdir(parents=True, exist_ok=True)
sys.argv = [str(BASE), DS_, str(OUT_ / f"_{STAGE}"), "0"]
G = {"__name__": "rhp_amend_base", "__file__": str(BASE)}
exec(compile(BASE.read_text(), str(BASE), "exec"), G)
sys.path.insert(0, str(HERE)); import amend_rhp_common as AC                                       # noqa: E402
TS, torch, DEV, _DL, RS, PKL, MINP = G["TS"], G["torch"], G["DEV"], G["_DL"], G["RS"], G["PKL"], G["MINP"]
TH0 = S / f"runs/rhp/{DS_}/theta0/ckpt"
torch.manual_seed(SEED); np.random.seed(SEED)


def load(ckdir):
    ms = []
    for cls, s in ((TS.GDEncoder_all, "gda"), (TS.FoePredict_risky_time, "f"), (TS.Risk_Decoder_auto_time, "g")):
        m = cls(TS.args).to(DEV); m.load_state_dict(torch.load(Path(ckdir) / f"best_{s}.tar", map_location=DEV)); m.eval(); ms.append(m)
    return ms
def log(o):
    print(json.dumps(o), flush=True); open(OUT_ / f"{STAGE}.jsonl", "a").write(json.dumps(o) + "\n")
D = {"train": RS.OursRiskyDataset(PKL["init"]), "val": RS.OursRiskyDataset(PKL["val"])}
(OUT_ / f"{STAGE}_argv.json").write_text(json.dumps({"stage": STAGE, "ds": DS_, "out": str(OUT_), "epochs": EP, "C": C_, "theta0": str(TH0), "pkl": PKL, "t": time.strftime("%F %T")}, ensure_ascii=False))

if STAGE == "cluster":
    from sklearn.cluster import KMeans
    R = {s: AC.persample(TS, _DL, DEV, D[s], *load(TH0)) for s in D}
    km = KMeans(n_clusters=C_, n_init=10, random_state=SEED).fit(R["train"]["lat"]); lab = {s: km.predict(R[s]["lat"]).astype(np.int64) for s in R}
    np.savez(OUT_ / "cluster.npz", centers=km.cluster_centers_, lab_train=lab["train"], lab_val=lab["val"])
    dy = R["val"]["plen"] >= MINP
    log({"C": C_, **{f"n_{s}": np.bincount(lab[s], minlength=C_).tolist() for s in lab}, "theta0_minADE5_train_by_cluster": [float(R["train"]["a5"][lab["train"] == c].mean()) for c in range(C_)],
         "theta0_val_minADE5_dyn": float(R["val"]["a5"][dy].mean()), "val_n_dyn": int(dy.sum())})

elif STAGE == "router":
    F = torch.nn.functional; L = np.load(OUT_ / "cluster.npz")
    E = {(s, c): AC.persample(TS, _DL, DEV, D[s], *load(OUT_ / f"expert{c}/amend_ckpt")) for c in range(C_) for s in D}
    rank = lambda M: M.argsort(1).argsort(1)
    tgt = {s: (rank(np.stack([E[s, c]["a5"] for c in range(C_)], 1)) + rank(np.stack([E[s, c]["f5"] for c in range(C_)], 1))).argmin(1) for s in D}
    VA = np.stack([E["val", c]["a5"] for c in range(C_)], 1); dy = E["val", 0]["plen"] >= MINP; y = torch.tensor(tgt["train"], device=DEV)
    enc = load(TH0)[0]; head = torch.nn.Sequential(torch.nn.Linear(64, 232), torch.nn.ReLU(), torch.nn.Linear(232, C_)).to(DEV)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=1e-4); a = TS.args
    @torch.no_grad()
    def route(ds):
        enc.eval(); head.eval(); P = []
        for b in _DL(ds, batch_size=a["batch_size"], shuffle=False, num_workers=a["num_worker"], collate_fn=ds.collate_fn):
            P.append(F.softmax(head(enc(b[3].to(DEV), b[4].to(DEV))[:, 0, -1, :]), -1).cpu())
        return torch.cat(P).numpy()
    best = None; g = torch.Generator(); g.manual_seed(SEED)
    for ep in range(1, EP + 1):
        enc.train(); head.train(); tot = []
        for b in _DL(D["train"], batch_size=a["batch_size"], shuffle=True, num_workers=a["num_worker"], collate_fn=D["train"].collate_fn, generator=g):
            rows = torch.as_tensor([int(x) - 1 for x in b[5]], dtype=torch.long, device=DEV)
            loss = F.cross_entropy(head(enc(b[3].to(DEV), b[4].to(DEV))[:, 0, -1, :]), y[rows]); opt.zero_grad(); loss.backward(); opt.step(); tot.append(loss.item())
        ch = route(D["val"]).argmax(1)
        v = {"epoch": ep, "loss": float(np.mean(tot)), "val_routed_minADE5": float(VA[np.arange(len(ch)), ch][dy].mean()), "val_acc": float((ch == tgt["val"])[dy].mean()), "val_choice": np.bincount(ch, minlength=C_).tolist()}
        isb = best is None or v["val_routed_minADE5"] < best["val_routed_minADE5"]
        if isb: best = v; torch.save({"enc": enc.state_dict(), "head": head.state_dict()}, OUT_ / "router.pth")
        log({**v, "best": isb})
    st = torch.load(OUT_ / "router.pth", map_location=DEV); enc.load_state_dict(st["enc"]); head.load_state_dict(st["head"]); P = route(D["val"])
    keys = np.array([f"{k[0]}|{int(k[1])}" for k in (tuple(x) for x in D["val"].keys)]); assert len(keys) == len(P), (len(keys), len(P))
    np.savez(OUT_ / "router_choice.npz", choice_val=P.argmax(1), prob_val=P, keys_val=keys, dyn_val=dy)
    ref = {"val_by_expert_minADE5": VA[dy].mean(0).tolist(), "val_oracle_minADE5": float(VA[dy].min(1).mean()), "val_cluster_routed_minADE5": float(VA[np.arange(len(VA)), L["lab_val"]][dy].mean()),
           "train_target_share": np.bincount(tgt["train"], minlength=C_).tolist(), "val_n_dyn": int(dy.sum())}
    (OUT_ / "router_best.json").write_text(json.dumps({"best": best, **ref}, indent=1)); log({"final": best, **ref})

elif STAGE == "route":
    F = torch.nn.functional; assert SP in ("val", "test"); ds = RS.OursRiskyDataset(str(Path(PKL["val"]).with_name(f"{SP}.pkl"))); a = TS.args
    enc = load(TH0)[0]; head = torch.nn.Sequential(torch.nn.Linear(64, 232), torch.nn.ReLU(), torch.nn.Linear(232, C_)).to(DEV)
    st = torch.load(OUT_ / "router.pth", map_location=DEV); enc.load_state_dict(st["enc"]); head.load_state_dict(st["head"]); enc.eval(); head.eval(); P = []
    with torch.no_grad():
        for b in _DL(ds, batch_size=a["batch_size"], shuffle=False, num_workers=a["num_worker"], collate_fn=ds.collate_fn):
            P.append(F.softmax(head(enc(b[3].to(DEV), b[4].to(DEV))[:, 0, -1, :]), -1).cpu())
    P = torch.cat(P).numpy(); keys = np.array([f"{k[0]}|{int(k[1])}" for k in (tuple(x) for x in ds.keys)]); assert len(keys) == len(P), (len(keys), len(P))
    np.savez(OUT_ / f"router_choice_{SP}.npz", **{f"choice_{SP}": P.argmax(1), f"prob_{SP}": P, f"keys_{SP}": keys})
    log({"split": SP, "n": len(P), "choice": np.bincount(P.argmax(1), minlength=C_).tolist()})
