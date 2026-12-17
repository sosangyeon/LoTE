"""(2026-12-13) AMEND (Mercurius et al., arXiv:2402.08698v2) re-implemented for TUTR. No official code is public.
Stages: cluster -> expert <c> -> router. Start = theta0 (Vanilla best 0-199), 100 epochs, seed 2024, K = 5 (s300 spec).
Paper: K-means on the encoder latent, one expert per cluster trained on all samples with weights (1+alpha) / (1-alpha),
router = baseline encoder + two FC layers (hidden 232) trained with cross-entropy on the best expert (rank_ADE + rank_FDE),
inference = the single expert with the highest router score.
Not given in the paper and chosen here: C = 3 (the paper's experiments), alpha = 0.5, experts start from theta0,
latent = interaction feature of the top-scored mode of theta0, expert checkpoint = smallest weighted val minADE5 (epoch 0 included),
router checkpoint = smallest val minADE5 of the routed output.
usage: amend_tutr.py <ds> cluster | expert <c> | router   [--epochs N] [--alpha A] [--out DIR]"""
import sys, os, json, pickle, argparse, importlib.util, copy, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
T = "/media/user/서도현7/ijat/gal/models/predictors/tutr/_tutr_patched"; sys.path.insert(0, T)
from torch.utils.data import DataLoader
from dataset import TrajectoryDataset
from model import TrajectoryModel
DS = {"ind_dyn": ("inDdyn_init_mf2_p50", "config/ind.py"), "lis_multi": ("LISM_init_p50", "config/lism.py"), "lis_ny": ("LISN_init_p50", "config/lisn.py")}
S = "/media/user/서도현7/TB_SCI/s300/runs/tutr"
ap = argparse.ArgumentParser(); ap.add_argument("ds"); ap.add_argument("stage"); ap.add_argument("c", nargs="?", type=int)
ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--alpha", type=float, default=0.5); ap.add_argument("--C", type=int, default=3)
ap.add_argument("--seed", type=int, default=2024); ap.add_argument("--out", default=None)
ap.add_argument("--val_dyn", default=None, help="theta0 val dump of the evaluator: val numbers on its dyn rows only (default: all val rows)"); a = ap.parse_args()
NAME, CFG = DS[a.ds]; OUT = a.out or f"{S}/{a.ds}/amend"; os.makedirs(OUT, exist_ok=True)
TH0 = f"{S}/{a.ds}/vanilla/ckpt/{NAME}/best_0-199.pth"
sp = importlib.util.spec_from_file_location("hp", f"{T}/{CFG}"); hp = importlib.util.module_from_spec(sp); sp.loader.exec_module(hp)
OB, PL = hp.OB_HORIZON, hp.PRED_HORIZON
np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed(a.seed)
mm = torch.tensor(pickle.load(open(f"{T}/dataset/{NAME}_motion_modes.pkl", "rb")), dtype=torch.float32).cuda()

def dset(split):
    return TrajectoryDataset(dataset_path=f"{T}/dataset/", dataset_name=NAME, dataset_type=split, translation=True, rotation=True, scaling=False,
                             obs_len=OB, dist_threshold=hp.dist_threshold, smooth=False, return_index=True)
def dynmask(d):
    if not a.val_dyn: return np.ones(len(d), bool)
    z = np.load(a.val_dyn, allow_pickle=True); g = np.stack([it[1] for it in d.scenario_list]); assert g.shape == z["gt"].shape and np.abs(g - z["gt"]).max() < 1e-4
    return z["dyn"].astype(bool)
def loader(d, shuffle): return DataLoader(d, collate_fn=d.coll_fn, batch_size=hp.batch_size, shuffle=shuffle, num_workers=2)
def net(ck=TH0):
    m = TrajectoryModel(in_size=2, obs_len=OB, pred_len=PL, embed_size=hp.model_hidden_dim, enc_num_layers=2, int_num_layers_list=[1, 1], heads=4, forward_expansion=2).cuda()
    m.load_state_dict(torch.load(ck, map_location="cuda", weights_only=True)); return m
def split(b):
    ped, neis, mask, idx = b; ped, neis, mask = ped.cuda(), neis.cuda(), mask.cuda(); return ped[:, :OB], ped[:, OB:], neis[:, :, :OB], mask, idx
def latent(m, obs, nb, mask):
    """interaction feature of the top-scored mode: [B, E]"""
    B = obs.shape[0]; seq = torch.cat((obs.unsqueeze(1).repeat(1, mm.shape[0], 1, 1), mm.unsqueeze(0).repeat(B, 1, 1, 1)), dim=-2).reshape(B, mm.shape[0], -1)
    f = m.mode_encoder(m.embedding(seq)); top = m.cls_head(f).reshape(B, -1).argmax(-1); return m.spatial_interaction(f[torch.arange(B).cuda(), top].unsqueeze(1), nb, mask).reshape(B, -1)
@torch.no_grad()
def errs(m, d):
    """per-sample minADE5, minFDE5 (top-5 by score) in dataset order"""
    m.eval(); A, Fd = np.zeros(len(d)), np.zeros(len(d))
    for b in loader(d, False):
        obs, gt, nb, mask, idx = split(b); p, _ = m(obs, nb, mm, mask, None, test=True, num_k=5); n = torch.norm(p.reshape(obs.shape[0], 5, PL, 2) - gt.unsqueeze(1), dim=-1)
        A[idx.numpy()] = n.mean(-1).min(-1).values.cpu().numpy(); Fd[idx.numpy()] = n[:, :, -1].min(-1).values.cpu().numpy()
    return A, Fd
@torch.no_grad()
def feats(m, d):
    m.eval(); X = np.zeros((len(d), hp.model_hidden_dim), np.float32)
    for b in loader(d, False):
        obs, gt, nb, mask, idx = split(b); X[idx.numpy()] = latent(m, obs, nb, mask).cpu().numpy()
    return X
log = lambda o: (print(json.dumps(o), flush=True), open(f"{OUT}/{a.stage}{'' if a.c is None else a.c}.jsonl", "a").write(json.dumps(o) + "\n"))
json.dump({"argv": sys.argv, "theta0": TH0, "t": time.strftime("%F %T")}, open(f"{OUT}/{a.stage}{'' if a.c is None else a.c}_argv.json", "w"), ensure_ascii=False)

if a.stage == "cluster":
    from sklearn.cluster import KMeans
    m = net(); X = {s: feats(m, dset(s)) for s in ("train", "val", "test")}; km = KMeans(n_clusters=a.C, n_init=10, random_state=a.seed).fit(X["train"])
    lab = {s: km.predict(X[s]).astype(np.int64) for s in X}; np.savez(f"{OUT}/cluster.npz", centers=km.cluster_centers_, **{f"lab_{s}": lab[s] for s in lab})
    e0 = {s: errs(m, dset(s))[0] for s in ("train", "val")}
    log({"C": a.C, **{f"n_{s}": np.bincount(lab[s], minlength=a.C).tolist() for s in lab}, **{f"theta0_minADE5_{s}_by_cluster": [float(e0[s][lab[s] == c].mean()) for c in range(a.C)] for s in e0}, "theta0_val_minADE5": float(e0["val"].mean())})

elif a.stage == "expert":
    c = a.c; L = np.load(f"{OUT}/cluster.npz"); wt = torch.tensor(np.where(L["lab_train"] == c, 1 + a.alpha, 1 - a.alpha), dtype=torch.float32).cuda(); wv = np.where(L["lab_val"] == c, 1 + a.alpha, 1 - a.alpha)
    m = net(); opt = torch.optim.AdamW(m.parameters(), lr=hp.lr); tr, va = dset("train"), dset("val"); dv = dynmask(va); ED = f"{OUT}/expert{c}"; os.makedirs(ED, exist_ok=True)
    def val(ep):
        A, _ = errs(m, va); return {"epoch": ep, "val_w": float((A * wv)[dv].sum() / wv[dv].sum()), "val_all": float(A[dv].mean()), "val_own": float(A[dv & (L["lab_val"] == c)].mean()), "n_val": int(dv.sum())}
    best = val(0); torch.save(m.state_dict(), f"{ED}/best.pth"); log({**best, "best": True})
    for ep in range(1, a.epochs + 1):
        m.train(); tot = []
        for b in loader(tr, True):
            obs, gt, nb, mask, idx = split(b); B = obs.shape[0]
            with torch.no_grad():
                d = torch.norm(gt.reshape(B, -1).unsqueeze(1) - mm.reshape(mm.shape[0], -1).unsqueeze(0), dim=-1); soft, close = F.softmax(-d, dim=-1), d.argmin(-1)
            p, s = m(obs, nb, mm, mask, close); p, s = p.reshape(B, -1), s.reshape(B, -1)
            li = F.smooth_l1_loss(p, gt.reshape(B, -1), reduction="none").mean(-1) + F.cross_entropy(s, soft, reduction="none")      # the original TUTR loss, per sample
            loss = (wt[idx.cuda()] * li).mean(); opt.zero_grad(); loss.backward(); opt.step(); tot.append(loss.item())
        v = val(ep); isb = v["val_w"] < best["val_w"]
        if isb: best = v; torch.save(m.state_dict(), f"{ED}/best.pth")
        log({**v, "loss": float(np.mean(tot)), "best": isb})
    json.dump(best, open(f"{ED}/best.json", "w"))

elif a.stage == "router":
    L = np.load(f"{OUT}/cluster.npz"); D = {s: dset(s) for s in ("train", "val", "test")}; E = {}
    for c in range(a.C):
        m = net(f"{OUT}/expert{c}/best.pth")
        for s in ("train", "val"): E[s, c] = errs(m, D[s])
    rank = lambda M: M.argsort(1).argsort(1)                                                                                         # [N, C] -> rank of each expert (0 = best)
    tgt = {s: (rank(np.stack([E[s, c][0] for c in range(a.C)], 1)) + rank(np.stack([E[s, c][1] for c in range(a.C)], 1))).argmin(1) for s in ("train", "val")}
    VA = np.stack([E["val", c][0] for c in range(a.C)], 1); dv = dynmask(D["val"]); y = torch.tensor(tgt["train"]).cuda()
    enc = net(); head = nn.Sequential(nn.Linear(hp.model_hidden_dim, 232), nn.ReLU(), nn.Linear(232, a.C)).cuda()
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=hp.lr)
    @torch.no_grad()
    def route(d):
        enc.eval(); head.eval(); P = np.zeros((len(d), a.C), np.float32)
        for b in loader(d, False):
            obs, gt, nb, mask, idx = split(b); P[idx.numpy()] = F.softmax(head(latent(enc, obs, nb, mask)), -1).cpu().numpy()
        return P
    best = None
    for ep in range(1, a.epochs + 1):
        enc.train(); head.train(); tot = []
        for b in loader(D["train"], True):
            obs, gt, nb, mask, idx = split(b); loss = F.cross_entropy(head(latent(enc, obs, nb, mask)), y[idx.cuda()]); opt.zero_grad(); loss.backward(); opt.step(); tot.append(loss.item())
        ch = route(D["val"]).argmax(1); v = {"epoch": ep, "loss": float(np.mean(tot)), "val_routed_minADE5": float(VA[np.arange(len(ch)), ch][dv].mean()), "val_acc": float((ch == tgt["val"])[dv].mean()), "val_choice": np.bincount(ch[dv], minlength=a.C).tolist()}
        isb = best is None or v["val_routed_minADE5"] < best["val_routed_minADE5"]
        if isb: best = v; torch.save({"enc": enc.state_dict(), "head": head.state_dict()}, f"{OUT}/router.pth")
        log({**v, "best": isb})
    st = torch.load(f"{OUT}/router.pth", map_location="cuda", weights_only=True); enc.load_state_dict(st["enc"]); head.load_state_dict(st["head"])
    sel = {}
    for s in ("val", "test"):                                                                                                        # the routed expert per sample, with the world-frame future as the join key
        P = route(D[s]); sel[f"choice_{s}"] = P.argmax(1); sel[f"prob_{s}"] = P; sel[f"gt_{s}"] = np.stack([it[1] for it in D[s].scenario_list]).astype(np.float64)
    np.savez(f"{OUT}/router_choice.npz", **sel)
    ref = {"n_val": int(dv.sum()), "val_by_expert_minADE5": VA[dv].mean(0).tolist(), "val_oracle_minADE5": float(VA[dv].min(1).mean()), "val_cluster_routed_minADE5": float(VA[np.arange(len(VA)), L["lab_val"]][dv].mean()),
           "train_target_share": np.bincount(tgt["train"], minlength=a.C).tolist(), "test_choice": np.bincount(sel["choice_test"], minlength=a.C).tolist()}
    json.dump({"best": best, **ref}, open(f"{OUT}/router_best.json", "w"), indent=1); log({"final": best, **ref})
