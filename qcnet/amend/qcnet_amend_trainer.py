"""(2026-12-13 s300 AMEND, QCNet) wrapper over qcnet_vanilla_const_trainer.py (imported unmodified, like qcnet_s300_trainer.py). Samples = rule agents (category == 3 after _apply_dynamic),
identified by the key "<processed file stem>|<agent index inside the scene>". The test split is read only by --am_mode route --am_split test.
  --am_mode cluster : at train start, theta0 encoder latent x_a[:, -1] of every rule agent of train and val -> K-means (C, n_init 10, seed 2024) on train -> <am_out>/cluster.npz, then exit
  --am_mode expert  : full-weight training from theta0 with per-agent loss weight (1+alpha) own cluster / (1-alpha) others (the trainer's own weighted-mean path, tail_agent_weight);
                      every epoch (0 = before training included) the cluster-weighted val minADE5 is written to val.jsonl (val_w); the state with the smallest val_w is kept
                      -> <run>/amend_best.ckpt (or theta0 itself when epoch 0 wins), <run>/amend_best.json
  --am_mode router  : per-expert minADE5 / minFDE5 on train and val -> target = argmin rank(ADE) + rank(FDE); router = copy of the theta0 encoder + Linear(D,232)-ReLU-Linear(232,C),
                      cross-entropy, AdamW lr 1e-4; kept epoch = smallest val minADE5 (dyn) of the routed output -> <am_out>/router.pt, router_choice.npz (val), router_best.json, then exit
  --am_mode route   : the kept router applied to --am_split (val | test) -> <am_out>/router_choice_<split>.npz (keys, tkeys, choice, prob), then exit. No error is computed.
use: python qcnet_amend_trainer.py <qcnet_vanilla_const_trainer.py arguments> --am_mode ... --am_out DIR [--am_labels cluster.npz --am_c c --am_alpha 0.5] [--am_experts ck0,ck1,ck2 --am_epochs 100]
"""
import copy
import json
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

QM = "/media/user/서도현7/QCNet_ours_v7/FEND_GALTraj/experiments/_code/qcnet_machine"
sys.path.insert(0, QM)
import qcnet_vanilla_const_trainer as W                                                      # noqa: E402
_A = list(sys.argv)
import qcnet_v7_trainer as V7                                                                # noqa: E402
sys.argv[:] = _A
assert str(Path(W.__file__).resolve()).startswith(QM), W.__file__
SEED = 2024


STEMS = {}


def tag(ds, split):
    """the processed scenes carry no id: make the dataset attach (file index, index inside the scene) to every agent. Called before any loader worker starts."""
    cls = ds.__class__; assert hasattr(cls, "get") and not cls.__name__.startswith("Am"), cls

    def get(self, idx):
        d = cls.get(self, idx); n = int(d['agent']['num_nodes'])
        d['agent']['am_idx'] = torch.full((n,), int(idx), dtype=torch.long); d['agent']['am_j'] = torch.arange(n); return d
    ds.__class__ = type("Am" + cls.__name__, (cls,), {"get": get}); STEMS[split] = [Path(x).stem for x in ds.processed_paths]; assert len(STEMS[split]) == len(ds)


def akeys(data, split):
    """one key per agent in batch order: "<processed file stem>|<index inside the scene>" """
    st = STEMS[split]; a = data['agent']
    return np.array([f"{st[i]}|{j}" for i, j in zip(a['am_idx'].tolist(), a['am_j'].tolist())])


def tkeys(ds, keys):
    """index keys -> "<stem>|<track id>" (the key of the evaluation dumps) through the processed side files _agent_ids/<stem>.json"""
    d = Path(ds.processed_dir) / "_agent_ids"; cache, out = {}, []
    for k in keys:
        stem, j = k.rsplit("|", 1)
        if stem not in cache:
            cache[stem] = json.loads((d / f"{stem}.json").read_text(encoding="utf-8"))
        t = cache[stem]["agent_ids"][int(j)]; out.append(f"{stem}|{cache[stem]['focal_track_id'] if t == 'AV' else t}")
    return np.array(out)


def rule(m, data):
    b2 = data.clone(); m._apply_dynamic(b2); return b2['agent']['category'] == 3


def main():
    ap = ArgumentParser(add_help=False)
    ap.add_argument("--am_mode", required=True, choices=["cluster", "expert", "router", "route"]); ap.add_argument("--am_out", required=True); ap.add_argument("--am_split", default="val", choices=["val", "test"])
    ap.add_argument("--am_labels", default=""); ap.add_argument("--am_c", type=int, default=-1); ap.add_argument("--am_alpha", type=float, default=0.5)
    ap.add_argument("--am_nc", type=int, default=3); ap.add_argument("--am_experts", default=""); ap.add_argument("--am_epochs", type=int, default=100)
    am, rest = ap.parse_known_args(); sys.argv = [sys.argv[0]] + rest
    assert "--vc_o13" in rest and rest[rest.index("--vc_o13") + 1] == "1" and "--use_weighted_sampler" not in rest and rest[rest.index("--tail_agent_weight") + 1] == "none"
    OUT = Path(am.am_out); OUT.mkdir(parents=True, exist_ok=True); RUN = Path(rest[rest.index("--default_root_dir") + 1]); TH0 = rest[rest.index("--init_ckpt") + 1]
    C = W.QCNetVanillaConst; _vr = C._van_rows; _ofs = C.on_fit_start

    def on_fit_start(self):
        _ofs(self); dm = self.trainer.datamodule; tag(dm.train_dataset, "train"); tag(dm.val_dataset, "val")
    C.on_fit_start = on_fit_start
    log = lambda o: (print("[amend] " + json.dumps(o), flush=True), open(OUT / f"{am.am_mode}.jsonl", "a").write(json.dumps(o) + "\n"))

    def loader(m, split):                                                                    # fixed order, the datamodule's own loader class
        dm = m.trainer.datamodule; v = dm.val_dataloader()
        return v if split == "val" else type(v)(dm.train_dataset, batch_size=v.batch_size, shuffle=False, num_workers=8)

    @torch.no_grad()
    def rows(m, split, latent=False):
        """per rule agent, fixed order: keys, minADE5, minFDE5 (top-5 by score), future path length [, encoder latent]"""
        m.eval(); K, R, X = [], [], []; torch.set_float32_matmul_precision("highest")              # as in the trainer's own val pass (TF32 off)
        for b in loader(m, split):
            b = b.to(m.device); em = rule(m, b)
            if not bool(em.any()):
                continue
            K.append(akeys(b, split)[em.cpu().numpy()]); r = _vr(m, b); R.append({k: r[k] for k in ("a5", "f5", "pl")})
            if latent:
                X.append(m.encoder(b.clone())['x_a'][em][:, -1].float().cpu())
        o = {k: torch.cat([r[k] for r in R]).numpy() for k in R[0]}; o["keys"] = np.concatenate(K); assert len(set(o["keys"])) == len(o["keys"]) == len(o["a5"])
        if latent:
            o["lat"] = torch.cat(X).numpy()
        return o

    if am.am_mode == "cluster":
        def on_train_start(self):
            from sklearn.cluster import KMeans
            R = {s: rows(self, s, latent=True) for s in ("train", "val")}; km = KMeans(n_clusters=am.am_nc, n_init=10, random_state=SEED).fit(R["train"]["lat"])
            lab = {s: km.predict(R[s]["lat"]).astype(np.int64) for s in R}; mp = float(self.min_path); dy = R["val"]["pl"] >= mp
            np.savez(OUT / "cluster.npz", centers=km.cluster_centers_, **{f"keys_{s}": R[s]["keys"] for s in R}, **{f"lab_{s}": lab[s] for s in R})
            log({"C": am.am_nc, **{f"n_{s}": np.bincount(lab[s], minlength=am.am_nc).tolist() for s in lab}, "theta0_minADE5_train_by_cluster": [float(R["train"]["a5"][lab["train"] == c].mean()) for c in range(am.am_nc)],
                 "theta0_val_minADE5_dyn": float(R["val"]["a5"][dy].mean()), "val_n_dyn": int(dy.sum()), "key_example": str(R["val"]["keys"][0])})
            (OUT / "cluster.done").write_text(time.strftime("%F %T")); raise SystemExit("[amend] stage finished")
        C.on_train_start = on_train_start

    elif am.am_mode == "expert":
        L = np.load(am.am_labels, allow_pickle=False); c_ = int(am.am_c); al = float(am.am_alpha); assert 0 <= c_ < am.am_nc
        LT = dict(zip(L["keys_train"].tolist(), L["lab_train"].tolist())); LV = dict(zip(L["keys_val"].tolist(), L["lab_val"].tolist()))
        AM = {"c": None, "best": None}; CY = sys.modules[W._QCNetCycle.__module__]
        CY.tail_agent_weights = lambda is_tail, wa: AM["c"]                                    # the trainer's agent-weight path, coefficient = AMEND weight
        C._scene_weights = lambda self, data, n: torch.ones(n)
        _ts, _ots, _ve, _om = C.training_step, C.on_train_start, C._van_epoch_end, V7._o13_metrics

        def training_step(self, data, batch_idx):
            own = torch.tensor([LT.get(k, -1) == c_ for k in akeys(data, "train")], device=self.device)
            AM["c"] = torch.where(own, torch.full((len(own),), 1 + al, device=self.device), torch.full((len(own),), 1 - al, device=self.device))
            data['agent']['is_tail'] = own; self.tail_agent_weight = "sampler"
            try:
                return _ts(self, data, batch_idx)
            finally:
                self.tail_agent_weight = "none"

        def _van_rows(self, data):
            r = _vr(self, data)
            if r is not None:
                r["lab"] = torch.tensor([LV[k] for k in akeys(data, "val")[rule(self, data).cpu().numpy()]])
            return r

        def _o13_metrics(buf, min_path):
            r = _om(buf, min_path)
            if buf and "lab" in buf[0]:
                a5 = torch.cat([b["a5"] for b in buf]).numpy().astype(np.float64); lab = torch.cat([b["lab"] for b in buf]).numpy(); dy = torch.cat([b["pl"] for b in buf]).numpy() >= float(min_path)
                w = np.where(lab == c_, 1 + al, 1 - al)
                r["val_w"] = float((a5 * w)[dy].sum() / w[dy].sum()); r["val_own"] = float(a5[dy & (lab == c_)].mean()) if (dy & (lab == c_)).any() else None
            return r

        def consider(self, ep, r):
            isb = AM["best"] is None or r["val_w"] < AM["best"]["val_w"]
            if isb:
                AM["best"] = {"epoch": ep, **{k: r[k] for k in ("val_w", "val_own", "val_minADE5", "n_dyn")}}
                if ep > 0:
                    torch.save({k: v.detach().cpu() for k, v in self.state_dict().items()}, RUN / "amend_best_state.pt")
                (RUN / "amend_best.json").write_text(json.dumps(AM["best"], indent=1))

        def on_train_start(self):
            _ots(self)                                                                       # writes the epoch-0 row of val.jsonl
            if self.trainer.is_global_zero and AM["best"] is None:
                consider(self, 0, json.loads(open(RUN / "val.jsonl").readline()))

        def _van_epoch_end(self):
            had = getattr(self, "_van_buf", None) is not None and not self.trainer.sanity_checking
            r = _ve(self)
            if had and r is not None and self.trainer.is_global_zero:
                consider(self, int(self.current_epoch) + 1, r)
            return r

        C.training_step, C._van_rows, C.on_train_start, C._van_epoch_end = training_step, _van_rows, on_train_start, _van_epoch_end; V7._o13_metrics = _o13_metrics

    elif am.am_mode == "router":
        EX = am.am_experts.split(","); assert len(EX) == am.am_nc, EX

        def on_train_start(self):
            F = torch.nn.functional; th0 = {k: v.detach().clone() for k, v in self.state_dict().items()}; E = {}
            for c, ck in enumerate(EX):
                self.load_state_dict(torch.load(ck, map_location=self.device, weights_only=False)["state_dict"])
                for s in ("train", "val"):
                    E[s, c] = rows(self, s); assert (E[s, c]["keys"] == E[s, 0]["keys"]).all()
            self.load_state_dict(th0)
            rank = lambda M: M.argsort(1).argsort(1)
            tgt = {s: (rank(np.stack([E[s, c]["a5"] for c in range(am.am_nc)], 1)) + rank(np.stack([E[s, c]["f5"] for c in range(am.am_nc)], 1))).argmin(1) for s in ("train", "val")}
            TG = dict(zip(E["train", 0]["keys"].tolist(), tgt["train"].tolist())); VA = np.stack([E["val", c]["a5"] for c in range(am.am_nc)], 1); vk = E["val", 0]["keys"]; dy = E["val", 0]["pl"] >= float(self.min_path)
            torch.manual_seed(SEED); enc = copy.deepcopy(self.encoder); D_ = int(self.hidden_dim)
            head = torch.nn.Sequential(torch.nn.Linear(D_, 232), torch.nn.ReLU(), torch.nn.Linear(232, am.am_nc)).to(self.device)
            opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=1e-4); dm = self.trainer.datamodule
            VLD, TLD = loader(self, "val"), dm.train_dataloader()                              # built once: a new loader per epoch leaks worker file handles

            @torch.no_grad()
            def route():
                enc.eval(); head.eval(); K, P = [], []
                for b in VLD:
                    b = b.to(self.device); em = rule(self, b)
                    if bool(em.any()):
                        K.append(akeys(b, "val")[em.cpu().numpy()]); P.append(F.softmax(head(enc(b.clone())['x_a'][em][:, -1]), -1).float().cpu())
                K = np.concatenate(K); assert (K == vk).all(); return torch.cat(P).numpy()
            best = None
            for ep in range(1, am.am_epochs + 1):
                enc.train(); head.train(); tot = []
                for b in TLD:
                    b = b.to(self.device); em = rule(self, b)
                    if not bool(em.any()):
                        continue
                    y = torch.tensor([TG[k] for k in akeys(b, "train")[em.cpu().numpy()]], device=self.device)
                    loss = F.cross_entropy(head(enc(b.clone())['x_a'][em][:, -1]), y); opt.zero_grad(); loss.backward(); opt.step(); tot.append(loss.item())
                ch = route().argmax(1)
                v = {"epoch": ep, "loss": float(np.mean(tot)), "val_routed_minADE5": float(VA[np.arange(len(ch)), ch][dy].mean()), "val_acc": float((ch == tgt["val"])[dy].mean()), "val_choice": np.bincount(ch, minlength=am.am_nc).tolist()}
                isb = best is None or v["val_routed_minADE5"] < best["val_routed_minADE5"]
                if isb:
                    best = v; torch.save({"enc": enc.state_dict(), "head": head.state_dict()}, OUT / "router.pt")
                log({**v, "best": isb})
            st = torch.load(OUT / "router.pt", map_location=self.device); enc.load_state_dict(st["enc"]); head.load_state_dict(st["head"]); P = route()
            try:
                tk = tkeys(dm.val_dataset, vk)
            except Exception as e:                                                               # index keys are kept either way
                tk = np.array([]); log({"tkeys_error": repr(e)})
            np.savez(OUT / "router_choice.npz", keys_val=vk, tkeys_val=tk, choice_val=P.argmax(1), prob_val=P, dyn_val=dy)
            Lb = np.load(am.am_labels); assert (Lb["keys_val"] == vk).all()
            ref = {"val_by_expert_minADE5": VA[dy].mean(0).tolist(), "val_oracle_minADE5": float(VA[dy].min(1).mean()), "val_cluster_routed_minADE5": float(VA[np.arange(len(VA)), Lb["lab_val"]][dy].mean()),
                   "train_target_share": np.bincount(tgt["train"], minlength=am.am_nc).tolist(), "val_n_dyn": int(dy.sum()), "experts": EX}
            (OUT / "router_best.json").write_text(json.dumps({"best": best, **ref}, indent=1)); log({"final": best, **ref})
            (OUT / "router.done").write_text(time.strftime("%F %T")); raise SystemExit("[amend] stage finished")
        C.on_train_start = on_train_start

    else:
        def on_train_start(self):
            F = torch.nn.functional; dm = self.trainer.datamodule; sp = am.am_split; ds = getattr(dm, f"{sp}_dataset"); torch.set_float32_matmul_precision("highest")
            if sp not in STEMS:
                tag(ds, sp)
            enc = copy.deepcopy(self.encoder); head = torch.nn.Sequential(torch.nn.Linear(int(self.hidden_dim), 232), torch.nn.ReLU(), torch.nn.Linear(232, am.am_nc)).to(self.device)
            st = torch.load(OUT / "router.pt", map_location=self.device); enc.load_state_dict(st["enc"]); head.load_state_dict(st["head"]); enc.eval(); head.eval()
            v = dm.val_dataloader(); ld = v if sp == "val" else type(v)(ds, batch_size=v.batch_size, shuffle=False, num_workers=8); K, P = [], []
            with torch.no_grad():
                for b in ld:
                    b = b.to(self.device); em = rule(self, b)
                    if bool(em.any()):
                        K.append(akeys(b, sp)[em.cpu().numpy()]); P.append(F.softmax(head(enc(b.clone())['x_a'][em][:, -1]), -1).float().cpu())
            K = np.concatenate(K); P = torch.cat(P).numpy(); assert len(set(K)) == len(K) == len(P)
            np.savez(OUT / f"router_choice_{sp}.npz", **{f"keys_{sp}": K, f"tkeys_{sp}": tkeys(ds, K), f"choice_{sp}": P.argmax(1), f"prob_{sp}": P})
            log({"split": sp, "n": len(P), "choice": np.bincount(P.argmax(1), minlength=am.am_nc).tolist()})
            (OUT / f"route_{sp}.done").write_text(time.strftime("%F %T")); raise SystemExit("[amend] stage finished")
        C.on_train_start = on_train_start

    print(f"[amend] mode {am.am_mode} out {OUT} c {am.am_c} alpha {am.am_alpha}", flush=True)
    W.main()
    if am.am_mode == "expert":                                                               # loadable checkpoint of the kept state
        b = json.loads((RUN / "amend_best.json").read_text())
        if b["epoch"] == 0:
            b["ckpt"] = TH0
        else:
            ck = torch.load((RUN / "best_ckpt.txt").read_text().splitlines()[0].strip(), map_location="cpu", weights_only=False); sd = torch.load(RUN / "amend_best_state.pt", map_location="cpu")
            assert list(ck["state_dict"].keys()) == list(sd.keys()); ck["state_dict"] = sd; torch.save(ck, RUN / "amend_best.ckpt"); b["ckpt"] = str(RUN / "amend_best.ckpt")
        (RUN / "amend_best.json").write_text(json.dumps(b, indent=1)); (RUN / "amend.done").write_text(time.strftime("%F %T")); print("[amend] kept " + json.dumps(b), flush=True)


if __name__ == "__main__":
    main()
