"""(2026-12-13 s300 AMEND, RHP) shared forward pass: per-sample minADE5 / minFDE5 (top-5 by probability, metres), future path length,
row index (dsId - 1) and the encoder latent values_all[:, 0, -1] (ego node, last observed step, 64-d).
Same forward and the same error formula as ValMinADE6.main in RHP_ours_v7/run/train_rhp_gal.py."""
import torch


@torch.no_grad()
def persample(TS, DL, DEV, ds, gda, foe, gen):
    a = TS.args; dl = DL(ds, batch_size=a["batch_size"], shuffle=False, num_workers=a["num_worker"], collate_fn=ds.collate_fn)
    A5, F5, PLn, RW, LT = [], [], [], [], []
    for hist, fut, mask, gf, adj, dsId, vehId, fr, ego_cur, v_fut, foe_future, foe_truth, man in dl:
        gf, fut, mask, adj, foe_future = gf.to(DEV), fut.to(DEV), mask.to(DEV).float(), adj.to(DEV), foe_future.to(DEV)
        vals = gda(gf, adj); fg = foe(gf, adj, vals)
        out = gen(vals[:, 0], ego_cur, torch.cat((foe_future[:, :, 0:1, 0:4], fg), dim=2), gf)
        d = (out["predicted_trajectory"][..., 0:2] - fut[:, None]).norm(dim=-1) * 0.3048                  # [B,6,T] m
        A_ = (d * mask[:, None]).sum(-1) / mask.sum(-1)[:, None]
        o_ = out["predicted_probability"].float().argsort(-1, descending=True)[:, :5]
        A5.append(A_.gather(1, o_).min(1)[0].cpu()); F5.append(d[:, :, -1].gather(1, o_).min(1)[0].cpu())
        PLn.append(((fut[:, 1:, 0:2] - fut[:, :-1, 0:2]).norm(dim=-1) * 0.3048).sum(-1).cpu())
        RW += [int(x) - 1 for x in dsId]; LT.append(vals[:, 0, -1, :].float().cpu())
    assert RW == list(range(len(ds))), "loader order differs from the sample index"
    return {"a5": torch.cat(A5).numpy(), "f5": torch.cat(F5).numpy(), "plen": torch.cat(PLn).numpy(), "lat": torch.cat(LT).numpy()}
