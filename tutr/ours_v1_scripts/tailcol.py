"""(12-06) 검증: 크게 틀리는 표본에서 충돌 비율이 더 높은가. test 덤프, 차량별 Col-I/Col-II(1순위) × 오차 분위 구간. 오차 = minADE@5 와 ADE@1 두 가지."""
import sys, os, json, numpy as np
sys.path.insert(0, "/media/user/서도현7/TB_SCI")
from collision_rate import corners, overlap
R = "/media/user/서도현7/TB_SCI/s300/runs/tutr/"
def boxes(xy):
    h = np.arctan2(np.gradient(xy[..., 1], axis=-1), np.gradient(xy[..., 0], axis=-1)); return corners(xy[..., 0], xy[..., 1], h), h
hit = lambda ca, ha, cb, hb: bool(overlap(ca, cb, ha, hb).any())
out = {}
for ds in sys.argv[2:]:
    z0 = np.load(R + ds + "/vanilla/test_dump/theta0_test_traj.npz", allow_pickle=True); keys = np.asarray(z0["keys"]).astype(str); dyn = z0["dyn"].astype(bool); y = z0["gt"].astype(np.float64); N = len(y)
    scn = np.array([k.split("|")[0] for k in keys]); uq, inv = np.unique(scn, return_inverse=True); order = np.argsort(inv, kind="stable"); bd = np.searchsorted(inv[order], np.arange(len(uq) + 1)); groups = [order[bd[g]:bd[g + 1]] for g in range(len(uq))]
    cg, hg = boxes(y); gg = set()
    for idx in groups:
        for i in idx:
            for j in idx:
                if i < j and hit(cg[i], hg[i], cg[j], hg[j]): gg.add((i, j)); gg.add((j, i))
    res = {}
    for n, p in (("Vanilla", "vanilla/test_dump/theta0_test_traj.npz"), ("GAL", "gal/test_dump/gal_test_traj.npz"), ("FEND", "fend/test_dump/fend_test_traj.npz")):
        if not os.path.isfile(R + ds + "/" + p): continue
        W = np.load(R + ds + "/" + p, allow_pickle=True)["wp"].astype(np.float64); ade = np.linalg.norm(W - y[:, None], axis=-1).mean(-1); cp, hp = boxes(W[:, 0]); c1 = np.zeros(N, bool); c2 = np.zeros(N, bool)
        for idx in groups:
            for i in idx:
                for j in idx:
                    if i == j or (i, j) in gg: continue
                    if not c1[i] and hit(cp[i], hp[i], cp[j], hp[j]): c1[i] = True
                    if not c2[i] and hit(cp[i], hp[i], cg[j], hg[j]): c2[i] = True
        r = {}
        for en, e in (("minADE5", ade[:, :5].min(1)), ("ADE1", ade[:, 0])):
            ed = e[dyn]; q = np.quantile(ed, [.5, .9, .99]); b = np.digitize(ed, q); rows = []
            for k, lab in enumerate(("0-50%", "50-90%", "90-99%", "99-100%")):
                mk = b == k; rows.append({"bin": lab, "n": int(mk.sum()), "ColI_%": float(c1[dyn][mk].mean() * 100), "ColII_%": float(c2[dyn][mk].mean() * 100), "nI": int(c1[dyn][mk].sum()), "nII": int(c2[dyn][mk].sum())})
            r[en] = rows
            print(ds, n, en, "| 전체 Col-I %.2f%% Col-II %.2f%% | " % (c1[dyn].mean() * 100, c2[dyn].mean() * 100) + " | ".join(f"{x['bin']} (n {x['n']}): I {x['ColI_%']:.2f}% ({x['nI']}) II {x['ColII_%']:.2f}% ({x['nII']})" for x in rows), flush=True)
        r["tail_share"] = {"ColI_in_top10pct_minADE5": float(c1[dyn][np.argsort(-ade[:, :5].min(1)[dyn])[:max(1, dyn.sum() // 10)]].sum() / max(c1[dyn].sum(), 1)), "ColII_in_top10pct_minADE5": float(c2[dyn][np.argsort(-ade[:, :5].min(1)[dyn])[:max(1, dyn.sum() // 10)]].sum() / max(c2[dyn].sum(), 1))}
        print(ds, n, "충돌 차량 중 minADE@5 상위 10%% 표본 비중: Col-I %.1f%% Col-II %.1f%%" % (r["tail_share"]["ColI_in_top10pct_minADE5"] * 100, r["tail_share"]["ColII_in_top10pct_minADE5"] * 100), flush=True)
        res[n] = r
    out[ds] = res
json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
