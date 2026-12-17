"""(2026-12-11) Export scenes for the qualitative figures (TUTR, Saesol and Namyang, Test).
For each dataset: tail candidates = samples in the top 1% of e0 whose fused error r is lower and whose best fused candidate is an expert candidate
(sorted by e0 - r), and common candidates = samples with e0 near the median and a moving ground truth. usage: qual_extract.py out.json"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "/media/user/서도현7/TB_SCI/s300/tutr/ours_v1_scripts")
from msel import fuse_seq
R = "/media/user/서도현7/TB_SCI/s300/runs/"
REG = json.load(open("/media/user/서도현7/TB_SCI/OURS_V1_registry.json"))["ours_cells"]["cells"]["tutr"]
AV2 = {"lis_multi": "/media/user/서도현7/ijat/data/splits/LIS_multi/test/AV2/", "lis_ny": "/media/user/서도현7/ijat/data/splits/LIS_ny/test/AV2/"}
MAP = {"lis_multi": "SS", "lis_ny": "NY"}
RAD = {"lis_multi": 20.0, "lis_ny": 25.0}   # (2026-12-11 v2) intersection zone: within RAD of the centre = mean midpoint of the is_intersection lanes
ade = lambda u, g: np.linalg.norm(u - g[:, None], axis=-1).mean(-1)
out = {}
for ds in ("lis_multi", "lis_ny"):
    c = REG[ds]; z = np.load(R + f"tutr/{ds}/vanilla/test_dump/theta0_test_traj.npz", allow_pickle=True); q = np.load(c["test_traj"], allow_pickle=True)
    keys = np.asarray(z["keys"]).astype(str); assert (keys == np.asarray(q["keys"]).astype(str)).all()
    m = int(c["m"]); dyn = z["dyn"].astype(bool); keys = keys[dyn]
    P, Q, y = z["wp"].astype(np.float64)[dyn], q["wp"].astype(np.float64)[dyn], z["gt"].astype(np.float64)[dyn]
    F = fuse_seq(P, Q, m); aP, aF = ade(P[:, :5], y), ade(F, y); e0, r = aP.min(1), aF.min(1); n = len(e0); k = max(1, int(np.ceil(n * .01)))
    isx = np.zeros((n, 5), bool); isx[:, 5 - m:] = np.abs(F[:, 5 - m:] - P[:, 5 - m:5]).reshape(n, m, -1).max(-1) > 1e-9
    T = np.argsort(-e0)[:k]; bx = isx[np.arange(n), aF.argmin(1)]
    tail = [i for i in T if r[i] < e0[i] and bx[i]]; tail.sort(key=lambda i: -(e0[i] - r[i]))
    plen = np.linalg.norm(np.diff(y, axis=1), axis=-1).sum(1)
    com = [i for i in np.argsort(np.abs(e0 - np.median(e0))) if plen[i] > 12][:400]
    def pack(i, kind):
        sc, tid = keys[i].split("|"); df = pd.read_csv(AV2[ds] + sc + ".csv").sort_values("timestep")
        tr = {int(t): x[["position_x", "position_y", "heading"]].values for t, x in df.groupby("track_id")}
        ego = tr[int(tid)]; assert np.abs(ego[10:40, :2] - y[i]).max() < 1e-2, (keys[i], np.abs(ego[10:40, :2] - y[i]).max())
        return {"kind": kind, "key": keys[i], "e0": float(e0[i]), "r": float(r[i]), "ego": ego.tolist(), "nb": [v.tolist() for t, v in tr.items() if t != int(tid) and len(v) == 40],
                "P": P[i, :5].tolist(), "F": F[i].tolist(), "isx": isx[i].tolist(), "bestP": int(aP[i].argmin()), "bestF": int(aF[i].argmin()), "aP": aP[i].tolist(), "aF": aF[i].tolist()}
    mp = json.load(open(f"/media/user/서도현7/TB_SCI/gal_lora/data/maps/{MAP[ds]}_map.json"))
    ctr = np.mean([[l["centerline"][len(l["centerline"]) // 2][k] for k in ("x", "y")] for l in mp["lane_segments"].values() if l["is_intersection"]], axis=0)
    dctr = np.linalg.norm(y - ctr, axis=-1).min(1); h = lambda v: np.arctan2(v[:, 1], v[:, 0])
    turn = np.abs(np.degrees((h(y[:, -1] - y[:, -6]) - h(y[:, 5] - y[:, 0]) + np.pi) % (2 * np.pi) - np.pi))
    Tall = np.argsort(-e0)[:k]; inz = [i for i in Tall if dctr[i] <= RAD[ds]]; tailz = [i for i in tail if dctr[i] <= RAD[ds]]
    print(ds, "centre", ctr.round(1), "tail", k, "| tail in zone", len(inz), "| in zone, improved, best=expert", len(tailz), flush=True)
    S = []
    for i in tailz[:48]:
        s = pack(i, "tail"); s.update(dctr=float(dctr[i]), turn=float(turn[i]), rank_e0=int(np.where(Tall == i)[0][0])); S.append(s)
    # (2026-12-11 v3) roundabout / intersection samples outside the top-1% condition: within 15 m of the centre, improved, best = expert, sorted by e0 - r
    order = np.argsort(-e0); rk = np.empty(n, int); rk[order] = np.arange(n)
    zz = [i for i in range(n) if dctr[i] <= 15.0 and r[i] < e0[i] and bx[i]]; zz.sort(key=lambda i: -(e0[i] - r[i]))
    print(ds, "zone15 improved best=expert", len(zz), "| top e0 percentiles", [round(100 * rk[i] / n, 1) for i in zz[:12]], flush=True)
    for i in zz[:36]:
        s = pack(i, "zone"); s.update(dctr=float(dctr[i]), turn=float(turn[i]), rank_e0=int(rk[i]), pct_e0=float(100 * rk[i] / n)); S.append(s)
    comS = [pack(i, "common") for i in com]; comS = [s for s in comS if s["nb"]][:16]
    xy = lambda L: [[p["x"], p["y"]] for p in L]
    out[ds] = {"m": m, "n": n, "n_tail": k, "n_tail_candidates": len(tail), "median_e0": float(np.median(e0)), "centre": ctr.tolist(), "radius": RAD[ds], "n_tail_in_zone": len(inz), "n_tail_in_zone_improved": len(tailz), "samples": S + comS,
               "map": {"areas": [{"b": xy(a["area_boundary"]), "holes": [xy(h) for h in a["holes"]]} for a in mp["drivable_areas"].values()],
                       "lanes": [{"c": xy(l["centerline"]), "l": xy(l["left_lane_boundary"]), "r": xy(l["right_lane_boundary"])} for l in mp["lane_segments"].values()]}}
    print(ds, "m", m, "n", n, "tail", k, "tail candidates", len(tail), "common", len(comS), "median e0 %.3f" % np.median(e0), flush=True)
json.dump(out, open(sys.argv[1], "w"))
