"""(12-06) 변형별: 칸 수 m 을 val 덤프에서 고르고(val minADE@5 최소) test 로 보고. usage: msel.py <ds> name=valtraj=testtraj ..."""
import sys, numpy as np
EPS = 1e-4; R = "/media/user/서도현7/TB_SCI/s300/runs/tutr/"
top = lambda x: float(np.sort(x)[::-1][:max(1, int(np.ceil(len(x) * .01)))].mean())
dmin = lambda u, K: np.linalg.norm(u[:, None] - K[:, :, -1], axis=-1).min(1)
def fuse_m(P, Q, m):
    N = len(P); ar = np.arange(N)
    if m == 0: return P[:, :5].copy()
    if m == 5: return Q[:, :5].copy()
    kp = P[:, :5 - m]; d0 = dmin(P[:, 5 - m, -1], kp); ok = np.stack([dmin(Q[:, j, -1], kp) for j in range(6)], 1) >= d0[:, None] * (1 - EPS)
    rank = np.cumsum(ok, 1) * ok; fill = [P[:, 5 - m + i].copy() for i in range(m)]
    for t in range(1, m + 1):
        has = (rank == t).any(1); j = (rank == t).argmax(1); fill[m - t] = np.where(has[:, None, None], Q[ar, j], fill[m - t])
    return np.concatenate([kp, np.stack(fill, 1)], 1)
def fuse_seq(P, Q, m):
    """(12-06 ① 수리) 칸별 순차 융합: 칸 i(θ0 후보 p_{5-m+i} 자리)의 문턱 = p_{5-m+i} 종점의 현재 집합(유지 θ0 + 앞서 채운 칸) 최소 거리.
    안 쓴 전문가 후보를 점수 순으로 보며 현재 집합까지 거리가 문턱 이상인 첫 후보를 넣고, 없으면 p_{5-m+i} 유지. 전문가 = θ0 이면 θ0 상위 5 와 같은 집합."""
    N = len(P); ar = np.arange(N)
    if m == 0: return P[:, :5].copy()
    if m == 5: return Q[:, :5].copy()                                                        # 유지 집합이 비면 fuse_m 과 같게 전문가 상위 5
    S = [P[:, k] for k in range(5 - m)]; used = np.zeros((N, Q.shape[1]), bool)
    for i in range(m):
        E = np.stack([x[:, -1] for x in S], 1); pi = P[:, 5 - m + i]
        th = np.linalg.norm(pi[:, -1][:, None] - E, axis=-1).min(1)
        dq = np.stack([np.linalg.norm(Q[:, j, -1][:, None] - E, axis=-1).min(1) for j in range(Q.shape[1])], 1)
        ok = (dq >= th[:, None] * (1 - EPS)) & ~used; has = ok.any(1); j = ok.argmax(1)
        used[ar[has], j[has]] = True; S.append(np.where(has[:, None, None], Q[ar, j], pi))
    return np.stack(S, 1)
RULE = {"m": fuse_m, "seq": fuse_seq}
def run(ds, items, rule="m"):
    fz = RULE[rule]
    out = {}
    Z = {s: np.load(R + ds + p, allow_pickle=True) for s, p in (("val", "/vanilla/val_theta0/theta0_val_traj.npz"), ("test", "/vanilla/test_dump/theta0_test_traj.npz"))}
    for it in items:
        n, pv, pt = it.split("="); res = {}
        for s, p in (("val", pv), ("test", pt)):
            z = Z[s]; q = np.load(p, allow_pickle=True); assert (z["keys"] == q["keys"]).all(); P, Q, y, dyn = z["wp"].astype(np.float64), q["wp"].astype(np.float64), z["gt"].astype(np.float64), z["dyn"].astype(bool)
            for m in range(6):
                e = np.linalg.norm(fz(P, Q, m) - y[:, None], axis=-1).mean(-1).min(1)[dyn]; res[(s, m)] = (float(e.mean()), top(e))
        ms = min(range(1, 6), key=lambda m: res[("val", m)][0]); out[n] = (ms, res)
        print(ds, f"{n:16s} val 선택 m={ms} | val " + " ".join(f"m{m}:{res[('val', m)][0]:.4f}/{res[('val', m)][1]:.3f}" for m in range(1, 6)) + " | test " + " ".join(f"m{m}:{res[('test', m)][0]:.4f}/{res[('test', m)][1]:.3f}" for m in range(1, 6)) + f" | ★test(m={ms}) {res[('test', ms)][0]:.4f}/{res[('test', ms)][1]:.3f}", flush=True)
    return out
if __name__ == "__main__":
    import os; run(sys.argv[1], sys.argv[2:], rule=os.environ.get("FUSE_RULE", "m"))   # FUSE_RULE=seq 면 칸별 순차 융합
