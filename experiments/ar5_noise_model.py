"""AR5（離線）：AR planning 選擇品質的雜訊模型與配置規則。

1. 捕獲率的高斯模型：把每個觀測的高精度參考值當真值 μ，策略的估計量 = μ + ε，ε ~ N(0, σ²_obs)
   獨立於候選（共模部分不影響 argmax，已扣掉），σ²_obs 是該策略估計量在這個觀測上的「候選相對值」雜訊變異
   （同種類的多組成員之間的變異）。用 Monte Carlo 算期望捕獲率，和 ar5_allocation 的實測比較。
2. 兩階段抽樣的變異分解（Cochran 的 nested design）：同一個 future 的 value 成員共用 future 樣本，
   候選相對值雜訊 = future 層 σ²_f／J ＋ value 層 σ²_v／(J·I)。每個候選的成本 = J·(c_f + I·c_v)，
   使「雜訊變異 × 成本」最小的 I* = sqrt(σ²_v·c_f／(σ²_f·c_v))。

    python experiments/ar5_noise_model.py --run pool
輸出 outputs/ar5/<run>/noise_model.json
"""

import argparse
import json

import numpy as np

import ar5_allocation as A


def member_set(name):
    """策略名稱 → (成員組種類, 成員列表)；只處理靜態策略。"""
    if name.startswith("official"):
        return "off", A.ALL
    head = name.split()[0]
    kind = {"static": "off", "crn": "crn", "s1crn": "s1crn", "s1off": "s1off"}.get(head)
    if kind is None or "J=" not in name or " N=" in name:
        return None
    J = eval(name.split("J=")[1].split(" I=")[0])
    I = eval(name.split("I=")[1])
    return kind, [(j, i) for j in J for i in I]


def noise_var(obs, kind, mem):
    """每個觀測：估計量（成員平均）的候選相對值雜訊變異（單一候選的變異，已校正扣候選平均的 (N−1)/N）。"""
    idx = tuple(np.array(mem).T)
    out = []
    for o in obs:
        X = np.stack([o[k][(slice(None),) + idx].mean(1) for k in o if not k.startswith("_") and A.kind_of(k) == kind])
        D = X - X.mean(1, keepdims=True)
        out.append(float(D.var(0, ddof=1).mean() * A.N / (A.N - 1)))
    return np.array(out)


def predicted_captured(obs, W, var_per_obs, n_mc=4000, seed=0):
    Z = np.random.default_rng(seed).standard_normal((n_mc, A.N))
    vals = []
    for o, v in zip(obs, var_per_obs):
        mu = A.reference(o, set(), W)
        H = mu.max() - mu.mean()
        q = np.argmax(mu[None] + np.sqrt(v) * Z, 1)
        vals.append(((mu[q] - mu.mean()) / H).mean())
    return float(np.mean(vals))


def two_stage(obs, kind):
    """單一成員的候選相對值雜訊，分成 future 層與 value 層（每個 future 步數 j、value 步數 i 各自估計）。"""
    E = []
    for o in obs:
        Y = np.stack([o[k] for k in o if not k.startswith("_") and A.kind_of(k) == kind])  # (R, N, 3, 5)
        D = Y - Y.mean(1, keepdims=True)
        E.append(D - D.mean(0, keepdims=True))  # 雜訊實現值
    E = np.concatenate([e.reshape(-1, 3, 5) * np.sqrt(e.shape[0] / (e.shape[0] - 1)) for e in E])  # (R·N·obs, 3, 5)
    tot = E.var(0).mean()
    # 同一個 future 的兩個 value 成員共變異 = future 層變異
    cov_f = np.mean([np.mean(E[:, j, a] * E[:, j, b]) for j in range(3) for a in range(5) for b in range(5) if a < b])
    cov_x = np.mean([np.mean(E[:, j, a] * E[:, k, b]) for j in range(3) for k in range(3) if j < k
                     for a in range(5) for b in range(5)])
    return dict(single_member_var=float(tot), future_level_var=float(cov_f), value_level_var=float(tot - cov_f),
                cross_future_cov=float(cov_x), future_share=float(cov_f / tot))


def two_stage_weighted(obs, W, kind):
    """每個狀態各自的兩階段分解。合併變異會被少數絕對雜訊大的狀態主導（確認集 5 個狀態佔 100%），
    所以報：每個狀態 future 層佔比的中位數，以及以「選擇難度」加權（除以該狀態候選間變異）的佔比與對應的 I*。"""
    tots, cfs, Bs = [], [], []
    for o in obs:
        Y = np.stack([o[k] for k in o if not k.startswith("_") and A.kind_of(k) == kind])
        R = Y.shape[0]
        D = Y - Y.mean(1, keepdims=True)
        E = (D - D.mean(0, keepdims=True)).reshape(-1, 3, 5) * np.sqrt(R / (R - 1))
        tots.append(E.var(0).mean())
        cfs.append(np.mean([np.mean(E[:, j, a] * E[:, j, b]) for j in range(3) for a in range(5) for b in range(5) if a < b]))
        Bs.append(A.reference(o, set(), W).var(ddof=1))
    tots, cfs, Bs = map(np.array, (tots, cfs, Bs))
    share = cfs / tots
    w = float((cfs / Bs).sum() / (tots / Bs).sum())
    top5 = float(np.sort(tots)[-5:].sum() / tots.sum())
    return dict(per_state_share_median=float(np.median(share)), per_state_share_iqr=np.percentile(share, [25, 75]).tolist(),
                weighted_share=w, istar_weighted=float(np.sqrt((1 - w) / max(w, 1e-12))),
                pooled_share=float(cfs.sum() / tots.sum()), top5_states_pooled_fraction=top5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="pool")
    ap.add_argument("--alloc", default="allocation.json", help="ar5_allocation.py 的輸出檔名（確認集是 allocation_scale.json）")
    ap.add_argument("--two-stage-only", action="store_true", help="只算每個狀態的兩階段分解 → two_stage.json")
    a = ap.parse_args()
    obs = A.load(a.run)
    W = A.ref_weights(obs)
    if a.two_stage_only:
        nsets = lambda kind: sum(1 for k in obs[0] if not k.startswith("_") and A.kind_of(k) == kind)  # noqa: E731
        r = {k: two_stage_weighted(obs, W, k) for k in ("crn", "off") if nsets(k) >= 2}
        json.dump(r, open(f"outputs/ar5/{a.run}/two_stage.json", "w"), indent=1)
        print(json.dumps(r, indent=1))
        return
    meas = json.load(open(f"outputs/ar5/{a.run}/{a.alloc}"))["policies"]
    rows = []
    for name, v in meas.items():
        ms = member_set(name)
        if ms is None:
            continue
        kind, mem = ms
        if sum(1 for k in obs[0] if not k.startswith("_") and A.kind_of(k) == kind) < 2:
            continue
        vp = noise_var(obs, kind, mem)
        rows.append(dict(policy=name, kind=kind, cost=v["cost"], noise_var=float(vp.mean()), captured=v["captured"],
                         pred_pooled=predicted_captured(obs, W, [vp.mean()] * len(obs)),
                         pred_per_obs=predicted_captured(obs, W, vp)))
    m = np.array([r["captured"] for r in rows])
    res = {"n_policies": len(rows)}
    for key in ("pred_pooled", "pred_per_obs"):
        p = np.array([r[key] for r in rows])
        res[key] = dict(corr=float(np.corrcoef(m, p)[0, 1]), mae=float(np.abs(m - p).mean()), bias=float((m - p).mean()),
                        by_kind={k: dict(n=int(s.sum()), mae=float(np.abs(m[s] - p[s]).mean()),
                                         bias=float((m[s] - p[s]).mean()))
                                 for k in ("off", "crn", "s1off", "s1crn")
                                 for s in [np.array([r["kind"] == k for r in rows])] if s.any()})
    nsets = lambda kind: sum(1 for k in obs[0] if not k.startswith("_") and A.kind_of(k) == kind)  # noqa: E731
    res["two_stage"] = {k: two_stage(obs, k) for k in ("off", "crn", "s1crn") if nsets(k) >= 2}
    for k, t in res["two_stage"].items():
        # 1 步成員：c_f = c_v = 1
        t["optimal_values_per_future_1step"] = float(np.sqrt(t["value_level_var"] / max(t["future_level_var"], 1e-30)))
    res["rows"] = rows
    json.dump(res, open(f"outputs/ar5/{a.run}/noise_model.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
