"""Rebuttal X4（離線，CPU）：CRN 建出的 reference 是否不偏；用完全獨立的 i.i.d. 成員重算主要品質數字。

讀 outputs/ar5/<run>/obs_*.npz（ar10 的成員池，加上 ar5_aloha_pool.py --add --sets iid0,iid1,iid2 補的 i.i.d. 組）。
i.i.d. 組的每個（狀態, q, j, i）都有自己的 seed（見 ar5_aloha_pool.py 的 docstring）。

(a) 不偏性：每種成員類型 (j, i) 的 E[crn − iid]。對每個狀態，取 crn0–2 的平均減 iid0–2 的平均，再對候選平均；
    以狀態為單位 bootstrap。兩者估計同一個量（每個成員的邊際分布與 seed 無關），期望值應為 0。
    關卡：15 種類型合併的 pooled 差值，95% CI 不含 0 → 判定 CRN 有偏（不要開始 X1）。
(b) 精度：三組 iid（與三組 crn，對照）兩兩的候選相對值相關，以及 Spearman–Brown 推算的三組合併信度；
    另報每個狀態 reference 1 與 reference 2 的候選排序一致性（Spearman）。
(c) 三種 reference 下的主要估計量：1 = off＋crn inverse-variance 加權（論文目前的作法，ref_weights），
    2 = 只用 iid，3 = off＋crn＋iid inverse-variance 加權。估計量：官方（off，majority_mean）、CRN 2×1、
    CRN 3×1、iid 3×5（iid 組用官方 majority_mean）。reference 交叉擬合（排除決策用到的組）。
(d) 每個狀態 CRN 2×1 的 captured 在 reference 1 與 2 下的差，落在 ±0.05 內的比例。

不修改 ar5_allocation.py，只 import 它的函式。

    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    $AL experiments/rx4_aloha_reference_validity.py --run r5090_scale --out r5090
輸出 outputs/rx4/<out>/summary.json
"""

import argparse
import itertools
import json
import os

import numpy as np

from ar5_allocation import ALL, boot_ci, build_policies, evaluate, kind_of, load, official_scores, paired_ci, \
    ref_weights, reference

N_BOOT = 10000


def boot_mean_ci(x, seed=0):
    x = np.asarray(x, dtype=float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def sets_of(o, kind):
    return sorted(k for k in o if not k.startswith("_") and kind_of(k) == kind)


def kind_weight(obs, kind):
    """與 ref_weights 相同的作法：1／（同種類各組之間候選相對值的變異）。"""
    v = []
    for o in obs:
        X = np.stack([o[k].mean((1, 2)) for k in sets_of(o, kind)])
        D = X - X.mean(1, keepdims=True)
        v.append(D.var(0, ddof=1).mean())
    return 1.0 / float(np.mean(v))


def unbiasedness(obs):
    """(a) d[state, j, i] = mean_q( mean_r crn_r[q, j, i] − mean_r iid_r[q, j, i] )。"""
    d = np.stack([np.mean([o[k] for k in sets_of(o, "crn")], 0).mean(0)
                  - np.mean([o[k] for k in sets_of(o, "iid")], 0).mean(0) for o in obs])  # (n_obs, 3, 5)
    rows = []
    for j, i in ALL:
        x = d[:, j, i]
        rows.append(dict(j=j, i=i, mean=float(x.mean()), ci95=boot_mean_ci(x, seed=10 * j + i)))
    pooled = d.mean((1, 2))
    ci = boot_mean_ci(pooled, seed=99)
    # 同一個量級的參考：每個狀態候選間的價差（max − min，以 iid 平均估），看偏差相對它有多大
    spread = np.array([np.ptp(np.mean([o[k] for k in sets_of(o, "iid")], 0).mean((1, 2))) for o in obs])
    return dict(by_type=rows, pooled_mean=float(pooled.mean()), pooled_ci95=ci,
                pooled_ci_excludes_zero=bool(ci[0] > 0 or ci[1] < 0),
                median_candidate_spread=float(np.median(spread)))


def placebo(obs):
    """(a) 的補充（不影響關卡）。crn、off 的 seed 與狀態無關，100 個狀態共用同一組噪聲，所以逐類型的差值
    反映的是這幾組固定噪聲的實現，以狀態為單位的 bootstrap 不含 seed 之間的變異。
    對照：同一種類不同組之間（crn−crn、off−off、iid−iid）逐類型顯著的個數；
    以及把 seed 當隨機單位的檢定：45 個 (r, j, i) 的 crn−iid 偏移，以 9 個 future seed (r, j) 為 cluster 算 t。"""
    idx = np.random.default_rng(0).integers(0, len(obs), (N_BOOT, len(obs)))

    def count(a, b):
        d = np.stack([o[a].mean(0) - o[b].mean(0) for o in obs])  # (n_obs, 3, 5)
        n = 0
        for j, i in ALL:
            lo, hi = np.percentile(d[idx, j, i].mean(1), [2.5, 97.5])
            n += bool(lo > 0 or hi < 0)
        lo, hi = np.percentile(d.mean((1, 2))[idx].mean(1), [2.5, 97.5])
        return dict(n_types_ci_excludes_zero=n, pooled_ci95=[float(lo), float(hi)])

    pairs = {}
    for kind in ("crn", "off", "iid"):
        for a, b in itertools.combinations(sets_of(obs[0], kind), 2):
            pairs[f"{a}-{b}"] = count(a, b)
    for a in sets_of(obs[0], "crn"):
        pairs[f"{a}-iid0"] = count(a, "iid0")
    iidm = np.stack([np.mean([o[k] for k in sets_of(o, "iid")], 0).mean(0) for o in obs]).mean(0)  # (3, 5)
    S = np.stack([np.stack([o[k].mean(0) for o in obs]).mean(0) - iidm for k in sets_of(obs[0], "crn")])  # (r, j, i)
    cl = S.mean(2).ravel()
    se = float(cl.std(ddof=1) / np.sqrt(len(cl)))
    return dict(pairs=pairs, seed_level=dict(mean=float(S.mean()), cluster_se=se, t=float(S.mean() / se),
                                             df=len(cl) - 1, n_clusters=len(cl)))


def precision(obs):
    """(b) 兩兩的候選相對值相關與 Spearman–Brown。

    pairwise_r：所有狀態、候選直接合併的 Pearson r（少數候選價差很大的狀態會主導）；
    另報兩個不受單一狀態主導的版本：每個狀態各自的 r 取中位數（per_state_median_r），
    以及每個狀態先除以自己的標準差再合併（standardized_r）。Spearman–Brown 各自另算。"""
    def sb(r, m):
        return float(m * r / (1 + (m - 1) * r))

    out = {}
    for kind in ("iid", "crn", "off"):
        names = sets_of(obs[0], kind)
        per = {k: [o[k].mean((1, 2)) - o[k].mean() for o in obs] for k in names}
        rel = {k: np.concatenate(v) for k, v in per.items()}
        std = {k: np.concatenate([x / x.std() for x in v]) for k, v in per.items()}
        pairs = list(itertools.combinations(names, 2))
        rs = [float(np.corrcoef(rel[a], rel[b])[0, 1]) for a, b in pairs]
        rs_med = [float(np.median([np.corrcoef(x, y)[0, 1] for x, y in zip(per[a], per[b])])) for a, b in pairs]
        rs_std = [float(np.corrcoef(std[a], std[b])[0, 1]) for a, b in pairs]
        m = len(names)
        out[kind] = dict(sets=names, pairs=[f"{a}-{b}" for a, b in pairs],
                         pairwise_r=rs, mean_r=float(np.mean(rs)) if rs else float("nan"),
                         spearman_brown=sb(np.mean(rs), m) if rs else float("nan"),
                         per_state_median_r=rs_med, standardized_r=rs_std,
                         spearman_brown_standardized=sb(np.mean(rs_std), m) if rs else float("nan"))
    return out


def rank_agreement(obs, w1, w2):
    """每個狀態 reference 1 與 2（全部組，不交叉擬合）的 Spearman 相關，以及 argmax 是否相同。"""
    def ranks(x):
        return np.argsort(np.argsort(x))
    rho, same = [], []
    for o in obs:
        a, b = reference(o, set(), w1), reference(o, set(), w2)
        rho.append(float(np.corrcoef(ranks(a), ranks(b))[0, 1]))
        same.append(float(np.argmax(a) == np.argmax(b)))
    return dict(spearman_median=float(np.median(rho)), spearman_mean=float(np.mean(rho)),
                argmax_same=float(np.mean(same)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="r5090_scale")
    ap.add_argument("--out", default="r5090")
    a = ap.parse_args()

    obs = load(a.run)
    need = {"off0", "off1", "crn0", "crn1", "crn2", "iid0", "iid1", "iid2"}
    obs = [o for o in obs if need <= set(o)]
    print(f"[rx4] {len(obs)} 個狀態有完整的 off、crn、iid 組", flush=True)
    assert len(obs) > 0

    w1 = ref_weights(obs)  # off、crn（論文目前的 reference）
    w_iid = kind_weight(obs, "iid")
    refs = {"ref1_off_crn": w1, "ref2_iid": {"iid": 1.0}, "ref3_off_crn_iid": dict(w1, iid=w_iid)}

    res = dict(run=a.run, n_obs=len(obs), weights={k: v for k, v in refs.items()})
    res["a_unbiasedness"] = unbiasedness(obs)
    res["a_placebo_and_seed_level"] = placebo(obs)
    res["b_precision"] = precision(obs)
    res["b_rank_agreement_ref1_vs_ref2"] = rank_agreement(obs, w1, {"iid": 1.0})

    pol = build_policies(obs)
    est = {"official": pol["official (8 cand, 15 members)"],
           "crn_2x1": pol["crn J=(0, 1) I=(0,)"],
           "crn_3x1": pol["crn J=(0, 1, 2) I=(0,)"],
           "iid_3x5": (["iid"], lambda S: (int(official_scores(S["iid"]).argmax()), 0, 8))}
    c, ev = {}, {}
    for rn, w in refs.items():
        c[rn] = {}
        for en, (uses, fn) in est.items():
            r = evaluate(obs, fn, uses, w)
            ev[(rn, en)] = r
            c[rn][en] = dict(captured=r["captured"], captured_ci95=r["captured_ci95"], argmax_agree=r["pcs"],
                             regret=r["regret"], nregret=r["nregret"], self_agree=r["self_agree"], n=r["n"])
        d, lo, hi = paired_ci(ev[(rn, "crn_2x1")], ev[(rn, "official")])
        c[rn]["crn_2x1_minus_official"] = dict(mean=d, ci95=[lo, hi])
        d, lo, hi = paired_ci(ev[(rn, "iid_3x5")], ev[(rn, "crn_2x1")])
        c[rn]["iid_3x5_minus_crn_2x1"] = dict(mean=d, ci95=[lo, hi])
    res["c_estimators"] = c

    p1 = ev[("ref1_off_crn", "crn_2x1")]["per_obs"]
    p2 = ev[("ref2_iid", "crn_2x1")]["per_obs"]
    diff = np.array([x["captured"] - y["captured"] for x, y in zip(p1, p2)])
    res["d_equivalence"] = dict(frac_within_0_05=float(np.mean(np.abs(diff) <= 0.05)),
                                median_abs_diff=float(np.median(np.abs(diff))), mean_diff=float(diff.mean()),
                                mean_diff_ci95=list(boot_ci(diff)))
    res["gate_crn_biased"] = res["a_unbiasedness"]["pooled_ci_excludes_zero"]

    os.makedirs(f"outputs/rx4/{a.out}", exist_ok=True)
    with open(f"outputs/rx4/{a.out}/summary.json", "w") as f:
        json.dump(res, f, indent=1)

    u = res["a_unbiasedness"]
    print(f"(a) pooled E[crn−iid] = {u['pooled_mean']:+.2e}，95% CI [{u['pooled_ci95'][0]:+.2e}, "
          f"{u['pooled_ci95'][1]:+.2e}]，候選價差中位數 {u['median_candidate_spread']:.2e}"
          f"｜關卡：{'CRN 有偏，停止' if res['gate_crn_biased'] else '通過'}")
    print(f"(a) 逐類型 CI 不含 0：{sum(1 for x in u['by_type'] if x['ci95'][0] > 0 or x['ci95'][1] < 0)} / 15")
    pz = res["a_placebo_and_seed_level"]
    print("(a) 對照（逐類型顯著個數／pooled CI）：" + "；".join(
        f"{k} {v['n_types_ci_excludes_zero']} [{v['pooled_ci95'][0]:+.1e}, {v['pooled_ci95'][1]:+.1e}]"
        for k, v in pz["pairs"].items()))
    sl = pz["seed_level"]
    print(f"(a) seed 層級：平均 {sl['mean']:+.2e}，cluster SE {sl['cluster_se']:.2e}，t = {sl['t']:+.2f}（df {sl['df']}）")
    for k, v in res["b_precision"].items():
        f3 = lambda L: ", ".join(f"{x:.3f}" for x in L)  # noqa: E731
        print(f"(b) {k} {v['pairs']}: 合併 r = {f3(v['pairwise_r'])}，Spearman–Brown {v['spearman_brown']:.3f}"
              f"｜每狀態 r 中位數 {f3(v['per_state_median_r'])}｜標準化後合併 r {f3(v['standardized_r'])}，"
              f"Spearman–Brown {v['spearman_brown_standardized']:.3f}")
    print(f"(b) ref1 vs ref2：Spearman 中位數 {res['b_rank_agreement_ref1_vs_ref2']['spearman_median']:.2f}，"
          f"argmax 相同 {res['b_rank_agreement_ref1_vs_ref2']['argmax_same']:.2f}")
    for rn in refs:
        print(f"(c) {rn}")
        for en in est:
            x = c[rn][en]
            print(f"    {en:9s} captured {x['captured']:+.3f} [{x['captured_ci95'][0]:+.3f}, {x['captured_ci95'][1]:+.3f}]"
                  f"  argmax一致 {x['argmax_agree']:.2f}  regret {x['regret']:.2e}  self-agree {x['self_agree']:.2f}  n={x['n']}")
        for k in ("crn_2x1_minus_official", "iid_3x5_minus_crn_2x1"):
            x = c[rn][k]
            print(f"    {k}: {x['mean']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]")
    e = res["d_equivalence"]
    print(f"(d) CRN 2×1 的 captured（ref1 − ref2）落在 ±0.05：{e['frac_within_0_05']:.2f}，"
          f"中位數 |差| {e['median_abs_diff']:.3f}，平均差 {e['mean_diff']:+.3f} {e['mean_diff_ci95']}")


if __name__ == "__main__":
    main()
