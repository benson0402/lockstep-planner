"""H0 補充分析：seed 偏差與扣除偏差後的選擇品質。

讀 h0_value_discrimination.py／h0_robocasa.py 產生的 snapshots.jsonl，輸出：

- 每個 seed 的 value 排名一致性（Kendall W，附隨機排列的 99 百分位）；
- 各 seed 實際結果 G 的排名差異（Friedman 檢定）；
- 每個選擇器（PD value、AR value，原始與扣除 seed 偏差）在 G 有差異的存檔點上的
  Spearman、top-1 命中率（附置換檢定 p 值）、regret，以及成敗混合點上選中候選的成功率。

扣除 seed 偏差：對每個存檔點，用「其他」存檔點估計每個 seed 的固定 value 偏移
（各點 value 去均值後平均），從這一點的 value 減掉後再排序（leave-one-snapshot-out）。

用法（只需要 numpy、scipy，任一 venv 皆可）：
    $RC experiments/h0_seed_debias.py outputs/h0/robocasa_h0/snapshots.jsonl
"""

import argparse
import json

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, spearmanr

KEYS = {"values": "PD value", "values_ar": "AR value"}


def load(path):
    snaps = [json.loads(line) for line in open(path)]
    G = [np.array([np.mean([o["G"] for o in oc]) for oc in s["outcomes"]]) for s in snaps]
    succ = [np.array([np.mean([o["success"] for o in oc]) for oc in s["outcomes"]]) for s in snaps]
    return snaps, G, succ


def kendall_w(R):
    m, n = R.shape
    Rs = R.sum(0)
    return 12 * ((Rs - Rs.mean()) ** 2).sum() / (m**2 * (n**3 - n))


def seed_consistency(snaps, key, rng, n_perm=2000):
    R = np.array([rankdata(-np.asarray(s[key])) for s in snaps])
    m, n = R.shape
    null = [kendall_w(np.array([rng.permutation(n) + 1 for _ in range(m)])) for _ in range(n_perm)]
    return kendall_w(R), np.percentile(null, 99), R.mean(0)


def debiased(snaps, key, i):
    V = np.asarray(snaps[i][key], float)
    others = [np.asarray(s[key]) - np.mean(s[key]) for j, s in enumerate(snaps) if j != i]
    return V - V.mean() - np.mean(others, 0)


def scores(snaps, key, idx, debias):
    return {i: debiased(snaps, key, i) if debias else np.asarray(snaps[i][key], float) for i in idx}


def evaluate(V, G, succ, var_idx, mixed_idx, rng, n_perm=5000):
    hit = [G[i][np.argmax(V[i])] >= G[i].max() - 1e-12 for i in var_idx]
    rand_hit = [np.mean(G[i] >= G[i].max() - 1e-12) for i in var_idx]
    null = [np.mean([G[i][rng.integers(len(G[i]))] >= G[i].max() - 1e-12 for i in var_idx]) for _ in range(n_perm)]
    return dict(
        spearman=np.nanmean([spearmanr(V[i], G[i])[0] for i in var_idx]),
        top1=np.mean(hit),
        top1_random=np.mean(rand_hit),
        p=np.mean(np.array(null) >= np.mean(hit)),
        regret=np.mean([G[i].max() - G[i][np.argmax(V[i])] for i in var_idx]),
        chosen_success=np.mean([succ[i][np.argmax(V[i])] for i in mixed_idx]) if mixed_idx else np.nan,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshots")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    snaps, G, succ = load(args.snapshots)
    var_idx = [i for i, g in enumerate(G) if np.ptp(g) > 0]
    mixed_idx = [i for i, s in enumerate(succ) if np.ptp(s) > 0]
    all_s = sum(all(o["success"] for oc in s["outcomes"] for o in oc) for s in snaps)
    all_f = sum(not any(o["success"] for oc in s["outcomes"] for o in oc) for s in snaps)
    disagree = np.mean([oc[0]["success"] != oc[1]["success"] for s in snaps for oc in s["outcomes"] if len(oc) > 1])
    print(f"存檔點 {len(snaps)}：全成功 {all_s}、全失敗 {all_f}、候選成功率不同 {len(mixed_idx)}、G 不同 {len(var_idx)}")
    print(f"同一候選的後續之間成敗不一致：{disagree:.1%}")

    print("\n== seed 一致性 ==")
    for key, name in KEYS.items():
        W, null99, mean_rank = seed_consistency(snaps, key, rng)
        print(f"{name}: Kendall W {W:.3f}（隨機 99 百分位 {null99:.3f}）；各 seed 平均排名 {np.round(mean_rank, 2).tolist()}")
    RG = np.array([rankdata(-G[i]) for i in var_idx])
    print(f"實際結果 G：Kendall W {kendall_w(RG):.3f}，Friedman p = {friedmanchisquare(*RG.T).pvalue:.2f}；"
          f"各 seed 平均排名 {np.round(RG.mean(0), 2).tolist()}")

    print(f"\n== 選擇品質（Spearman／top-1／regret：G 不同的 {len(var_idx)} 點；選中成功率：成敗混合的 {len(mixed_idx)} 點）==")
    rows = []
    for key, name in KEYS.items():
        for deb in (False, True):
            r = evaluate(scores(snaps, key, range(len(snaps)), deb), G, succ, var_idx, mixed_idx, rng)
            rows.append((name + ("，扣除 seed 偏差" if deb else ""), r))
    for name, r in rows:
        print(f"{name:20s} Spearman {r['spearman']:+.3f}  top-1 {r['top1']:.0%}（隨機 {r['top1_random']:.0%}，p = {r['p']:.3f}）"
              f"  regret {r['regret']:.4f}  選中成功率 {r['chosen_success']:.2f}")
    if mixed_idx:
        print(f"{'隨機':20s} 選中成功率 {np.mean([succ[i].mean() for i in mixed_idx]):.2f}；"
              f"oracle {np.mean([succ[i].max() for i in mixed_idx]):.2f}")


if __name__ == "__main__":
    main()
