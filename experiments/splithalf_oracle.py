"""Split-half oracle：Best-of-N 的 oracle 增益有多少是可重現的。

每個存檔點的每個候選都有兩次後續 rollout（cont_seed 195、196）。
用其中一次挑出最好的候選（同分時取平均），再看它在另一次的結果；
兩個方向取平均。若候選間的成敗差異大多來自後續的混沌敏感度，
split-half oracle 會接近隨機，代表沒有任何評估器能從生成結果抓到這個差距。

輸入：H0-RoboCasa 的 snapshots.jsonl，或 div_robocasa 的 outcomes.jsonl（依 knob 分組）。

    python experiments/splithalf_oracle.py \
        --h0 outputs/h0/robocasa_h0/snapshots.jsonl \
        --div outputs/div/mixed11/outcomes.jsonl outputs/div/mixed11_b/outcomes.jsonl
"""
import argparse
import ast
import json
from collections import defaultdict

import numpy as np


def load(path):
    rows = []
    for line in open(path):
        d = json.loads(line)
        oc = d["outcomes"]
        if isinstance(oc, str):
            oc = ast.literal_eval(oc)
        d["outcomes"] = oc
        rows.append(d)
    return rows


def matrix(row, key="success"):
    """回傳 (候選數, 2) 的結果矩陣。"""
    return np.array([[float(o[key]) for o in cand[:2]] for cand in row["outcomes"]])


def split_half(S):
    """S: (N, 2)。回傳 (隨機, 原始 oracle, split-half oracle, split-half 第一名)。"""
    rand = S.mean()
    full = S.mean(1).max()
    sh = []
    for a, b in ((0, 1), (1, 0)):
        best = S[:, a] == S[:, a].max()
        sh.append(S[best, b].mean())
    return rand, full, float(np.mean(sh))


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def report(name, rows, key="success"):
    stats = np.array([split_half(matrix(r, key)) for r in rows])
    mixed = np.array([np.ptp(matrix(r, key).mean(1)) > 0 for r in rows])
    # 只用第一次後續判定是否為混合點，避免用到評估那一半
    mixed_a = np.array([np.ptp(matrix(r, key)[:, 0]) > 0 for r in rows])
    out = {"name": name, "key": key, "n_points": len(rows)}
    for tag, m in (("all", np.ones(len(rows), bool)), ("mixed", mixed), ("mixed_by_half", mixed_a)):
        s = stats[m]
        if len(s) == 0:
            continue
        gain = s[:, 2] - s[:, 0]
        out[tag] = {
            "n": int(m.sum()),
            "random": float(s[:, 0].mean()),
            "oracle": float(s[:, 1].mean()),
            "splithalf_oracle": float(s[:, 2].mean()),
            "splithalf_gain": float(gain.mean()),
            "gain_ci95": boot_ci(gain),
            "oracle_gain": float((s[:, 1] - s[:, 0]).mean()),
        }
    # 同一候選兩次後續的一致率
    agree = np.concatenate([matrix(r, key)[:, 0] == matrix(r, key)[:, 1] for r in rows])
    out["cont_agreement"] = float(agree.mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h0", default="outputs/h0/robocasa_h0/snapshots.jsonl")
    ap.add_argument("--div", nargs="*", default=[])
    ap.add_argument("--out", default="outputs/splithalf/summary.json")
    a = ap.parse_args()

    results = []
    h0 = load(a.h0)
    results.append(report("h0_robocasa", h0))
    by_knob = defaultdict(list)
    for p in a.div:
        for r in load(p):
            by_knob[r["knob"]].append(r)
    for k, rows in by_knob.items():
        results.append(report(f"div_{k}", rows))

    import os
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)
    for r in results:
        print(f"== {r['name']}  points={r['n_points']}  cont_agree={r['cont_agreement']:.3f}")
        for tag in ("all", "mixed", "mixed_by_half"):
            if tag in r:
                s = r[tag]
                print(f"  {tag:14s} n={s['n']:3d} random={s['random']:.3f} oracle={s['oracle']:.3f} "
                      f"splithalf={s['splithalf_oracle']:.3f} gain={s['splithalf_gain']:+.3f} "
                      f"CI[{s['gain_ci95'][0]:+.3f},{s['gain_ci95'][1]:+.3f}]")


if __name__ == "__main__":
    main()
