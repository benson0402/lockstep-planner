"""Rebuttal X1（離線，CPU）：每個狀態各自用 seed（--per-state-seeds）時，主要品質數字是否成立。

讀 outputs/ar5/<run>/pipeline.jsonl（ar10_aloha_scale.py 的輸出）：三輪 per-state seed（--replicate 0、1、2），
以及原本所有狀態共用 seed 的 run（對照組）。不修改 ar10_analysis.py，直接從 jsonl 計算。

估計量：official_off0、serial_crn2x1（都在官方候選 S 上選），final8（在 Lockstep 的候選 A 上選）。
指標都以共同評價 V（全新 CRN 噪聲、完整 15 成員，與決策獨立）計算，每個狀態：
  argmax 一致：選中的 V 等於該候選集合的 V 最大值（S_max；final8 用 A_max）
  regret：S_max − V_sel（final8 用 A_max）
  captured：(V_sel − S_mean) / (S_max − S_mean)（final8 用 A）
regret 比 = serial_crn2x1 的 regret 總和 ÷ official_off0 的 regret 總和。
合併三輪時，先對每個狀態平均三輪，再對狀態平均；95% CI 以狀態為單位 bootstrap（同一狀態的三輪一起抽）。

    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    $AL experiments/rx1_aloha_aggregate.py --runs r5090_x1r0,r5090_x1r1,r5090_x1r2 --baseline r5090_scale --out r5090
輸出 outputs/rx1/<out>/summary.json
"""

import argparse
import json
import os

import numpy as np

ARMS = {"official_off0": "S", "serial_crn2x1": "S", "final8": "A"}
N_BOOT = 10000


def load(run):
    """讀 pipeline.jsonl。較早的紀錄（3090 的 scale run）以算術平均選官方候選；若有 ar10_analysis.py 存下的
    official_majority.json，就換成官方 majority_mean 的選擇，與 ar10_summary.json 的 captured 用同一套。"""
    recs = {}
    for line in open(f"outputs/ar5/{run}/pipeline.jsonl"):
        r = json.loads(line)
        recs[r["id"]] = r
    side = f"outputs/ar5/{run}/official_majority.json"
    if os.path.exists(side):
        for i, fix in json.load(open(side))["states"].items():
            if i in recs:
                recs[i]["sel"].update(fix["sel"])
                recs[i]["V_sel"].update(fix["V_sel"])
    return recs


def metrics(r):
    """一個狀態、每個估計量的 (agree, regret, captured)。"""
    out = {}
    st = r["V_stats"]
    for arm, cs in ARMS.items():
        v, mx, mn = r["V_sel"][arm], st[f"{cs}_max"], st[f"{cs}_mean"]
        out[arm] = (float(abs(v - mx) < 1e-12), mx - v, (v - mn) / (mx - mn) if mx > mn else 0.0)
    return out


def summarize(M, ids, seed=0):
    """M[k][id][arm] = (agree, regret, captured)，k 為重複；回傳各指標的平均與 bootstrap CI。"""
    K = len(M)
    # arr[state, rep, arm, metric]
    arr = np.array([[[M[k][i][a] for a in ARMS] for k in range(K)] for i in ids])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), (N_BOOT, len(ids)))

    def stat(x):  # x: (state, rep, arm, metric) → dict
        per_state = x.mean(1)  # 先平均重複
        res = {}
        for arm_index, arm in enumerate(ARMS):
            res[arm] = dict(argmax_agree=float(per_state[:, arm_index, 0].mean()), regret=float(per_state[:, arm_index, 1].mean()),
                            captured=float(per_state[:, arm_index, 2].mean()))
        reg = x[..., 1]  # (state, rep, arm)
        res["regret_ratio_crn_over_off"] = float(reg[:, :, 1].sum() / reg[:, :, 0].sum())
        res["captured_crn_minus_off"] = res["serial_crn2x1"]["captured"] - res["official_off0"]["captured"]
        res["agree_crn_minus_off"] = res["serial_crn2x1"]["argmax_agree"] - res["official_off0"]["argmax_agree"]
        return res

    point = stat(arr)
    boots = [stat(arr[b]) for b in idx]

    def ci(f):
        v = np.array([f(b) for b in boots])
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    for arm in ARMS:
        for m in ("argmax_agree", "regret", "captured"):
            point[arm][f"{m}_ci95"] = ci(lambda b, a=arm, m=m: b[a][m])
    for m in ("regret_ratio_crn_over_off", "captured_crn_minus_off", "agree_crn_minus_off"):
        point[f"{m}_ci95"] = ci(lambda b, m=m: b[m])
    point["n_states"] = len(ids)
    point["n_replicates"] = K
    return point


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="r5090_x1r0,r5090_x1r1,r5090_x1r2")
    ap.add_argument("--baseline", default="r5090_scale")
    ap.add_argument("--out", default="r5090")
    # 敏感度：去掉指定狀態後再合併一次。預設 069（候選價差最大的狀態）
    ap.add_argument("--drop", default="069", help="逗號分隔的狀態 id；空字串表示不做")
    a = ap.parse_args()

    runs = a.runs.split(",")
    data = {r: load(r) for r in runs}
    base = load(a.baseline)
    ids = sorted(set.intersection(*[set(d) for d in data.values()], set(base)))
    print(f"[rx1] {len(ids)} 個狀態同時出現在 {runs} 與 {a.baseline}", flush=True)
    for r, d in data.items():
        bases = [d[i].get("base") for i in ids]
        assert all(b is not None for b in bases), f"{r} 沒有 per-state seed 的紀錄"
        assert len(set(bases)) == len(ids), f"{r} 的 base 有重複"
    M = [{i: metrics(data[r][i]) for i in ids} for r in runs]
    Mb = [{i: metrics(base[i]) for i in ids}]

    res = dict(runs=runs, baseline=a.baseline, ids=ids,
               per_replicate={r: summarize([M[k]], ids, seed=k) for k, r in enumerate(runs)},
               pooled=summarize(M, ids, seed=7),
               baseline_shared_seed=summarize(Mb, ids, seed=11))
    drop = [x for x in a.drop.split(",") if x]
    if drop:
        kept = [i for i in ids if i not in drop]
        res["pooled_without_dropped"] = dict(dropped=drop, **summarize(M, kept, seed=7))
        res["baseline_without_dropped"] = dict(dropped=drop, **summarize(Mb, kept, seed=11))
    os.makedirs(f"outputs/rx1/{a.out}", exist_ok=True)
    with open(f"outputs/rx1/{a.out}/summary.json", "w") as f:
        json.dump(res, f, indent=1)

    def ci(c, f="{:.2f}"):
        return "[" + ", ".join(f.format(v) for v in c) + "]"

    def show(name, s):
        print(f"{name}（{s['n_states']} 個狀態 × {s['n_replicates']} 輪）")
        for arm in ARMS:
            x = s[arm]
            print(f"   {arm:14s} argmax一致 {x['argmax_agree']:.2f} {ci(x['argmax_agree_ci95'])}  "
                  f"captured {x['captured']:+.3f} {ci(x['captured_ci95'], '{:+.3f}')}  regret {x['regret']:.2e}")
        print(f"   regret 比（CRN 2×1 ÷ 官方）{s['regret_ratio_crn_over_off']:.2f} {ci(s['regret_ratio_crn_over_off_ci95'])}"
              f"｜captured 差 {s['captured_crn_minus_off']:+.3f} {ci(s['captured_crn_minus_off_ci95'], '{:+.3f}')}"
              f"｜一致率差 {s['agree_crn_minus_off']:+.2f} {ci(s['agree_crn_minus_off_ci95'], '{:+.2f}')}")

    for r in runs:
        show(r, res["per_replicate"][r])
    show("合併", res["pooled"])
    show(f"對照：{a.baseline}（共用 seed）", res["baseline_shared_seed"])
    if drop:
        show(f"合併，去掉 {','.join(drop)}", res["pooled_without_dropped"])
        show(f"對照，去掉 {','.join(drop)}", res["baseline_without_dropped"])


if __name__ == "__main__":
    main()
