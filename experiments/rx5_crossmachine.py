"""RX5：同型號 GPU、不同機器，AR10 的決策與共同評價是否逐位元相同？（CPU 分析）

比較兩份 AR10 的 pipeline.jsonl（預設：本機 3090 的 outputs/ar5/local3090/ 與隊友 3090 的 outputs/ar5/scale/）。
兩邊用同一份程式、同一組 seed，共同的狀態上逐項比較：
  - V_stats（S、A、A∪B 三組候選在共同評價下的平均與最大值）：這些是 float，逐位元相同代表候選 action
    與 15 個評價成員的分數都相同；
  - sel（各 pipeline 選的候選）與 V_sel。官方 off0／off1 的選擇在隊友的紀錄是算術平均（早於 majority_mean
    修正），本機是 majority_mean，所以分開報告，不算進「全部相同」。
另外列出兩邊的環境（GPU、driver、torch、cuDNN），取自各自 run 目錄的 env.json（若有）。

    python experiments/rx5_crossmachine.py --a local3090 --b scale
輸出 outputs/rx5/<a>_vs_<b>.json
"""

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OFFICIAL = ("official_off0", "official_off1")


def load(run):
    p = OUT / "ar5" / run / "pipeline.jsonl"
    recs = {}
    for line in open(p):
        r = json.loads(line)
        recs[r["id"]] = r
    return recs


def env(run):
    p = OUT / "ar5" / run / "env.json"
    if not p.exists():
        return None
    e = json.load(open(p))
    keep = ("torch", "torch_cuda", "cudnn", "gpu_snapshot", "cpu", "driver")
    return {k: (str(v)[:120] if v is not None else None) for k, v in e.items() if k in keep}


def same(x, y):
    if x is None or y is None:
        return x is None and y is None
    return x == y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="local3090")
    ap.add_argument("--b", default="scale")
    a = ap.parse_args()
    A, B = load(a.a), load(a.b)
    ids = sorted(set(A) & set(B))
    rows = []
    for i in ids:
        ra, rb = A[i], B[i]
        vs = {k: same(ra["V_stats"].get(k), rb["V_stats"].get(k)) for k in ra["V_stats"]}
        sel = {k: same(ra["sel"].get(k), rb["sel"].get(k)) for k in ra["sel"]}
        vsel = {k: same(ra["V_sel"].get(k), rb["V_sel"].get(k)) for k in ra["V_sel"]}
        diff = max((abs(ra["V_stats"][k] - rb["V_stats"][k]) for k in ra["V_stats"]
                    if ra["V_stats"].get(k) is not None and rb["V_stats"].get(k) is not None), default=math.nan)
        lock = [k for k in sel if k not in OFFICIAL]
        rows.append(dict(id=i, V_stats_identical=all(vs.values()), V_stats_max_abs_diff=diff,
                         lockstep_sel_identical=all(sel[k] for k in lock),
                         lockstep_V_sel_identical=all(vsel[k] for k in lock),
                         official_sel_identical={k: sel.get(k) for k in OFFICIAL if k in sel},
                         canonical_shape_invariant=(ra.get("canonical_shape_invariant"),
                                                    rb.get("canonical_shape_invariant"))))
    n = len(rows)
    res = dict(a=a.a, b=a.b, n_states=n, ids=ids,
               V_stats_identical=sum(r["V_stats_identical"] for r in rows),
               lockstep_sel_identical=sum(r["lockstep_sel_identical"] for r in rows),
               lockstep_V_sel_identical=sum(r["lockstep_V_sel_identical"] for r in rows),
               official_off0_sel_identical=sum(bool(r["official_sel_identical"].get("official_off0")) for r in rows),
               max_abs_diff=max((r["V_stats_max_abs_diff"] for r in rows), default=None),
               env_a=env(a.a), env_b=env(a.b), rows=rows)
    (OUT / "rx5").mkdir(parents=True, exist_ok=True)
    p = OUT / "rx5" / f"{a.a}_vs_{a.b}.json"
    p.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(f"[rx5] {a.a} vs {a.b}：{n} 個共同狀態；V_stats 逐位元相同 {res['V_stats_identical']}/{n}，"
          f"Lockstep／CRN 的選擇相同 {res['lockstep_sel_identical']}/{n}，V_sel 相同 {res['lockstep_V_sel_identical']}/{n}，"
          f"官方 off0 選擇相同 {res['official_off0_sel_identical']}/{n}（算術平均 vs majority_mean），"
          f"最大差 {res['max_abs_diff']}")
    print(f"[rx5] 寫入 {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
