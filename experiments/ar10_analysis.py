"""AR10 分析：官方 pipeline vs 最終 pipeline（N=8、N=16）的配對比較、分任務、時間。

讀 outputs/ar5/<run>/pipeline.jsonl（ar10_aloha_scale.py 的輸出）。品質用共同評價 V（全新 CRN 噪聲、完整 15 成員，
與所有決策獨立）：每個 pipeline 選中候選的 V，減掉官方候選 S 的平均（隨機選一個官方候選的期望）。
以 S 的 max − mean（平均）正規化成「相對官方候選集的增益」，只是為了好讀；配對差的 CI 以狀態為單位 bootstrap。

    python experiments/ar10_analysis.py --run scale
輸出 outputs/ar5/<run>/ar10_summary.json，以及 official_majority.json：官方 majority_mean 重播後每個狀態的
sel／V_sel（較早的 3090 紀錄以算術平均選，見下方註解）。成員池 npz 不進 git；有這個小檔時，沒有 npz 的機器
也能重跑本分析，rx1_aloha_aggregate.py 與 paper_numbers.py 的 argmax 一致率、regret 比也會用同一套官方選擇。
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ar5_allocation import official_scores

PIPES = ["official_off0", "official_off1", "serial_crn2x1", "final8", "final16"]


def boot(x, n=10000, seed=0):
    x = np.asarray(x, dtype=float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="scale")
    a = ap.parse_args()
    run = Path("outputs/ar5") / a.run
    R = [json.loads(l) for l in (run / "pipeline.jsonl").read_text().splitlines()]
    R = list({r["id"]: r for r in R}.values())
    n = len(R)
    side_path = run / "official_majority.json"
    side = json.loads(side_path.read_text()) if side_path.exists() else None
    replayed = {}
    for r in R:
        # Older AR10 records selected with the raw mean. Replay the official
        # aggregation from the stored members without rewriting the raw data.
        pool_path, pipe_path = run / f"obs_{r['id']}.npz", run / f"pipe_{r['id']}.npz"
        if not (pool_path.exists() and pipe_path.exists()):
            # 沒有成員池（例如從 git clone）：改用先前重播存下的 official_majority.json
            if side is None or r["id"] not in side["states"]:
                raise SystemExit(f"{pool_path} 不存在，也沒有 {side_path}：請在有成員池的機器上先跑一次本分析")
            fix = side["states"][r["id"]]
            r["sel"].update(fix["sel"])
            r["V_sel"].update(fix["V_sel"])
            continue
        with np.load(pool_path) as pool, np.load(pipe_path) as pipe:
            value = pipe["eval_members"][:8].mean((1, 2))
            fix = dict(sel={}, V_sel={}, raw_mean_sel={})
            for set_name in ("off0", "off1"):
                member_key = f"members_{set_name}"
                if member_key not in pool:
                    continue
                members = pool[member_key]
                winner = int(official_scores(members).argmax())
                raw = int(members.mean((1, 2)).argmax())
                r["sel"][f"official_{set_name}"] = winner
                r["V_sel"][f"official_{set_name}"] = float(value[winner])
                fix["sel"][f"official_{set_name}"] = winner
                fix["V_sel"][f"official_{set_name}"] = float(value[winner])
                fix["raw_mean_sel"][f"official_{set_name}"] = raw
            replayed[r["id"]] = fix
    states = {**(side["states"] if side else {}), **replayed}
    if replayed:
        side_path.write_text(json.dumps(dict(
            note="official majority_mean selection replayed from obs_*.npz members; V_sel uses pipe_*.npz eval_members",
            states=dict(sorted(states.items()))), indent=1) + "\n")
    used = [states[r["id"]] for r in R]
    decisions = sum(len(s["sel"]) for s in used)
    flips = sum(s["sel"][k] != s["raw_mean_sel"][k] for s in used for k in s["sel"])
    H = np.mean([r["V_stats"]["S_max"] - r["V_stats"]["S_mean"] for r in R])
    # --no-n16 的 run 沒有 final16（V_sel 為 None、沒有 N=16 的時間）：只分析每個狀態都有的 pipeline
    pipes = [p for p in PIPES if all(r["V_sel"].get(p) is not None for r in R)]
    gain = {p: np.array([r["V_sel"][p] - r["V_stats"]["S_mean"] for r in R if r["V_sel"].get(p) is not None]) for p in PIPES}
    out = dict(n_states=n, mean_S_headroom=float(H), official_aggregation="majority_mean",
               official_aggregation_audit=dict(decisions=decisions, winner_flips_vs_mean=flips))
    print(f"{n} 個狀態；官方候選集的 max − mean 平均 {H:.2e}（以此正規化）")
    print(f"{'pipeline':16s} {'增益/H':>7s}  95% CI")
    for p in pipes:
        g = gain[p]
        out[p] = dict(gain=float(g.mean()), gain_norm=float(g.mean() / H), ci_norm=[c / H for c in boot(g)])
        print(f"{p:16s} {g.mean() / H:7.3f}  [{out[p]['ci_norm'][0]:.3f}, {out[p]['ci_norm'][1]:.3f}]")
    # 配對差
    pairs = [("final8", "official_off0"), ("final16", "official_off0"), ("serial_crn2x1", "official_off0"),
             ("final8", "serial_crn2x1"), ("final16", "final8")]
    out["paired"] = {}
    print("\n配對差（÷H）")
    for x, y in [(x, y) for x, y in pairs if x in pipes and y in pipes]:
        d = np.array([r["V_sel"][x] - r["V_sel"][y] for r in R])
        ci = boot(d)
        out["paired"][f"{x}-{y}"] = dict(mean_norm=float(d.mean() / H), ci_norm=[c / H for c in ci],
                                         p_better=float(np.mean(d > 0)), p_equal=float(np.mean(d == 0)))
        print(f"  {x:14s} − {y:14s} {d.mean() / H:+.3f} [{ci[0] / H:+.3f}, {ci[1] / H:+.3f}]  "
              f"較好 {np.mean(d > 0):.2f}、相同 {np.mean(d == 0):.2f}")
    # 每個狀態各自正規化的捕獲率（各 pipeline 相對自己的候選集：官方、serial CRN 用 S，最終 N=8 用 A，N=16 用 A∪B）。
    # 上面以平均 headroom 正規化的增益會被 headroom 大的任務（eggplant）主導，這個指標與 AR5 的 captured 同義。
    own = dict(official_off0="S", official_off1="S", serial_crn2x1="S", final8="A", final16="AB")
    cap = {p: np.array([(r["V_sel"][p] - r["V_stats"][f"{s}_mean"]) / (r["V_stats"][f"{s}_max"] - r["V_stats"][f"{s}_mean"])
                        for r in R]) for p, s in own.items() if p in pipes}
    out["captured_per_state"] = {p: dict(mean=float(v.mean()), ci=boot(v)) for p, v in cap.items()}
    print("\n每個狀態正規化的捕獲率（相對自己的候選集）")
    for p, v in cap.items():
        print(f"  {p:16s} {v.mean():.3f} [{boot(v)[0]:.3f}, {boot(v)[1]:.3f}]")
    out["captured_per_state_paired"] = {}
    for x, y in [(x, y) for x, y in pairs if x in pipes and y in pipes]:
        d = cap[x] - cap[y]
        out["captured_per_state_paired"][f"{x}-{y}"] = dict(mean=float(d.mean()), ci=boot(d))
        print(f"  {x:14s} − {y:14s} {d.mean():+.3f} [{boot(d)[0]:+.3f}, {boot(d)[1]:+.3f}]")
    # 官方自我一致、標準形狀
    same = [r["sel"]["official_off0"] == r["sel"]["official_off1"] for r in R if r["sel"].get("official_off1") is not None]
    out["official_self_agree"] = float(np.mean(same))
    inv = [r["canonical_shape_invariant"] for r in R if r["canonical_shape_invariant"] is not None]  # 沒跑 N=16 時為 None
    out["canonical_shape_invariant"] = float(np.mean(inv)) if inv else None
    inv_txt = f"{out['canonical_shape_invariant']:.2f}" if inv else "（沒跑 N=16）"
    print(f"\n官方換 seed 選同一個：{out['official_self_agree']:.2f}；標準形狀下 N=16 前 8 個分數與 N=8 逐位元相同：{inv_txt}")
    # 時間
    T = defaultdict(list)
    for r in R:
        t = r["t"]
        T["official"].append(t["action_serial"] + t["pool_off0"])
        T["final8"].append(t["action_condshare_8"] + t["plan_final_8"])
        if "final16" in pipes:
            T["final16"].append(t["action_condshare_8"] + t["action_condshare_extra8"] + t["plan_final_16"])
        T["action_serial"].append(t["action_serial"])
        T["action_condshare_8"].append(t["action_condshare_8"])
        T["plan_final_8"].append(t["plan_final_8"])
        if "final16" in pipes:
            T["plan_final_16"].append(t["plan_final_16"])
        T["state_total"].append(t["state_total"])
    out["time_s"] = {k: float(np.mean(v)) for k, v in T.items()}
    o = out["time_s"]
    n16 = f"N=16 {o['final16']:.1f} s（{o['official'] / o['final16']:.2f}×）；" if "final16" in o else ""
    print(f"時間：官方 {o['official']:.1f} s，最終 N=8 {o['final8']:.1f} s（{o['official'] / o['final8']:.2f}×），"
          f"{n16}每個狀態實驗總時間 {o['state_total']:.0f} s")
    # 分任務
    out["by_task"] = {}
    print("\n分任務（增益/H：官方、最終 N=8、N=16；最終 − 官方）")
    for task in sorted({r["task"] for r in R}):
        rs = [r for r in R if r["task"] == task]
        h = np.mean([r["V_stats"]["S_max"] - r["V_stats"]["S_mean"] for r in rs])
        g = {p: np.mean([r["V_sel"][p] - r["V_stats"]["S_mean"] for r in rs]) / h
             for p in ("official_off0", "final8", "final16") if p in pipes}
        d = np.array([r["V_sel"]["final8"] - r["V_sel"]["official_off0"] for r in rs])
        ci = boot(d)
        out["by_task"][task] = dict(n=len(rs), headroom=float(h), **{p: float(v) for p, v in g.items()},
                                    final8_minus_official_norm=float(d.mean() / h), ci_norm=[c / h for c in ci])
        print(f"  {task:32s} n={len(rs):3d} H={h:.1e}  {g['official_off0']:.2f} {g['final8']:.2f} {g.get('final16', np.nan):.2f}  "
              f"{d.mean() / h:+.2f} [{ci[0] / h:+.2f}, {ci[1] / h:+.2f}]")
    (run / "ar10_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
