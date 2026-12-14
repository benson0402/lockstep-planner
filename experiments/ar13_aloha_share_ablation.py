"""AR13：future 階段條件共用（AR9）會不會傷選擇品質——AR10 的 100 個狀態上，開／關 future 共用的配對消融。

推論模式：AR planning（官方 ALOHA policy＋planning model），cudnn 固定（跨 process 逐位元可重現，AR11）。
AR10 發現最終 pipeline 在候選 A（條件共用 action）上的 captured 0.854，比 CRN 2×1 在官方候選 S 上的 0.911 低
（−0.057 [−0.119, +0.001]）。兩個可能：future 共用本身有代價，或 A 這組候選比較難選。這裡把兩者拆開：
每個狀態重建 S（官方 serial action）與 A（條件共用 action，seed base+0..7），先檢查與 AR10 存檔逐位元相同，
再對 {S, A} × {crn0, crn1} × {共用, 不共用} 各算 CRN 2×1（future 1、3 步 × value 1 步）的分數，CHUNK=8 標準形狀。
品質用 AR10 的共同評價 V（crn8，15 成員，與這裡的噪聲獨立）。

輸出 outputs/ar13/<run>/scores_<id>.npz、records.jsonl、summary.json。可中斷續跑。
    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    HF_HUB_OFFLINE=1 $AL experiments/ar13_aloha_share_ablation.py --run main
    third_party/cosmos-policy/.venv/bin/python experiments/ar13_aloha_share_ablation.py --run main --analyze
"""

import argparse
import itertools
import json

import common  # noqa: F401
from common import OUTPUTS, env_info, out_dir, save_json

import numpy as np

from ar5_allocation import official_scores

SETS = ("crn0", "crn1")
SHARES = (True, False)
CANDS = ("S", "A")


def key(c, s, sh):
    return f"{c}_{s}_{'share' if sh else 'noshare'}"


def boot(x, n=10000, seed=0):
    x = np.asarray(x, dtype=float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def analyze(out, ar10_run):
    recs = [json.loads(line) for line in open(out / "records.jsonl")]
    recs = list({r["id"]: r for r in recs}.values())
    res = dict(n_states=len(recs), repro_actions_S=float(np.mean([r["repro_S"] for r in recs])),
               repro_actions_A=float(np.mean([r["repro_A"] for r in recs])),
               repro_score_final8=float(np.mean([r["repro_final8"] for r in recs])))
    cap = {}
    for r in recs:
        p = np.load(OUTPUTS / "ar5" / ar10_run / f"pipe_{r['id']}.npz")
        V = p["eval_members"].mean((1, 2))
        z = np.load(out / f"scores_{r['id']}.npz")
        for c, sl in (("S", slice(0, 8)), ("A", slice(8, 16))):
            v = V[sl]
            for s, sh in itertools.product(SETS, SHARES):
                k = key(c, s, sh)
                cap.setdefault(k, []).append((v[int(np.argmax(z[k]))] - v.mean()) / (v.max() - v.mean()))
    cap = {k: np.array(v) for k, v in cap.items()}
    res["captured"] = {k: dict(mean=float(v.mean()), ci=boot(v)) for k, v in cap.items()}
    # 共用 − 不共用（兩組 seed 平均），分 S、A 與合併
    res["share_minus_noshare"] = {}
    for c in CANDS + ("both",):
        cs = CANDS if c == "both" else (c,)
        d = np.mean([cap[key(cc, s, True)] - cap[key(cc, s, False)] for cc in cs for s in SETS], 0)
        res["share_minus_noshare"][c] = dict(mean=float(d.mean()), ci=boot(d))
    # 候選組難度：不共用時 A − S
    d = np.mean([cap[key("A", s, False)] - cap[key("S", s, False)] for s in SETS], 0)
    res["A_minus_S_noshare"] = dict(mean=float(d.mean()), ci=boot(d))
    # 同一組 seed 下，共用與不共用選到同一個候選的比例
    same = {c: [] for c in CANDS}
    for r in recs:
        z = np.load(out / f"scores_{r['id']}.npz")
        for c in CANDS:
            same[c] += [int(np.argmax(z[key(c, s, True)])) == int(np.argmax(z[key(c, s, False)])) for s in SETS]
    res["same_selection_share_vs_noshare"] = {c: float(np.mean(v)) for c, v in same.items()}
    # --split-control：共用的批次形狀（1＋7 列）但不共用。和不共用（8 列）比，改變的決策只來自批次形狀；
    # 和共用比，改變的決策只來自共用本身。
    split = {c: dict(vs_noshare=[], vs_share=[]) for c in CANDS}
    for r in recs:
        z = np.load(out / f"scores_{r['id']}.npz")
        for c, s in itertools.product(CANDS, SETS):
            if f"{c}_{s}_split" not in z.files:
                continue
            q = int(np.argmax(z[f"{c}_{s}_split"]))
            split[c]["vs_noshare"].append(q == int(np.argmax(z[key(c, s, False)])))
            split[c]["vs_share"].append(q == int(np.argmax(z[key(c, s, True)])))
    if any(v["vs_noshare"] for v in split.values()):
        res["split_control_same_selection"] = {c: {k: float(np.mean(x)) for k, x in v.items() if x}
                                               for c, v in split.items()}
    # 公平的端到端比較：官方與 Lockstep（N=8）各取兩組 seed 的平均捕獲率（同一個共同評價 V）。
    # 官方：AR10 的 off0、off1 在候選 S 上的選擇；Lockstep：本實驗 A 上 crn0、crn1（future 共用）的選擇。
    off2, lock2 = [], []
    source = OUTPUTS / "ar5" / ar10_run
    for r in recs:
        with np.load(source / f"pipe_{r['id']}.npz") as pipe, np.load(source / f"obs_{r['id']}.npz") as pool, \
                np.load(out / f"scores_{r['id']}.npz") as z:
            E = pipe["eval_members"].mean((1, 2))
            S, A = E[:8], E[8:16]
            cs = lambda v, q: (v[q] - v.mean()) / (v.max() - v.mean())  # noqa: E731
            off2.append(np.mean([cs(S, official_scores(pool[f"members_off{i}"]).argmax()) for i in range(len(SETS))]))
            lock2.append(np.mean([cs(A, int(np.argmax(z[key("A", s, True)]))) for s in SETS]))
    off2, lock2 = np.array(off2), np.array(lock2)
    res["endtoend_2sets"] = dict(official=dict(mean=float(off2.mean()), ci=boot(off2)),
                                 lockstep8=dict(mean=float(lock2.mean()), ci=boot(lock2)),
                                 diff=dict(mean=float((lock2 - off2).mean()), ci=boot(lock2 - off2)))
    save_json(res, out / "summary.json")
    print(json.dumps(res, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--ar10-run", default="scale")
    ap.add_argument("--n-obs", type=int, default=140)
    ap.add_argument("--start", type=int, default=40)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--split-control", action="store_true",
                    help="另算「不共用、但 future 拆成 1＋7 列」：共用的批次形狀而沒有共用本身（12/01 方法審查建議）")
    a = ap.parse_args()
    out = out_dir(f"ar13/{a.run}")
    if a.analyze:
        return analyze(out, a.ar10_run)

    import time

    import torch

    from ar0_aloha_planning import PLANNING_CFG, sample_observations
    from ar2_aloha_lossless import FastAR
    from ar5_aloha_pool import Planner, fix_cudnn
    from ar10_aloha_scale import action_condshare, members, sync
    from cosmos_policy.experiments.robot.aloha import deploy as D

    pl = Planner(FastAR(D.PolicyServer(D.DeployConfig(**PLANNING_CFG))))
    save_json(env_info() | {"cudnn_after_load": fix_cudnn(True), "args": vars(a)}, out / "env.json")
    obs_list = sample_observations(a.n_obs, 0)[a.start:]
    src = OUTPUTS / "ar5" / a.ar10_run

    def P(o):
        return {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}

    with torch.inference_mode(), open(out / "records.jsonl", "a") as fo:
        # warmup（不計時）
        c = action_condshare(pl, P(obs_list[0]))
        members(pl, c, "crn0", J=(0, 1), I=(0,), share=True)
        for o in obs_list:
            if (out / f"scores_{o['id']}.npz").exists() or not (src / f"pipe_{o['id']}.npz").exists():
                continue
            t0 = time.perf_counter()
            ref_pool, ref_pipe = np.load(src / f"obs_{o['id']}.npz"), np.load(src / f"pipe_{o['id']}.npz")
            ctx = dict(S=pl.action_stage(P(o)), A=action_condshare(pl, P(o), 0))
            rec = dict(id=o["id"], task=o["task"],
                       repro_S=bool(np.array_equal(np.asarray(ctx["S"]["actions"], dtype=np.float32),
                                                   np.asarray(ref_pool["actions"], dtype=np.float32))),
                       repro_A=bool(np.array_equal(ctx["A"]["actions"], ref_pipe["actions_A"])), t={})
            sc = {}
            for c, s, sh in itertools.product(CANDS, SETS, SHARES):
                t = sync()
                sc[key(c, s, sh)] = members(pl, ctx[c], s, J=(0, 1), I=(0,), share=sh).mean((1, 2))
                rec["t"][key(c, s, sh)] = sync() - t
            if a.split_control:
                for c, s in itertools.product(CANDS, SETS):
                    t = sync()
                    sc[f"{c}_{s}_split"] = members(pl, ctx[c], s, J=(0, 1), I=(0,), share=False, split_ref=True).mean((1, 2))
                    rec["t"][f"{c}_{s}_split"] = sync() - t
            rec["repro_final8"] = bool(np.array_equal(sc[key("A", "crn0", True)], ref_pipe["score_final8"]))
            rec["t"]["state_total"] = time.perf_counter() - t0
            np.savez(out / f"scores_{o['id']}.tmp.npz", **sc)
            (out / f"scores_{o['id']}.tmp.npz").rename(out / f"scores_{o['id']}.npz")
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            print(f"[ar13] {o['id']} {o['task']}: {rec['t']['state_total']:.0f} s｜重現 S {rec['repro_S']} "
                  f"A {rec['repro_A']} final8 {rec['repro_final8']}｜選 "
                  + " ".join(f"{k}={int(np.argmax(v))}" for k, v in sc.items()), flush=True)
    analyze(out, a.ar10_run)


if __name__ == "__main__":
    main()
