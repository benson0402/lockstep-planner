"""X2：候選數擴展（reviewer E4）與 Lockstep 2×1 vs 3×1（reviewer E5）。ALOHA，AR planning，cudnn 固定（AR11）。

--part scaling（預設 obs 040–049，確認集前 10 個，與 AR15 相同）：
  每個狀態、每個 N ∈ {4, 8, 16, 32}：
    official（優化後官方基準，Figure 5 的 C）：官方 serial action（N 次 get_action，encode 一次）＋
      官方 3 future × 5 value（off0 seed），future 切 8 列、value 切 24 列（同 run_set）。
    lockstep（完整 Lockstep，Figure 5 的 G）：條件共用 action（每 8 個候選一批，N=4 時一批 4 個，
      seed base+0..N-1）＋CRN 2×1（crn0，future 1、3 步 × value 1 步）＋ future 共用，切 8 列（同 AR10）。
  N=8 時兩者與 AR15 的 official_serial、crn_shared 同一路徑。記錄 action／future／value 時間、峰值顯存、
  實際計算列數與 row-equivalent forward 次數。

--part s3x1（預設 obs 040–139，AR10 的 100 個狀態）：
  候選 A（條件共用 action，seed base+0..7，應與 AR10 的 A 逐位元相同）上，future 共用，比較
    2×1（crn<r>：future 1、3 步 × value 1 步）與 3×1（s1crn<r>：3 個 1 步 future × value 1 步），r ∈ {0, 1}。
  兩者 row-equivalent forward 相同（每候選 4+2 = 3+3 = 6）。品質用 AR10 的共同評價 V（crn8，15 成員）。

輸出 outputs/x2/<run>/scaling.jsonl、s3x1.jsonl、s3x1_<id>.npz、summary.json。可中斷續跑。
    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    HF_HUB_OFFLINE=1 $AL experiments/x2_aloha_scaling.py --run r5090 --part scaling
    HF_HUB_OFFLINE=1 $AL experiments/x2_aloha_scaling.py --run r5090 --part s3x1 --ar10-run r5090_scale
    $AL experiments/x2_aloha_scaling.py --run r5090 --analyze --ar10-run r5090_scale
"""

import argparse
import json

import common  # noqa: F401
from common import OUTPUTS, env_info, out_dir, save_json

import numpy as np

NS = (4, 8, 16, 32)
CHUNK = 8


def boot(x, n=10000, seed=0):
    x = np.asarray(x, dtype=float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def analyze(out, ar10_run):
    res = {}
    p = out / "scaling.jsonl"
    if p.exists():
        recs = list({(r["id"], r["N"], r["pipeline"]): r for r in map(json.loads, open(p))}.values())
        sc = {}
        for pipe in ("official", "lockstep"):
            for n in NS:
                rs = [r for r in recs if r["pipeline"] == pipe and r["N"] == n]
                if not rs:
                    continue
                tot = np.array([r["t_action"] + r["t_future"] + r["t_value"] for r in rs])
                sc[f"{pipe}_{n}"] = dict(
                    n_states=len(rs), total_mean=float(tot.mean()), total_median=float(np.median(tot)),
                    total_p95=float(np.percentile(tot, 95)), total_ci=boot(tot),
                    action=float(np.mean([r["t_action"] for r in rs])), future=float(np.mean([r["t_future"] for r in rs])),
                    value=float(np.mean([r["t_value"] for r in rs])), cand_per_s=float(n / tot.mean()),
                    peak_alloc_gb=float(max(r["peak_alloc_gb"] for r in rs)),
                    peak_reserved_gb=float(max(r["peak_reserved_gb"] for r in rs)),
                    # 每候選的 row-equivalent forward：官方 61（AR0 實測 488/8），Lockstep 16（128/8）
                    fwd_row_equiv=n * (61 if pipe == "official" else 16), rows_computed=rs[0]["rows_computed"])
        for n in NS:
            o = {(r["id"]): r for r in recs if r["pipeline"] == "official" and r["N"] == n}
            l = {(r["id"]): r for r in recs if r["pipeline"] == "lockstep" and r["N"] == n}
            ids = sorted(set(o) & set(l))
            if ids:
                ratio = [sum(o[i][k] for k in ("t_action", "t_future", "t_value")) /
                         sum(l[i][k] for k in ("t_action", "t_future", "t_value")) for i in ids]
                sc[f"speedup_{n}"] = dict(mean=float(np.mean(ratio)), ci=boot(ratio), n=len(ids))
        res["scaling"] = sc
    p = out / "s3x1.jsonl"
    if p.exists():
        recs = list({r["id"]: r for r in map(json.loads, open(p))}.values())
        q = {k: dict(captured=[], regret=[], gain=[]) for k in ("2x1_r0", "2x1_r1", "3x1_r0", "3x1_r1")}
        flips = []
        for r in recs:
            z = np.load(out / f"s3x1_{r['id']}.npz")
            V = np.load(OUTPUTS / "ar5" / ar10_run / f"pipe_{r['id']}.npz")["eval_members"].mean((1, 2))[8:16]
            for k in q:
                s = z[k]
                w = int(np.argmax(s))
                q[k]["captured"].append((V[w] - V.mean()) / (V.max() - V.mean()))
                q[k]["regret"].append(float(V.max() - V[w]))
                q[k]["gain"].append(float(V[w] - V.mean()))
            flips.append([int(np.argmax(z["2x1_r0"])) != int(np.argmax(z["2x1_r1"])),
                          int(np.argmax(z["3x1_r0"])) != int(np.argmax(z["3x1_r1"]))])
        s = {}
        for k, d in q.items():
            s[k] = {m: dict(mean=float(np.mean(v)), ci=boot(v)) for m, v in d.items()}
            s[k]["regret_p95"] = float(np.percentile(d["regret"], 95))
            s[k]["regret_max"] = float(np.max(d["regret"]))
        for m in ("captured", "regret", "gain"):
            d = [(a + b) / 2 - (c + e) / 2 for a, b, c, e in zip(q["3x1_r0"][m], q["3x1_r1"][m], q["2x1_r0"][m], q["2x1_r1"][m])]
            s[f"diff_3x1_minus_2x1_{m}"] = dict(mean=float(np.mean(d)), ci=boot(d))
        s["self_disagreement_2x1"] = float(np.mean([f[0] for f in flips]))
        s["self_disagreement_3x1"] = float(np.mean([f[1] for f in flips]))
        s["repro_A_vs_ar10"] = float(np.mean([r["repro_A"] for r in recs]))
        s["ar10_2x1_r0_equal"] = float(np.mean([r["equals_ar10_final"] for r in recs]))
        for k in ("t_2x1", "t_3x1"):
            s[k] = dict(mean=float(np.mean([r[k] for r in recs])), median=float(np.median([r[k] for r in recs])))
        s["n_states"] = len(recs)
        res["s3x1"] = s
    save_json(res, out / "summary.json")
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="r5090")
    ap.add_argument("--part", choices=("scaling", "s3x1"))
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--n", type=int, default=None, help="狀態數（scaling 預設 10，s3x1 預設 100）")
    ap.add_argument("--ns", default=",".join(map(str, NS)))
    ap.add_argument("--ar10-run", default="r5090_scale")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    out = out_dir(f"x2/{a.run}")
    if a.analyze:
        return analyze(out, a.ar10_run)
    assert a.part, "--part scaling 或 s3x1"
    start = 40 if a.start is None else a.start
    n_states = a.n or (10 if a.part == "scaling" else 100)

    import torch

    from ar0_aloha_planning import PLANNING_CFG, sample_observations
    from ar2_aloha_lossless import FastAR, slice_batch
    from ar5_aloha_pool import Planner, fix_cudnn, set_spec
    from ar5_allocation import official_scores
    from ar10_aloha_scale import concat, members, sync
    from cosmos_policy.experiments.robot.aloha import deploy as D
    from e7_cond_share import cond_share
    from fastpath import per_candidate_noise

    pl = Planner(FastAR(D.PolicyServer(D.DeployConfig(**PLANNING_CFG))))
    save_json(env_info() | {"cudnn_after_load": fix_cudnn(True), "args": vars(a)}, out / f"env_{a.part}.json")
    obs_list = sample_observations(start + n_states, 0)[start:]
    n_act = pl.cfg.num_denoising_steps_action

    def P(o):
        return {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}

    def action_condshare_n(payload, offset, n):
        """ar10.action_condshare 的一般化：n 個候選一批＋條件共用，seed base+offset+q。n=8 時與原函式同路徑。"""
        from cosmos_policy.experiments.robot import cosmos_utils as CU

        f, cfg = pl.fast, pl.cfg
        f.cache.reset()
        ob = dict(payload, proprio=np.tile(np.asarray(payload["proprio"], dtype=np.float32), (n, 1)))
        seeds = [pl.base + offset + q for q in range(n)]
        with f.cache.active(), per_candidate_noise(f.policy, seeds), \
                cond_share(f.policy.net, f.policy.config.min_num_conditional_frames):
            r = CU.get_action(cfg, f.policy, f.s.dataset_stats, ob, payload["task_description"], seed=pl.base + offset,
                              num_denoising_steps_action=cfg.num_denoising_steps_action,
                              generate_future_state_and_value_in_parallel=False, batch_size=n)
        x = np.asarray(r["actions"], dtype=np.float32)
        return dict(gen=r["generated_latent"], orig=r["orig_clean_latent_frames"], li=r["latent_indices"],
                    db1=slice_batch(r["data_batch"], 0, 1, B=n), actions=x.reshape(n, -1, x.shape[-1]))

    def lockstep_action(payload, n):
        ctxs = [action_condshare_n(payload, s, min(CHUNK, n - s)) for s in range(0, n, CHUNK)]
        return ctxs[0] if len(ctxs) == 1 else concat(ctxs)

    # 分階段計時：包住 Planner.futures／values（每次呼叫前後 synchronize；呼叫本身是數百 ms 的 DiT）
    acc = dict(future=0.0, value=0.0)
    orig_f, orig_v = pl.futures, pl.values

    def tf(*x, **k):
        t = sync()
        r = orig_f(*x, **k)
        acc["future"] += sync() - t
        return r

    def tv(*x, **k):
        t = sync()
        r = orig_v(*x, **k)
        acc["value"] += sync() - t
        return r

    pl.futures, pl.values = tf, tv

    def official_members(ctx, K):
        """run_set（off0）的一般化：future 每 8 列一批，value 全部列一起、每 24 列一批。K=8 時與 run_set 同路徑。"""
        fs, vs, sf, sv = set_spec("off0", pl.base)
        lats = []
        for j, st in enumerate(sf):
            lats.append(torch.cat([pl.futures(ctx, list(range(s, min(s + CHUNK, K))),
                                              [fs(q, j) for q in range(s, min(s + CHUNK, K))], st)
                                   for s in range(0, K, CHUNK)], 0))
        lat = torch.cat(lats, 0)
        rows = [(j, q) for j in range(len(sf)) for q in range(K)]
        M = np.zeros((K, len(sf), len(sv)))
        for i, st in enumerate(sv):
            for (j, q), x in zip(rows, pl.values(ctx, lat, [vs(q, j, i) for j, q in rows], st)):
                M[q, j, i] = x
        return M

    def measure(fn_action, fn_plan):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        acc["future"] = acc["value"] = 0.0
        t = sync()
        ctx = fn_action()
        t_action = sync() - t
        M = fn_plan(ctx)
        return ctx, M, dict(t_action=t_action, t_future=acc["future"], t_value=acc["value"],
                            peak_alloc_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                            peak_reserved_gb=torch.cuda.max_memory_reserved() / 2 ** 30)

    with torch.inference_mode():
        # warmup（兩條 pipeline 各一次）
        measure(lambda: lockstep_action(P(obs_list[0]), 8),
                lambda c: members(pl, c, "crn0", J=(0, 1), I=(0,), share=True))
        measure(lambda: pl.action_stage(P(obs_list[0]), n=8), lambda c: official_members(c, 8))

        if a.part == "scaling":
            ns = [int(x) for x in a.ns.split(",")]
            done = set()
            p = out / "scaling.jsonl"
            if p.exists():
                done = {(r["id"], r["N"], r["pipeline"]) for r in map(json.loads, open(p))}
            with open(p, "a") as fo:
                for o in obs_list:
                    for n in ns:
                        for pipe in ("lockstep", "official"):
                            if (o["id"], n, pipe) in done:
                                continue
                            if pipe == "lockstep":
                                _, M, rec = measure(lambda: lockstep_action(P(o), n),
                                                    lambda c: members(pl, c, "crn0", J=(0, 1), I=(0,), share=True))
                                fwd = n * (n_act + (1 + 3) + 2 * 1)
                                rows = dict(action=n, future=2 * n, value=2 * n)
                            else:
                                _, M, rec = measure(lambda: pl.action_stage(P(o), n=n), lambda c: official_members(c, n))
                                fwd = n * (n_act + (1 + 3 + 5) + 42)  # value 階段實測 336 = 8 × 42 次（AR0 的 stage_counts）
                                rows = dict(action=n, future=3 * n, value=15 * n)
                            s = M.mean((1, 2)) if pipe == "lockstep" else official_scores(M)
                            rec.update(id=o["id"], task=o["task"], N=n, pipeline=pipe, fwd_row_equiv=fwd,
                                       rows_computed=rows, winner=int(np.argmax(s)), scores=s.tolist(),
                                       finite=bool(np.isfinite(M).all()))
                            fo.write(json.dumps(rec) + "\n")
                            fo.flush()
                            print(f"[x2] {o['id']} N={n:2d} {pipe:8s} action {rec['t_action']:6.2f} future "
                                  f"{rec['t_future']:6.2f} value {rec['t_value']:6.2f} s  peak "
                                  f"{rec['peak_alloc_gb']:.1f} GB", flush=True)
        else:
            src = OUTPUTS / "ar5" / a.ar10_run
            p = out / "s3x1.jsonl"
            done = {r["id"] for r in map(json.loads, open(p))} if p.exists() else set()
            with open(p, "a") as fo:
                for o in obs_list:
                    if o["id"] in done:
                        continue
                    A = lockstep_action(P(o), 8)
                    ref = np.load(src / f"pipe_{o['id']}.npz")
                    rec = dict(id=o["id"], task=o["task"],
                               repro_A=bool(np.array_equal(A["actions"], ref["actions_A"])))
                    sc = {}
                    for r in (0, 1):
                        for kind, spec, J in (("2x1", f"crn{r}", (0, 1)), ("3x1", f"s1crn{r}", (0, 1, 2))):
                            t = sync()
                            M = members(pl, A, spec, J=J, I=(0,), share=True)
                            dt = sync() - t
                            sc[f"{kind}_r{r}"] = M.mean((1, 2))
                            if r == 0:
                                rec[f"t_{kind}"] = dt
                    rec["equals_ar10_final"] = bool(np.array_equal(sc["2x1_r0"], ref["score_final8"]))
                    np.savez(out / f"s3x1_{o['id']}.npz", **sc)
                    fo.write(json.dumps(rec) + "\n")
                    fo.flush()
                    print(f"[x2] {o['id']} 2x1 {rec['t_2x1']:.2f}s 3x1 {rec['t_3x1']:.2f}s repro_A={rec['repro_A']} "
                          f"eq_ar10={rec['equals_ar10_final']}", flush=True)
    analyze(out, a.ar10_run)


if __name__ == "__main__":
    main()
