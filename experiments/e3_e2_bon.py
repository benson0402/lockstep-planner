"""E3 + E2: lossless redundancy removal and batching for single-GPU Joint Best-of-N.

Variants (candidate i always uses seed base_seed + i, so every variant should pick from the
same candidate set as the official serial loop):

  official_serial      official RoboCasa/LIBERO eval loop: N x get_action(batch_size=1)
                       -> N encodes, N full decodes                                  (baseline A)
  serial_enc           + encode once per decision                                    (E3b)
  serial_enc_nodec     + no per-candidate decode; value from latent; decode winner   (E3b+c)
  batch_official       official get_action(batch_size=N) with per-candidate noise
                       -> encodes N copies, decodes N                                (E2, naive)
  batch_fast_m{m}      E3b+c + microbatches of m candidates                          (E2 on E3)

Correctness: every variant's first decision is compared candidate-by-candidate with
official_serial at the same N (actions, values, winner, winner future images).

Usage:
  third_party/cosmos-policy/.venv/bin/python experiments/e3_e2_bon.py [--ns 1,2,4,8,16] [--ms 2,4,8,16]
"""

from __future__ import annotations

import argparse
import time

from common import (
    StageTimer,
    env_info,
    instrument_model,
    load_libero,
    load_sample_observation,
    out_dir,
    save_json,
    summarize,
)
from fastpath import EncodeCache, decode_winner, joint_values, per_candidate_noise

import numpy as np
import torch


class Runner:
    def __init__(self, cfg, model, stats, obs, task, base_seed):
        self.cfg, self.model, self.stats, self.obs, self.task = cfg, model, stats, obs, task
        self.base_seed = base_seed
        self.timer = StageTimer()
        instrument_model(model, self.timer)  # must precede EncodeCache (it wraps the timed encode)
        self.cache = EncodeCache(model)

    def _get_action(self, seed, batch_size, parallel):
        from cosmos_policy.experiments.robot.cosmos_utils import get_action

        obs = self.obs
        if batch_size > 1:
            # get_action tiles images itself but reshapes proprio to (B, -1): caller must tile it.
            obs = dict(obs, proprio=np.tile(np.asarray(obs["proprio"]), (batch_size, 1)))
        return get_action(
            self.cfg,
            self.model,
            self.stats,
            obs,
            self.task,
            seed=seed,
            num_denoising_steps_action=self.cfg.num_denoising_steps_action,
            generate_future_state_and_value_in_parallel=parallel,
            batch_size=batch_size,
        )

    # ---- variants: each returns dict(actions (N,16,7), values (N,), winner, winner_images)
    def official_serial(self, N):
        acts, vals, imgs = [], [], []
        for i in range(N):
            r = self._get_action(self.base_seed + i, 1, True)
            acts.append(np.asarray(r["actions"]))
            vals.append(r["value_prediction"])
            imgs.append(r["future_image_predictions"])
        w = int(np.argmax(vals))
        return dict(actions=np.stack(acts), values=np.asarray(vals), winner=w, winner_images=imgs[w])

    def serial_enc(self, N):
        self.cache.reset()
        with self.cache.active():
            return self.official_serial(N)

    def serial_enc_nodec(self, N):
        self.cache.reset()
        acts, vals, rets = [], [], []
        with self.cache.active():
            for i in range(N):
                r = self._get_action(self.base_seed + i, 1, False)
                acts.append(np.asarray(r["actions"]))
                vals.append(float(joint_values(r["generated_latent"])[0]))
                rets.append(r)
            w = int(np.argmax(vals))
            with self.timer.stage("decode_winner"):
                wi = decode_winner(self.model, self.cfg, rets[w], 0)
        return dict(actions=np.stack(acts), values=np.asarray(vals), winner=w, winner_images=wi)

    def batch_official(self, N):
        seeds = [self.base_seed + i for i in range(N)]
        with per_candidate_noise(self.model, seeds):
            r = self._get_action(self.base_seed, N, True)
        acts = np.asarray(r["actions"]).reshape(N, -1, np.asarray(r["actions"]).shape[-1])
        vals = np.asarray(r["value_prediction"], dtype=np.float64).reshape(N)
        w = int(np.argmax(vals))
        fip = r["future_image_predictions"]
        wi = fip[w] if isinstance(fip, list) else fip
        return dict(actions=acts, values=vals, winner=w, winner_images=wi)

    def batch_fast(self, N, m):
        self.cache.reset()
        acts, vals, chunks = [], [], []
        with self.cache.active():
            for start in range(0, N, m):
                seeds = [self.base_seed + i for i in range(start, min(N, start + m))]
                with per_candidate_noise(self.model, seeds):
                    r = self._get_action(seeds[0], len(seeds), False)
                a = np.asarray(r["actions"])
                acts.append(a.reshape(len(seeds), -1, a.shape[-1]))
                vals.append(joint_values(r["generated_latent"]).float().cpu().numpy())
                chunks.append((start, r))
            vals = np.concatenate(vals)
            w = int(np.argmax(vals))
            start, r = next((s, r) for s, r in reversed(chunks) if s <= w)
            with self.timer.stage("decode_winner"):
                wi = decode_winner(self.model, self.cfg, r, w - start)
        return dict(actions=np.concatenate(acts), values=vals, winner=w, winner_images=wi)


def compare(out, ref):
    d = {
        "actions_max_abs": float(np.abs(out["actions"] - ref["actions"]).max()),
        "values_max_abs": float(np.abs(out["values"] - ref["values"]).max()),
        "winner_same": bool(out["winner"] == ref["winner"]),
        "winner": out["winner"],
        "ref_winner": ref["winner"],
    }
    if d["winner_same"]:
        diffs = [
            float(np.abs(out["winner_images"][k].astype(np.int16) - ref["winner_images"][k].astype(np.int16)).max())
            for k in ref["winner_images"]
        ]
        d["winner_images_max_abs"] = max(diffs) if diffs else None
    return d


def bench(runner, name, fn, warmup, repeats):
    torch.cuda.empty_cache()
    first = None
    for _ in range(warmup):
        first = fn()
    walls, stage_tot, peak = [], {}, 0.0
    for r in range(repeats):
        runner.timer.reset()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        walls.append((time.perf_counter() - t0) * 1e3)
        peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
        st = runner.timer.collect()
        for k, v in st.items():
            stage_tot.setdefault(k, []).append(float(np.sum(v["gpu_ms"])))
        counts = dict(runner.timer.counts)
        if first is None:
            first = out
    return first, {
        "wall_ms": summarize(walls),
        "stage_gpu_ms_mean": {k: float(np.mean(v)) for k, v in stage_tot.items()},
        "calls_per_decision": counts,
        "peak_allocated_gb": peak,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="1,2,4,8,16")
    ap.add_argument("--ms", default="2,4,8,16")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--base-seed", type=int, default=1)
    ap.add_argument("--variants", default="official_serial,serial_enc,serial_enc_nodec,batch_official,batch_fast")
    args = ap.parse_args()
    ns = [int(x) for x in args.ns.split(",")]
    ms = [int(x) for x in args.ms.split(",")]
    variants = args.variants.split(",")

    out = out_dir("e3_e2")
    cfg, model, stats = load_libero()
    obs, task = load_sample_observation()
    runner = Runner(cfg, model, stats, obs, task, args.base_seed)
    result = {"args": vars(args), "env_before": env_info(), "runs": []}

    # warm cuDNN / allocator once
    runner.official_serial(1)

    refs = {}
    plan = []
    for N in ns:
        for v in variants:
            if v == "batch_fast":
                plan += [(f"batch_fast_m{m}", N, (lambda N=N, m=m: runner.batch_fast(N, m))) for m in ms if 1 < m <= N]
            elif v == "batch_official":
                if N > 1:
                    plan.append((v, N, (lambda N=N: runner.batch_official(N))))
            else:
                plan.append((v, N, (lambda N=N, v=v: getattr(runner, v)(N))))

    for name, N, fn in plan:
        rec = {"variant": name, "N": N}
        try:
            first, stats_ = bench(runner, name, fn, args.warmup, args.repeats)
            rec.update(stats_)
            if name == "official_serial":
                refs[N] = first
                rec["check"] = {"reference": True, "values": first["values"].tolist(), "winner": first["winner"]}
            elif N in refs:
                rec["check"] = compare(first, refs[N])
        except torch.cuda.OutOfMemoryError as e:
            rec["error"] = f"OOM: {str(e)[:200]}"
            torch.cuda.empty_cache()
        result["runs"].append(rec)
        save_json(result, out / "e3_e2_result.json")
        w = rec.get("wall_ms", {}).get("mean")
        chk = rec.get("check", {})
        print(
            f"N={N:2d} {name:20s} "
            + (f"{w:9.1f} ms  peak={rec['peak_allocated_gb']:.2f} GB  calls={rec['calls_per_decision']}" if w else rec.get("error", ""))
            + (f"  | dA={chk.get('actions_max_abs'):.2e} dV={chk.get('values_max_abs'):.2e} win={chk.get('winner_same')} dImg={chk.get('winner_images_max_abs')}" if "actions_max_abs" in chk else ""),
            flush=True,
        )

    result["env_after"] = env_info()
    save_json(result, out / "e3_e2_result.json")
    print("saved", out / "e3_e2_result.json")


if __name__ == "__main__":
    main()
