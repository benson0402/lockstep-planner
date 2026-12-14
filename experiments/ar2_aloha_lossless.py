"""AR2：官方 ALOHA AR planning 的無損加速（與 AR0 base20 比對保真度）。

推論模式：AR planning（與 AR0 相同的官方設定與模型）。

模式（--modes，可多選）：
  serial_lossless  官方 PolicyServer serial 路徑，只去掉兩件事：
                     (a) future 階段的 VAE decode（value 只吃 latent，decode 出的影像沒有用在選擇上）；
                     (b) 8 個候選重複 encode 同一個觀測 → encode 一次（fastpath.EncodeCache）。
                   預期 value 與勝出者和 AR0 逐位元相同。
  batched          只用官方函式，但把同一階段、同一步數的樣本合成一批：
                     action：get_action(batch_size=8)；
                     future：每個 ensemble 成員 i（步數 1、3、5）一批 8 列；
                     value：每個 ensemble 成員 i（步數 1–5）一批 24 列（8 候選 × 3 future），
                            可用 --max-batch 切小。
                   每列的初始噪聲與官方 serial 對應 seed 相同（fastpath.per_candidate_noise），
                   差異只來自批次大小不同的數值誤差。
  batched_fv       action 用官方 serial（只 encode 一次，逐位元相同），只有 future 與 value 批次化；
                   用來區分數值誤差來自哪個階段。
  batched_merge12  同 batched，但 value 的 1 步與 2 步成員合成一批 48 列（AR1 實測兩者都只在 σ=80
                   做一次 forward），檢查結果是否與分開跑相同。

輸出 outputs/ar2/<run>/：decisions.jsonl（每個模式 × 觀測）、summary.json

用法：
    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    $AL experiments/ar2_aloha_lossless.py --run main --n-obs 20 --modes serial_lossless,batched
"""

import argparse
import contextlib
import json
import time
from collections import defaultdict

import common  # noqa: F401
from common import env_info, out_dir, save_json, summarize

import numpy as np
import torch

from ar0_aloha_planning import PLANNING_CFG, sample_observations
from fastpath import EncodeCache, per_candidate_noise

N = 8
FUTURE_STEPS = [1, 3, 5]  # linspace(1, 5, 3)
VALUE_STEPS = [1, 2, 3, 4, 5]  # linspace(1, 5, 5)


@contextlib.contextmanager
def no_future_decode():
    from cosmos_policy.experiments.robot import cosmos_utils as CU

    orig = CU.get_future_images_from_generated_samples
    CU.get_future_images_from_generated_samples = lambda *a, **k: {}
    try:
        yield
    finally:
        CU.get_future_images_from_generated_samples = orig


class Timer:
    def __init__(self):
        self.ev = defaultdict(list)

    @contextlib.contextmanager
    def __call__(self, name):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        yield
        e.record()
        self.ev[name].append((s, e))

    def collect(self):
        torch.cuda.synchronize()
        return {k: float(sum(s.elapsed_time(e) for s, e in v)) for k, v in self.ev.items()}


def expand_batch(db: dict, reps: int, B: int = N) -> dict:
    """data_batch 中第一維為 B 的張量重複 reps 次（列順序：rep 為外層）。"""
    out = {}
    for k, v in db.items():
        if isinstance(v, torch.Tensor) and v.dim() > 0 and v.shape[0] == B:
            out[k] = v.repeat(reps, *([1] * (v.dim() - 1)))
        else:
            out[k] = v
    return out


def slice_batch(db: dict, a: int, b: int, B: int) -> dict:
    out = {}
    for k, v in db.items():
        if isinstance(v, torch.Tensor) and v.dim() > 0 and v.shape[0] == B:
            out[k] = v[a:b]
        else:
            out[k] = v
    return out


class FastAR:
    def __init__(self, server):
        self.s = server
        self.cfg = server.cfg
        self.policy = server.model
        self.plan = server.planning_model
        self.cache = EncodeCache(self.policy)

    def decide(self, payload, max_batch=24, merge12=False, batch_action=True,
               future_steps=FUTURE_STEPS, value_steps=VALUE_STEPS):
        from cosmos_policy.experiments.robot import cosmos_utils as CU

        cfg, base = self.cfg, self.cfg.seed
        T = Timer()
        task = payload["task_description"]
        obs = dict(payload, proprio=np.tile(np.asarray(payload["proprio"], dtype=np.float32), (N, 1)))
        seeds = [base + q for q in range(N)]

        # ---- action：一批 8 個候選 ----
        self.cache.reset()
        if batch_action:
            with T("action"), self.cache.active(), per_candidate_noise(self.policy, seeds):
                r = CU.get_action(cfg, self.policy, self.s.dataset_stats, obs, task, seed=base,
                                  num_denoising_steps_action=cfg.num_denoising_steps_action,
                                  generate_future_state_and_value_in_parallel=False, batch_size=N)
            db = r["data_batch"]
        else:  # 官方 serial 的 action（逐位元相同），只 encode 一次
            rs = []
            with T("action"), self.cache.active():
                for sd in seeds:
                    rs.append(CU.get_action(cfg, self.policy, self.s.dataset_stats, payload, task, seed=sd,
                                            num_denoising_steps_action=cfg.num_denoising_steps_action,
                                            generate_future_state_and_value_in_parallel=False))
            r = dict(rs[0])
            r["generated_latent"] = torch.cat([x["generated_latent"] for x in rs], 0)
            r["orig_clean_latent_frames"] = torch.cat([x["orig_clean_latent_frames"] for x in rs], 0)
            r["actions"] = [x["actions"] for x in rs]
            db = expand_batch(rs[0]["data_batch"], N, B=1)
        li = r["latent_indices"]

        # ---- future：每個 ensemble 成員一批 8 列 ----
        futures = []
        with T("future"), no_future_decode():
            for i, steps in enumerate(future_steps):
                with per_candidate_noise(self.plan, [sd + i for sd in seeds]):
                    fs = CU.get_future_state_prediction(
                        cfg, model=self.plan, data_batch=db, generated_latent_with_action=r["generated_latent"],
                        orig_clean_latent_frames=r["orig_clean_latent_frames"],
                        future_proprio_latent_idx=li["future_proprio_latent_idx"],
                        future_wrist_image_latent_idx=li["future_wrist_image_latent_idx"],
                        future_wrist_image2_latent_idx=li["future_wrist_image2_latent_idx"],
                        future_image_latent_idx=li["future_image_latent_idx"],
                        future_image2_latent_idx=li["future_image2_latent_idx"],
                        seed=base + i, num_denoising_steps_future_state=steps, batch_size=N,
                        use_ensemble_future_state_predictions=False)
                futures.append(fs["future_state_samples_list"][0])  # (8, C, T, H, W)

        # ---- value：列 = (future j, 候選 q)，j 為外層；每個 ensemble 成員 i 一批 ----
        lat = torch.cat(futures, 0)  # (24, ...)
        R = lat.shape[0]
        db_r = expand_batch(db, len(FUTURE_STEPS))
        member = np.zeros((N, len(FUTURE_STEPS), len(value_steps)), dtype=np.float64)
        groups = [[0, 1], [2], [3], [4]] if merge12 else [[i] for i in range(len(value_steps))]
        with T("value"):
            for g in groups:
                steps = 1 if merge12 and g == [0, 1] else value_steps[g[0]]
                rows = [(i, j, q) for i in g for j in range(len(FUTURE_STEPS)) for q in range(N)]
                lat_g = torch.cat([lat] * len(g), 0)
                db_g = expand_batch(db, len(FUTURE_STEPS) * len(g)) if len(g) > 1 else db_r
                Bg = len(rows)
                for a in range(0, Bg, max_batch):
                    b = min(a + max_batch, Bg)
                    sub = rows[a:b]
                    with per_candidate_noise(self.plan, [base + q + i for i, j, q in sub]):
                        v = CU.get_value_prediction(
                            cfg, model=self.plan, data_batch=slice_batch(db_g, a, b, Bg),
                            future_state_samples_list=[lat_g[a:b]], seed=base,
                            num_denoising_steps_value=steps, batch_size=b - a,
                            use_ensemble_value_predictions=False)
                    vals = v["value_prediction"]
                    vals = vals if isinstance(vals, list) else [vals]
                    for (i, j, q), x in zip(sub, vals):
                        member[q, j, i] = x
        assert R == N * len(FUTURE_STEPS)

        # ---- 聚合（官方 majority_mean，成員順序同官方：future 外層、value 內層）----
        agg = []
        for q in range(N):
            ms = [torch.tensor([member[q, j, i]], dtype=torch.float32) for j in range(3) for i in range(5)]
            agg.append(float(CU.aggregate_value_predictions(ms, cfg.value_ensemble_aggregation_scheme)[0].item()))
        stages = T.collect()
        return agg, member.reshape(N, -1).tolist(), stages, np.asarray(r["actions"], dtype=np.float32)


def run_serial_lossless(server, payload):
    import json_numpy

    from cosmos_policy.experiments.robot import cosmos_utils as CU

    cache = EncodeCache(server.model)
    members = []
    orig_agg = CU.aggregate_value_predictions

    def agg(values, scheme):
        members.append([float(v.flatten()[0]) for v in values])
        return orig_agg(values, scheme)

    CU.aggregate_value_predictions = agg
    p = dict(payload, return_all_query_results=True)
    try:
        with no_future_decode(), cache.active():
            cache.reset()
            resp = server.get_server_action(p)
    finally:
        CU.aggregate_value_predictions = orig_agg
    assert not isinstance(resp, str)
    r = json_numpy.loads(resp.body.decode())
    return [float(x) for x in r["all_value_predictions"]], members, {}, np.asarray(r["all_actions"], dtype=np.float32)


def select(vals):
    return int(np.argmax(vals)) if max(vals) > vals[0] else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--n-obs", type=int, default=20)
    ap.add_argument("--modes", default="serial_lossless,batched,batched_merge12")
    ap.add_argument("--max-batch", type=int, default=24)
    ap.add_argument("--official-run", default="base20")
    args = ap.parse_args()

    from cosmos_policy.experiments.robot.aloha import deploy as D

    out = out_dir(f"ar2/{args.run}")
    save_json(env_info(), out / "env.json")
    save_json(dict(args=vars(args)), out / "config.json")
    server = D.PolicyServer(D.DeployConfig(**PLANNING_CFG))
    fast = FastAR(server)
    obs_list = sample_observations(args.n_obs, 0)
    official = {}
    for line in open(common.OUTPUTS / "ar0" / args.official_run / "decisions.jsonl"):
        r = json.loads(line)
        if r["rep"] == 0:
            official[r["id"]] = r
    off_actions = np.load(common.OUTPUTS / "ar0" / args.official_run / "actions.npz")

    def run(mode, o):
        p = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}
        torch.cuda.synchronize()
        t = time.perf_counter()
        if mode == "serial_lossless":
            res = run_serial_lossless(server, p)
        else:
            base_mode, mb = (mode[:-3], 8) if mode.endswith("_b8") else (mode, args.max_batch)
            res = fast.decide(p, max_batch=mb, merge12=(base_mode == "batched_merge12"),
                              batch_action=(base_mode != "batched_fv"))
        torch.cuda.synchronize()
        return time.perf_counter() - t, res

    # 每個模式可寫成 name:k，只跑前 k 個觀測
    modes, limit = [], {}
    for item in args.modes.split(","):
        name, _, k = item.partition(":")
        modes.append(name)
        limit[name] = int(k) if k else len(obs_list)
    for m in modes:  # warmup 每種模式一次
        run(m, obs_list[0])

    recs = []
    with open(out / "decisions.jsonl", "w") as fo:
        for m in modes:
            for o in obs_list[: limit[m]]:
                wall, (vals, members, stages, acts) = run(m, o)
                off = official[o["id"]]
                ov, om = np.asarray(off["values"]), np.asarray(off["member_values"])
                spread = float(np.ptp(ov))
                rec = dict(
                    mode=m, id=o["id"], task=o["task"], wall_s=wall, stages_gpu_ms=stages,
                    values=vals, selected_idx=select(vals), official_selected_idx=off["selected_idx"],
                    same_selection=select(vals) == off["selected_idx"],
                    values_bitwise_equal=bool(np.array_equal(np.asarray(vals), ov)),
                    max_abs_value_err=float(np.max(np.abs(np.asarray(vals) - ov))),
                    max_abs_member_err=float(np.max(np.abs(np.asarray(members) - om))),
                    official_value_spread=spread,
                    err_over_spread=float(np.max(np.abs(np.asarray(vals) - ov)) / spread) if spread > 0 else None,
                    max_abs_action_err=float(np.max(np.abs(acts.reshape(N, -1) - off_actions[f"{o['id']}_r0"].reshape(N, -1)))),
                )
                from scipy.stats import spearmanr

                rec["spearman_vs_official"] = float(spearmanr(vals, ov)[0])
                recs.append(rec)
                fo.write(json.dumps(rec) + "\n")
                fo.flush()
                print(f"[ar2] {m:16s} obs {o['id']}: {wall:5.1f} s，選 {rec['selected_idx']}（官方 {off['selected_idx']}），"
                      f"bitwise {rec['values_bitwise_equal']}，value 誤差 {rec['max_abs_value_err']:.2e}"
                      f"（候選間差距 {spread:.4f}），action 誤差 {rec['max_abs_action_err']:.2e}", flush=True)

    summary = {}
    for m in modes:
        rs = [r for r in recs if r["mode"] == m]
        summary[m] = dict(
            n=len(rs),
            wall_s=summarize([r["wall_s"] for r in rs]),
            stages_gpu_ms_mean={k: float(np.mean([r["stages_gpu_ms"][k] for r in rs])) for k in rs[0]["stages_gpu_ms"]},
            same_selection=float(np.mean([r["same_selection"] for r in rs])),
            values_bitwise_equal=float(np.mean([r["values_bitwise_equal"] for r in rs])),
            max_abs_value_err=float(np.max([r["max_abs_value_err"] for r in rs])),
            median_err_over_spread=float(np.median([r["err_over_spread"] for r in rs if r["err_over_spread"] is not None])),
            spearman_vs_official=float(np.mean([r["spearman_vs_official"] for r in rs])),
            max_abs_action_err=float(np.max([r["max_abs_action_err"] for r in rs])),
        )
    summary["official_wall_s_ar0"] = 90.84
    save_json(summary, out / "summary.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
