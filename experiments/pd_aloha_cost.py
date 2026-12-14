"""PD Best-of-8 在 ALOHA 上的成本（與 AR0／AR2 同一批觀測、同一個 policy model）。

推論模式：**parallel decoding**（policy model `Cosmos-Policy-ALOHA-Predict2-2B`，action 10 步，value 取自
生成的 latent）。把 LIBERO 上 E3／E2／E7 的最佳化等級搬到 ALOHA，讓 PD 與 AR 在同一個 benchmark、
同一套最佳化等級下比較成本。

變體（候選 i 的 seed 一律是 195+i，與 AR0 相同）：
  official    官方 serial：8 × get_action(parallel=True)，每個候選 encode＋decode future 影像
  lossless    encode 一次、不 decode，value 從 latent 讀，只 decode 勝出者（E3b+c）
  batched     lossless＋8 個候選一批（per-candidate noise，E2）
  condshare   batched＋條件 token 跨候選共用（E7；近似，非逐位元）
  steps5、steps1   batched，但 action 只跑 5 步／1 步（權衡點，不是無損）

保真度對照 official（同一次執行）：勝出者、value 誤差、action 誤差；另記與 AR0 官方 AR 勝出者是否相同。

輸出 outputs/pd_aloha/<run>/：decisions.jsonl、summary.json
用法：
    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    $AL experiments/pd_aloha_cost.py --run main --n-obs 20
"""

import argparse
import contextlib
import json
import time

import common  # noqa: F401
from common import env_info, out_dir, save_json, summarize

import numpy as np
import torch

from ar0_aloha_planning import PLANNING_CFG, sample_observations
from e7_cond_share import cond_share
from fastpath import EncodeCache, joint_values, per_candidate_noise

N = 8
ALOHA_INDICES_TO_REPLACE = [0, 1, 5, 6]


def decode_one(model, cfg, r, row):
    """官方 get_future_images_from_generated_samples，ALOHA 的 index。"""
    from cosmos_policy.experiments.robot import cosmos_utils as CU

    li = r["latent_indices"]
    pred = CU.get_future_images_from_generated_samples(
        model, r["generated_latent"][row:row + 1].clone(), cfg, r["orig_clean_latent_frames"][row:row + 1],
        ALOHA_INDICES_TO_REPLACE,
        li["future_wrist_image_latent_idx"], li["future_wrist_image2_latent_idx"],
        li["future_image_latent_idx"], -1,
        temporal_compression_factor=CU.COSMOS_TEMPORAL_COMPRESSION_FACTOR)
    return {k: v[0] for k, v in pred.items() if v is not None}


class PD:
    def __init__(self, server):
        self.cfg = server.cfg
        self.model = server.model
        self.stats = server.dataset_stats
        self.cache = EncodeCache(self.model)

    def _ga(self, obs, seed, parallel, bs=1, steps=None):
        from cosmos_policy.experiments.robot import cosmos_utils as CU

        return CU.get_action(self.cfg, self.model, self.stats, obs, obs["task_description"], seed=seed,
                             num_denoising_steps_action=steps or self.cfg.num_denoising_steps_action,
                             generate_future_state_and_value_in_parallel=parallel, batch_size=bs)

    def official(self, obs):
        acts, vals = [], []
        for q in range(N):
            r = self._ga(obs, 195 + q, True)
            acts.append(np.asarray(r["actions"]))
            vals.append(float(r["value_prediction"]))
        return np.stack(acts), np.asarray(vals)

    def lossless(self, obs):
        self.cache.reset()
        acts, vals, rs = [], [], []
        with self.cache.active():
            for q in range(N):
                r = self._ga(obs, 195 + q, False)
                acts.append(np.asarray(r["actions"]))
                vals.append(float(joint_values(r["generated_latent"])[0]))
                rs.append(r)
            w = int(np.argmax(vals))
            decode_one(self.model, self.cfg, rs[w], 0)
        return np.stack(acts), np.asarray(vals)

    def batched(self, obs, steps=None, shared=False):
        self.cache.reset()
        ob = dict(obs, proprio=np.tile(np.asarray(obs["proprio"], dtype=np.float32), (N, 1)))
        seeds = [195 + q for q in range(N)]
        ctx = cond_share(self.model.net, self.model.config.min_num_conditional_frames) if shared else contextlib.nullcontext()
        with self.cache.active(), per_candidate_noise(self.model, seeds), ctx:
            r = self._ga(ob, 195, False, bs=N, steps=steps)
        vals = joint_values(r["generated_latent"]).float().cpu().numpy().astype(np.float64)
        w = int(np.argmax(vals))
        with self.cache.active():
            decode_one(self.model, self.cfg, r, w)
        a = np.asarray(r["actions"])
        return a.reshape(N, -1, a.shape[-1]), vals


VARIANTS = {
    "official": lambda pd, o: pd.official(o),
    "lossless": lambda pd, o: pd.lossless(o),
    "batched": lambda pd, o: pd.batched(o),
    "condshare": lambda pd, o: pd.batched(o, shared=True),
    "steps5": lambda pd, o: pd.batched(o, steps=5),
    "steps1": lambda pd, o: pd.batched(o, steps=1),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--n-obs", type=int, default=20)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    args = ap.parse_args()

    from cosmos_policy.experiments.robot.aloha import deploy as D

    out = out_dir(f"pd_aloha/{args.run}")
    save_json(env_info(), out / "env.json")
    cfg = dict(PLANNING_CFG, planning_model_ckpt_path="", planning_model_config_name="",
               ar_future_prediction=False, ar_value_prediction=False)
    server = D.PolicyServer(D.DeployConfig(**cfg))
    pd = PD(server)
    obs_list = sample_observations(args.n_obs, 0)
    ar_official = {}
    for line in open(common.OUTPUTS / "ar0" / "base20" / "decisions.jsonl"):
        r = json.loads(line)
        if r["rep"] == 0:
            ar_official[r["id"]] = r
    variants = args.variants.split(",")
    for v in variants:  # warmup
        VARIANTS[v](pd, obs_list[0]["payload"])

    refs, recs = {}, []
    with open(out / "decisions.jsonl", "w") as fo:
        for v in variants:
            for o in obs_list:
                p = {k: (x.copy() if hasattr(x, "copy") else x) for k, x in o["payload"].items()}
                torch.cuda.synchronize()
                t = time.perf_counter()
                acts, vals = VARIANTS[v](pd, p)
                torch.cuda.synchronize()
                wall = time.perf_counter() - t
                w = int(np.argmax(vals))
                if v == "official":
                    refs[o["id"]] = (acts, vals, w)
                ra, rv, rw = refs.get(o["id"], (None, None, None))
                rec = dict(variant=v, id=o["id"], wall_s=wall, values=vals.tolist(), winner=w,
                           same_winner_as_official_pd=None if rw is None else w == rw,
                           max_abs_value_err=None if rv is None else float(np.max(np.abs(vals - rv))),
                           max_abs_action_err=None if ra is None else float(np.max(np.abs(acts.reshape(N, -1) - ra.reshape(N, -1)))),
                           same_winner_as_official_ar=(w == ar_official[o["id"]]["selected_idx"]))
                recs.append(rec)
                fo.write(json.dumps(rec) + "\n")
                fo.flush()
                print(f"[pd] {v:9s} obs {o['id']}: {wall:5.2f} s，選 {w}，value 誤差 {rec['max_abs_value_err']}，"
                      f"action 誤差 {rec['max_abs_action_err']}", flush=True)
    summary = {}
    for v in variants:
        rs = [r for r in recs if r["variant"] == v]
        summary[v] = dict(
            wall_s=summarize([r["wall_s"] for r in rs]),
            same_winner_as_official_pd=float(np.mean([r["same_winner_as_official_pd"] for r in rs])),
            max_abs_value_err=float(np.max([r["max_abs_value_err"] for r in rs])),
            max_abs_action_err=float(np.max([r["max_abs_action_err"] for r in rs])),
            same_winner_as_official_ar=float(np.mean([r["same_winner_as_official_ar"] for r in rs])),
            winners=[r["winner"] for r in rs],
        )
    save_json(summary, out / "summary.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
