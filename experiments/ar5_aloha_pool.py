"""AR5（成員池）：替 ALOHA AR planning 的 future／value ensemble 產生多組獨立重抽的成員，供離線分析自適應配置。
（檔名必須含 "aloha"：cosmos_policy.constants 依 sys.argv 判斷平台，否則 ACTION_DIM 會用 LIBERO 的 7。）

推論模式：AR planning（官方 ALOHA policy＋planning model）。action 階段用官方 serial（只 encode 一次，
與官方逐位元相同）；future 與 value 用 AR2 的批次化路徑（每列噪聲由 seed 指定，fastpath.per_candidate_noise）。

每個觀測產生下列成員組，每組都是 8 個候選 × 3 個 future × 5 個 value：

  off<r>    官方結構。future (q, j) 的 seed = b + q + j，value (q, j, i) 的 seed = b + q + i（三個 future 共用
            value 噪聲，與官方相同），b = cfg.seed + 100·r。r=0 就是官方 seed。
            用途：官方估計量自身的穩定度（換一組 seed 會不會選同一個候選）；所有 off 組平均是高精度參考值。
  crn<r>    common random numbers：所有候選共用同一組噪聲。future (j) 的 seed = c + j，
            value (j, i) 的 seed = c + 10 + 5j + i，c = cfg.seed + 5000 + 100·r。
            用途：候選間差異的變異是否因共用噪聲而下降（模擬最佳化的 CRN）。
  s1off<r>  減步基準：結構同 off<r>，但 future 與 value 都只跑 1 步（AR6 steps1_fv 的成員）。
  s1crn<r>  減步＋CRN：結構同 crn<r>，全部 1 步，c = cfg.seed + 7000 + 100·r（與 crn 組獨立）。
  iid<r>    完全獨立（X4 的 i.i.d. reference）：結構與步數同 off<r>，但每個（狀態, q, j, i）各用一個
            seed，候選、future、value、狀態之間都獨立。X = cfg.seed + 100_000_000·(r+1) + 10_000·obs，
            future (q, j) 的 seed = X + 100q + 10j，value (q, j, i) 的 seed = X + 100q + 10j + 5 + i
            （obs 為觀測編號，由 Planner.obs_index 傳入）。q ≤ 99 時不會撞號，也不會和 off（base+0…）、
            crn（base+5000…）、s1crn（base+7000…）或 ar10 --per-state-seeds（base+10⁷…）的範圍重疊。

步數：future [1, 3, 5]、value [1, 2, 3, 4, 5]（官方 linspace）；s1 組全部 1 步。

輸出 outputs/ar5/<run>/：obs_<id>.npz（members_<set> (8, 3, 5)、actions）、pool.jsonl（每組的 GPU 時間）

用法：
    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    HF_HUB_OFFLINE=1 $AL experiments/ar5_aloha_pool.py --run pool --n-obs 20 --sets off0,off1,off2,off3,crn0,crn1,s1off0,s1off1
    # 對已存在的觀測補成員組（先確認新 process 的 action 與存檔逐位元相同，否則跳過）
    HF_HUB_OFFLINE=1 $AL experiments/ar5_aloha_pool.py --run pool --n-obs 20 --add --sets crn2,crn3,s1crn0,s1crn1
"""

import argparse
import json
import time

import common  # noqa: F401
from common import env_info, out_dir, save_json

import numpy as np
import torch

from ar0_aloha_planning import PLANNING_CFG, sample_observations
from ar2_aloha_lossless import FUTURE_STEPS, N, VALUE_STEPS, FastAR, Timer, expand_batch, no_future_decode
from fastpath import per_candidate_noise


class Planner:
    """把 AR planning 拆成可任意組合的 future／value 批次呼叫（給成員池與線上自適應排程共用）。"""

    def __init__(self, fast: FastAR):
        self.fast = fast
        self.cfg = fast.cfg
        self.base = fast.cfg.seed
        self.share_future = False  # AR9：future 階段的觀測 frame（0–4）跨候選共用（E7 的近似）
        self.obs_index = 0  # 目前觀測的編號；只有 iid 成員組會用到（每個狀態的 seed 不同）

    def action_stage(self, payload, n=N, timed=False):
        """官方 serial 的前 n 個候選（只 encode 一次，與官方逐位元相同）。timed=True 時記錄每個候選的時間
        （第一個候選含 encode）。"""
        from cosmos_policy.experiments.robot import cosmos_utils as CU

        f, cfg = self.fast, self.cfg
        f.cache.reset()
        rs, ts = [], []
        with f.cache.active():
            for q in range(n):
                if timed:
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                rs.append(CU.get_action(cfg, f.policy, f.s.dataset_stats, payload, payload["task_description"],
                                        seed=self.base + q, num_denoising_steps_action=cfg.num_denoising_steps_action,
                                        generate_future_state_and_value_in_parallel=False))
                if timed:
                    torch.cuda.synchronize()
                    ts.append(time.perf_counter() - t)
        return dict(
            t_cand=ts,
            gen=torch.cat([x["generated_latent"] for x in rs], 0),
            orig=torch.cat([x["orig_clean_latent_frames"] for x in rs], 0),
            li=rs[0]["latent_indices"],
            db1=rs[0]["data_batch"],
            actions=np.asarray([x["actions"] for x in rs], dtype=np.float32),
        )

    def futures(self, ctx, qs, seeds, steps):
        """一批：候選 qs[k] 的 future，噪聲 seed 為 seeds[k]，步數相同。回傳 (len(qs), ...) latent。"""
        from cosmos_policy.experiments.robot import cosmos_utils as CU

        import contextlib

        from e7_cond_share import cond_share

        li = ctx["li"]
        idx = torch.as_tensor(qs, device=ctx["gen"].device)
        plan = self.fast.plan
        share = (cond_share(plan.net, plan.config.min_num_conditional_frames)
                 if self.share_future and len(qs) > 1 else contextlib.nullcontext())
        with no_future_decode(), per_candidate_noise(self.fast.plan, list(seeds)), share:
            fs = CU.get_future_state_prediction(
                self.cfg, model=self.fast.plan, data_batch=expand_batch(ctx["db1"], len(qs), B=1),
                generated_latent_with_action=ctx["gen"].index_select(0, idx),
                orig_clean_latent_frames=ctx["orig"].index_select(0, idx),
                future_proprio_latent_idx=li["future_proprio_latent_idx"],
                future_wrist_image_latent_idx=li["future_wrist_image_latent_idx"],
                future_wrist_image2_latent_idx=li["future_wrist_image2_latent_idx"],
                future_image_latent_idx=li["future_image_latent_idx"],
                future_image2_latent_idx=li["future_image2_latent_idx"],
                seed=self.base, num_denoising_steps_future_state=steps, batch_size=len(qs),
                use_ensemble_future_state_predictions=False)
        return fs["future_state_samples_list"][0]

    def values(self, ctx, lat, seeds, steps, max_batch=24):
        """一批（必要時切成 max_batch）：給定 future latent 列，各列 value 噪聲 seed 為 seeds[k]，步數相同。"""
        from cosmos_policy.experiments.robot import cosmos_utils as CU

        out = []
        for a in range(0, lat.shape[0], max_batch):
            b = min(a + max_batch, lat.shape[0])
            with per_candidate_noise(self.fast.plan, list(seeds[a:b])):
                v = CU.get_value_prediction(
                    self.cfg, model=self.fast.plan, data_batch=expand_batch(ctx["db1"], b - a, B=1),
                    future_state_samples_list=[lat[a:b]], seed=self.base,
                    num_denoising_steps_value=steps, batch_size=b - a, use_ensemble_value_predictions=False)
            vals = v["value_prediction"]
            out.extend(float(x) for x in (vals if isinstance(vals, list) else [vals]))
        return out


def set_spec(name, base, obs=0):
    """回傳 (future_seed(q, j), value_seed(q, j, i), future_steps, value_steps)。obs 只有 iid 組會用到。"""
    kind, r = name.rstrip("0123456789"), int(name[len(name.rstrip("0123456789")):] or 0)
    if kind in ("off", "s1off"):
        b = base + 100 * r
        fs, vs = (lambda q, j: b + q + j), (lambda q, j, i: b + q + i)
    elif kind in ("crn", "s1crn"):
        c = base + (5000 if kind == "crn" else 7000) + 100 * r
        fs, vs = (lambda q, j: c + j), (lambda q, j, i: c + 10 + 5 * j + i)
    elif kind == "iid":
        x = base + 100_000_000 * (r + 1) + 10_000 * int(obs)
        fs, vs = (lambda q, j: x + 100 * q + 10 * j), (lambda q, j, i: x + 100 * q + 10 * j + 5 + i)
    else:
        raise ValueError(name)
    steps_f = [1, 1, 1] if kind.startswith("s1") else FUTURE_STEPS
    steps_v = [1] * 5 if kind.startswith("s1") else VALUE_STEPS
    return fs, vs, steps_f, steps_v


def fix_cudnn(enable: bool):
    """官方 get_model（model_loader）在 set_seed_everywhere 之後把 cudnn.benchmark 設回 config 預設的 True，
    cuDNN 依當下計時挑 conv 演算法，不同 process 可能挑到不同演算法 → bf16 結果跨 process 不同。
    enable=True 時關掉 benchmark、打開 deterministic。回傳載入後原本的設定，記在 env 裡。"""
    before = dict(benchmark=torch.backends.cudnn.benchmark, deterministic=torch.backends.cudnn.deterministic)
    if enable:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    print(f"[ar5] cudnn 載入後 {before} → benchmark={torch.backends.cudnn.benchmark}, "
          f"deterministic={torch.backends.cudnn.deterministic}", flush=True)
    return before


def run_set(pl: Planner, ctx, name):
    fs, vs, steps_f, steps_v = set_spec(name, pl.base, pl.obs_index)
    T = Timer()
    lats = []
    with T("future"):
        for j, st in enumerate(steps_f):
            lats.append(pl.futures(ctx, list(range(N)), [fs(q, j) for q in range(N)], st))
    lat = torch.cat(lats, 0)  # 列 = (j, q)，j 為外層
    rows = [(j, q) for j in range(len(steps_f)) for q in range(N)]
    M = np.zeros((N, len(steps_f), len(steps_v)))
    with T("value"):
        for i, st in enumerate(steps_v):
            vals = pl.values(ctx, lat, [vs(q, j, i) for j, q in rows], st)
            for (j, q), x in zip(rows, vals):
                M[q, j, i] = x
    return M, T.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="pool")
    ap.add_argument("--n-obs", type=int, default=20)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--sets", default="off0,off1,off2,off3,crn0,crn1,s1off0,s1off1")
    ap.add_argument("--add", action="store_true", help="對已存在的 obs npz 補上缺少的成員組")
    ap.add_argument("--cudnn-fixed", action="store_true", help="關掉 cudnn.benchmark（跨 process 可重現）")
    args = ap.parse_args()

    from cosmos_policy.experiments.robot.aloha import deploy as D

    out = out_dir(f"ar5/{args.run}")
    save_json(dict(args=vars(args)), out / "config.json")
    server = D.PolicyServer(D.DeployConfig(**PLANNING_CFG))
    save_json(env_info() | {"cudnn_after_load": fix_cudnn(args.cudnn_fixed), "cudnn_fixed": args.cudnn_fixed},
              out / "env.json")
    pl = Planner(FastAR(server))
    sets = args.sets.split(",")
    obs_list = sample_observations(args.n_obs, 0)[args.start:]
    with open(out / "pool.jsonl", "a") as fo:
        for o in obs_list:
            pl.obs_index = int(o["id"])
            f = out / f"obs_{o['id']}.npz"
            old = {}
            if f.exists():
                if not args.add:
                    continue
                z = np.load(f)
                old = {k: z[k] for k in z.files}
                todo = [s for s in sets if f"members_{s}" not in old]
                if not todo:
                    continue
            else:
                todo = sets
            payload = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}
            t0 = time.perf_counter()
            with torch.inference_mode():
                ctx = pl.action_stage(payload)
                if old:
                    err = float(np.abs(np.asarray(ctx["actions"]) - old["actions"]).max())
                    if err > 0:
                        print(f"[ar5] obs {o['id']}：action 與存檔不同（最大差 {err:.1e}），跳過補組", flush=True)
                        continue
                res = {}
                for s in todo:
                    torch.cuda.synchronize()
                    ts = time.perf_counter()
                    M, gpu = run_set(pl, ctx, s)
                    torch.cuda.synchronize()
                    res[s] = M
                    rec = dict(id=o["id"], task=o["task"], set=s, wall_s=time.perf_counter() - ts, gpu_ms=gpu,
                               cand_mean=M.mean((1, 2)).tolist())
                    fo.write(json.dumps(rec) + "\n")
                    fo.flush()
            merged = old | {"actions": ctx["actions"]} | {f"members_{k}": v for k, v in res.items()}
            np.savez(out / f"obs_{o['id']}.tmp.npz", **merged)
            (out / f"obs_{o['id']}.tmp.npz").rename(f)
            m0 = res[todo[0]].mean((1, 2))
            print(f"[ar5] obs {o['id']} {o['task']}: {time.perf_counter() - t0:.0f} s，"
                  f"{todo[0]} 選 {int(np.argmax(m0))}，候選間差距 {np.ptp(m0):.4f}", flush=True)


if __name__ == "__main__":
    main()
