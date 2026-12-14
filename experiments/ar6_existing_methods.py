"""AR6：把既有的 WAM／擴散加速方法移植到 Cosmos AR planning，量真實加速與選擇保真度。

推論模式：AR planning（官方 ALOHA 設定）。所有變體都建在 AR2 的 batched_fv 上（future 與 value 依步數
批次化、action 逐一執行、無 decode、encode 一次；68.3 s），結果和 AR0 官方 serial 比對。

移植的方法（只能用在「單一決策」上的部分；MARS 的跨 query 重用、WAMachine、Reflex 的 action 快取
都要靠時間上相鄰的決策，離線評估無從作用）：

  rr_fv        MARS diffusion-level「multi-step solver with residual reuse」：每次生成的第一步跑完整 DiT，
               快取 transformer 殘差 R₁＝blocks 輸出−輸入；之後各步跳過全部 blocks，用「輸入＋R₁」近似。
               只用在 planning model（future、value 階段）。DiCache、X-Cache 也是這一類（跨步／跨 chunk 的
               block 殘差重用），MARS 是最激進的版本。
  rr_all       同上，也用在 policy 的 action 階段（MARS 原本作用的地方；會改變候選本身）。
  steps1_fv    同成本的減步基準（Reflex 的教訓、Cosmos 1 步只掉 0.5 個百分點）：future、value 的每個
               ensemble 成員都只跑 1 步，seed 不變。planning DiT forward 數與 rr_fv 相同。
  xattn_fv     MARS transformer-level：跳過重要度最低的 N_cross 個 cross-attention 分支（planning model）。
               重要度依 MARS Eq. 2，在另外 2 個校準觀測上逐 block 量測。head 剪枝需要結構化改寫，
               MARS 自己的消融顯示 attention 跳算合計只有約 1.08×，這裡不做。
  rr_xattn_fv  rr_fv＋xattn_fv。
  base         AR2 batched_fv（同一次執行的計時基準）。

輸出 outputs/ar6/<run>/：decisions.jsonl、xattn_importance.json、summary.json
用法：
    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    $AL experiments/ar6_existing_methods.py --run main --n-obs 20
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
from ar2_aloha_lossless import FastAR, select


@contextlib.contextmanager
def residual_reuse(model):
    """MARS 的殘差重用：每次 generate 的第一個 DiT forward 完整計算並快取 R₁，之後的 forward 跳過全部 blocks。"""
    net = model.net
    blocks = list(net.blocks)
    st = {"k": 0, "x_in": None, "R": None, "skip": False}
    orig_gen, orig_net = model.generate_samples_from_batch, net.forward
    origs = [b.forward for b in blocks]

    def gen(*a, **k):
        st.update(k=0, x_in=None, R=None, skip=False)
        return orig_gen(*a, **k)

    def net_fwd(*a, **k):
        try:
            return orig_net(*a, **k)
        finally:
            st["k"] += 1
            st["skip"] = False

    def first(x, *a, **k):
        if st["k"] > 0 and st["R"] is not None and st["R"].shape == x.shape:
            st["skip"] = True
            return x + st["R"]
        st["x_in"] = x
        return origs[0](x, *a, **k)

    def make_mid(o):
        return lambda x, *a, **k: x if st["skip"] else o(x, *a, **k)

    def last(x, *a, **k):
        if st["skip"]:
            return x
        out = origs[-1](x, *a, **k)
        if st["k"] == 0:
            st["R"] = out - st["x_in"]
            st["x_in"] = None
        return out

    model.generate_samples_from_batch = gen
    net.forward = net_fwd
    blocks[0].forward = first
    for b, o in zip(blocks[1:-1], origs[1:-1]):
        b.forward = make_mid(o)
    blocks[-1].forward = last
    try:
        yield
    finally:
        del model.generate_samples_from_batch
        del net.forward
        for b in blocks:
            del b.forward


@contextlib.contextmanager
def skip_cross_attn(model, block_ids):
    """MARS Eq. 4：在指定 block 跳過整個 cross-attention 殘差分支（不計算 attention）。"""
    patched = []
    for i in block_ids:
        ca = model.net.blocks[i].cross_attn
        ca.forward = lambda x, *a, **k: torch.zeros_like(x)
        patched.append(ca)
    try:
        yield
    finally:
        for ca in patched:
            del ca.forward


def calibrate_xattn(fast, obs_list, max_forwards=120):
    """MARS Eq. 2：s_b = E[‖y_b − y_b(去掉 cross-attn)‖₁ / ‖x_b‖₁]，在 planning model 的 forward 上平均。"""
    net = fast.plan.net
    blocks = list(net.blocks)
    sums, cnt = np.zeros(len(blocks)), {"n": 0}
    origs = [b.forward for b in blocks]

    def make(i, o):
        ca = blocks[i].cross_attn

        def f(x, *a, **k):
            out = o(x, *a, **k)
            if cnt["n"] < max_forwards:
                ca.forward = lambda y, *aa, **kk: torch.zeros_like(y)
                try:
                    out_skip = o(x, *a, **k)
                finally:
                    del ca.forward
                sums[i] += float((out - out_skip).abs().sum() / (x.abs().sum() + 1e-6))
            return out

        return f

    orig_net = net.forward

    def net_fwd(*a, **k):
        try:
            return orig_net(*a, **k)
        finally:
            cnt["n"] += 1

    for i, (b, o) in enumerate(zip(blocks, origs)):
        b.forward = make(i, o)
    net.forward = net_fwd
    try:
        for o in obs_list:
            p = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}
            fast.decide(p, batch_action=False)
            if cnt["n"] >= max_forwards:
                break
    finally:
        for b in blocks:
            del b.forward
        del net.forward
    return sums / max(min(cnt["n"], max_forwards), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--n-obs", type=int, default=20)
    ap.add_argument("--variants", default="base,rr_fv,steps1_fv,xattn_fv,rr_xattn_fv,rr_all")
    ap.add_argument("--n-cross", type=int, default=10)
    args = ap.parse_args()

    from cosmos_policy.experiments.robot.aloha import deploy as D
    from scipy.stats import spearmanr

    out = out_dir(f"ar6/{args.run}")
    save_json(env_info(), out / "env.json")
    save_json(dict(args=vars(args)), out / "config.json")
    server = D.PolicyServer(D.DeployConfig(**PLANNING_CFG))
    fast = FastAR(server)
    obs_list = sample_observations(args.n_obs, 0)
    calib = sample_observations(2, 1)  # 與測試觀測不同的抽樣

    imp = calibrate_xattn(fast, calib)
    skip_ids = [int(i) for i in np.argsort(imp)[: args.n_cross]]
    save_json(dict(importance=imp.tolist(), skip_blocks=sorted(skip_ids)), out / "xattn_importance.json")
    print(f"[ar6] cross-attn 重要度：{np.round(imp, 4).tolist()}；跳過 block {sorted(skip_ids)}", flush=True)

    off = {}
    for line in open(common.OUTPUTS / "ar0" / "base20" / "decisions.jsonl"):
        r = json.loads(line)
        if r["rep"] == 0:
            off[r["id"]] = r

    def run(variant, payload):
        ctx = contextlib.ExitStack()
        kw = dict(batch_action=False)
        if variant in ("rr_fv", "rr_xattn_fv", "rr_all"):
            ctx.enter_context(residual_reuse(fast.plan))
        if variant == "rr_all":
            ctx.enter_context(residual_reuse(fast.policy))
        if variant in ("xattn_fv", "rr_xattn_fv"):
            ctx.enter_context(skip_cross_attn(fast.plan, skip_ids))
        if variant == "steps1_fv":
            kw.update(future_steps=[1, 1, 1], value_steps=[1, 1, 1, 1, 1])
        with ctx:
            return fast.decide(payload, **kw)

    variants = args.variants.split(",")
    for v in variants:  # warmup
        run(v, {k: (x.copy() if hasattr(x, "copy") else x) for k, x in obs_list[0]["payload"].items()})

    recs = []
    with open(out / "decisions.jsonl", "w") as fo:
        for v in variants:
            for o in obs_list:
                p = {k: (x.copy() if hasattr(x, "copy") else x) for k, x in o["payload"].items()}
                torch.cuda.synchronize()
                t = time.perf_counter()
                vals, members, stages, acts = run(v, p)
                torch.cuda.synchronize()
                wall = time.perf_counter() - t
                ov = np.asarray(off[o["id"]]["values"])
                sel = select(vals)
                spread = float(np.ptp(ov))
                rec = dict(variant=v, id=o["id"], wall_s=wall, stages_gpu_ms=stages, values=vals, selected_idx=sel,
                           official_selected_idx=off[o["id"]]["selected_idx"],
                           same_selection=sel == off[o["id"]]["selected_idx"],
                           max_abs_value_err=float(np.max(np.abs(np.asarray(vals) - ov))),
                           err_over_spread=float(np.max(np.abs(np.asarray(vals) - ov)) / spread) if spread > 0 else None,
                           spearman_vs_official=float(spearmanr(vals, ov)[0]),
                           regret_official_value=float(ov.max() - ov[sel]))
                recs.append(rec)
                fo.write(json.dumps(rec) + "\n")
                fo.flush()
                print(f"[ar6] {v:12s} obs {o['id']}: {wall:5.1f} s，選 {sel}（官方 {rec['official_selected_idx']}），"
                      f"value 誤差 {rec['max_abs_value_err']:.1e}，ρ {rec['spearman_vs_official']:.2f}", flush=True)
    summary = {}
    for v in variants:
        rs = [r for r in recs if r["variant"] == v]
        summary[v] = dict(
            wall_s=summarize([r["wall_s"] for r in rs]),
            stages_gpu_ms_mean={k: float(np.mean([r["stages_gpu_ms"][k] for r in rs])) for k in rs[0]["stages_gpu_ms"]},
            same_selection=float(np.mean([r["same_selection"] for r in rs])),
            max_abs_value_err=float(np.max([r["max_abs_value_err"] for r in rs])),
            median_err_over_spread=float(np.median([r["err_over_spread"] for r in rs if r["err_over_spread"] is not None])),
            spearman_vs_official=float(np.mean([r["spearman_vs_official"] for r in rs])),
            mean_regret_official_value=float(np.mean([r["regret_official_value"] for r in rs])),
        )
    save_json(summary, out / "summary.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
