"""AR1：官方 ALOHA AR planning 的拆解。

推論模式：AR planning（與 AR0 相同的官方設定；policy＋planning model，serial 路徑）。

四個部分（--parts 選擇，預設全跑）：
  frames    對一個候選，記錄每次 generate_samples_from_batch 的 num_conditional_frames、每次 DiT
            forward 的 sigma，以及 condition mask 在每個 latent frame 上的值（1＝當條件，0＝生成）。
            用來回答：每個階段實際生成哪些 frame、masking 怎麼作用、num_steps 與 forward 數的對應。
  flops     每次 DiT forward、VAE encode／decode 的 FLOPs（torch FlopCounterMode）。
  profile   在 value 階段擷取一次 planning model 的 DiT forward 輸入，單獨 profile；kernel 依類別分組。
  variants  官方設定以外的配置（同一批觀測，與 AR0 base20 的官方選擇比較）：
              paper_steps  future／value ensemble 每次都 5 步（論文 A.4.2 的寫法）
              noens_5_5    不做 ensemble，future 5 步＋value 5 步
              noens_1_1    不做 ensemble，future 1 步＋value 1 步（LIBERO H0 用的輕量 AR）
              pd           只用 policy 的 parallel decoding value（N=8，無 AR）

輸出 outputs/ar1/<run>/：frames.json、flops.json、profile.json（＋top ops 表）、variants.jsonl、summary.json

用法：
    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    $AL experiments/ar1_aloha_breakdown.py --run main --n-obs 10 --n-obs-paper 3
"""

import argparse
import json
import time
from collections import defaultdict

import common  # noqa: F401
from common import env_info, out_dir, save_json, summarize

import numpy as np
import torch

from ar0_aloha_planning import PLANNING_CFG, sample_observations

MODELS = ("policy", "plan")


class Recorder:
    """包裝兩個模型的 generate_samples_from_batch、denoise、net.forward、encode、decode。"""

    def __init__(self, server):
        self.server = server
        self._pending = []
        self.enabled_frames = False
        self.calls = []  # 每次 generate：dict(model, ncond, num_steps, sigmas, masks)
        self.counts = defaultdict(int)
        self.gpu_ms = defaultdict(float)
        self.force_plan_steps = None
        for tag, m in zip(MODELS, (server.model, server.planning_model)):
            self._wrap_generate(tag, m)
            self._wrap_denoise(tag, m)
            for attr in ("encode", "decode"):
                self._wrap_timed(m, attr, f"{tag}_vae_{attr}")
            self._wrap_timed(m.net, "forward", f"{tag}_dit")

    def _wrap_generate(self, tag, m):
        orig = m.generate_samples_from_batch

        def gen(data_batch, *a, **k):
            if tag == "plan" and self.force_plan_steps is not None:
                k["num_steps"] = self.force_plan_steps
            ncond = data_batch.get("num_conditional_frames")
            self.calls.append(dict(model=tag, ncond=int(ncond) if ncond is not None else None,
                                   num_steps=k.get("num_steps"), sigmas=[], masks=None,
                                   masked_for_value=bool(data_batch.get("mask_current_state_action_for_value_prediction", False))))
            return orig(data_batch, *a, **k)

        m.generate_samples_from_batch = gen

    def _wrap_denoise(self, tag, m):
        orig = m.denoise

        def den(x, sigma, condition):
            c = self.calls[-1] if self.calls else None
            if c is not None and self.enabled_frames:
                c["sigmas"].append(float(sigma.flatten()[0]))
                if c["masks"] is None:
                    c["masks"] = condition.condition_video_input_mask_B_C_T_H_W[0, 0, :, 0, 0].float().cpu().tolist()
                    c["latent_shape"] = list(x.shape)
            return orig(x, sigma, condition)

        m.denoise = den

    def _wrap_timed(self, obj, attr, key):
        orig = getattr(obj, attr)

        def w(*a, **k):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            r = orig(*a, **k)
            e.record()
            self._pending.append((key, s, e))
            self.counts[key] += 1
            return r

        setattr(obj, attr, w)

    def reset(self):
        self.calls.clear()
        self.counts.clear()
        self.gpu_ms.clear()
        self._pending = []

    def flush(self):
        torch.cuda.synchronize()
        for key, s, e in self._pending:
            self.gpu_ms[key] += s.elapsed_time(e)
        self._pending = []


def decide(server, rec, obs, n=None):
    import json_numpy

    payload = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in obs["payload"].items()}
    payload["return_all_query_results"] = True
    old_n = server.cfg.num_queries_best_of_n
    if n is not None:
        server.cfg.num_queries_best_of_n = n
    rec.reset()
    torch.cuda.synchronize()
    t = time.perf_counter()
    resp = server.get_server_action(payload)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t
    rec.flush()
    server.cfg.num_queries_best_of_n = old_n
    assert not isinstance(resp, str), "官方 server 回傳 error"
    return wall, json_numpy.loads(resp.body.decode())


def part_frames(server, rec, obs, out):
    rec.enabled_frames = True
    decide(server, rec, obs, n=1)
    rec.enabled_frames = False
    rows = []
    for c in rec.calls:
        m = c["masks"] or []
        rows.append(dict(
            model=c["model"], ncond=c["ncond"], num_steps=c["num_steps"], n_forward=len(c["sigmas"]),
            sigmas=[round(s, 4) for s in c["sigmas"]], masked_for_value=c["masked_for_value"],
            cond_frames=[i for i, v in enumerate(m) if v > 0.5], gen_frames=[i for i, v in enumerate(m) if v <= 0.5],
            latent_shape=c.get("latent_shape"),
        ))
    save_json(rows, out / "frames.json")
    for r in rows:
        print(f"[frames] {r['model']:6s} ncond={r['ncond']} steps={r['num_steps']} forwards={r['n_forward']} "
              f"cond={r['cond_frames']} gen={r['gen_frames']} sigmas={r['sigmas']}", flush=True)
    return rows


def part_flops(server, obs, out):
    from torch.utils.flop_counter import FlopCounterMode

    res = {}
    targets = {
        "policy_dit": (server.model.net, "forward"),
        "plan_dit": (server.planning_model.net, "forward"),
        "policy_vae_encode": (server.model, "encode"),
        "plan_vae_decode": (server.planning_model, "decode"),
    }
    origs = {}
    for key, (obj, attr) in targets.items():
        orig = getattr(obj, attr)
        origs[key] = (obj, attr, orig)

        def w(*a, _orig=orig, _key=key, **k):
            if _key in res:
                return _orig(*a, **k)
            counter = FlopCounterMode(display=False)
            with counter:
                r = _orig(*a, **k)
            res[_key] = counter.get_total_flops() / 1e12
            return r

        setattr(obj, attr, w)
    server.cfg.num_queries_best_of_n, old = 1, server.cfg.num_queries_best_of_n
    import json_numpy  # noqa: F401

    payload = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in obs["payload"].items()}
    server.get_server_action(payload)
    server.cfg.num_queries_best_of_n = old
    for obj, attr, orig in origs.values():
        setattr(obj, attr, orig)
    save_json({k: dict(tflop_per_call=v) for k, v in res.items()}, out / "flops.json")
    print("[flops]", {k: round(v, 3) for k, v in res.items()}, flush=True)
    return res


def part_profile(server, rec, obs, out):
    from torch.profiler import ProfilerActivity, profile

    from e1_stage_breakdown import _categorize

    captured = {}
    net = server.planning_model.net
    cur = net.forward

    def cap(*a, **k):
        if not captured and rec.calls and rec.calls[-1]["masked_for_value"]:
            captured["a"], captured["k"] = a, k
        return cur(*a, **k)

    net.forward = cap
    decide(server, rec, obs, n=1)
    net.forward = cur
    with torch.inference_mode():
        for _ in range(3):
            net(*captured["a"], **captured["k"])
        torch.cuda.synchronize()
        ts = []
        for _ in range(10):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            net(*captured["a"], **captured["k"])
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            net(*captured["a"], **captured["k"])
            torch.cuda.synchronize()
    r = _categorize(prof, out / "profile_plan_dit_top_ops.txt")
    x = captured["a"][0] if captured["a"] else next(iter(captured["k"].values()))
    r["input_shape"] = list(x.shape)
    r["isolated_forward_ms"] = summarize(ts)
    save_json(r, out / "profile.json")
    print(f"[profile] plan DiT forward {np.mean(ts):.1f} ms，input {r['input_shape']}；"
          f"{ {k: round(v, 2) for k, v in r['by_category_share'].items()} }", flush=True)
    return r


VARIANTS = {
    "paper_steps": dict(cfg={}, force_plan_steps=5),
    "noens_5_5": dict(cfg=dict(use_ensemble_future_state_predictions=False, use_ensemble_value_predictions=False,
                               num_denoising_steps_future_state=5, num_denoising_steps_value=5)),
    "noens_1_1": dict(cfg=dict(use_ensemble_future_state_predictions=False, use_ensemble_value_predictions=False,
                               num_denoising_steps_future_state=1, num_denoising_steps_value=1)),
    "pd": dict(cfg=dict(ar_future_prediction=False, ar_value_prediction=False)),
}


def part_variants(server, rec, obs_list, n_paper, out, official):
    rows = []
    with open(out / "variants.jsonl", "w") as fo:
        for name, v in VARIANTS.items():
            olds = {k: getattr(server.cfg, k) for k in v["cfg"]}
            for k, val in v["cfg"].items():
                setattr(server.cfg, k, val)
            rec.force_plan_steps = v.get("force_plan_steps")
            obs_sub = obs_list[:n_paper] if name == "paper_steps" else obs_list
            for o in obs_sub:
                wall, r = decide(server, rec, o)
                vals = [float(x) for x in r["all_value_predictions"]]
                sel = int(np.argmax(vals)) if max(vals) > vals[0] else 0
                off = official.get(o["id"])
                row = dict(variant=name, id=o["id"], task=o["task"], wall_s=wall, values=vals, selected_idx=sel,
                           official_selected_idx=None if off is None else off["selected_idx"],
                           spearman_vs_official=None if off is None else _spearman(vals, off["values"]),
                           counts=dict(rec.counts), gpu_ms={k: round(x, 1) for k, x in rec.gpu_ms.items()})
                rows.append(row)
                fo.write(json.dumps(row) + "\n")
                fo.flush()
                print(f"[variants] {name:11s} obs {o['id']}: {wall:6.1f} s，選 {sel}（官方 {row['official_selected_idx']}），"
                      f"counts {row['counts']}", flush=True)
            for k, val in olds.items():
                setattr(server.cfg, k, val)
            rec.force_plan_steps = None
    return rows


def _spearman(a, b):
    from scipy.stats import spearmanr

    a, b = np.asarray(a), np.asarray(b)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a, b)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--parts", default="frames,flops,profile,variants")
    ap.add_argument("--n-obs", type=int, default=10)
    ap.add_argument("--n-obs-paper", type=int, default=3)
    ap.add_argument("--official-run", default="base20", help="AR0 的 run 名稱，用來比較選擇結果")
    args = ap.parse_args()
    parts = set(args.parts.split(","))

    from cosmos_policy.experiments.robot.aloha import deploy as D

    out = out_dir(f"ar1/{args.run}")
    save_json(env_info(), out / "env.json")
    save_json(dict(args=vars(args)), out / "config.json")
    server = D.PolicyServer(D.DeployConfig(**PLANNING_CFG))
    rec = Recorder(server)
    obs_list = sample_observations(args.n_obs, 0)  # 與 AR0 相同的抽樣（seed 0），id 對得上

    summary = {}
    decide(server, rec, obs_list[0], n=1)  # warmup
    if "frames" in parts:
        summary["frames"] = part_frames(server, rec, obs_list[0], out)
    if "flops" in parts:
        summary["flops_tflop_per_call"] = part_flops(server, obs_list[0], out)
    if "profile" in parts:
        p = part_profile(server, rec, obs_list[0], out)
        summary["profile"] = dict(isolated_forward_ms=p["isolated_forward_ms"], by_category_share=p["by_category_share"],
                                  input_shape=p["input_shape"])
    if "variants" in parts:
        official = {}
        path = common.OUTPUTS / "ar0" / args.official_run / "decisions.jsonl"
        if path.exists():
            for line in open(path):
                r = json.loads(line)
                if r["rep"] == 0:
                    official[r["id"]] = r
        rows = part_variants(server, rec, obs_list, args.n_obs_paper, out, official)
        agg = {}
        for name in VARIANTS:
            rs = [r for r in rows if r["variant"] == name]
            agg[name] = dict(
                n=len(rs),
                wall_s=summarize([r["wall_s"] for r in rs]),
                same_selection_as_official=float(np.mean([r["selected_idx"] == r["official_selected_idx"]
                                                          for r in rs if r["official_selected_idx"] is not None]))
                if official else None,
                spearman_vs_official=float(np.nanmean([r["spearman_vs_official"] for r in rs
                                                       if r["spearman_vs_official"] is not None] or [np.nan])),
                counts=rs[0]["counts"],
            )
        summary["variants"] = agg
    save_json(summary, out / "summary.json")
    print(json.dumps({k: v for k, v in summary.items() if k != "frames"}, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
