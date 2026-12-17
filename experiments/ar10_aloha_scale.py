"""AR10：大規模確認（ALOHA，obs 040–139，每個任務 20 個狀態）——成員池、最終 pipeline、N=16、共同評價。

推論模式：AR planning（官方 ALOHA policy＋planning model）。每個狀態在同一個 process 內：
  1. 官方 serial action 階段 → 候選 S（seed base+q，與官方逐位元同路徑）。在 S 上算成員池
     （預設 off0、off1、crn0、crn1、crn2、s1crn0，與 AR5 同格式）→ outputs/ar5/<run>/obs_<id>.npz，
     可直接用 ar5_allocation.py --run <run> 分析前緣、自我一致率、雜訊結構。
  2. 最終 pipeline：條件共用 action 階段 → 候選 A（seed base+0..7）、B（seed base+8..15）；
     CRN 2 future（1、3 步）× 1 value（1 步），future 階段條件共用（AR9），crn0 的 seed。
     N=8 用 A，N=16 用 A∪B。全部批次切成 8 列（標準形狀），所以 N=16 的前 8 個候選分數應與 N=8 逐位元相同。
  3. 共同評價：S、A、B 共 24 個候選用全新的 CRN 噪聲（--eval-set，預設 crn8，完整 15 成員）一起評，
     與所有決策用的噪聲獨立；各 pipeline 選中候選的評價可以配對比較（官方 vs 最終 vs N=16）。
     注意：評價的估計量是官方 15 成員的期望值 μ（同官方 planner 的目標）。

輸出 outputs/ar5/<run>/：obs_<id>.npz（成員池）、pipe_<id>.npz（評價成員、最終 pipeline 分數、A／B action）、
pipeline.jsonl（每個狀態的決策與時間）。可中斷續跑（已有 pipe_<id>.npz 的狀態跳過）。

    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    HF_HUB_OFFLINE=1 $AL experiments/ar10_aloha_scale.py --run scale --n-obs 140 --start 40
"""

import argparse
import json
import time

import common  # noqa: F401
from common import env_info, out_dir, save_json

import numpy as np
import torch

from ar0_aloha_planning import PLANNING_CFG, sample_observations
from ar2_aloha_lossless import N, FastAR, slice_batch
from ar5_aloha_pool import Planner, fix_cudnn, run_set, set_spec
from ar5_allocation import official_scores
from e7_cond_share import cond_share
from fastpath import per_candidate_noise

CHUNK = 8  # 標準批次形狀


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def action_condshare(pl: Planner, payload, offset=0):
    """8 個候選一批＋條件共用（AR8），seed base+offset+q。"""
    from cosmos_policy.experiments.robot import cosmos_utils as CU

    f, cfg = pl.fast, pl.cfg
    f.cache.reset()
    ob = dict(payload, proprio=np.tile(np.asarray(payload["proprio"], dtype=np.float32), (N, 1)))
    seeds = [pl.base + offset + q for q in range(N)]
    with f.cache.active(), per_candidate_noise(f.policy, seeds), \
            cond_share(f.policy.net, f.policy.config.min_num_conditional_frames):
        r = CU.get_action(cfg, f.policy, f.s.dataset_stats, ob, payload["task_description"], seed=pl.base + offset,
                          num_denoising_steps_action=cfg.num_denoising_steps_action,
                          generate_future_state_and_value_in_parallel=False, batch_size=N)
    a = np.asarray(r["actions"], dtype=np.float32)
    return dict(gen=r["generated_latent"], orig=r["orig_clean_latent_frames"], li=r["latent_indices"],
                db1=slice_batch(r["data_batch"], 0, 1, B=N), actions=a.reshape(N, -1, a.shape[-1]))


def concat(ctxs):
    return dict(gen=torch.cat([c["gen"] for c in ctxs], 0), orig=torch.cat([c["orig"] for c in ctxs], 0),
                li=ctxs[0]["li"], db1=ctxs[0]["db1"], actions=np.concatenate([c["actions"] for c in ctxs], 0))


def members(pl: Planner, ctx, set_name, J=(0, 1, 2), I=(0, 1, 2, 3, 4), share=False, split_ref=False):
    """K 個候選的成員 value (K, |J|, |I|)；future、value 都切成 CHUNK 列（標準形狀）。
    split_ref=True（只在 share=False 時有意義）：每個 chunk 的 future 拆成第 0 列單獨一批、其餘列一批，但不共用條件，
    也就是條件共用的批次形狀（reference row batch 1、其餘 7 列）而沒有共用本身；AR13 的 --split-control 用它
    把「共用改變的決策」裡屬於批次形狀的部分分出來。"""
    K = ctx["gen"].shape[0]
    fs, vs, sf, sv = set_spec(set_name, pl.base, pl.obs_index)
    M = np.zeros((K, len(J), len(I)))
    prev = pl.share_future
    pl.share_future = share

    def chunk(j, s):
        qs = list(range(s, min(s + CHUNK, K)))
        seeds = [fs(q, j) for q in qs]
        if split_ref and not share and len(qs) > 1:
            return torch.cat([pl.futures(ctx, qs[:1], seeds[:1], sf[j]), pl.futures(ctx, qs[1:], seeds[1:], sf[j])], 0)
        return pl.futures(ctx, qs, seeds, sf[j])

    try:
        for a, j in enumerate(J):
            lat = torch.cat([chunk(j, s) for s in range(0, K, CHUNK)], 0)
            for b, i in enumerate(I):
                M[:, a, b] = pl.values(ctx, lat, [vs(q, j, i) for q in range(K)], sv[i], max_batch=CHUNK)
    finally:
        pl.share_future = prev
    return M


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="scale")
    ap.add_argument("--n-obs", type=int, default=140)
    ap.add_argument("--start", type=int, default=40)
    ap.add_argument("--pool-sets", default="off0,off1,crn0,crn1,crn2,s1crn0")
    ap.add_argument("--eval-set", default="crn8")
    # X1：每個狀態各自一組 seed（所有階段一起換），--replicate 選第幾組；預設關閉，行為與原本相同
    ap.add_argument("--per-state-seeds", action="store_true",
                    help="每個狀態的 base = 原 base + 10_000_000·(K+1) + 10_000·obs（K 由 --replicate 決定）")
    ap.add_argument("--replicate", type=int, default=0)
    ap.add_argument("--no-n16", action="store_true", help="跳過 N=16（B 候選），共同評價只評 S 與 A")
    # camera-ready：future 階段的條件共用改成可依 GPU 開關。論文的紀錄都是 on；H100 上共用會讓 captured 少 0.040，
    # auto 在 H100 上關掉、其他 GPU 打開。選 off／auto 時請用新的 --run 名稱，不要和 on 的紀錄混在一起。
    ap.add_argument("--share-future", choices=("on", "off", "auto"), default="on",
                    help="最終 pipeline 的 future 階段是否共用觀測 token（auto：H100 off，其他 on）")
    a = ap.parse_args()
    share_future = a.share_future == "on" or (a.share_future == "auto" and "H100" not in torch.cuda.get_device_name())
    from cosmos_policy.experiments.robot.aloha import deploy as D

    out = out_dir(f"ar5/{a.run}")
    save_json(dict(args=vars(a), share_future=share_future), out / "config.json")  # auto 實際選到的值也記下來
    pl = Planner(FastAR(D.PolicyServer(D.DeployConfig(**PLANNING_CFG))))
    save_json(env_info() | {"cudnn_after_load": fix_cudnn(True)}, out / "env.json")
    base0 = pl.base
    sets = a.pool_sets.split(",")
    obs_list = sample_observations(a.n_obs, 0)[a.start:]

    def P(o):
        return {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}

    # warmup（不計時）。官方格也跑一次：否則第一個狀態的 pool_off0 要付第一次 24 列 value 呼叫與較大配置的成本
    # （rh100b 上第一個狀態多約 0.8 s）。seed 都是逐列、依位置決定，warmup 不影響任何輸出。
    c = action_condshare(pl, P(obs_list[0]))
    members(pl, c, "crn0", J=(0, 1), I=(0,), share=share_future)
    pl.obs_index = int(obs_list[0]["id"])
    run_set(pl, pl.action_stage(P(obs_list[0])), sets[0])

    with open(out / "pipeline.jsonl", "a") as fo:
        for o in obs_list:
            if (out / f"pipe_{o['id']}.npz").exists():
                continue
            t_all = time.perf_counter()
            rec = dict(id=o["id"], task=o["task"], t={})
            pl.obs_index = int(o["id"])
            if a.per_state_seeds:
                pl.base = base0 + 10_000_000 * (a.replicate + 1) + 10_000 * int(o["id"])
                rec["base"] = pl.base
            # 1. 官方 serial action → S，成員池
            t = sync()
            S = pl.action_stage(P(o))
            rec["t"]["action_serial"] = sync() - t
            pool = {}
            for s in sets:
                t = sync()
                pool[s], _ = run_set(pl, S, s)
                rec["t"][f"pool_{s}"] = sync() - t
            np.savez(out / f"obs_{o['id']}.tmp.npz", actions=S["actions"], **{f"members_{k}": v for k, v in pool.items()})
            (out / f"obs_{o['id']}.tmp.npz").rename(out / f"obs_{o['id']}.npz")
            # 2. 最終 pipeline：條件共用 action＋CRN 2×1＋future 共用（--share-future）
            t = sync()
            A = action_condshare(pl, P(o), 0)
            rec["t"]["action_condshare_8"] = sync() - t
            t = sync()
            sc8 = members(pl, A, "crn0", J=(0, 1), I=(0,), share=share_future).mean((1, 2))
            rec["t"]["plan_final_8"] = sync() - t
            if a.no_n16:
                B = sc16 = None
                rec["canonical_shape_invariant"] = None
            else:
                t = sync()
                B = action_condshare(pl, P(o), N)
                rec["t"]["action_condshare_extra8"] = sync() - t
                AB = concat([A, B])
                t = sync()
                sc16 = members(pl, AB, "crn0", J=(0, 1), I=(0,), share=share_future).mean((1, 2))
                rec["t"]["plan_final_16"] = sync() - t
                rec["canonical_shape_invariant"] = bool(np.array_equal(sc16[:N], sc8))
            # 3. 共同評價：S、A、B 一起（--no-n16 時只有 S、A），全新 CRN 噪聲，完整 15 成員
            t = sync()
            E = members(pl, concat([S, A] if a.no_n16 else [S, A, B]), a.eval_set)
            rec["t"]["eval"] = sync() - t
            V = E.mean((1, 2))
            # 決策
            off_sel = {k: int(official_scores(pool[k]).argmax()) for k in sets if k.startswith("off")}
            crn_s = int(np.argmax(pool["crn0"][:, :2, :1].mean((1, 2))))
            rec["sel"] = dict(official_off0=off_sel.get("off0"), official_off1=off_sel.get("off1"),
                              serial_crn2x1=crn_s, final8=int(np.argmax(sc8)),
                              final16=None if a.no_n16 else int(np.argmax(sc16)))
            # 評價（V 的索引：S 0–7、A 8–15、B 16–23）
            vS, vA = V[:N], V[N:2 * N]
            vAB = None if a.no_n16 else V[N:]
            rec["V_sel"] = dict(official_off0=float(vS[rec["sel"]["official_off0"]]),
                                official_off1=float(vS[rec["sel"]["official_off1"]]) if "off1" in off_sel else None,
                                serial_crn2x1=float(vS[crn_s]), final8=float(vA[rec["sel"]["final8"]]),
                                final16=None if a.no_n16 else float(vAB[rec["sel"]["final16"]]))
            rec["V_stats"] = dict(S_mean=float(vS.mean()), S_max=float(vS.max()), A_mean=float(vA.mean()),
                                  A_max=float(vA.max()),
                                  AB_mean=None if a.no_n16 else float(vAB.mean()),
                                  AB_max=None if a.no_n16 else float(vAB.max()))
            rec["t"]["state_total"] = time.perf_counter() - t_all
            if a.no_n16:
                arrs = dict(eval_members=E, score_final8=sc8, actions_A=A["actions"])
            else:  # 與原本相同的鍵與順序
                arrs = dict(eval_members=E, score_final8=sc8, score_final16=sc16, actions_A=A["actions"],
                            actions_B=B["actions"])
            np.savez(out / f"pipe_{o['id']}.tmp.npz", **arrs)
            (out / f"pipe_{o['id']}.tmp.npz").rename(out / f"pipe_{o['id']}.npz")
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            d = rec["V_sel"]
            f16 = "—" if a.no_n16 else f"{1e4 * (d['final16'] - vS.mean()):+.1f}"
            print(f"[ar10] {o['id']} {o['task']}: {rec['t']['state_total']:.0f} s｜選 {rec['sel']}｜"
                  f"V−S平均(×1e-4) 官方 {1e4 * (d['official_off0'] - vS.mean()):+.1f}，最終8 {1e4 * (d['final8'] - vS.mean()):+.1f}，"
                  f"最終16 {f16}｜S max−mean {1e4 * (vS.max() - vS.mean()):.1f}｜"
                  f"形狀不變 {rec['canonical_shape_invariant']}", flush=True)


if __name__ == "__main__":
    main()
