"""AR5（線上）：在 GPU 上實際執行自適應的 AR planning 配置，量 wall-clock，並與離線模擬（ar5_allocation.py）比對。

推論模式：AR planning（官方 ALOHA policy＋planning model）。action 階段為官方 serial；future／value 由
MemberExecutor 依需求計算：每一輪把所有存活候選需要的成員依「forward 次數」合成一批（1 步與 2 步的 value
都只跑 1 次 forward，可以同批，AR2 已確認結果與分開跑相同），已算過的成員快取起來。噪聲 seed 與官方結構
（off0）相同，所以和成員池的 off0 是同一組成員，差異只來自批次組成不同的 bf16 數值誤差。

策略（--policies，逗號分隔；<set> 為成員組 off0／crn0／s1crn0…，決定 seed 結構與步數，預設 off0）：
  official                      8 候選 × 15 成員（AR2 batched_fv 的計算量）
  static:J:I[:set[:n]]          例：static:01:0:crn0:6 → 前 6 個候選、future 0–1、value 0，CRN 噪聲
  sh:<blocks>:<keep>[:set]      successive halving；blocks 用 by_future 或 cheap_first，keep 例 4-2-1-1
  race:<blocks>:<z>[:set]       successive elimination（配對差的 z 倍標準誤）
  screen:<K>                    1+1 步 AR 篩選，再對前 K 個做完整 15 成員

action 階段每個 observation 只跑一次（8 個候選），各候選的時間分開記錄；n 個候選的策略 wall-clock =
前 n 個候選的 action 時間 + planning 時間。

輸出 outputs/ar5/<run>/decisions.jsonl、summary.json

    AL=third_party/cosmos-policy/.venv-aloha/bin/python
    HF_HUB_OFFLINE=1 $AL experiments/ar5_aloha_adaptive.py --run online --n-obs 20 \
        --policies official,static:0:01234,sh:cheap_first:4-2-1-1,race:by_future:1.0,screen:2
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
from ar2_aloha_lossless import N, FastAR
from ar5_aloha_pool import Planner, fix_cudnn, run_set, set_spec
from ar5_allocation import official_scores


def n_fwd(steps):
    """value／future 的 DiT forward 數：2 步在 σ=80 只跑 1 次 forward（AR1）。"""
    return 1 if steps <= 2 else steps


ALL = [(j, i) for j in range(3) for i in range(5)]
BLOCKS = {
    "by_future": [[(j, i) for i in range(5)] for j in range(3)],
    "cheap_first": [[(0, 0), (0, 1)], [(0, 2), (0, 3), (0, 4)], [(1, i) for i in range(5)], [(2, i) for i in range(5)]],
}


class MemberExecutor:
    """依需求計算成員並快取；每次 request 內同一 forward 次數的列合成一批。"""

    def __init__(self, pl: Planner, ctx, set_name="off0"):
        self.pl, self.ctx, self.set_name = pl, ctx, set_name
        self.fs, self.vs, self.steps_f, self.steps_v = set_spec(set_name, pl.base)
        self.fut = {}  # (q, j) -> latent (1, ...)
        self.val = {}  # (q, j, i) -> float
        self.fwd = 0  # planning forward 數（列 × 步）
        self.launches = 0

    def request(self, need):
        """need：[(q, j, i)]；回傳 dict (q, j, i) -> value。"""
        need = [m for m in dict.fromkeys(need) if m not in self.val]
        # future：依 j（步數）分批
        fneed = sorted({(q, j) for q, j, _ in need if (q, j) not in self.fut})
        for j in sorted({j for _, j in fneed}):
            qs = [q for q, jj in fneed if jj == j]
            lat = self.pl.futures(self.ctx, qs, [self.fs(q, j) for q in qs], self.steps_f[j])
            for k, q in enumerate(qs):
                self.fut[(q, j)] = lat[k : k + 1]
            self.fwd += len(qs) * n_fwd(self.steps_f[j])
            self.launches += n_fwd(self.steps_f[j])
        # value：依 forward 次數分批（1、2 步同批；用 1 步執行）
        groups = defaultdict(list)
        for q, j, i in need:
            groups[n_fwd(self.steps_v[i])].append((q, j, i))
        for nf, rows in sorted(groups.items()):
            steps = 1 if nf == 1 else self.steps_v[rows[0][2]]
            lat = torch.cat([self.fut[(q, j)] for q, j, _ in rows], 0)
            vals = self.pl.values(self.ctx, lat, [self.vs(q, j, i) for q, j, i in rows], steps, max_batch=48)
            for m, v in zip(rows, vals):
                self.val[m] = v
            self.fwd += len(rows) * nf
            self.launches += nf * ((len(rows) + 47) // 48)
        return self.val


def policy_set(spec):
    """策略用的成員組與候選數。"""
    kind, *args = spec.split(":")
    if kind == "static":
        return (args[2] if len(args) > 2 else "off0"), (int(args[3]) if len(args) > 3 else N)
    if kind in ("sh", "race"):
        return (args[2] if len(args) > 2 else "off0"), N
    return "off0", N


def run_policy(ex: MemberExecutor, spec: str):
    """回傳選中的候選。"""
    kind, *args = spec.split(":")
    _, n = policy_set(spec)
    if kind == "official" or kind == "static":
        mem = ALL if kind == "official" else [(int(j), int(i)) for j in args[0] for i in args[1]]
        if n == 1:
            return 0
        V = ex.request([(q, j, i) for q in range(n) for j, i in mem])
        scores = np.array([[V[(q, j, i)] for j, i in mem] for q in range(n)])
        means = official_scores(scores) if kind == "official" else scores.mean(axis=1)
        return int(means.argmax())
    if kind in ("sh", "race"):
        blocks = BLOCKS[args[0]]
        keep = [int(x) for x in args[1].split("-")] if kind == "sh" else None
        z = float(args[1]) if kind == "race" else None
        alive, done = list(range(N)), []
        for r, blk in enumerate(blocks):
            V = ex.request([(q, j, i) for q in alive for j, i in blk])
            done += blk
            X = {q: np.array([V[(q, j, i)] for j, i in done]) for q in alive}
            if kind == "sh":
                alive = sorted(alive, key=lambda q: -X[q].mean())[: keep[r]]
            else:
                best = max(alive, key=lambda q: X[q].mean())
                nxt = [best]
                for q in alive:
                    if q != best:
                        d = X[best] - X[q]
                        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.inf
                        if not (d.mean() - z * se > 0):
                            nxt.append(q)
                alive = nxt
            if len(alive) == 1:
                break
        X = {q: np.mean([ex.val[(q, j, i)] for j, i in done]) for q in alive}
        return max(alive, key=lambda q: X[q])
    if kind == "screen":
        K = int(args[0])
        V = ex.request([(q, 0, 0) for q in range(N)])
        top = sorted(range(N), key=lambda q: -V[(q, 0, 0)])[:K]
        if K == 1:
            return top[0]
        V = ex.request([(q, j, i) for q in top for j, i in ALL])
        return max(top, key=lambda q: np.mean([V[(q, j, i)] for j, i in ALL]))
    raise ValueError(spec)


def load_pool(run):
    """成員池（含參考值權重）；common 會 chdir，所以用 common.OUTPUTS 的絕對路徑。"""
    import ar5_allocation as AA

    obs = {}
    for f in sorted((common.OUTPUTS / "ar5" / run).glob("obs_[0-9][0-9][0-9].npz")):
        z = np.load(f)
        obs[f.stem[4:]] = {k[len("members_"):]: z[k] for k in z.files if k.startswith("members_")} | {
            "_actions": z["actions"]}
    W = AA.ref_weights(list(obs.values())) if obs else None
    return AA, obs, W


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="online")
    ap.add_argument("--n-obs", type=int, default=20)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--policies", default="official,static:01:0:crn0,static:0:0:crn0,static:01:0:crn0:6")
    ap.add_argument("--pool-run", default="pool", help="dev 成員池：參考值權重；沒有 --ref-sets 時也是參考值來源")
    ap.add_argument("--ref-sets", default="",
                    help="同一個 process 內、線上策略之後再算的完整成員組（例 off0,off1,crn0,crn1,crn2,crn3,s1crn0），"
                         "存成 obs_<id>.npz（與成員池同格式），參考值與離線重播都用它們，不受跨 process 數值差異影響")
    ap.add_argument("--cudnn-fixed", action="store_true", help="關掉 cudnn.benchmark（跨 process 可重現）")
    a = ap.parse_args()
    from cosmos_policy.experiments.robot.aloha import deploy as D

    out = out_dir(f"ar5/{a.run}")
    save_json(dict(args=vars(a)), out / "config.json")
    pl = Planner(FastAR(D.PolicyServer(D.DeployConfig(**PLANNING_CFG))))
    save_json(env_info() | {"cudnn_after_load": fix_cudnn(a.cudnn_fixed), "cudnn_fixed": a.cudnn_fixed},
              out / "env.json")
    pols = a.policies.split(",")
    ref_sets = [s for s in a.ref_sets.split(",") if s]
    obs_list = sample_observations(a.n_obs, 0)[a.start:]
    AA, pool, W = load_pool(a.pool_run)
    keep_alive = []  # AA.reference 以 id(dict) 快取，留住每個觀測的 dict 避免 id 重用

    def P(o):
        return {k: (v.copy() if hasattr(v, "copy") else v) for k, v in o["payload"].items()}

    # warmup
    ctx = pl.action_stage(P(obs_list[0]))
    for p in pols:
        run_policy(MemberExecutor(pl, ctx, policy_set(p)[0]), p)

    recs = []
    with open(out / "decisions.jsonl", "a") as fo:
        for o in obs_list:
            if ref_sets and (out / f"obs_{o['id']}.npz").exists():
                continue
            ctx = pl.action_stage(P(o), timed=True)
            po = pool.get(o["id"])
            act_err = float(np.abs(ctx["actions"] - po["_actions"]).max()) if po is not None else None
            obs_recs, execs = [], []
            for p in pols:
                set_name, n = policy_set(p)
                ex = MemberExecutor(pl, ctx, set_name)
                torch.cuda.synchronize()
                t = time.perf_counter()
                q = run_policy(ex, p)
                torch.cuda.synchronize()
                t_plan = time.perf_counter() - t
                t_act = float(np.sum(ctx["t_cand"][:n]))
                rec = dict(id=o["id"], task=o["task"], policy=p, set=set_name, ncand=n, selected=q, t_action_s=t_act,
                           t_plan_s=t_plan, t_total_s=t_act + t_plan, plan_fwd=ex.fwd, launches=ex.launches,
                           n_members=len(ex.val), action_err_vs_pool=act_err)
                obs_recs.append(rec)
                execs.append(ex)
            if ref_sets:  # 同一個 process 內算完整成員組，當參考值與離線重播的來源
                po, gpu = {}, {}
                for s in ref_sets:
                    torch.cuda.synchronize()
                    ts = time.perf_counter()
                    po[s], _ = run_set(pl, ctx, s)
                    torch.cuda.synchronize()
                    gpu[s] = time.perf_counter() - ts
                np.savez(out / f"obs_{o['id']}.tmp.npz", actions=ctx["actions"],
                         **{f"members_{k}": v for k, v in po.items()})
                (out / f"obs_{o['id']}.tmp.npz").rename(out / f"obs_{o['id']}.npz")
                keep_alive.append(po)
                print(f"[ar5o] {o['id']} 參考成員組 " + "，".join(f"{k} {v:.0f} s" for k, v in gpu.items()), flush=True)
            for rec, ex in zip(obs_recs, execs):
                p, q, set_name = rec["policy"], rec["selected"], rec["set"]
                if po is not None:
                    full = AA.reference(po, set(), W)
                    H = full.max() - full.mean()
                    ref = AA.reference(po, {set_name}, W)
                    rec.update(captured=float((ref[q] - ref.mean()) / H), pcs=bool(q == int(np.argmax(ref))),
                               ref_source="in_process" if ref_sets else "pool")
                    if set_name in po and ex.val:
                        rec["max_err_vs_pool"] = float(max(abs(v - po[set_name][q_, j, i])
                                                           for (q_, j, i), v in ex.val.items()))
                    if set_name in po:
                        rec["replay_selected"] = int(AA.offline_select(po, p))
                recs.append(rec)
                fo.write(json.dumps(rec) + "\n")
                fo.flush()
                print(f"[ar5o] {o['id']} {p:24s} 選 {q}  total {rec['t_total_s']:5.1f} s（action {rec['t_action_s']:4.1f}，"
                      f"plan {rec['t_plan_s']:5.1f} s，{ex.fwd} fwd，{ex.launches} 次呼叫）"
                      + (f"  captured {rec['captured']:+.2f}" if "captured" in rec else "")
                      + (f"  err {rec['max_err_vs_pool']:.1e}" if "max_err_vs_pool" in rec else "")
                      + (f"  重播選 {rec['replay_selected']}" if "replay_selected" in rec else ""), flush=True)
    summary = {}
    for p in pols:
        rs = [r for r in recs if r["policy"] == p]
        summary[p] = dict(n=len(rs), t_total_s=summarize([r["t_total_s"] for r in rs]),
                          t_plan_s=summarize([r["t_plan_s"] for r in rs]),
                          t_action_s=summarize([r["t_action_s"] for r in rs]),
                          plan_fwd=float(np.mean([r["plan_fwd"] for r in rs])),
                          ms_per_fwd=float(np.sum([r["t_plan_s"] for r in rs]) / max(np.sum([r["plan_fwd"] for r in rs]), 1)
                                           * 1000))
        if "captured" in rs[0]:
            summary[p].update(captured=float(np.mean([r["captured"] for r in rs])),
                              pcs=float(np.mean([r["pcs"] for r in rs])))
        if "max_err_vs_pool" in rs[0]:
            summary[p]["max_err_vs_pool"] = float(np.max([r["max_err_vs_pool"] for r in rs]))
        if "replay_selected" in rs[0]:
            summary[p]["same_as_replay"] = float(np.mean([r["replay_selected"] == r["selected"] for r in rs]))
    save_json(summary, out / "summary.json")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
