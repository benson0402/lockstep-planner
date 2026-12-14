"""AR5（離線）：AR planning 的 ensemble 計算分配——靜態縮減、減步、CRN、successive halving、racing、篩選。

把 Cosmos AR planning 看成 ranking-and-selection：8 個候選是 alternatives，每個 (future j, value i) 成員是一次
有雜訊的模擬，官方決策是 15 個成員的平均取最大。在 ar5_aloha_pool.py 產生的成員池上離線模擬各種「少算一點」
的策略，成本以 DiT forward 計，品質以相對高精度參考值的 regret 計。

參考值（交叉擬合）：對每個決策排除用於選擇的成員組，再以 off 與 CRN 成員組的加權平均估計期望分數。
官方配置用 upstream 的 majority_mean 選擇。參考分數與其他配置使用算術平均。

成本（DiT forward）：action 每個候選 10（policy model）；future 步數 [1,3,5]；value 步數 [1,2,3,4,5]，
其中 2 步實際只跑 1 次 forward（AR1），所以 value 成本 [1,1,3,4,5]；s1 組全部 1。官方每候選 10+9+42=61。

輸出 outputs/ar5/<run>/allocation.json 與終端機表格。
    python experiments/ar5_allocation.py --run pool
    python experiments/ar5_allocation.py --runs pool_heldout          # held-out 觀測
    python experiments/ar5_allocation.py --run pool --online online   # 線上實測 vs 成本模型與離線選擇
"""

import argparse
import glob
import itertools
import json
import os

import numpy as np

N = 8
ACT = 10
FUT_COST = [1, 3, 5]
VAL_COST = [1, 1, 3, 4, 5]
ALL = [(j, i) for j in range(3) for i in range(5)]


def official_scores(members):
    """Reproduce Cosmos ALOHA's majority_mean for each candidate on CPU."""
    scores = members.reshape(len(members), -1).astype(np.float32, copy=False)
    success = scores > 0.05
    count = success.sum(axis=1)
    summed = np.where(success, scores, 0).sum(axis=1)
    mean_success = summed / np.maximum(count, 1).astype(np.float32)
    return np.where(2 * count >= scores.shape[1], mean_success, 0)


def load(run):
    pd = {}
    if os.path.exists("outputs/pd_aloha/main/decisions.jsonl"):
        for line in open("outputs/pd_aloha/main/decisions.jsonl"):
            r = json.loads(line)
            if r["variant"] == "official":
                pd[r["id"]] = int(r["winner"])
    obs = []
    for f in sorted(glob.glob(f"outputs/ar5/{run}/obs_*.npz")):
        z = np.load(f)
        o = {k[len("members_"):]: z[k] for k in z.files if k.startswith("members_")}
        o["_pd"] = pd.get(os.path.basename(f)[4:7])
        obs.append(o)
    return obs


# ---------------------------------------------------------------- 成本
def plan_cost(members, fut_cost=FUT_COST, val_cost=VAL_COST):
    """一個候選計算 members（(j, i) 集合）所需的 planning forward 數。"""
    js = {j for j, _ in members}
    return sum(fut_cost[j] for j in js) + sum(val_cost[i] for _, i in members)


# ---------------------------------------------------------------- 策略：回傳 (選中的候選, 總 forward, 用到的候選數)
def static(pool, members, cands=range(N), fc=FUT_COST, vc=VAL_COST):
    cands = list(cands)
    if len(cands) == 1:  # 只有一個候選時不需要 planning
        return cands[0], ACT, 1
    idx = tuple(np.array(members).T)
    score = np.array([pool[q][idx].mean() for q in cands])
    return cands[int(np.argmax(score))], len(cands) * (ACT + plan_cost(members, fc, vc)), len(cands)


def successive_halving(pool, blocks, keep):
    """blocks：每輪新增的成員（所有存活候選同一批，配對比較）；keep：每輪後保留的候選數。"""
    alive, done, cost = list(range(N)), [], N * ACT
    have_f = {q: set() for q in range(N)}
    for blk, k in zip(blocks, keep):
        for q in alive:
            for j, i in blk:
                if j not in have_f[q]:
                    have_f[q].add(j)
                    cost += FUT_COST[j]
                cost += VAL_COST[i]
        done = done + list(blk)
        idx = tuple(np.array(done).T)
        score = {q: pool[q][idx].mean() for q in alive}
        alive = sorted(alive, key=lambda q: -score[q])[:k]
    return alive[0], cost, N


def racing(pool, blocks, z, eps=0.0):
    """Successive elimination：每個 block 後，以配對差的平均與標準誤淘汰明顯較差的候選。"""
    alive, done, cost = list(range(N)), [], N * ACT
    have_f = {q: set() for q in range(N)}
    for blk in blocks:
        for q in alive:
            for j, i in blk:
                if j not in have_f[q]:
                    have_f[q].add(j)
                    cost += FUT_COST[j]
                cost += VAL_COST[i]
        done = done + list(blk)
        idx = tuple(np.array(done).T)
        X = {q: pool[q][idx] for q in alive}
        best = max(alive, key=lambda q: X[q].mean())
        keep = [best]
        for q in alive:
            if q == best:
                continue
            d = X[best] - X[q]
            se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.inf
            if not (d.mean() - z * se > eps):
                keep.append(q)
        alive = keep
        if len(alive) == 1:
            break
    idx = tuple(np.array(done).T)
    return max(alive, key=lambda q: pool[q][idx].mean()), cost, N


def screen_then_full(pool_screen, screen_members, pool_full, K, sfc=FUT_COST, svc=VAL_COST):
    """HY3：便宜的 screen 選前 K 個，再對這 K 個做完整 15 成員（官方）。"""
    idx = tuple(np.array(screen_members).T)
    s = np.array([pool_screen[q][idx].mean() for q in range(N)])
    top = list(np.argsort(-s)[:K])
    cost = N * (ACT + plan_cost(screen_members, sfc, svc))
    if K == 1:
        return int(top[0]), cost, N
    full = np.array([pool_full[q].mean() for q in top])
    # screen 成員若與完整 ensemble 重疊（同一組），不重複計算
    overlap = plan_cost(screen_members) if pool_screen is pool_full else 0
    cost += K * (plan_cost(ALL) - overlap)
    return int(top[int(np.argmax(full))]), cost, N


# ---------------------------------------------------------------- 評估
def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def kind_of(name):
    return name.rstrip("0123456789")


def ref_weights(obs):
    """各種類成員組的權重 ∝ 1／（候選相對值的估計雜訊變異）。off、crn 估計同一個量（每個成員的邊際分佈與 seed 無關），
    所以加權平均仍不偏；s1 組的估計量不同（1 步有偏差），不進參考值。"""
    w = {}
    for kind in ("off", "crn"):
        v = []
        for o in obs:
            X = np.stack([o[k].mean((1, 2)) for k in o if not k.startswith("_") and kind_of(k) == kind])
            if len(X) < 2:
                continue
            D = X - X.mean(1, keepdims=True)
            v.append(D.var(0, ddof=1).mean())
        w[kind] = 1.0 / float(np.mean(v))
    return w


_REF = {}


def reference(o, exclude, weights):
    key = (id(o), frozenset(exclude), tuple(sorted(weights.items())))
    if key in _REF:
        return _REF[key]
    sets = [k for k in o if not k.startswith("_") and kind_of(k) in weights and k not in exclude]
    ws = np.array([weights[kind_of(k)] for k in sets])
    _REF[key] = np.tensordot(ws / ws.sum(), np.stack([o[k].mean((1, 2)) for k in sets]), 1)
    return _REF[key]


def evaluate(obs, policy_fn, uses, weights):
    """uses：策略用到的成員組種類（例如 ["off"]、["crn"]、["s1off", "off"]），第 r 次決策用各種類的第 r 組。

    分子的參考分數排除決策用到的組（交叉擬合）。主指標：
      captured = (ref[q] − mean(ref)) / H，H = 全部組參考值的 max − mean（每個觀測固定、各策略共用）。
    以相同分母跨策略、跨候選數比較。分母的 max 是有限樣本估計；隨機選的期望為 0。
    兩種參考值：w（off、crn 以 inverse-variance 加權）與 off（只用官方結構的組）。
    PCS／nregret 會受參考值精度影響（max 有偏），僅供參考。"""
    rows, per_obs = [], []
    for o in obs:
        full = reference(o, set(), weights)
        H = full.max() - full.mean()
        r, this = 0, []
        while all(f"{k}{r}" in o for k in uses):
            used = {f"{k}{r}" for k in uses}
            # s1off<r> 與 off<r> 用同一組 seed（成員 (q, 0, 0) 是同一個計算），參考值也要排除 off<r>。
            # s1crn<r> 的 seed（base+7000）與 crn<r>（base+5000）不同，不需要排除。
            if "s1off" in uses and f"off{r}" in o:
                used.add(f"off{r}")
            sets = {k: o[f"{k}{r}"] for k in uses} | {"_o": o}
            ref = reference(o, used, weights)
            ref_off = reference(o, used, {"off": 1.0})
            q, cost, ncand = policy_fn(sets)
            spread = np.ptp(ref)
            this.append(dict(captured=(ref[q] - ref.mean()) / H, captured_off=(ref_off[q] - ref_off.mean()) / H,
                             gain=ref[q] - ref.mean(), regret=ref.max() - ref[q],
                             nregret=(ref.max() - ref[q]) / spread if spread > 0 else 0.0,
                             pcs=float(q == int(np.argmax(ref))), cost=cost, ncand=ncand, sel=q))
            r += 1
        rows += this
        sel = [x["sel"] for x in this]
        agree = [a == b for a, b in itertools.combinations(sel, 2)]
        per_obs.append({k: float(np.mean([x[k] for x in this])) for k in ("captured", "captured_off", "cost")}
                       | {"self_agree": float(np.mean(agree)) if agree else np.nan, "_n": len(this)})
    # 每個觀測等權：先對觀測內的決策平均，再對觀測平均，與 captured_ci95、paired_ci 用同一種權重。
    # （合併的 run 裡各觀測的成員組數不同，例如 dev 4 組、確認集 2 組；直接對全部決策平均會讓 dev 佔兩倍權重。）
    by_obs, k0 = [], 0
    for x in per_obs:
        by_obs.append(rows[k0:k0 + x["_n"]])
        k0 += x["_n"]
    keys = [k for k in rows[0] if k != "sel"]
    res = {k: float(np.mean([np.mean([x[k] for x in b]) for b in by_obs])) for k in keys} | {"n": len(rows)}
    for x in per_obs:
        del x["_n"]
    res["captured_ci95"] = boot_ci([x["captured"] for x in per_obs])
    valid = [x["self_agree"] for x in per_obs if not np.isnan(x["self_agree"])]
    res["self_agree"] = float(np.mean(valid)) if valid else float("nan")
    res["per_obs"] = per_obs
    return res


def paired_ci(a, b, n=5000, seed=0, key="captured"):
    """以觀測為單位的 paired bootstrap：mean(a − b) 的 95% CI。"""
    d = np.array([x[key] - y[key] for x, y in zip(a["per_obs"], b["per_obs"])])
    m = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def noise_structure(obs, weights):
    """每種成員組：候選相對值（扣掉候選平均）的估計雜訊、決策自我一致；單一成員的共模雜訊比例。"""
    out = {}
    full = [reference(o, set(), weights) for o in obs]
    # 候選間真實差異的變異：用加權全參考值的候選間變異（雜訊已很小，扣掉其估計雜訊）
    kinds = sorted({kind_of(k) for k in obs[0] if not k.startswith("_")})
    for kind in kinds:
        nv, agree, single = [], [], []
        for o in obs:
            names = sorted(k for k in o if not k.startswith("_") and kind_of(k) == kind)
            if len(names) < 2:
                continue
            X = np.stack([o[k].mean((1, 2)) for k in names])
            D = X - X.mean(1, keepdims=True)
            nv.append(D.var(0, ddof=1).mean())
            # 官方 seed 的 15 成員 ensemble 以官方 majority_mean 選；其餘種類以平均選
            w = np.array([official_scores(o[k]).argmax() for k in names]) if kind == "off" else X.argmax(1)
            agree.append(np.mean([w[a_] == w[b_] for a_, b_ in itertools.combinations(range(len(w)), 2)]))
            Y = np.stack([o[k][:, 0, 0] for k in names])
            single.append((Y - Y.mean(1, keepdims=True)).var(0, ddof=1).mean())
        if nv:
            out[kind] = dict(n_sets=len(names), rel_noise_var=float(np.mean(nv)), self_agree=float(np.mean(agree)),
                             single_member_rel_noise_var=float(np.mean(single)))
    tot = np.mean([np.var(f, ddof=1) for f in full])
    noise_full = 1.0 / sum(weights[k] * sum(1 for n in obs[0] if not n.startswith("_") and kind_of(n) == k)
                           for k in weights)
    between = tot - noise_full
    for kind in out:
        noise = out[kind]["rel_noise_var"]
        out[kind]["snr_var"] = float(between / noise) if noise else (float(np.copysign(np.inf, between)) if between else float("nan"))
    if "off" in out and "crn" in out:
        out["common_mode_fraction_single_member"] = float(
            1 - out["crn"]["single_member_rel_noise_var"] / out["off"]["single_member_rel_noise_var"])
        # 上面是合併各狀態的變異，會被少數雜訊大的狀態主導；另報逐狀態的共模比例
        per_state = []
        for o in obs:
            v = {}
            for kind in ("off", "crn"):
                names = [k for k in o if not k.startswith("_") and kind_of(k) == kind]
                if len(names) >= 2:
                    Y = np.stack([o[k][:, 0, 0] for k in names])
                    v[kind] = (Y - Y.mean(1, keepdims=True)).var(0, ddof=1).mean()
            if len(v) == 2 and v["off"] > 0:
                per_state.append(1 - v["crn"] / v["off"])
        if per_state:
            out["common_mode_fraction_per_state_median"] = float(np.median(per_state))
            out["common_mode_fraction_per_state_quartiles"] = np.percentile(per_state, [25, 75]).tolist()
    # 每個觀測的 SNR 分佈（官方 15 成員）
    per = []
    for o, f in zip(obs, full):
        X = np.stack([o[k].mean((1, 2)) for k in o if not k.startswith("_") and kind_of(k) == "off"])
        D = X - X.mean(1, keepdims=True)
        per.append(max(np.var(f, ddof=1) - noise_full, 0) / D.var(0, ddof=1).mean())
    out["between_var"] = float(between)
    out["official_snr_per_obs_median"] = float(np.median(per))
    out["official_snr_per_obs_quartiles"] = [float(np.percentile(per, 25)), float(np.percentile(per, 75))]
    return out


T_ACT_PER_CAND = 13.1 / 8  # AR2：action 階段（serial、encode 一次）8 個候選 13.1 s
T_FWD = 0.136  # ar5_aloha_batchscale：planning forward 每列（batch ≥ 4）


def est_wall(v):
    """成本模型：action 階段每候選 1.64 s ＋ planning forward × 0.136 s。"""
    return v["ncand"] * T_ACT_PER_CAND + (v["cost"] - v["ncand"] * ACT) * T_FWD


def subsets(n, sizes):
    return list(itertools.chain.from_iterable(itertools.combinations(range(n), r) for r in sizes))


def build_policies(obs):
    pol = {}
    OFF = ["off"]
    pol["official (8 cand, 15 members)"] = (
        OFF, lambda S: (int(official_scores(S["off"]).argmax()), N * (ACT + plan_cost(ALL)), N))
    if all(o["_pd"] is not None for o in obs):
        pol["PD value (free draft)"] = (OFF, lambda S: (S["_o"]["_pd"], N * ACT, N))
    for n in (1, 2, 4):
        pol[f"N={n}, 15 members"] = (OFF, lambda S, n=n: static(S["off"], ALL, cands=range(n)))
    # 只用所有觀測都有的成員組種類（合併成員組組成不同的 run 時，例如 pool＋heldout＋scale）
    kinds = set.intersection(*[{kind_of(k) for k in o if not k.startswith("_")} for o in obs])
    S1 = dict(fc=[1] * 3, vc=[1] * 5)
    # 靜態子集：J × I 全掃（off、crn；s1 組只掃 J 與 |I|）
    for J in subsets(3, (1, 2, 3)):
        for I in subsets(5, range(1, 6)):
            mem = [(j, i) for j in J for i in I]
            pol[f"static J={J} I={I}"] = (OFF, lambda S, m=mem: static(S["off"], m))
            pol[f"crn J={J} I={I}"] = (["crn"], lambda S, m=mem: static(S["crn"], m))
    for kind in ("s1off", "s1crn"):
        if kind not in kinds:
            continue
        for J in ((0,), (0, 1), (0, 1, 2)):
            for I in ((0,), (0, 1), (0, 1, 2), (0, 1, 2, 3, 4)):
                mem = [(j, i) for j in J for i in I]
                pol[f"{kind} J={J} I={I}"] = ([kind], lambda S, m=mem, k=kind: static(S[k], m, **S1))
    # CRN × 候選數
    for n in (1, 2, 4, 6):
        for J, I in (((0,), (0,)), ((0, 1), (0,)), ((0, 1, 2), (0, 1, 2, 3, 4))):
            mem = [(j, i) for j in J for i in I]
            pol[f"crn N={n} J={J} I={I}"] = (["crn"], lambda S, m=mem, n=n: static(S["crn"], m, cands=range(n)))
    # Successive halving 與 racing
    by_future = [[(j, i) for i in range(5)] for j in range(3)]
    cheap_first = [[(0, 0), (0, 1)], [(0, 2), (0, 3), (0, 4)], [(1, i) for i in range(5)], [(2, i) for i in range(5)]]
    for name, blocks in (("by_future", by_future), ("cheap_first", cheap_first)):
        for keep in ([4, 2, 1], [2, 1, 1], [4, 2, 1, 1], [2, 1, 1, 1], [4, 4, 2, 1]):
            if len(keep) == len(blocks):
                pol[f"SH {name} keep={keep}"] = (OFF, lambda S, b=blocks, k=keep: successive_halving(S["off"], b, k))
        for z in (0.5, 1.0, 2.0, 3.0):
            pol[f"race {name} z={z}"] = (OFF, lambda S, b=blocks, z=z: racing(S["off"], b, z))
    for keep in ([2, 1, 1, 1], [4, 2, 1, 1]):
        pol[f"crn SH cheap_first keep={keep}"] = (["crn"], lambda S, k=keep: successive_halving(S["crn"], cheap_first, k))
    for z in (0.5, 1.0, 2.0):
        pol[f"crn race cheap_first z={z}"] = (["crn"], lambda S, z=z: racing(S["crn"], cheap_first, z))
    # HY3：篩選後對前 K 個做完整 ensemble
    for K in (1, 2, 3, 4):
        pol[f"screen 1+1 → full, K={K}"] = (OFF, lambda S, K=K: screen_then_full(S["off"], [(0, 0)], S["off"], K))
        if "s1off" in kinds:
            pol[f"screen s1(1x5) → full, K={K}"] = (
                ["s1off", "off"],
                lambda S, K=K: screen_then_full(S["s1off"], [(0, i) for i in range(5)], S["off"], K, **{
                    "sfc": [1] * 3, "svc": [1] * 5}))
    return pol


HEADLINE = [
    "official (8 cand, 15 members)", "PD value (free draft)", "N=1, 15 members", "N=4, 15 members",
    "static J=(0,) I=(0,)", "static J=(0, 1) I=(0, 1)",
    "s1off J=(0, 1, 2) I=(0, 1, 2, 3, 4)", "screen 1+1 → full, K=2", "race cheap_first z=1.0",
    "SH cheap_first keep=[4, 2, 1, 1]",
    "crn J=(0,) I=(0,)", "crn J=(0, 1) I=(0,)", "crn J=(0,) I=(0, 1, 2, 3, 4)", "crn J=(0, 1, 2) I=(0, 1, 2, 3, 4)",
    "crn race cheap_first z=1.0",
    "s1crn J=(0,) I=(0,)", "s1crn J=(0, 1) I=(0,)", "s1crn J=(0, 1, 2) I=(0, 1, 2)",
    "crn N=4 J=(0,) I=(0,)", "crn N=4 J=(0, 1) I=(0,)", "crn N=6 J=(0, 1) I=(0,)",
]


def offline_select(o, spec):
    """用成員池的同一組成員模擬線上策略（ar5_aloha_adaptive 的 spec 格式）。"""
    kind, *args = spec.split(":")
    if kind == "official":
        return int(official_scores(o["off0"]).argmax())
    if kind == "static":
        mem = [(int(j), int(i)) for j in args[0] for i in args[1]]
        set_name = args[2] if len(args) > 2 else "off0"
        n = int(args[3]) if len(args) > 3 else N
        k = kind_of(set_name)
        fc, vc = ([1] * 3, [1] * 5) if k.startswith("s1") else (FUT_COST, VAL_COST)
        return static(o[set_name], mem, cands=range(n), fc=fc, vc=vc)[0]
    blocks = {"by_future": [[(j, i) for i in range(5)] for j in range(3)],
              "cheap_first": [[(0, 0), (0, 1)], [(0, 2), (0, 3), (0, 4)], [(1, i) for i in range(5)],
                              [(2, i) for i in range(5)]]}[args[0]]
    set_name = args[2] if len(args) > 2 else "off0"
    if kind == "race":
        return racing(o[set_name], blocks, float(args[1]))[0]
    if kind == "sh":
        return successive_halving(o[set_name], blocks, [int(x) for x in args[1].split("-")])[0]
    raise ValueError(spec)


def online_report(pool_run, online_run):
    """線上執行（ar5_aloha_adaptive）對照：實測 wall-clock vs 成本模型；線上選擇 vs 用成員池同一組成員的離線選擇。"""
    obs = {os.path.basename(f)[4:7]: o for f, o in zip(sorted(glob.glob(f"outputs/ar5/{pool_run}/obs_[0-9][0-9][0-9].npz")),
                                                        load(pool_run))}
    recs = [json.loads(l) for l in open(f"outputs/ar5/{online_run}/decisions.jsonl")]
    rep = {}
    for p in dict.fromkeys(r["policy"] for r in recs):
        rs = [r for r in recs if r["policy"] == p and r["id"] in obs]
        same = [r["selected"] == offline_select(obs[r["id"]], p) for r in rs]
        pred = [r["ncand"] * T_ACT_PER_CAND + r["plan_fwd"] * T_FWD for r in rs]
        rep[p] = dict(n=len(rs), wall_s=float(np.mean([r["t_total_s"] for r in rs])),
                      action_s=float(np.mean([r["t_action_s"] for r in rs])),
                      plan_s=float(np.mean([r["t_plan_s"] for r in rs])),
                      plan_fwd=float(np.mean([r["plan_fwd"] for r in rs])),
                      model_wall_s=float(np.mean(pred)),
                      ms_per_fwd=float(np.sum([r["t_plan_s"] for r in rs]) / max(1, np.sum([r["plan_fwd"] for r in rs])) * 1e3),
                      captured=float(np.mean([r["captured"] for r in rs])),
                      same_as_offline=float(np.mean(same)),
                      max_err_vs_pool=float(np.max([r.get("max_err_vs_pool", np.nan) for r in rs])))
    acts = sorted({r["action_err_vs_pool"] for r in recs})
    print(f"線上 action 與成員池的最大差：{min(acts):.1e}–{max(acts):.1e}")
    off = rep.get("official")
    print(f"{'policy':28s} {'wall':>6s} {'model':>6s} {'action':>6s} {'plan':>6s} {'fwd':>4s} {'ms/fwd':>6s} "
          f"{'×off':>5s} {'captured':>8s} {'=離線':>5s} {'member err':>10s}")
    for p, v in rep.items():
        sp = off["wall_s"] / v["wall_s"] if off else np.nan
        print(f"{p:28s} {v['wall_s']:6.1f} {v['model_wall_s']:6.1f} {v['action_s']:6.1f} {v['plan_s']:6.1f} "
              f"{v['plan_fwd']:4.0f} {v['ms_per_fwd']:6.0f} {sp:5.2f} {v['captured']:8.2f} {v['same_as_offline']:5.2f} "
              f"{v['max_err_vs_pool']:10.1e}")
    json.dump(rep, open(f"outputs/ar5/{online_run}/report.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="pool")
    ap.add_argument("--runs", nargs="*", help="合併多個 run 的觀測（例如 pool pool_heldout）")
    ap.add_argument("--online", help="線上 run 名稱：只做線上 vs 離線對照（--run 為成員池）")
    a = ap.parse_args()
    if a.online:
        return online_report(a.run, a.online)
    obs = sum((load(r) for r in (a.runs or [a.run])), [])
    print(f"{len(obs)} 個觀測，成員組：{sorted(k for k in obs[0] if not k.startswith('_'))}")
    W = ref_weights(obs)
    print("參考值權重（相對 off）：", {k: round(v / W["off"], 1) for k, v in W.items()})
    res = {"official_aggregation": "majority_mean", "weighting": "states",
           "ref_weights": W, "noise": noise_structure(obs, W)}
    print("雜訊結構：", json.dumps(res["noise"], indent=1))

    pol = build_policies(obs)
    out = {name: evaluate(obs, fn, uses, W) | {"uses": uses} for name, (uses, fn) in pol.items()}
    off = out["official (8 cand, 15 members)"]
    for k, v in out.items():
        v["est_wall_s"] = est_wall(v)
        v["delta_vs_official"] = paired_ci(v, off)
    res["policies"] = out

    # 靜態子集（off、crn）的交叉驗證：依觀測序號奇偶分兩半，在一半上為每個預算挑 captured 最高的子集，在另一半上評估
    cvres = {}
    for fam in ("static", "crn J"):
        cands = {k: pol[k] for k in pol if k.startswith(fam) or k.startswith("official")}
        folds = [obs[0::2], obs[1::2]]
        fold_res = [{k: evaluate(f, fn, uses, W) for k, (uses, fn) in cands.items()} for f in folds]
        cv = {}
        for budget in (96, 104, 112, 128, 160, 200, 250, 300, 400, 488):
            tot = []
            for a_, b_ in ((0, 1), (1, 0)):
                ok = [k for k, v in fold_res[a_].items() if v["cost"] <= budget]
                if ok:
                    k = max(ok, key=lambda k: fold_res[a_][k]["captured"])
                    tot.append((k, fold_res[b_][k]["captured"], fold_res[b_][k]["cost"]))
            if len(tot) == 2:
                cv[budget] = dict(chosen=[t[0] for t in tot], captured=float(np.mean([t[1] for t in tot])),
                                  cost=float(np.mean([t[2] for t in tot])))
        cvres[fam] = cv
    res["cv"] = cvres

    # 帕雷托前緣（成本 vs captured）
    front, best = [], -np.inf
    for k, v in sorted(out.items(), key=lambda kv: (kv[1]["cost"], -kv[1]["captured"])):
        if v["captured"] > best + 1e-12:
            front.append(k)
            best = v["captured"]
    res["frontier"] = front
    os.makedirs(f"outputs/ar5/{a.run}", exist_ok=True)
    tag = "_".join(a.runs) if a.runs else ""
    json.dump(res, open(f"outputs/ar5/{a.run}/allocation{('_' + tag) if tag else ''}.json", "w"), indent=1)

    print(f"\n{'policy':40s} {'fwd':>4s} {'×off':>5s} {'wall':>5s} {'captured [95% CI]':>21s} "
          f"{'Δ vs official [95% CI]':>24s} {'cap_off':>7s} {'PCS':>5s} {'agree':>5s}")
    seen = set()
    for k in [h for h in HEADLINE if h in out] + front:
        if k in seen:
            continue
        seen.add(k)
        v = out[k]
        d = v["delta_vs_official"]
        print(f"{k[:40]:40s} {v['cost']:4.0f} {off['cost'] / v['cost']:5.2f} {v['est_wall_s']:5.1f} "
              f"{v['captured']:6.3f} [{v['captured_ci95'][0]:5.2f},{v['captured_ci95'][1]:5.2f}]  "
              f"{d[0]:+6.3f} [{d[1]:+5.2f},{d[2]:+5.2f}]  {v['captured_off']:7.3f} {v['pcs']:5.2f} "
              f"{v['self_agree']:5.2f}{' *' if k in front else ''}")
    for fam, cv in cvres.items():
        print(f"\n交叉驗證（{fam}）：預算 → 另一半觀測上的 captured")
        for b, v in cv.items():
            print(f"  ≤{b:3d} fwd: captured {v['captured']:.3f}  cost {v['cost']:.0f}  {v['chosen']}")


if __name__ == "__main__":
    main()
