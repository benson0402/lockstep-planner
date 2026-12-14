"""RB1：對照實驗的離線分析，讀取 ./run.sh controls 的輸出。

分析項目：
  E1  future 共用的效果與批次形狀分開（AR13 --split-control）：同候選、同 seed、同順序，
      「不共用但 1＋7 列」（只有共用的批次形狀）分別和不共用（8 列）、共用比較。
  E2  同 128 passes 的四個分配在 100 個確認狀態上（AR16 matched）：captured、時間、配對差。
  E3  選擇和「全預算參考」（共同評價 crn8：15 成員、全新 CRN 噪聲、與所有決策獨立）的 argmax 不一致的比例，
      依參考的前兩名差距分三等份（close／mid／far）。另附一個同樣是全預算（15 成員、488 passes）但噪聲獨立的
      估計（成員池 crn0 的完整格）作為上限：它和參考不一致的部分只來自噪聲。
  E4  短 schedule 造成的分數位移：同一組 CRN 噪聲下，2×1（future 1、3 步 × value 1 步）與完整 15 成員格的期望
      之差，扣掉候選平均後（候選相對位移）是否系統性、多大；用兩組獨立 CRN 組（crn0 池、crn8 評價）的交叉共變異數
      分開系統部分與雜訊。另外分 value 步數（1 步 vs 5 步）與 future 步數（1 步 vs 5 步）。
  check  與團隊 3090 的 AR10 紀錄（outputs/ar5/scale/pipeline.jsonl）逐位元比對共同評價與 CRN 選擇。

所有分數單位是 value（0–1）；論文用 10^-4 表示候選差距，這裡輸出時同樣乘 1e4（鍵名以 _e4 結尾）。
CI 都以狀態為單位 bootstrap（配對）。

    python experiments/control_analysis.py --tag l3090rb
輸出 outputs/rb1/<tag>/summary.json
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from ar5_allocation import N, official_scores

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def boot(x, n=10000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return [None, None]
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def stat(x):
    x = np.asarray(x, dtype=float)
    return dict(mean=float(x.mean()), ci=boot(x), n=int(len(x)))


def captured(v, c):
    return float((v[c] - v.mean()) / (v.max() - v.mean()))


def load_states(tag, until=None):
    src = OUT / "ar5" / f"{tag}_scale"
    ids = sorted(Path(p).stem.removeprefix("pipe_") for p in glob.glob(str(src / "pipe_*.npz")))
    ids = [i for i in ids if until is None or int(i) <= until]
    states = {}
    for i in ids:
        with np.load(src / f"obs_{i}.npz") as pool, np.load(src / f"pipe_{i}.npz") as pipe:
            states[i] = dict(pool={k: pool[k] for k in pool.files}, eval=pipe["eval_members"].astype(np.float64),
                             score_final8=pipe["score_final8"])
    return src, states


# ---------------------------------------------------------------- E1：共用 vs 批次形狀
def e1_split(tag, states):
    d = OUT / "ar13" / f"{tag}_split"
    files = sorted(glob.glob(str(d / "scores_*.npz")))
    if not files:
        return None
    rows = []
    rowwise = dict(n_decisions=0, rows_1_7_bitwise_equal=0, row0_differs=0)  # split（1＋7 列）vs 不共用（8 列），逐列
    for f in files:
        i = Path(f).stem.removeprefix("scores_")
        if i not in states:
            continue
        z = np.load(f)
        V = states[i]["eval"].mean((1, 2))
        for c, sl in (("S", slice(0, N)), ("A", slice(N, 2 * N))):
            v = V[sl]
            for s in ("crn0", "crn1"):
                k = f"{c}_{s}"
                if f"{k}_split" not in z.files:
                    continue
                sel = {m: int(np.argmax(z[f"{k}_{m}"])) for m in ("share", "noshare", "split")}
                eq = z[f"{k}_split"] == z[f"{k}_noshare"]
                rowwise["n_decisions"] += 1
                rowwise["rows_1_7_bitwise_equal"] += int(eq[1:].all())
                rowwise["row0_differs"] += int(not eq[0])
                top2 = np.sort(v)[-2:]
                rows.append(dict(id=i, cand=c, set=s, sel=sel, cap={m: captured(v, q) for m, q in sel.items()},
                                 gap=float(top2[1] - top2[0]), reg={m: float(v.max() - v[q]) for m, q in sel.items()}))
    if not rows:
        return None

    def block(rs):
        n = len(rs)
        # 狀態層級配對：同一狀態的（候選組 × seed 組）先平均，再對狀態 bootstrap
        by = {}
        for r in rs:
            by.setdefault(r["id"], []).append(r)
        per = lambda f: [np.mean([f(r) for r in v]) for v in by.values()]  # noqa: E731
        return dict(
            n_decisions=n, n_states=len(by),
            changed_share_vs_noshare=float(np.mean([r["sel"]["share"] != r["sel"]["noshare"] for r in rs])),
            changed_split_vs_noshare=float(np.mean([r["sel"]["split"] != r["sel"]["noshare"] for r in rs])),
            changed_share_vs_split=float(np.mean([r["sel"]["share"] != r["sel"]["split"] for r in rs])),
            captured={m: stat(per(lambda r, m=m: r["cap"][m])) for m in ("share", "noshare", "split")},
            share_minus_split=stat(per(lambda r: r["cap"]["share"] - r["cap"]["split"])),
            split_minus_noshare=stat(per(lambda r: r["cap"]["split"] - r["cap"]["noshare"])),
            share_minus_noshare=stat(per(lambda r: r["cap"]["share"] - r["cap"]["noshare"])),
        )

    # 共用改變的決策是否集中在前兩名接近的決策：以參考（共同評價）在該候選組上的前兩名差距分三等份
    t1, t2 = np.percentile([r["gap"] for r in rows], [100 / 3, 200 / 3])
    by_gap = {}
    for name, lo, hi in (("close", -np.inf, t1), ("mid", t1, t2), ("far", t2, np.inf)):
        rs = [r for r in rows if lo < r["gap"] <= hi]
        by_gap[name] = dict(
            n_decisions=len(rs), median_gap_e4=float(np.median([r["gap"] for r in rs]) * 1e4),
            changed_share_vs_split=float(np.mean([r["sel"]["share"] != r["sel"]["split"] for r in rs])),
            changed_split_vs_noshare=float(np.mean([r["sel"]["split"] != r["sel"]["noshare"] for r in rs])),
            regret_e4={m: float(np.mean([r["reg"][m] for r in rs]) * 1e4) for m in ("share", "noshare", "split")},
            share_vs_split_changed=_better_worse(rs, "share", "split"))
    overall = dict(share_vs_split=_better_worse(rows, "share", "split"), split_vs_noshare=_better_worse(rows, "split", "noshare"),
                   share_vs_noshare=_better_worse(rows, "share", "noshare"))
    return dict(note="同候選、同 seed、同順序；split = 不共用但 future 拆成 1＋7 列（共用的批次形狀）。"
                     "share_vs_split 的差異只來自共用本身，split_vs_noshare 只來自批次形狀。"
                     "by_gap：決策依參考在該候選組上的前兩名差距分三等份（決策層級，不做 CI）。",
                rowwise_split_vs_noshare=rowwise,
                all=block(rows), S=block([r for r in rows if r["cand"] == "S"]),
                A=block([r for r in rows if r["cand"] == "A"]), by_gap=by_gap, changed_better_worse=overall)


def _better_worse(rs, x, y):
    """x 與 y 選不同候選的決策裡，x 選的在參考上較好／較差的個數（參考＝共同評價在該候選組上的平均）。"""
    ch = [r for r in rs if r["sel"][x] != r["sel"][y]]
    return dict(changed=len(ch), better=sum(r["reg"][x] < r["reg"][y] for r in ch),
                worse=sum(r["reg"][x] > r["reg"][y] for r in ch))


# ---------------------------------------------------------------- E2：AR16 matched
def load_ar16(tag, until=None):
    rows = []
    for d in sorted(glob.glob(str(OUT / "ar16" / f"{tag}_m*"))) or [str(OUT / "ar16" / tag)]:
        for f in sorted(glob.glob(f"{d}/obs_*.json")):
            rows += json.loads(Path(f).read_text())
    return {(r["id"], r["variant"], r["repeat"]): r for r in rows if until is None or int(r["id"]) <= until}


def e2_matched(ar16):
    if not ar16:
        return None
    variants = sorted({k[1] for k in ar16})
    ids = sorted({k[0] for k in ar16})
    per = {v: {i: np.mean([ar16[(i, v, r)]["captured"] for r in (0, 1) if (i, v, r) in ar16]) for i in ids
               if any((i, v, r) in ar16 for r in (0, 1))} for v in variants}
    res = dict(n_states=len(ids), variants={})
    for v in variants:
        recs = [r for k, r in ar16.items() if k[1] == v]
        res["variants"][v] = dict(captured=stat(list(per[v].values())),
                                  total_s=float(np.mean([r["total_s"] for r in recs])),
                                  plan_s=float(np.mean([r["plan_s"] for r in recs])),
                                  plan_s_p95=float(np.percentile([r["plan_s"] for r in recs], 95)))
    res["paired"] = {}
    for a, b in (("crn_2x1", "independent_2x1"), ("crn_3x1", "crn_2x1"), ("crn_halving", "crn_2x1"),
                 ("crn_halving", "crn_3x1")):
        if a in per and b in per:
            common = [i for i in per[a] if i in per[b]]
            res["paired"][f"{a}-{b}"] = stat([per[a][i] - per[b][i] for i in common])
    return res


# ---------------------------------------------------------------- E3：依前兩名差距分層的選擇
def e3_gap(states, ar16):
    methods = {}  # name -> {id: [choices]}

    def add(name, i, c):
        methods.setdefault(name, {}).setdefault(i, []).append(int(c))

    for i, s in states.items():
        p = s["pool"]
        for k in ("off0", "off1"):
            if f"members_{k}" in p:
                m = p[f"members_{k}"]
                add("official_488", i, official_scores(m).argmax())
                add("shifted_2x1_128", i, m[:, :2, :1].mean((1, 2)).argmax())
        m = p["members_crn0"]
        add("crn_2x1_128 (crn0 pool)", i, m[:, :2, :1].mean((1, 2)).argmax())
        add("crn_full_488 (crn0 pool, ceiling)", i, m.mean((1, 2)).argmax())
    # 依（方法、狀態、重複）排序：輸出順序不受 AR16 存成一個或多個資料夾影響
    for (i, v, _), r in sorted(ar16.items(), key=lambda kv: tuple(map(str, (kv[0][1], kv[0][0], kv[0][2])))):
        if i in states:
            add(f"ar16 {v}", i, r["winner"])

    ids = sorted(states)
    V = {i: states[i]["eval"][:N].mean((1, 2)) for i in ids}
    gap = {i: float(np.sort(V[i])[-1] - np.sort(V[i])[-2]) for i in ids}
    spread = {i: float(V[i].max() - V[i].mean()) for i in ids}
    t1, t2 = np.percentile(list(gap.values()), [100 / 3, 200 / 3])
    stratum = {i: "close" if gap[i] <= t1 else ("mid" if gap[i] <= t2 else "far") for i in ids}
    res = dict(
        reference="共同評價 crn8（15 成員、全新 CRN 噪聲）在官方 serial 候選 S 上的平均",
        n_states=len(ids),
        gap_terciles_e4=[float(t1 * 1e4), float(t2 * 1e4)],
        median_gap_e4={k: float(np.median([gap[i] for i in ids if stratum[i] == k]) * 1e4)
                       for k in ("close", "mid", "far")},
        median_gap_over_headroom={k: float(np.median([gap[i] / spread[i] for i in ids if stratum[i] == k]))
                                  for k in ("close", "mid", "far")},
        methods={})
    for name, ch in methods.items():
        out = {}
        for k in ("all", "close", "mid", "far"):
            sel = [i for i in ids if i in ch and (k == "all" or stratum[i] == k)]
            if not sel:
                continue
            argmax = {i: int(V[i].argmax()) for i in sel}
            dis = [np.mean([c != argmax[i] for c in ch[i]]) for i in sel]
            cap = [np.mean([captured(V[i], c) for c in ch[i]]) for i in sel]
            reg = [np.mean([(V[i].max() - V[i][c]) * 1e4 for c in ch[i]]) for i in sel]
            out[k] = dict(n_states=len(sel), disagree=float(np.mean(dis)), disagree_ci=boot(dis),
                          captured=float(np.mean(cap)), regret_e4=float(np.mean(reg)))
        res["methods"][name] = out
    return res


# ---------------------------------------------------------------- E4：短 schedule 的分數位移
def e4_shift(states):
    def cen(x):
        return x - x.mean()

    raw = []
    for s in states.values():
        raw.append((s["pool"]["members_crn0"].astype(np.float64), s["eval"][:N]))
    # 原始值在狀態間的尺度差很多（少數狀態有一個明顯勝出的候選，候選間差距大兩個數量級），合併時會被它們主導；
    # normalized 版把每個狀態除以該狀態完整格候選平均（兩組平均）的候選間標準差，讓每個狀態權重相同。
    scale = [float(np.std(0.5 * (a.mean((1, 2)) + b.mean((1, 2))))) for a, b in raw]
    var_raw = np.array([np.mean(cen(a.mean((1, 2))) * cen(b.mean((1, 2)))) for a, b in raw])
    top = np.sort(var_raw)[::-1]
    res = dict(
        note="兩組獨立 CRN 組（crn0 池、crn8 評價）在官方候選 S 上；位移 = 短 schedule 期望 − 完整 15 成員格期望，"
             "候選間置中。systematic = 兩組交叉共變異數（雜訊獨立，所以只剩系統部分）。"
             "cov_with_mu_over_var_mu > 0 表示短 schedule 拉開候選差距，< 0 表示壓縮（壓縮不改排序，除非 ≤ −1）。"
             "raw 用原始值合併（被候選差距最大的少數狀態主導），normalized 每個狀態先除以自己的候選間標準差。",
        n_states=len(raw),
        raw_top3_states_share_of_between_var=float(top[:3].sum() / top.sum()),
        median_state_between_sd_e4=float(np.median(scale) * 1e4),
        raw=_e4_block(raw, 1e4, "_e4"),
        normalized=_e4_block([(a / sc, b / sc) for (a, b), sc in zip(raw, scale)], 1.0, "_in_state_sd"),
    )
    return res


def _e4_block(sets, unit, sfx):  # unit／sfx：raw 用 1e4、"_e4"；normalized 用 1、"_in_state_sd"
    def cen(x):
        return x - x.mean()

    def xcov(a, b):  # 候選間的交叉共變異數（a、b 各自置中），對狀態平均
        return float(np.mean([np.mean(cen(x) * cen(y)) for x, y in zip(a, b)]))

    full = [(a.mean((1, 2)), b.mean((1, 2))) for a, b in sets]
    short = [(a[:, :2, :1].mean((1, 2)), b[:, :2, :1].mean((1, 2))) for a, b in sets]
    var_mu = xcov([f[0] for f in full], [f[1] for f in full])  # 完整 schedule 的候選間真實變異（交叉估計）

    def shift_block(pairs):
        a = [p[0] for p in pairs]
        b = [p[1] for p in pairs]
        sys_var = xcov(a, b)
        noise_var = float(np.mean([np.mean((cen(x) - cen(y)) ** 2) / 2 for x, y in zip(a, b)]))
        cov_mu = 0.5 * (xcov(a, [f[1] for f in full]) + xcov(b, [f[0] for f in full]))
        return {f"systematic_sd{sfx}": float(np.sqrt(max(sys_var, 0)) * unit),
                "systematic_var_signed": sys_var * unit ** 2,
                f"noise_sd_single_set{sfx}": float(np.sqrt(noise_var) * unit),
                "systematic_sd_over_between_candidate_sd": float(np.sqrt(max(sys_var, 0) / var_mu)),
                "cov_with_mu_over_var_mu": float(cov_mu / var_mu)}

    d_2x1 = [(s0 - f0, s1 - f1) for (s0, s1), (f0, f1) in zip(short, full)]
    d_val = [(a[:, :, 0].mean(1) - a[:, :, 4].mean(1), b[:, :, 0].mean(1) - b[:, :, 4].mean(1)) for a, b in sets]
    d_fut = [(a[:, 0, :].mean(1) - a[:, 2, :].mean(1), b[:, 0, :].mean(1) - b[:, 2, :].mean(1)) for a, b in sets]
    # 同一組噪聲下，2×1 截短 vs 完整格：選擇的參考 captured（參考用另一組，交叉兩個方向平均）
    cap_short, cap_full, same = [], [], []
    for (a, b), (fa, fb), (sa, sb) in zip(sets, full, short):
        cap_short.append(0.5 * (captured(fb, int(sa.argmax())) + captured(fa, int(sb.argmax()))))
        cap_full.append(0.5 * (captured(fb, int(fa.argmax())) + captured(fa, int(fb.argmax()))))
        # int()：兩個 np.bool_ 相加是邏輯 OR，不是計數
        same.append(0.5 * (int(sa.argmax() == fa.argmax()) + int(sb.argmax() == fb.argmax())))
    return dict(
        **{f"between_candidate_sd_full{sfx}": float(np.sqrt(var_mu) * unit)},
        shift_2x1_vs_full=shift_block(d_2x1),
        shift_value_1step_vs_5step=shift_block(d_val),
        shift_future_1step_vs_5step=shift_block(d_fut),
        same_noise_short_vs_full=dict(
            captured_2x1=stat(cap_short), captured_full=stat(cap_full),
            full_minus_2x1=stat(np.array(cap_full) - np.array(cap_short)),
            same_argmax=float(np.mean(same))),
    )


# ---------------------------------------------------------------- 與團隊 3090 紀錄比對
def check_team(src, states):
    team = {}
    p = OUT / "ar5" / "scale" / "pipeline.jsonl"
    for line in open(p):
        r = json.loads(line)
        team[r["id"]] = r
    mine = {}
    for line in open(src / "pipeline.jsonl"):
        r = json.loads(line)
        mine[r["id"]] = r
    keys_stats = ("S_mean", "S_max", "A_mean", "A_max")
    keys_sel = ("serial_crn2x1", "final8")
    n = same_stats = same_sel = same_vsel = 0
    for i in mine:
        if i not in team or i not in states:
            continue
        n += 1
        same_stats += all(mine[i]["V_stats"][k] == team[i]["V_stats"][k] for k in keys_stats)
        same_sel += all(mine[i]["sel"][k] == team[i]["sel"][k] for k in keys_sel)
        same_vsel += all(mine[i]["V_sel"][k] == team[i]["V_sel"][k] for k in keys_sel)
    return dict(n_states=n, eval_stats_bitwise=same_stats, crn_selections_equal=same_sel,
                crn_selected_values_bitwise=same_vsel,
                note="與團隊 3090 的 AR10（outputs/ar5/scale/pipeline.jsonl）比：共同評價的 S／A 平均與最大值、"
                     "CRN 2×1（serial 候選、crn0）與最終 pipeline 的選擇與其評價值。官方選擇不比（團隊紀錄用算術平均）。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="l3090rb")
    ap.add_argument("--until", type=int, help="只用狀態 id ≤ 此值（佇列還在跑時的進度快照）")
    ap.add_argument("--out-name", default="summary.json", help="快照另存檔名，避免蓋掉最終 summary.json")
    a = ap.parse_args()
    src, states = load_states(a.tag, a.until)
    ar16 = load_ar16(a.tag, a.until)
    res = dict(tag=a.tag, until=a.until, n_states_ar10=len(states),
               check_team_3090=check_team(src, states),
               e1_split_control=e1_split(a.tag, states),
               e2_matched_budget=e2_matched(ar16),
               e3_by_top2_gap=e3_gap(states, ar16),
               e4_schedule_shift=e4_shift(states))
    out = OUT / "rb1" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / a.out_name).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
