"""論文數字：從實驗輸出（JSON）產生 paper/numbers.tex 的 LaTeX 巨集，避免手抄錯誤。

    python experiments/paper_numbers.py            # 重新產生 paper/numbers.tex
    python experiments/paper_numbers.py --check    # 只比對，不寫檔；和 repo 裡的 numbers.tex 不同時 exit 1
    python experiments/paper_numbers.py --check --strict   # 另外要求每個巨集的輸入都在（缺輸入時 exit 2）

來源：
  outputs/ar5/pool/allocation.json、outputs/ar5/heldout/allocation.json    dev／held-out（AR5）
  outputs/ar5/scale/allocation_scale.json                               確認集 100 個狀態（AR10 成員池）
  outputs/ar5/scale/allocation_pool_heldout_scale.json                  合併 140 個狀態
  outputs/ar5/scale/ar10_summary.json                                   最終 pipeline 端到端（AR10）
  outputs/ar12/main/summary.json                                        RoboCasa（AR12）
  outputs/ar13/main/summary.json                                        future 共用消融、跨 process 重現（AR13）
  outputs/ar14/main/perf.json、summary.json                             效能特性、批次形狀翻轉（AR14）
  outputs/ar16/main/summary.json                                        同預算取樣與 MARS 基準（AR16）
  outputs/ar5/{scale,r5090_scale,rh100b_scale}/pipeline.jsonl           三張 GPU 的 argmax 一致率、regret 比
  outputs/rx1/r5090/summary.json                                        per-state seed（X1）
  outputs/rx4/r5090/summary.json                                        i.i.d. reference（X4）
  outputs/rx3/main_x3/summary.json、outputs/ar0/main_x3_unmod/summary.json   Figure 5 同一批狀態（X3）
  outputs/rb1/l3090rb/summary.json                                     同預算表、共用與批次形狀分開（RB1，第二張 3090）
缺的來源不會中斷：論文（paper/*/main.tex）用到、而上一版 numbers.tex 已有數值的巨集，沿用舊值並在 stderr 列出缺的
輸入檔（本版已移除無原始記錄的 5090 CUPTI 數字）；其餘缺的巨集輸出紅色 TODO。
"""

import argparse
import difflib
import glob
import json
import os
import re
import sys

import rx1_aloha_aggregate as rx1
import numpy as np

from ar5_allocation import boot_ci, paired_ci

OUT = "paper/numbers.tex"
HEADER = "% 由 experiments/paper_numbers.py 自動產生，請勿手改。"
OFF, CRN2 = "official (8 cand, 15 members)", "crn J=(0, 1) I=(0,)"
lines = []
MISSING = []  # 找不到的輸入檔（依第一次讀取的順序）
WARNINGS = []
# 缺輸入時可以沿用上一版數值的巨集：只由「已知可能不在 git 裡」的輸入登記（本版只用 H100 的 CUPTI trace）。
# 其他巨集沒產生出來就是產生器的問題，不沿用，讓 --check 失敗。
CARRY_OK = set()
CUPTI_SUFFIXES = ("BusyLo", "BusyOne", "GemmFrac", "KGemmOne", "KGemmEight", "KGemmSixteen", "KGemmShare",
                  "KernelsShare", "GapOne", "BusyEight", "GemmFracEight", "NormFracEight")


def m(name, val):
    lines.append(f"\\newcommand{{\\{name}}}{{\\ensuremath{{{val}}}}}")


def todo(name):
    lines.append(f"\\newcommand{{\\{name}}}{{\\textcolor{{red}}{{[{name}]}}}}")


def load(p):
    if os.path.exists(p):
        return json.load(open(p))
    if p not in MISSING:
        MISSING.append(p)
    return None


def f(x, d=2, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "-")


def ci(lo, hi, d=2, sign=False):
    return f"[{f(lo, d, sign)}, {f(hi, d, sign)}]"


def pct(x):
    return f(100 * x, 0) + r"\%"


def sci(x):
    """1 位有效數字的科學記號，例如 9\times10^{-6}。"""
    mant, ex = f"{x:.0e}".split("e")
    return f"{mant}\\times10^{{{int(ex)}}}"


def sign_test(a, b):
    """雙尾 exact sign test（平手不計）。"""
    from math import comb
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


# t 分布 97.5% 分位數（df 1–30），用於 seed 層級的 CI
T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


def pci(lo, hi):
    return f"[{f(100 * lo, 0)}, {f(100 * hi, 0)}]" + r"\%"


def alloc(prefix, A):
    names = ["OffCap", "OffCapCI", "CrnCap", "CrnCapCI", "Delta", "DeltaCI", "OffAgree", "CrnAgree", "CommonMode",
             "NoiseRatio", "N"]
    if A is None:
        for n in names:
            todo(prefix + n)
        return
    P = A["policies"]
    o, c = P[OFF], P[CRN2]
    m(prefix + "OffCap", f(state_mean(o)))
    m(prefix + "OffCapCI", ci(*o["captured_ci95"]))
    m(prefix + "CrnCap", f(state_mean(c)))
    m(prefix + "CrnCapCI", ci(*c["captured_ci95"]))
    d = c["delta_vs_official"]
    m(prefix + "Delta", f(d["mean"] if isinstance(d, dict) else d[0], sign=True))
    dci = d["ci95"] if isinstance(d, dict) else d[1:]
    m(prefix + "DeltaCI", ci(*dci, sign=True))
    m(prefix + "OffAgree", f(o["self_agree"]))
    m(prefix + "CrnAgree", f(c["self_agree"]))
    m(prefix + "CommonMode", f(A["noise"]["common_mode_fraction_single_member"]))
    m(prefix + "NoiseRatio", f(A["noise"]["off"]["rel_noise_var"] / A["noise"]["crn"]["rel_noise_var"], 0))
    m(prefix + "N", str(o["n"]))


RUNS = (("Dev", "outputs/ar5/pool/allocation.json"), ("Held", "outputs/ar5/heldout/allocation.json"),
        ("Conf", "outputs/ar5/scale/allocation_scale.json"), ("All", "outputs/ar5/scale/allocation_pool_heldout_scale.json"))
RUNS_PATH = dict(RUNS)
RAW15 = "static J=(0, 1, 2) I=(0, 1, 2, 3, 4)"  # 官方 seed 的 15 成員以算術平均選
TAB2 = (("Official (shifted, $3\\times5$)", OFF),
        ("Shifted, $3\\times5$, mean", RAW15),
        ("Shifted, 1 member", "static J=(0,) I=(0,)"),
        ("Shifted, $2\\times1$", "static J=(0, 1) I=(0,)"),
        ("Shifted, racing", "race cheap_first z=1.0"),
        ("Shifted, halving", "SH cheap_first keep=[4, 2, 1, 1]"),
        ("Shifted, screen $\\to$ top 2", "screen 1+1 → full, K=2"),
        ("CRN, $3\\times5$", "crn J=(0, 1, 2) I=(0, 1, 2, 3, 4)"),
        ("CRN, 1 member", "crn J=(0,) I=(0,)"),
        ("CRN, racing", "crn race cheap_first z=2.0"),
        ("CRN, 6 candidates, $2\\times1$", "crn N=6 J=(0, 1) I=(0,)"),
        ("CRN, $3\\times1$, one-step", "s1crn J=(0, 1, 2) I=(0,)"),
        ("\\textbf{\\sys, CRN $2\\times1$}", CRN2))


ALL_START = {"Dev": 0, "Held": 20, "Conf": 40}  # 140 狀態合併檔（All）裡各組的列：dev、held-out、確認集


def state_mean(p, key="captured"):
    """每個狀態等權的平均，與 captured_ci95、paired_ci 同一種權重（合併檔的 p["captured"] 是對決策平均，
    dev 狀態的決策數是確認集的兩倍，所以 140 狀態的值會偏向 dev）。"""
    return float(np.mean([x[key] for x in p["per_obs"]]))


_ALLOC = {}


def allocations():
    """讀四個 allocation JSON。commit f0a909d（官方改用 majority_mean）之前產生的 dev、held-out、確認集 JSON，
    「official」其實是 15 成員的算術平均（逐狀態與 RAW15 相同）；之後重產的 140 狀態合併檔才是 majority_mean。
    在重新跑 ar5_allocation.py（會寫入 official_aggregation）之前，若某組在合併檔裡有 majority_mean 改變的
    決策，就改用合併檔該組各狀態的官方值（同一批成員池、同一程式；合併檔的參考權重不同，先檢查 CRN 2×1 的
    逐狀態值相差 < 1e-4），重算官方的 captured、CI、每個配置對官方的配對差與官方的自我一致率。"""
    if _ALLOC:
        return _ALLOC
    A = {k: load(v) for k, v in RUNS}
    _ALLOC.update(A)
    whole = A["All"]
    if any(v is None for v in A.values()) or whole.get("official_aggregation") not in (None, "majority_mean"):
        return _ALLOC
    for k, start in ALL_START.items():
        a = A[k]
        if a.get("official_aggregation") == "majority_mean":
            continue
        n = len(a["policies"][OFF]["per_obs"])
        mm = whole["policies"][OFF]["per_obs"][start:start + n]
        raw = whole["policies"][RAW15]["per_obs"][start:start + n]
        flips = [i for i, (x, y) in enumerate(zip(mm, raw)) if abs(x["captured"] - y["captured"]) > 1e-9]
        if not flips:
            continue  # 這一組沒有 majority_mean 與算術平均選擇不同的決策，原值就是官方規則的值
        same = [abs(x["captured"] - y["captured"]) for x, y in
                zip(a["policies"][CRN2]["per_obs"], whole["policies"][CRN2]["per_obs"][start:start + n])]
        assert max(same) < 1e-4, f"{k}：合併檔與分組檔的逐狀態值對不上（{max(same):.1e}），不能替換官方值"
        off = a["policies"][OFF]
        off["per_obs"] = [dict(x) for x in mm]
        for key in ("captured", "captured_off", "cost"):
            off[key] = state_mean(off, key)
        off["self_agree"] = float(np.nanmean([x["self_agree"] for x in off["per_obs"]]))
        for key in ("gain", "regret", "nregret", "pcs"):  # 只有對決策平均的值，逐狀態資料裡沒有，不能重算
            off.pop(key, None)
        off["captured_ci95"] = list(boot_ci([x["captured"] for x in off["per_obs"]]))
        for v in a["policies"].values():
            v["delta_vs_official"] = list(paired_ci(v, off))
        # 官方 15 成員的自我一致率（表 1）：確認集只有 off0、off1 兩組，等於 AR10 用 majority_mean 重播的同一個量
        if k == "Conf" and a["noise"]["off"]["n_sets"] == 2:
            recs = list({r["id"]: r for r in map(json.loads, open("outputs/ar5/scale/pipeline.jsonl"))}.values())
            raw_agree = float(np.mean([r["sel"]["official_off0"] == r["sel"]["official_off1"] for r in recs]))
            a10 = load("outputs/ar5/scale/ar10_summary.json")
            if abs(raw_agree - a["noise"]["off"]["self_agree"]) < 1e-9 and a10 is not None:
                a["noise"]["off"]["self_agree"] = a10["official_self_agree"]
            else:
                WARNINGS.append("表 1 確認集的官方自我一致率無法換成 majority_mean：pipeline.jsonl 的算術平均一致率 "
                                f"{raw_agree:.3f} 與 allocation_scale.json 的 {a['noise']['off']['self_agree']:.3f} 不同")
        WARNINGS.append(f"{RUNS_PATH[k]} 早於 majority_mean 修正：官方 planner 改用 {RUNS_PATH['All']} 第 "
                        f"{start}–{start + n - 1} 列（{len(flips)} 個狀態不同）。"
                        f"See ARTIFACT.md for the original and corrected aggregates.")
    # 140 狀態合併檔的官方自我一致率＝三組逐狀態值的平均（分組值已是 majority_mean）
    if "n_sets" in whole["noise"].get("off", {}):
        whole["noise"]["off"]["self_agree"] = float(sum(
            len(A[k]["policies"][OFF]["per_obs"]) * A[k]["noise"]["off"]["self_agree"] for k in ALL_START)
            / len(whole["policies"][OFF]["per_obs"]))
    return _ALLOC


def tables():
    """表 1（雜訊結構，ALOHA 三組）與表 2（配置的捕獲率，四組）的列。"""
    A = allocations()
    if any(v is None for v in A.values()):
        todo("TabNoiseRows")
        todo("TabAllocRows")
        return
    names = {"Dev": "ALOHA development", "Held": "ALOHA held-out", "Conf": "ALOHA confirmation"}
    nstate = {"Dev": 20, "Held": 20, "Conf": 100}
    rows = []
    for k in ("Dev", "Held", "Conf"):
        n = A[k]["noise"]
        rows.append(f"{names[k]} & {nstate[k]} & {n['common_mode_fraction_single_member']:.2f} & "
                    f"{n['off']['rel_noise_var'] / n['crn']['rel_noise_var']:.0f} & {n['off']['self_agree']:.2f} & "
                    f"{n['crn']['self_agree']:.2f} \\\\")
        m(f"{k}CrnAgreeFull", f(n["crn"]["self_agree"]))
    lines.append("\\newcommand{\\TabNoiseRows}{" + " ".join(rows) + "}")
    rows = []
    for lab, key in TAB2:
        costs = [state_mean(A[k]["policies"][key], "cost") for k, _ in RUNS if key in A[k]["policies"]]
        lo, hi = round(min(costs)), round(max(costs))
        cost = f"{lo}" if lo == hi else f"{lo}--{hi}"
        bold = lab.startswith("\\textbf")
        cells = []
        for k, _ in RUNS:
            P = A[k]["policies"]
            v = f"{state_mean(P[key]):.2f}" if key in P else "--"
            cells.append(f"\\textbf{{{v}}}" if bold else v)
        c = f"\\textbf{{{cost}}}" if bold else cost
        rows.append(f"{lab} & {c} & " + " & ".join(cells) + " \\\\")
    d = []
    for k, _ in RUNS:
        dd = A[k]["policies"]["crn J=(0, 1) I=(0,)"]["delta_vs_official"]
        d.append(f"{{\\footnotesize${dd[0]:+.2f}$}}")  # PPoPP：表中字體 ≥ 8 pt
    rows.append("\\quad $\\Delta$ vs.\\ official & & " + " & ".join(d) + " \\\\")
    lines.append("\\newcommand{\\TabAllocRows}{" + " ".join(rows) + "}")
    # 主要差異（含 CI），dev／held-out 也從 JSON 取
    for k, _ in RUNS:
        dd = A[k]["policies"]["crn J=(0, 1) I=(0,)"]["delta_vs_official"]
        m(f"{k}DeltaTwo", f(dd[0], sign=True))
        m(f"{k}DeltaTwoCI", ci(dd[1], dd[2], sign=True))
        m(f"{k}OffCapTwo", f(state_mean(A[k]["policies"][OFF])))
        m(f"{k}CrnCapTwo", f(state_mean(A[k]["policies"][CRN2])))
    # 逐狀態：CRN 2×1 在幾個狀態上比官方好（140 個狀態，各自的官方規則已由 allocations() 統一）
    o = [x["captured"] for x in A["All"]["policies"][OFF]["per_obs"]]
    c = [x["captured"] for x in A["All"]["policies"][CRN2]["per_obs"]]
    m("AllCrnBetter", str(sum(y > x + 1e-12 for x, y in zip(o, c))))
    m("AllStates", str(len(o)))
    m("AllCommonModePct", f(100 * A["All"]["noise"]["common_mode_fraction_single_member"], 0) + "\\%")
    m("AllOffAgreePct", f(100 * A["All"]["noise"]["off"]["self_agree"], 0) + "\\%")
    confirm = A["Conf"]["policies"]
    shifted = confirm["static J=(0, 1) I=(0,)"]
    three = confirm["s1crn J=(0, 1, 2) I=(0,)"]
    d, lo, hi = paired_ci(confirm[CRN2], shifted)
    m("ReplayShiftShort", f(state_mean(shifted)))
    m("ReplayThree", f(state_mean(three)))
    m("ReplayCoupling", f(d, sign=True))
    m("ReplayCouplingCI", ci(lo, hi, sign=True))


def review_baselines():
    result = load("outputs/ar16/main/summary.json")
    names = {
        "official": "Official (batched)",
        "mars_residual": "MARS residual reuse",
        "one_step": "Direct one-step",
        "lockstep": "\\sys",
        "independent_2x1": "Independent $2\\times1$",
        "crn_2x1": "CRN $2\\times1$",
        "crn_3x1": "CRN $3\\times1$, one-step",
        "crn_halving": "CRN sequential halving",
    }
    differences = {
        "ReviewCoupling": "crn_2x1-independent_2x1",
        "ReviewAllocation": "crn_3x1-crn_2x1",
        "ReviewHalving": "crn_halving-crn_3x1",
        "ReviewMars": "mars_residual-one_step",
    }
    if result is None:
        lines.append(r"\newcommand{\TabReviewRows}{\multicolumn{6}{c}{\textcolor{red}{[AR16 results]}} \\}")
        todo("ReviewN")
        for name in differences:
            todo(name)
            todo(name + "CI")
        return
    m("ReviewN", str(result["n_states"]))
    rows = []
    for key, label in names.items():
        v = result["variants"][key]
        rows.append(f"{label} & {v['full_block_forwards']} & {f(v['captured'], 3)} & "
                    f"{f(v['p50_s'], 1)} & {f(v['p95_s'], 1)} & {f(v['peak_gib'], 1)} \\\\")
    lines.append("\\newcommand{\\TabReviewRows}{" + " ".join(rows) + "}")
    for name, key in differences.items():
        d = result["paired"][key]
        m(name, f(d["mean"], 3, sign=True))
        m(name + "CI", ci(*d["ci95"], 4, sign=True))


# 跨硬體重測（reviewer E0–E8）：同一套程式與軟體堆疊在其他 GPU 上的 run 名稱與巨集前綴。
# 3090（run main）的巨集沿用原本沒有前綴的名稱；Bw＝RTX 5090（Blackwell），Hp＝H100（Hopper）。
# 每張 GPU 兩個 run：效能量測（AR8、AR14 perf、AR15、AR0、X2 scaling、AR11）與品質、決定性、CUPTI
# （AR10、AR13、AR14 summary、X4）。H100 的後者是 2026-11 補做的 rh100b。
GPUS = (("r5090", "r5090", "Bw"), ("rh100", "rh100b", "Hp"))


def action_gains(run):
    """AR8：action 階段 serial → 一批 8 列（batched）→ 條件共用（condshare）的加速。"""
    a = load(f"outputs/ar8/{run}/summary.json")
    if not a:
        return None
    s, b, c = (a[f"{k}+crn_J01_I0"]["t_action_s"] for k in ("serial", "batched", "condshare"))
    return s / b, b / c


def other_gpu(run, qrun, P, p3, f3):
    """一張 GPU 的巨集（前綴 P）；run 是效能量測的 run，qrun 是品質、決定性與 CUPTI 的 run。
    缺的輸出就不產生對應巨集。"""
    p = load(f"outputs/ar14/{run}/perf.json")
    if p:
        pl, pk = p["planning"], p["gemm_bf16_tflops"]
        m(f"{P}GemmPeak", f(pk, 0))
        for b, nm in (("1", "One"), ("8", "Eight"), ("16", "Sixteen")):
            m(f"{P}Tput{nm}", f(pl[b]["value_tflops"], 0))
            m(f"{P}Util{nm}", f(100 * pl[b]["value_tflops"] / pk, 0) + r"\%")
            m(f"{P}Ms{nm}", f(1e3 * pl[b]["value_s_per_row"], 0))
        m(f"{P}BatchGain", f(pl["1"]["value_s_per_row"] / pl["16"]["value_s_per_row"], 2))
        st = p["stages"]
        m(f"{P}ActTimeCut", f(100 * (1 - st["action_condshare_s"] / st["action_serial_s"]), 0) + r"\%")
        m(f"{P}ActUtil", f(100 * st["action_serial_flops"] / st["action_serial_s"] / 1e12 / pk, 0) + r"\%")
        m(f"{P}FutTimeCut", f(100 * (1 - st["future_b8_share_s"] / st["future_b8_noshare_s"]), 0) + r"\%")
        if p3:
            m(f"{P}GemmRatio", f(pk / p3["gemm_bf16_tflops"], 1))
    else:
        for n in ("GemmPeak", "UtilOne", "UtilSixteen", "BatchGain"):
            todo(P + n)
    g = action_gains(run)
    if g:
        m(f"{P}ActBatchGain", f(g[0], 2))
        m(f"{P}ActShareGain", f(g[1], 2))
    f5 = load(f"outputs/ar15/{run}/summary.json")
    if f5:
        m(f"{P}FactShareOnly", f(f5["official_shared"]["speedup"], 2))
        m(f"{P}FactCrnOnly", f(f5["crn_serial"]["speedup"], 2))
        m(f"{P}FactBoth", f(f5["crn_shared"]["speedup"], 2))
        m(f"{P}FactShareAfterCrn", f(f5["crn_serial"]["t_total"] / f5["crn_shared"]["t_total"], 2))
        m(f"{P}FactTotal", f(f5["crn_shared"]["t_total"], 2))
        m(f"{P}FactActShare", f(100 * f5["crn_serial"]["t_action"] / f5["crn_serial"]["t_total"], 0) + r"\%")
        if f3:
            m(f"{P}HwGainLock", f(f3["crn_shared"]["t_total"] / f5["crn_shared"]["t_total"], 2))
            m(f"{P}HwGainOff", f(f3["official_serial"]["t_total"] / f5["official_serial"]["t_total"], 2))
    a0 = load(f"outputs/ar0/{run}_base20/summary.json")
    if a0:
        m(f"{P}TUnmod", f(a0["wall_s"]["mean"], 1))
    x2 = load(f"outputs/x2/{run}/summary.json")
    if x2 and "scaling" in x2:
        sc = x2["scaling"]
        ns = [n for n in (4, 8, 16, 32) if f"lockstep_{n}" in sc and f"official_{n}" in sc]
        for n, nm in zip(ns, ("Four", "Eight", "Sixteen", "ThirtyTwo")):
            m(f"{P}ScaleT{nm}", f(sc[f"lockstep_{n}"]["total_mean"], 1))
        sp = [sc[f"official_{n}"]["total_mean"] / sc[f"lockstep_{n}"]["total_mean"] for n in ns]
        m(f"{P}ScaleSpeedLo", f(min(sp), 1))
        m(f"{P}ScaleSpeedHi", f(max(sp), 1))
        # run 的第一個決策（lockstep、N=4、狀態 040）含預熱：H100 上 3.4 s，其餘 9 個的中位數 1.6 s。
        # 附錄 A 另報第一個決策的時間，與不受它影響的中位數 N=4 加速
        if 4 in ns:
            m(f"{P}ScaleSpeedFourMed", f(sc["official_4"]["total_median"] / sc["lockstep_4"]["total_median"], 1))
            m(f"{P}ScaleTFourMed", f(sc["lockstep_4"]["total_median"], 1))
            m(f"{P}ScaleTEightMed", f(sc["lockstep_8"]["total_median"], 1))
        jl = f"outputs/x2/{run}/scaling.jsonl"
        if os.path.exists(jl):
            r0 = json.loads(open(jl).readline())
            if r0["pipeline"] == "lockstep" and r0["N"] == 4:
                m(f"{P}ScaleFirstT", f(r0["t_action"] + r0["t_future"] + r0["t_value"], 1))
        # 附錄寫「N>=8 時加速幾乎是常數，約 \ScaleSpeedHi」：N>=8 的加速彼此相差不超過 0.1，最大值也在 N>=8
        full = [x for n, x in zip(ns, sp) if n >= 8]
        if full and (max(full) - min(full) > 0.1 or max(full) < max(sp)):
            WARNINGS.append(f"{run}: N>=8 的加速不是近乎常數（{[round(x, 2) for x in sp]}），附錄 A 的「nearly constant」要改寫")
        m(f"{P}ScaleMem", f(max(sc[f"lockstep_{n}"]["peak_alloc_gb"] for n in ns), 1))
        # 附錄的 scaling 圖：最大 N 的吞吐（候選／秒）與兩種 planner 的峰值顯存範圍（GiB）
        nmax = max(ns)
        m(f"{P}ScaleThruLock", f(nmax / sc[f"lockstep_{nmax}"]["total_mean"], 1))
        m(f"{P}ScaleThruOff", f(nmax / sc[f"official_{nmax}"]["total_mean"], 2))
        m(f"{P}ScaleMemLo", f(min(sc[f"lockstep_{n}"]["peak_alloc_gb"] for n in ns), 1))
        m(f"{P}ScaleMemOffHi", f(max(sc[f"official_{n}"]["peak_alloc_gb"] for n in ns), 1))
    c11 = load(f"outputs/ar11/{run}/summary.json")
    if c11:
        m(f"{P}CudnnDistinct", str(max(v["n_distinct"] for v in c11["official"]["per_obs"].values())))
        m(f"{P}CudnnFixedDistinct", str(max(v["n_distinct"] for v in c11["fixed"]["per_obs"].values())))
    s = load(f"outputs/ar5/{qrun}_scale/ar10_summary.json")
    if s:
        t = s["time_s"]
        R = list({r["id"]: r for r in map(json.loads, open(f"outputs/ar5/{qrun}_scale/pipeline.jsonl"))}.values())
        m(f"{P}GpuHoursConf", f(sum(r["t"]["state_total"] for r in R) / 3600, 0))  # 附錄 C
        m(f"{P}TOfficial", f(t["official"], 1))
        m(f"{P}TFinalEight", f(t["final8"], 2))
        m(f"{P}TFinalSixteen", f(t["final16"], 1))
        m(f"{P}SpeedEight", f(t["official"] / t["final8"], 1))
        m(f"{P}NStates", str(s["n_states"]))
    s13 = load(f"outputs/ar13/{qrun}/summary.json")
    if s13:
        ok = min(s13["repro_actions_S"], s13["repro_actions_A"], s13["repro_score_final8"])
        m(f"{P}ReproRate", f(100 * ok, 0) + r"\%")
        b = s13["share_minus_noshare"]["both"]
        m(f"{P}ShareEffect", f(b["mean"], 3, sign=True))
        m(f"{P}ShareEffectCI", ci(*b["ci"], 3, sign=True))
        ss = [1 - v for v in s13["same_selection_share_vs_noshare"].values()]
        m(f"{P}ShareChangeLo", f(100 * min(ss), 0))
        m(f"{P}ShareChangeHi", f(100 * max(ss), 0) + r"\%")
        e = s13["endtoend_2sets"]
        m(f"{P}EteOff", f(e["official"]["mean"]))
        m(f"{P}EteLock", f(e["lockstep8"]["mean"]))
        m(f"{P}EteDiff", f(e["diff"]["mean"], sign=True))
        m(f"{P}EteDiffCI", ci(*e["diff"]["ci"], sign=True))
    s14 = load(f"outputs/ar14/{qrun}/summary.json")
    if s14:
        bc = s14["by_chunk"]
        r = [bc[c]["flip_rate"] for c in ("1", "2", "4", "16")]
        m(f"{P}FlipMinRate", f(100 * min(r), 0))  # 只當範圍下限用
        m(f"{P}FlipMaxRate", f(100 * max(r), 0) + r"\%")
        m(f"{P}ReseedFlip", f(100 * s14["reseed_flip_rate_2x1"], 0) + r"\%")
    # X4（reviewer E7）：CUPTI kernel trace
    if P == "Bw":
        # This release excludes all twelve unsupported 5090 kernel-trace
        # macros. The camera-ready paper uses measured AR14 throughput.
        return
    x4 = load(f"outputs/x4/{qrun}/cupti.json")
    if x4:
        w = x4["workloads"]
        busy = [w[k]["gpu_busy_frac_of_wall"] for k in ("future_b1", "future_b8", "future_b16", "value_b1", "value_b16")]
        m(f"{P}BusyLo", f(100 * min(busy), 0) + r"\%")
        m(f"{P}BusyOne", f(100 * w["future_b1"]["gpu_busy_frac_of_wall"], 0) + r"\%")
        m(f"{P}GemmFrac", f(100 * w["future_b1"]["cat_frac"]["gemm"], 0) + r"\%")
        m(f"{P}KGemmOne", f(w["future_b1"]["gemm_tflops_in_kernels"], 0))
        m(f"{P}KGemmEight", f(w["future_b8"]["gemm_tflops_in_kernels"], 0))
        m(f"{P}KGemmSixteen", f(w["future_b16"]["gemm_tflops_in_kernels"], 0))
        m(f"{P}KGemmShare", f(w["future_b8_share"]["gemm_tflops_in_kernels"], 0))
        m(f"{P}KernelsShare", f(w["future_b8_share"]["n_kernels_per_call"] / w["future_b8"]["n_kernels_per_call"], 1))
        # X2(a)：B=1 的 host 端閒置（相鄰 kernel 間隔中位數，µs）與 B=8 的忙碌比例、kernel 組成
        m(f"{P}GapOne", f(w["future_b1"]["gap_us"]["median"], 0))
        m(f"{P}BusyEight", pct(w["future_b8"]["gpu_busy_frac_of_wall"]))
        cf = w["future_b8"]["cat_frac"]
        m(f"{P}GemmFracEight", pct(cf["gemm"]))
        m(f"{P}NormFracEight", pct(cf.get("norm", 0) + cf.get("elementwise", 0)))
    else:
        CARRY_OK.update(P + s for s in CUPTI_SUFFIXES)


def cross_hardware(p3, f3):
    """3090 的補充巨集、各 GPU 的巨集，以及三張 GPU 並列的 2×2 因子表（AR15，總時間與加速比）。"""
    if p3:
        pl = p3["planning"]
        m("BatchGain", f(pl["1"]["value_s_per_row"] / pl["16"]["value_s_per_row"], 2))
        # §4.4 padding 的代價：一個 8 列 pass 對 2 列 pass 的時間比（3090，value 階段）
        m("PadCost", f(8 * pl["8"]["value_s_per_row"] / (2 * pl["2"]["value_s_per_row"]), 1))
    g = action_gains("main")
    if g:
        m("ActBatchGain", f(g[0], 2))
        m("ActShareGain", f(g[1], 2))
    a8 = load("outputs/ar8/main/summary.json")
    if a8:  # §5.3：action 階段批次化、不共用條件時，10 步與 5 步的時間
        m("ActTimeBatched", f(a8["batched+crn_J01_I0"]["t_action_s"], 1))
        m("ActTimeBatchedFive", f(a8["batched_s5+crn_J01_I0"]["t_action_s"], 1))
    if f3:
        m("FactActShare", f(100 * f3["crn_serial"]["t_action"] / f3["crn_serial"]["t_total"], 0) + r"\%")
    for run, qrun, P in GPUS:
        other_gpu(run, qrun, P, p3, f3)
    fs = [f3] + [load(f"outputs/ar15/{run}/summary.json") for run, _, _ in GPUS]
    if all(fs):
        lab = {"official_serial": ("Official $3\\times5$", "own"),
               "official_shared": ("Official $3\\times5$", "shared"),
               "crn_serial": ("CRN $2\\times1$", "own"),
               "crn_shared": ("\\textbf{\\sys}", "\\textbf{shared}")}
        rows = []
        for k, (e, c) in lab.items():
            cells = " & ".join(f"{x[k]['t_total']:.1f} & {x[k]['speedup']:.2f}" for x in fs)
            rows.append(f"{e} & {c} & {cells} \\\\")
        lines.append("\\newcommand{\\TabFactGpuRows}{" + " ".join(rows) + "}")
        tot = [x["crn_shared"]["speedup"] for x in fs]
        m("FactBothLo", f(min(tot), 1))
        m("FactBothHi", f(max(tot), 1))
        # abstract／結論：Lockstep 對批次化官方 planner 的所有同 GPU 量測（表 3 的 10 個狀態，加上三張 GPU 的 100 狀態
        # 端到端）。H100 的 100 狀態 run（rh100b）比表 3 的 rh100 慢（2.36 vs 2.12 s），所以下限是 5.1
        for run in ("scale", "r5090_scale", "rh100b_scale"):
            s = load(f"outputs/ar5/{run}/ar10_summary.json")
            if s:
                tot.append(s["time_s"]["official"] / s["time_s"]["final8"])
        m("SpeedAllLo", f(min(tot), 1))
        m("SpeedAllHi", f(max(tot), 1))
        # 公平對照：官方 planner 也共用條件 token 時（official_shared）的加速
        vs = [x["official_shared"]["t_total"] / x["crn_shared"]["t_total"] for x in fs]
        m("FactVsSharedLo", f(min(vs), 1))
        m("FactVsSharedHi", f(max(vs), 1))
    else:
        todo("TabFactGpuRows")


# ---------------------------------------------------------------- 補做實驗（2026-11）
# 三張 GPU 的確認集（100 個狀態、共用 seed），前綴同 GPUS（3090 沒有前綴）
SCALE_RUNS = (("scale", ""), ("r5090_scale", "Bw"), ("rh100b_scale", "Hp"))
FLIP_B = ("1", "2", "4", "16")


def agreement():
    """argmax 一致率與 regret 比（共同評價 V，定義同 rx1_aloha_aggregate），每張 GPU 一組，並給三張 GPU 的範圍。
    一致率：選中的候選就是 V 最大的候選；regret 比：CRN 2×1 的 regret 總和 ÷ 官方 off0 的 regret 總和。"""
    got = []
    for run, P in SCALE_RUNS:
        if not os.path.exists(f"outputs/ar5/{run}/pipeline.jsonl"):
            MISSING.append(f"outputs/ar5/{run}/pipeline.jsonl")
            continue
        d = rx1.load(run)
        if run == "scale" and not os.path.exists("outputs/ar5/scale/official_majority.json"):
            # Independent RTX 3090 rerun with the majority_mean sidecar. Only
            # use it after checking the recorded state and choice invariants.
            from replay import verify_3090
            verify_3090()
            d = rx1.load("l3090rb_scale")
        ids = sorted(d)
        s = rx1.summarize([{i: rx1.metrics(d[i]) for i in ids}], ids, seed=0)
        got.append(s)
        # 官方候選要和 ar10_summary.json（majority_mean 重播）同一套選擇；較早的紀錄以算術平均選，
        # 需要 ar10_analysis.py 存下的 official_majority.json（見 rx1.load）
        a10 = load(f"outputs/ar5/{run}/ar10_summary.json")
        if a10:
            want = a10["captured_per_state"]["official_off0"]["mean"]
            if abs(s["official_off0"]["captured"] - want) > 1e-9:
                WARNINGS.append(
                    f"{run}: pipeline.jsonl 的官方選擇（captured {s['official_off0']['captured']:.4f}）與 "
                    f"ar10_summary.json 的 majority_mean 重播（{want:.4f}）不同，{P or '3090'} 的 AgreeOff、RegretRatio "
                    f"等巨集用的是算術平均的官方選擇。請在有成員池 npz 的機器上跑 "
                    f"`python experiments/ar10_analysis.py --run {run}`，並提交 outputs/ar5/{run}/official_majority.json")
        m(f"{P}AgreeOff", pct(s["official_off0"]["argmax_agree"]))
        m(f"{P}AgreeCrn", pct(s["serial_crn2x1"]["argmax_agree"]))
        m(f"{P}AgreeFinal", pct(s["final8"]["argmax_agree"]))
        m(f"{P}AgreeDiff", f(s["agree_crn_minus_off"], sign=True))
        m(f"{P}AgreeDiffCI", ci(*s["agree_crn_minus_off_ci95"], sign=True))
        m(f"{P}RegretRatio", pct(s["regret_ratio_crn_over_off"]))
        m(f"{P}RegretRatioCI", pci(*s["regret_ratio_crn_over_off_ci95"]))
    names = ("AgreeOffLo", "AgreeOffHi", "AgreeCrnLo", "AgreeCrnHi", "RegretRatioLo", "RegretRatioHi")
    if len(got) < len(SCALE_RUNS):
        for n in names:
            todo(n)
        return
    for key, arm, nm in (("argmax_agree", "official_off0", "AgreeOff"), ("argmax_agree", "serial_crn2x1", "AgreeCrn")):
        v = [s[arm][key] for s in got]
        m(f"{nm}Lo", f(100 * min(v), 0))  # 範圍下限不帶 %，寫成「68--77\%」
        m(f"{nm}Hi", pct(max(v)))
    v = [s["regret_ratio_crn_over_off"] for s in got]
    m("RegretRatioLo", f(100 * min(v), 0))
    m("RegretRatioHi", pct(max(v)))


def flip_range():
    """batch-shape 翻轉率在 RTX 3090 與 RTX 5090 上的範圍（B = 1、2、4、16）；H100 上全為 0（\\HpFlipMaxRate）。"""
    r = []
    for run in ("main", "r5090"):
        s14 = load(f"outputs/ar14/{run}/summary.json")
        if s14 and s14.get("n_states", 0) > 0:
            r += [s14["by_chunk"][c]["flip_rate"] for c in FLIP_B]
    if len(r) == 2 * len(FLIP_B):
        m("FlipGpuLo", f(100 * min(r), 0))
        m("FlipGpuHi", pct(max(r)))
    else:
        todo("FlipGpuLo")
        todo("FlipGpuHi")


def per_state_seeds():
    """X1（RTX 5090）：每個狀態各自的 seed，3 輪 × 100 個狀態合併。前綴 Pss。"""
    s = load("outputs/rx1/r5090/summary.json")
    if s is None:
        for n in ("PssAgreeDiff", "PssAgreeDiffCI", "PssCapDiff", "PssCapDiffCI", "PssRegretRatio"):
            todo(n)
        return
    p = s["pooled"]
    m("PssN", str(p["n_states"]))
    m("PssReps", str(p["n_replicates"]))
    for arm, nm in (("official_off0", "Off"), ("serial_crn2x1", "Crn"), ("final8", "Final")):
        m(f"PssAgree{nm}", pct(p[arm]["argmax_agree"]))
        m(f"PssCap{nm}", f(p[arm]["captured"], 3))
    m("PssAgreeDiff", f(p["agree_crn_minus_off"], sign=True))
    m("PssAgreeDiffCI", ci(*p["agree_crn_minus_off_ci95"], sign=True))
    m("PssCapDiff", f(p["captured_crn_minus_off"], 3, sign=True))
    m("PssCapDiffCI", ci(*p["captured_crn_minus_off_ci95"], 3, sign=True))
    m("PssRegretRatio", pct(p["regret_ratio_crn_over_off"]))
    m("PssRegretRatioCI", pci(*p["regret_ratio_crn_over_off_ci95"]))
    reps = [s["per_replicate"][r]["agree_crn_minus_off"] for r in s["runs"]]
    m("PssAgreeDiffRepLo", f(min(reps), sign=True))
    m("PssAgreeDiffRepHi", f(max(reps), sign=True))
    w = s.get("pooled_without_dropped")
    if w:  # 去掉候選價差最大的狀態（obs 069）後的 regret 比
        m("PssDropped", ",".join(w["dropped"]))
        m("PssRegretRatioDrop", pct(w["regret_ratio_crn_over_off"]))
        m("PssRegretRatioDropCI", pci(*w["regret_ratio_crn_over_off_ci95"]))


def iid_reference():
    """X4（RTX 5090，100 個確認狀態）：CRN reference 的偏差與 i.i.d. reference 下的估計量。
    偏差（Iid*）的單位是 1e-4。reference 前綴：RefCur＝off＋crn（論文目前）、RefInd＝只用 i.i.d.、RefMix＝三者加權；
    估計量：Off＝官方、Crn＝CRN 2×1、Ens＝i.i.d. 3×5。"""
    s = load("outputs/rx4/r5090/summary.json")
    if s is None:
        for n in ("IidBias", "IidBiasCI", "RefIndCrnMinusOff", "RefIndCrnMinusOffCI"):
            todo(n)
        return
    u = s["a_unbiasedness"]
    m("IidN", str(s["n_obs"]))
    m("IidBias", f(1e4 * u["pooled_mean"], 2, sign=True))
    m("IidBiasCI", ci(*(1e4 * x for x in u["pooled_ci95"]), 2, sign=True))
    m("IidSpread", f(1e4 * u["median_candidate_spread"], 1))
    m("IidBiasTypes", str(sum(1 for x in u["by_type"] if x["ci95"][0] > 0 or x["ci95"][1] < 0)))
    sl = s["a_placebo_and_seed_level"]["seed_level"]
    m("IidBiasT", f(sl["t"], 2, sign=True))
    # 所有狀態共用同一組 crn／off seed，以狀態 bootstrap 的 CI 太窄（同分佈的 crn0−crn1 也排除 0）；
    # 論文改報以 seed 為單位的 CI：mean ± t(0.975, df)·cluster SE
    h = T975[sl["df"] - 1] * sl["cluster_se"]
    m("IidBiasSeedCI", ci(1e4 * (sl["mean"] - h), 1e4 * (sl["mean"] + h), 1, sign=True))
    b = s["b_precision"]
    m("IidRelStd", f(b["iid"]["spearman_brown_standardized"]))
    m("IidCrnRelStd", f(b["crn"]["spearman_brown_standardized"]))
    for rn, P in (("ref1_off_crn", "RefCur"), ("ref2_iid", "RefInd"), ("ref3_off_crn_iid", "RefMix")):
        x = s["c_estimators"][rn]
        for en, nm in (("official", "Off"), ("crn_2x1", "Crn"), ("iid_3x5", "Ens")):
            m(f"{P}Cap{nm}", f(x[en]["captured"]))
        d = x["crn_2x1_minus_official"]
        m(f"{P}CrnMinusOff", f(d["mean"], sign=True))
        m(f"{P}CrnMinusOffCI", ci(*d["ci95"], sign=True))
        d = x["iid_3x5_minus_crn_2x1"]
        m(f"{P}EnsMinusCrn", f(d["mean"], sign=True))
        m(f"{P}EnsMinusCrnCI", ci(*d["ci95"], sign=True))
    e = s["d_equivalence"]
    m("IidEquivFrac", pct(e["frac_within_0_05"]))
    m("IidEquivDiff", f(e["mean_diff"], sign=True))
    m("IidEquivDiffCI", ci(*e["mean_diff_ci95"], sign=True))


def review_pass2():
    """12/01 第二輪審稿補的巨集：表 4 的配對差在 5090／H100 上的值、100 狀態的 3×1 對 2×1（x2 s3x1）、
    H100 上 future 階段共用省下的 planning 時間，以及兩個 H100 session 的時間差。"""
    for run, P in (("r5090", "Bw"), ("rh100b", "Hp")):
        r = load(f"outputs/ar16/{run}/summary.json")
        if r:
            for name, key in (("ReviewCoupling", "crn_2x1-independent_2x1"), ("ReviewMars", "mars_residual-one_step")):
                d = r["paired"][key]
                m(P + name, f(d["mean"], 2, sign=True))
                m(P + name + "CI", ci(*d["ci95"], 2, sign=True))
        x = load(f"outputs/x2/{run}/summary.json")
        if x and "s3x1" in x:
            d = x["s3x1"]["diff_3x1_minus_2x1_captured"]
            m(P + "ThreeMinusTwo", f(d["mean"], 3, sign=True))
            m(P + "ThreeMinusTwoCI", ci(*d["ci"], 2, sign=True))
            m(P + "ThreeSlower", pct(x["s3x1"]["t_3x1"]["mean"] / x["s3x1"]["t_2x1"]["mean"] - 1))
    f5 = load("outputs/ar15/rh100/summary.json")
    a10 = load("outputs/ar5/rh100b_scale/ar10_summary.json")
    if f5:
        m("HpFutShareSave", f(f5["crn_serial"]["t_plan"] - f5["crn_shared"]["t_plan"], 2))
    if f5 and a10:
        t = a10["time_s"]
        m("HpSessionLock", pct(1 - f5["crn_shared"]["t_total"] / t["final8"]))
        m("HpSessionOff", pct(f5["official_serial"]["t_total"] / t["official"] - 1))


def latency_x3():
    """X3（RTX 3090）：Figure 5 的每一條在同一批狀態（obs 040–049）上重量。前綴 Lat；加速都相對 Batched official。"""
    s = load("outputs/rx3/main_x3/summary.json")
    u = load("outputs/ar0/main_x3_unmod/summary.json")
    if s is None or u is None:
        for n in ("LatUnmod", "LatBatched", "LatFinal", "LatSpeedFinal"):
            todo(n)
        return
    b = s["bars"]
    tot = {k: v["t_total_s"] for k, v in b.items()}
    base, final, unmod = tot["official_batched"], tot["shared_future"], u["wall_s"]["mean"]
    m("LatN", str(s["n_states"]))
    m("LatReps", str(s["n_repeats"]))
    m("LatUnmod", f(unmod, 1))
    m("LatBatched", f(base, 1))
    m("LatBatchedPlan", f(b["official_batched"]["t_plan_s"], 1))
    m("LatCrn", f(tot["crn2x1"], 1))
    m("LatCrnPlan", f(b["crn2x1"]["t_plan_s"], 1))
    m("LatSpeedCrn", f(base / tot["crn2x1"], 1))
    m("LatActBatchGain", f(b["crn2x1"]["t_action_s"] / b["batched_actions"]["t_action_s"], 2))
    m("LatShareAct", f(b["shared_action"]["t_action_s"], 1))
    m("LatFinal", f(final, 1))
    m("LatFinalAct", f(b["shared_future"]["t_action_s"], 1))
    m("LatFinalActFrac", pct(b["shared_future"]["t_action_s"] / final))
    m("LatSpeedFinal", f(base / final, 1))
    m("LatSpeedFinalUnmod", f(unmod / final, 1))
    m("LatSixteen", f(tot["n16"], 1))
    m("LatSpeedSixteen", f(base / tot["n16"], 1))
    m("LatMaxSd", f(max(v["t_total_sd_s"] for v in b.values()), 2))


def local3090_followup():
    """12/01 課程審查補的巨集。
    RefRow：條件共用的 reference row 是候選 0（N=16 時是 0 與 8），三張卡 AR10 的 final8 選中它的次數（機率 1/8）。
    Sm：X5，本機第二張 3090 上只用 MPS 改變可用 SM 數時，100 個確認狀態的 Lockstep 決策（outputs/x5/local3090）。
    Xm：RX5，同一份 AR10 在本機 3090 與隊友 3090 上的共同評價是否逐位元相同（outputs/rx5）。"""
    picks = []
    for run in ("scale", "r5090_scale", "rh100b_scale"):
        p = f"outputs/ar5/{run}/pipeline.jsonl"
        if not os.path.exists(p):
            MISSING.append(p)
            continue
        R = list({r["id"]: r for r in map(json.loads, open(p))}.values())
        picks.append((sum(r["sel"]["final8"] == 0 for r in R), len(R)))
    if picks:
        m("RefRowLo", str(min(k for k, _ in picks)))
        m("RefRowHi", str(max(k for k, _ in picks)))
        m("RefRowN", str(picks[0][1]))
    x5 = load("outputs/x5/local3090/summary.json")
    if x5:
        c = x5["configs"]
        full = c[x5["ref"]]
        m("SmN", str(x5["n_states"]))
        m("SmFull", str(full["sm_count"]))
        if "full_b" in c:
            m("SmFreshSame", str(c["full_b"]["scores_identical"]))
        m("SmTeamSame", str(full["argmax_equals_team_3090"]))
        m("SmOtherFlip", pct(1 - full["argmax_equals_team_3090"] / full["n_team"]))
        for tag, P in (("mps50", "Half"), ("mps25", "Quarter")):
            if tag in c:
                m("Sm" + P, str(c[tag]["sm_count"]))
                m("Sm" + P + "Changed", str(c[tag]["decisions_changed"]))
                m("Sm" + P + "Flip", pct(c[tag]["decisions_changed"] / c[tag]["n"]))
                m("Sm" + P + "ActSame", str(c[tag]["actions_identical"]))
        lim = [c[t] for t in ("mps50", "mps25") if t in c and c[t].get("action_max_abs_diff")]
        if lim:
            # 候選 action 的最大差：各狀態取最大，再在 MPS 設定之間取最小／最大
            m("SmActDiffLo", f(1e3 * min(h["action_max_abs_diff"]["min"] for h in lim), 0))
            m("SmActDiffHi", f(1e3 * max(h["action_max_abs_diff"]["max"] for h in lim), 0))
            m("SmRmsChange", f(1e4 * lim[0]["rel_score_rms_change_median"], 1))
            m("SmSpread", f(1e4 * lim[0]["candidate_score_sd_median"], 1))
    xm = load("outputs/rx5/local3090_vs_scale.json")
    if xm:
        m("XmN", str(xm["n_states"]))
        m("XmSame", str(xm["V_stats_identical"]))
    # X6 --rowwise／X7：小 GEMM 改成逐樣本計算（RTX 3090）
    x6r = load("outputs/x6/local3090/summary_rowwise.json")
    if x6r:
        r = x6r["rowwise"]
        m("RowLinears", str(r["n_patched"]))
        m("RowFwdCost", f(100 * r["overhead"], 1) + r"\%")
    x7 = load("outputs/x7/local3090/summary.json")
    if x7:
        m("RowStates", str(x7["n_states"]))
        m("RowSame", str(x7["rowwise_all_chunks_identical"]))
        if x7["rowwise_all_chunks_identical"] != x7["n_states"]:
            print(f"[warn] X7：逐樣本後只有 {x7['rowwise_all_chunks_identical']}/{x7['n_states']} 個狀態在各 batch size "
                  "逐位元相同，論文 §5.5 Cost 段寫的是「all」，要改寫")
        m("RowBaseFlips", str(x7["base_flips_chunk1_vs_8"]))
        m("RowCost", f(100 * x7["overhead_median"], 1) + r"\%")


MACRO_LINE = re.compile(r"\\newcommand\{\\(\w+)\}")
TODO_MARK = r"\textcolor{red}{["


def parse_macros(text):
    """numbers.tex 的每一行是一個巨集；回傳 [(name, line)]，略過註解。"""
    out = []
    for ln in text.splitlines():
        mt = MACRO_LINE.match(ln)
        if mt:
            out.append((mt.group(1), ln))
    return out


def paper_commands():
    names = set()
    for p in glob.glob("paper/*/main.tex"):
        names |= set(re.findall(r"\\([A-Za-z]+)", open(p).read()))
    return names


def carry_over(new, old_text):
    """輸入檔缺少時（這個 checkout 沒有某台機器的原始輸出），沿用上一版的數值，而不是讓論文出現未定義巨集或紅字。
    只沿用 CARRY_OK 裡的巨集（由缺輸入的那段程式登記）；其他上一版有、這一版沒有的巨集視為刻意刪除或產生器的錯，
    不沿用。沿用的巨集放在上一版中它前面那個巨集之後，所以缺輸入時的輸出仍與上一版逐位元相同。"""
    if not CARRY_OK:
        return list(new), []
    old = parse_macros(old_text)
    old_line = dict(old)
    result = list(new)
    carried = []
    for i, (n, ln) in enumerate(result):  # 新版只有紅字 TODO、上一版有數值
        if n in CARRY_OK and TODO_MARK in ln and n in old_line and TODO_MARK not in old_line[n]:
            result[i] = (n, old_line[n])
            carried.append(n)
    have = {n for n, _ in result}
    order = [n for n, _ in old]
    for k, n in enumerate(order):  # 新版完全沒有產生
        if n in have or n not in CARRY_OK:
            continue
        pos = 0
        for prev in reversed(order[:k]):
            j = next((j for j, (x, _) in enumerate(result) if x == prev), None)
            if j is not None:
                pos = j + 1
                break
        result.insert(pos, (n, old_line[n]))
        have.add(n)
        carried.append(n)
    return result, carried


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="不寫檔；與現有 numbers.tex 比對，不同時 exit 1")
    ap.add_argument("--strict", action="store_true", help="有巨集因缺輸入而沿用舊值時 exit 2")
    args = ap.parse_args()
    build()
    names = [n for n, _ in parse_macros("\n".join(lines))]
    dup = sorted({n for n in names if names.count(n) > 1})
    assert not dup, f"巨集名稱重複：{dup}"
    old_text = open(OUT).read() if os.path.exists(OUT) else ""
    final, carried = carry_over(parse_macros("\n".join(lines)), old_text)
    text = "\n".join([HEADER] + [ln for _, ln in final]) + "\n"
    for w in WARNINGS:
        print(f"[warn] {w}", file=sys.stderr)
    if carried:
        print(f"[warn] 缺輸入檔，{len(carried)} 個巨集沿用上一版 {OUT} 的值（未重新驗證）：{', '.join(carried)}",
              file=sys.stderr)
        print(f"[warn] 缺的輸入檔：{', '.join(MISSING)}", file=sys.stderr)
    todos = [n for n, ln in final if TODO_MARK in ln and n in paper_commands()]
    if todos:
        print(f"[warn] 論文用到、但沒有數值的巨集（PDF 會出現紅字）：{', '.join(todos)}", file=sys.stderr)
    if args.check:
        if text != old_text:
            sys.stdout.writelines(difflib.unified_diff(old_text.splitlines(True), text.splitlines(True),
                                                       f"{OUT}（repo）", f"{OUT}（重新產生）"))
            print(f"[check] {OUT} 與輸出不一致", file=sys.stderr)
            sys.exit(1)
        print(f"[check] {OUT} 與重新產生的結果一致（{len(final)} 個巨集，其中 {len(carried)} 個沿用舊值）")
        if args.strict and carried:
            sys.exit(2)
        return
    os.makedirs("paper", exist_ok=True)
    open(OUT, "w").write(text)
    print(f"wrote {OUT}（{len(final)} 個巨集）")
    if args.strict and carried:
        sys.exit(2)


def build():
    tables()
    review_baselines()
    alloc("Conf", allocations()["Conf"])
    alloc("All", allocations()["All"])

    s = load("outputs/ar5/scale/ar10_summary.json")
    if s:
        t = s["time_s"]
        m("TOfficial", f(t["official"], 1))
        m("TFinalEight", f(t["final8"], 1))
        m("TFinalSixteen", f(t["final16"], 1))
        m("SpeedEight", f(t["official"] / t["final8"], 1))
        m("SpeedSixteen", f(t["official"] / t["final16"], 1))
        m("SpeedEightUnmod", f(90.8 / t["final8"], 1))
        m("TActionShare", f(t["action_condshare_8"], 1))
        m("TPlanShare", f(t["plan_final_8"], 1))
        import statistics
        R10 = list({r["id"]: r for r in map(json.loads, open("outputs/ar5/scale/pipeline.jsonl"))}.values())
        m("TFinalEightSd", f(statistics.stdev([r["t"]["action_condshare_8"] + r["t"]["plan_final_8"] for r in R10]), 2))
        m("TOfficialSd", f(statistics.stdev([r["t"]["action_serial"] + r["t"]["pool_off0"] for r in R10]), 2))
        m("GpuHoursConf", f(sum(r["t"]["state_total"] for r in R10) / 3600, 0))
        cp = s["captured_per_state"]
        for k, n in (("official_off0", "PsOff"), ("serial_crn2x1", "PsCrnS"), ("final8", "PsFinalEight"),
                     ("final16", "PsFinalSixteen")):
            m(n, f(cp[k]["mean"]))
            m(n + "CI", ci(*cp[k]["ci"]))
        m("PsOffOne", f(cp["official_off1"]["mean"]))
        pp = s["captured_per_state_paired"]
        m("PsFinalMinusOff", f(pp["final8-official_off0"]["mean"], sign=True))
        m("PsFinalMinusOffCI", ci(*pp["final8-official_off0"]["ci"], sign=True))
        m("PsSixteenMinusOff", f(pp["final16-official_off0"]["mean"], sign=True))
        m("PsSixteenMinusOffCI", ci(*pp["final16-official_off0"]["ci"], sign=True))
        g = s["paired"]["final16-final8"]
        m("GainSixteenOverEight", f(g["mean_norm"], sign=True))
        m("GainSixteenOverEightCI", ci(*g["ci_norm"], sign=True))
        # N=16 對 N=8：在共同評價下選得較好／較差的狀態數與雙尾 sign test（上面的平均增益是 ratio of means，
        # obs 069 佔官方候選 headroom 總和的 61% 而兩者選同一個候選，會被稀釋）
        d = [r["V_sel"]["final16"] - r["V_sel"]["final8"] for r in R10]
        better, worse = sum(x > 0 for x in d), sum(x < 0 for x in d)
        m("SixteenBetter", str(better))
        m("SixteenWorse", str(worse))
        m("SixteenSame", str(len(d) - better - worse))
        m("SixteenSignP", sci(sign_test(better, worse)))
        m("CanonInvariant", f(100 * s["canonical_shape_invariant"], 0) + r"\%")
        m("OfficialSelfAgreeConf", f(s["official_self_agree"]))
        m("NConfStates", str(s["n_states"]))
    # 分任務（確認集、成員池離線重播）：官方與 CRN 2×1 在 5 個任務上的捕獲率範圍
    al = allocations()["Conf"]
    if al and os.path.exists("outputs/ar5/scale/pipeline.jsonl"):
        task = {json.loads(l)["id"]: json.loads(l)["task"] for l in open("outputs/ar5/scale/pipeline.jsonl")}
        # per_obs 的順序是 obs_<id>.npz 依檔名排序，等於 id 排序；用 pipeline.jsonl 的 id，不必有 npz 成員池
        ids = sorted(task)
        po = [x["captured"] for x in al["policies"][OFF]["per_obs"]]
        pc = [x["captured"] for x in al["policies"][CRN2]["per_obs"]]
        mo, mc = [], []
        for t in sorted(set(task.values())):
            idx = [i for i, k in enumerate(ids) if task[k] == t]
            mo.append(sum(po[i] for i in idx) / len(idx))
            mc.append(sum(pc[i] for i in idx) / len(idx))
        m("TaskOffLo", f(min(mo)))
        m("TaskOffHi", f(max(mo)))
        m("TaskCrnLo", f(min(mc)))
        m("TaskCrnHi", f(max(mc)))
    # 兩階段分解（每個狀態、以選擇難度加權）與確認集上的高斯模型
    shares, istars, istars_off, med = [], [], [], []
    for run in ("pool", "heldout", "scale"):
        t = load(f"outputs/ar5/{run}/two_stage.json")
        if t:
            shares.append(t["crn"]["weighted_share"])
            istars.append(t["crn"]["istar_weighted"])
            istars_off.append(t["off"]["istar_weighted"])
            med.append(t["crn"]["per_state_share_median"])
    if len(shares) == 3:
        m("FutShareLo", f(100 * min(shares), 0))  # 範圍下限不帶 %
        m("FutShareHi", f(100 * max(shares), 0) + "\\%")
        m("FutShareMedLo", f(100 * min(med), 0))
        m("FutShareMedHi", f(100 * max(med), 0) + "\\%")
        m("IstarCrnLo", f(min(istars), 1))
        m("IstarCrnHi", f(max(istars), 1))
        m("IstarOffLo", f(min(istars_off), 1))
        m("IstarOffHi", f(max(istars_off), 1))
    nm = load("outputs/ar5/scale/noise_model.json")
    if nm:
        po = nm["pred_per_obs"]
        m("NmConfCorr", f(po["corr"], 3))
        m("NmConfCrnMae", f(po["by_kind"]["crn"]["mae"], 3))
        m("NmConfOffMae", f(po["by_kind"]["off"]["mae"], 3))
        m("NmConfN", str(nm["n_policies"]))
    s12 = load("outputs/ar12/main/summary.json")
    if s12:
        m("RcCommonMode", f(100 * s12["common_mode_fraction_single"], 1) + r"\%")
        m("RcAgreeInd", f(s12["ind"]["self_agree"]))
        m("RcAgreeCrn", f(s12["crn"]["self_agree"]))
        m("RcNoiseRatio", f(s12["ind"]["rel_noise_var_Kmean"] / s12["crn"]["rel_noise_var_Kmean"], 0))
        m("RcSuccInd", f(s12["success_ind_mixed"]))
        m("RcSuccCrn", f(s12["success_crn_mixed"]))
        m("RcSuccRand", f(s12["success_random_mixed"]))
        m("RcNMixed", str(s12["n_mixed"]))
        m("RcN", str(s12["n_snapshots"]))
    s13 = load("outputs/ar13/main/summary.json")
    if s13:
        m("ReproStates", str(s13["n_states"]))
        ok = min(s13["repro_actions_S"], s13["repro_actions_A"], s13["repro_score_final8"])
        m("ReproRate", f(100 * ok, 0) + r"\%")
        b = s13["share_minus_noshare"]["both"]
        m("ShareEffect", f(b["mean"], 3, sign=True))
        m("ShareEffectCI", ci(*b["ci"], 3, sign=True))
        ss = s13["same_selection_share_vs_noshare"]
        m("ShareSameS", f(ss["S"]))
        m("ShareSameA", f(ss["A"]))
        # 與 other_gpu() 的 {P}ShareChangeLo/Hi 同一算法（3090 原本在 main.tex 手打 22--29\%）
        ch = [1 - v for v in ss.values()]
        m("ShareChangeLo", f(100 * min(ch), 0))
        m("ShareChangeHi", f(100 * max(ch), 0) + r"\%")
        a = s13["A_minus_S_noshare"]
        m("AMinusS", f(a["mean"], 3, sign=True))
        m("AMinusSCI", ci(*a["ci"], 3, sign=True))
        e = s13.get("endtoend_2sets")
        if e:
            m("EteOff", f(e["official"]["mean"]))
            m("EteOffCI", ci(*e["official"]["ci"]))
            m("EteLock", f(e["lockstep8"]["mean"]))
            m("EteLockCI", ci(*e["lockstep8"]["ci"]))
            m("EteDiff", f(e["diff"]["mean"], sign=True))
            m("EteDiffCI", ci(*e["diff"]["ci"], sign=True))
        c = s13["captured"]
        m("CapAcrnZero", f(c["A_crn0_share"]["mean"]))
        m("CapAcrnOne", f(c["A_crn1_share"]["mean"]))
    else:
        for n in ("ReproStates", "ReproRate", "ShareEffect", "ShareEffectCI"):
            todo(n)
    p = load("outputs/ar14/main/perf.json")
    if p:
        m("GemmPeak", f(p["gemm_bf16_tflops"], 1))
        pl = p["planning"]
        m("FwdTflop", f(pl["1"]["value_flops_per_row"] / 1e12, 2))
        for b in ("1", "8", "16"):
            nm = {"1": "One", "8": "Eight", "16": "Sixteen"}[b]
            m(f"Tput{nm}", f(pl[b]["value_tflops"], 1))
            m(f"Util{nm}", f(100 * pl[b]["value_tflops"] / p["gemm_bf16_tflops"], 0) + r"\%")
            m(f"Ms{nm}", f(1e3 * pl[b]["value_s_per_row"], 0))
        st = p["stages"]
        m("ActFlopSerial", f(st["action_serial_flops"] / 1e12, 0))
        m("ActFlopShare", f(st["action_condshare_flops"] / 1e12, 0))
        m("ActFlopCut", f(100 * (1 - st["action_condshare_flops"] / st["action_serial_flops"]), 0) + r"\%")
        m("ActTimeSerial", f(st["action_serial_s"], 1))
        m("ActTimeShare", f(st["action_condshare_s"], 1))
        m("ActTimeCut", f(100 * (1 - st["action_condshare_s"] / st["action_serial_s"]), 0) + r"\%")
        m("ActTputSerial", f(st["action_serial_flops"] / st["action_serial_s"] / 1e12, 1))
        m("ActTputShare", f(st["action_condshare_flops"] / st["action_condshare_s"] / 1e12, 1))
        m("FutFlopCut", f(100 * (1 - st["future_b8_share_flops"] / st["future_b8_noshare_flops"]), 0) + r"\%")
        m("FutTimeCut", f(100 * (1 - st["future_b8_share_s"] / st["future_b8_noshare_s"]), 0) + r"\%")
        fp = p["final_pipeline_s"]
        # 中位數：autotuning 的平均含第一次執行時的 cuDNN 調校，會讓 autotuning 看起來比較慢
        m("DetFixed", f(fp["fixed"]["median"], 2))
        m("DetBench", f(fp["benchmark"]["median"], 2))
        m("DetOverhead", f(100 * (fp["fixed"]["median"] / fp["benchmark"]["median"] - 1), 1, sign=True) + r"\%")
    else:
        for n in ("GemmPeak", "FwdTflop", "TputOne", "UtilOne", "TputEight", "UtilEight", "DetOverhead"):
            todo(n)
    s14 = load("outputs/ar14/main/summary.json")
    if s14 and s14.get("n_states", 0) > 0:
        m("FlipN", str(s14["n_states"]))
        bc = s14["by_chunk"]
        for c, nm in (("1", "One"), ("2", "Two"), ("4", "Four"), ("16", "Sixteen")):
            m(f"Flip{nm}", f(100 * bc[c]["flip_rate"], 0) + r"\%")
            m(f"FlipCap{nm}", f(bc[c]["captured"]))
            m(f"FlipPert{nm}", f(bc[c]["rel_perturbation_rms"] * 1e4, 2))
        m("FlipCapEight", f(bc["8"]["captured"]))
        m("ReseedFlip", f(100 * s14["reseed_flip_rate_2x1"], 0) + r"\%")
        pr = [bc[c]["rel_perturbation_rms"] * 1e4 for c in ("1", "2", "4", "16")]
        m("FlipPertLo", f(min(pr), 1))
        m("FlipPertHi", f(max(pr), 1))
        m("ReseedDiffRms", f(s14["estimator_rel_noise_sd_2x1"] * 2 ** 0.5 * 1e4, 1))  # 兩組獨立 seed 之差的 rms
        caps = [bc[c]["captured"] for c in ("1", "2", "4", "16")]
        m("FlipCapLo", f(min(caps)))
        m("FlipCapHi", f(max(caps)))
        m("EstNoiseSd", f(s14["estimator_rel_noise_sd_2x1"] * 1e4, 2))
        m("FlipMaxRate", f(100 * max(bc[c]["flip_rate"] for c in ("1", "2", "4", "16")), 0) + r"\%")
        m("FlipMinRate", f(100 * min(bc[c]["flip_rate"] for c in ("1", "2", "4", "16")), 0))  # 只當範圍下限用
        if s14.get("flip_value_gap_over_headroom_median") is not None:
            m("FlipGap", f(s14["flip_value_gap_over_headroom_median"]))
    else:
        for n in ("FlipN", "FlipOne", "FlipTwo", "FlipFour", "FlipSixteen", "FlipCapOne", "FlipCapTwo", "FlipCapFour",
                  "FlipCapSixteen", "FlipCapEight", "FlipPertOne", "ReseedFlip", "EstNoiseSd", "FlipMaxRate",
                  "FlipMinRate", "FlipGap"):
            todo(n)
    # AR15：兩種耦合的 2×2 因子實驗
    f15 = load("outputs/ar15/main/summary.json")
    if f15:
        lab = {"official_serial": ("Official $3\\times5$", "per candidate"),
               "official_shared": ("Official $3\\times5$", "shared"),
               "crn_serial": ("CRN $2\\times1$", "per candidate"),
               "crn_shared": ("\\textbf{\\sys}", "\\textbf{shared}")}
        rows = []
        for k, (e, c) in lab.items():
            v = f15[k]
            rows.append(f"{e} & {c} & {v['t_action']:.1f} & {v['t_plan']:.1f} & {v['t_total']:.1f} & "
                        f"{v['speedup']:.2f}$\\times$ & {v['peak_mem_gb']:.1f} \\\\")
        lines.append("\\newcommand{\\TabFactRows}{" + " ".join(rows) + "}")
        sh, cr, both = f15["official_shared"]["speedup"], f15["crn_serial"]["speedup"], f15["crn_shared"]["speedup"]
        m("FactShareOnly", f(sh, 2))
        m("FactCrnOnly", f(cr, 2))
        m("FactBoth", f(both, 2))
        m("FactShareAfterCrn", f(f15["crn_serial"]["t_total"] / f15["crn_shared"]["t_total"], 2))
        m("FactMemLock", f(f15["crn_shared"]["peak_mem_gb"], 1))
        m("FactMemOff", f(f15["official_serial"]["peak_mem_gb"], 1))
        m("FactN", str(f15["n_states"]))
    else:
        todo("TabFactRows")
    cross_hardware(p, f15)
    agreement()
    flip_range()
    per_state_seeds()
    iid_reference()
    latency_x3()
    review_pass2()
    local3090_followup()
    camera_ready()


def camera_ready():
    """Camera-ready（12/18）新增的巨集。
    Mb*：第二張 RTX 3090 上 100 個確認狀態的同預算比較與表（RB1 E2、E3）；Split*：future 共用與批次形狀分開（RB1 E1）；
    Shift*：2×1 相對完整 15 成員格的系統性分數位移（RB1 E4，以狀態內候選標準差正規化）；
    Hp*NoFut：H100 關掉 future 共用（加回 HpFutShareSave）後的加速，表 3 的 session 與 100 狀態 run 各一；
    HpGraph*：CUDA Graphs 最多能省多少的粗估（假設消掉所有閒置：表 3 的階段時間 × CUPTI 的 batch 1／8 忙碌比例）。"""
    rb = load("outputs/rb1/l3090rb/summary.json")
    if rb:
        e2, e3 = rb["e2_matched_budget"], rb["e3_by_top2_gap"]
        v, pd = e2["variants"], e2["paired"]
        m("MbN", str(e2["n_states"]))
        for name, key in (("Ind", "independent_2x1"), ("Crn", "crn_2x1"), ("Three", "crn_3x1"), ("Halv", "crn_halving")):
            m("MbCap" + name, f(v[key]["captured"]["mean"], 2))
        plan = [x["plan_s"] for x in v.values()]
        m("MbPlanLo", f(min(plan), 1))
        m("MbPlanHi", f(max(plan), 1))
        m("MbHalvSlower", f(100 * (v["crn_halving"]["plan_s"] / v["crn_2x1"]["plan_s"] - 1), 1) + r"\%")
        for name, key in (("Coupling", "crn_2x1-independent_2x1"), ("Three", "crn_3x1-crn_2x1"),
                          ("Halv", "crn_halving-crn_2x1")):
            m("MbDiff" + name, f(pd[key]["mean"], 3, sign=True))
            m("MbDiff" + name + "CI", ci(*pd[key]["ci"], 3, sign=True))
        meth = e3["methods"]
        rows = (("Official $3\\times5$", 488, meth["official_488"], None),
                ("Independent $2\\times1$", 128, meth["ar16 independent_2x1"], v["independent_2x1"]),
                ("\\textbf{CRN $2\\times1$ (\\sys)}", 128, meth["ar16 crn_2x1"], v["crn_2x1"]),
                ("CRN $3\\times1$, one-step", 128, meth["ar16 crn_3x1"], v["crn_3x1"]),
                ("CRN halving", 128, meth["ar16 crn_halving"], v["crn_halving"]),
                ("CRN $3\\times5$, other noise", 488, meth["crn_full_488 (crn0 pool, ceiling)"], None))
        out = []
        for lab, n, d, var in rows:
            t = f(var["plan_s"], 1) if var else "--"
            out.append(f"{lab} & {n} & {f(d['all']['captured'], 2)} & {t} & {f(d['all']['disagree'], 2)} & "
                       f"{f(d['close']['disagree'], 2)} & {f(d['far']['disagree'], 2)} \\\\")
        lines.append("\\newcommand{\\TabMatchedRows}{" + " ".join(out) + "}")
        m("MbFarCrn", pct(meth["ar16 crn_2x1"]["far"]["disagree"]))
        m("MbFarOff", pct(meth["official_488"]["far"]["disagree"]))
        m("MbCloseFull", pct(meth["crn_full_488 (crn0 pool, ceiling)"]["close"]["disagree"]))
        n4 = rb["e4_schedule_shift"]["normalized"]["shift_2x1_vs_full"]
        m("ShiftSd", f(n4["systematic_sd_over_between_candidate_sd"], 2))
        m("ShiftSlope", f(n4["cov_with_mu_over_var_mu"], 2, sign=True))
        e1 = rb["e1_split_control"]
        a, cw, rw = e1["all"], e1["changed_better_worse"], e1["rowwise_split_vs_noshare"]
        m("SplitN", str(a["n_decisions"]))
        m("SplitShapeN", str(cw["split_vs_noshare"]["changed"]))
        m("SplitShapePct", pct(a["changed_split_vs_noshare"]))
        m("SplitShareN", str(cw["share_vs_split"]["changed"]))
        m("SplitSharePct", pct(a["changed_share_vs_split"]))
        m("SplitDelta", f(a["share_minus_split"]["mean"], 3, sign=True))
        m("SplitDeltaCI", ci(*a["share_minus_split"]["ci"], 3, sign=True))
        m("SplitClose", pct(e1["by_gap"]["close"]["changed_share_vs_split"]))
        m("SplitFar", pct(e1["by_gap"]["far"]["changed_share_vs_split"]))
        # 文中寫「其他 7 列在所有決策都逐位元相同」：不成立時不產生巨集，讓 --check 失敗
        if rw["rows_1_7_bitwise_equal"] == rw["n_decisions"]:
            m("SplitRowsSame", str(rw["rows_1_7_bitwise_equal"]))
    f5 = load("outputs/ar15/rh100/summary.json")
    a10 = load("outputs/ar5/rh100b_scale/ar10_summary.json")
    x4 = load("outputs/x4/rh100b/cupti.json")
    if f5:
        save = f5["crn_serial"]["t_plan"] - f5["crn_shared"]["t_plan"]
        m("HpFactNoFut", f(f5["official_serial"]["t_total"] / (f5["crn_shared"]["t_total"] + save), 1))
        if a10:
            t = a10["time_s"]
            m("HpSpeedNoFut", f(t["official"] / (t["final8"] + save), 1))
    if f5 and x4:
        w = x4["workloads"]
        b1, b8 = w["future_b1"]["gpu_busy_frac_of_wall"], w["future_b8"]["gpu_busy_frac_of_wall"]
        off = f5["official_serial"]["t_action"] * b1 + f5["official_serial"]["t_plan"] * b8
        lock = f5["crn_shared"]["t_total"]
        m("HpGraphOffOnly", f(off / lock, 1))
        m("HpGraphBoth", f(off / (lock * b8), 1))


if __name__ == "__main__":
    main()
