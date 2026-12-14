"""論文圖表（ICPP 與 PPoPP 兩版共用，sigconf 與 sigplan 欄寬相同）：讀 AR5／AR8／AR10／AR14 的輸出，畫到 paper/figures/（PDF＋PNG）。

    python experiments/paper_figs.py            # 全部
    python experiments/paper_figs.py --only compute,latency

PPoPP 規定圖中字體 ≥ 8 pt：每張圖都以印刷尺寸繪製（單欄 3.33 in、跨欄 7.0 in），不用 bbox_inches="tight"，
LaTeX 以原尺寸放入（width=\\columnwidth 或 \\textwidth，縮放比 1），所以這裡設定的字級就是印出來的字級。
配色：參考調色盤前三個 slot（all-pairs 驗證過；light 模式 CVD ΔE 9.2、一般視覺 24.0），另以 marker 形狀當第二編碼。
文字一律用中性墨色。
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = "paper/figures"
COL, FULL = 3.334, 7.0  # 英吋（sigplan：\columnwidth 240.9 pt、\textwidth 505.9 pt）
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
C_IND, C_CRN, C_AQUA, C_GRAY = "#eb6834", "#2a78d6", "#1baf7a", "#b9b7b0"
FS = 8  # 最小字級

# 圖中字型與內文一致（Linux Libertine）：從 ~/texmf 的 libertine 套件註冊 OpenType 字型
import glob  # noqa: E402

from matplotlib import font_manager  # noqa: E402

for _f in glob.glob(os.path.expanduser("~/texmf/fonts/opentype/public/libertine/LinLibertine_R*.otf")):
    font_manager.fontManager.addfont(_f)

plt.rcParams.update({
    "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS, "legend.fontsize": FS, "xtick.labelsize": FS,
    "ytick.labelsize": FS, "font.family": "serif", "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
    "mathtext.fontset": "dejavuserif", "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.facecolor": "white",
    "axes.facecolor": "white", "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "lines.linewidth": 1.6,
    "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02,
})


# 經 LaTeX（pgf 後端＋pdflatex）排版圖中文字：字型就是論文內文的 Type 1 Libertine，避免 OpenType CFF 嵌入問題。
plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
    "pgf.preamble": "\\usepackage[T1]{fontenc}\\usepackage[tt=false,type1=true]{libertine}"
                    "\\usepackage[libertine]{newtxmath}"
                    "\\pdfmapfile{+libertine.map}\\pdfmapfile{+newtx.map}\\pdfmapfile{+zi4.map}",
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    if OUT == "build/figures":
        fig.savefig(f"{OUT}/{name}.pdf")
        fig.savefig(f"{OUT}/{name}.png", dpi=220)
        plt.close(fig)
        print("wrote", name)
        return
    fig.savefig(f"{OUT}/{name}.pdf", backend="pgf")
    plt.close(fig)
    os.system(f"pdftoppm -r 220 -png -singlefile {OUT}/{name}.pdf {OUT}/{name} 2>/dev/null")  # 預覽用
    print("wrote", f"{OUT}/{name}.pdf", fig.get_size_inches())


def family(name):
    """策略 → (耦合, 步數)；只取靜態子集、官方。"""
    if name.startswith("official"):
        return ("ind", "full")
    head = name.split()[0]
    if "J=" not in name or " N=" in name:
        return None
    return {"static": ("ind", "full"), "s1off": ("ind", "1step"), "crn": ("crn", "full"),
            "s1crn": ("crn", "1step")}.get(head)


def envelope(xs, ys):
    o = np.argsort(xs)
    ex, ey, best = [], [], -np.inf
    for i in o:
        if ys[i] > best + 1e-9:
            ex.append(xs[i])
            ey.append(ys[i])
            best = ys[i]
    return ex, ey


# ---------------------------------------------------------------- 效能：達成的 TFLOP/s
def fig_compute():
    """三張 GPU：planning DiT 一次前向達成的 TFLOP/s 佔各自實測 bf16 GEMM 峰值的比例（AR14 perf，同一套程式）。"""
    B = [1, 2, 4, 8, 16]
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    ax.axhline(100, color=INK2, lw=1, ls="--")
    series = (("main", "RTX 3090", C_IND, "s", 7), ("r5090", "RTX 5090", C_CRN, "o", -7),
              ("rh100", "H100", C_AQUA, "D", -7))
    for run, label, color, marker, dy in series:
        p = json.load(open(f"outputs/ar14/{run}/perf.json"))
        peak = p["gemm_bf16_tflops"]
        util = [100 * p["planning"][str(b)]["value_tflops"] / peak for b in B]
        ms = [1e3 * p["planning"][str(b)]["value_s_per_row"] for b in B]
        ax.plot(B, util, color=color, marker=marker, markersize=5, markeredgecolor="white", markeredgewidth=0.7,
                label=f"{label} ({peak:.0f} TFLOP/s)")
        for b, u, m in zip(B, util, ms):  # 每列時間：3090 標在線上方、5090 與 H100 標在線下方
            ax.annotate(f"{m:.0f}", (b, u), xytext=(0, dy), textcoords="offset points", ha="center",
                        va="bottom" if dy > 0 else "top", color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks(B)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(0, 100)
    ax.set_xlim(0.8, 20)
    ax.set_xlabel("Batch size (rows per DiT call)")
    ax.set_ylabel("\\% of measured GEMM")
    ax.legend(loc="lower right", handlelength=1.6, borderaxespad=0.1, labelspacing=0.3)
    save(fig, "fig_compute")


# ---------------------------------------------------------------- 雜訊模型
def fig_noise_model():
    R = json.load(open("outputs/ar5/pool/noise_model.json"))
    fig, ax = plt.subplots(figsize=(COL, 2.55))
    style = {"off": (C_IND, "o", "Shifted"), "s1off": (C_IND, "^", "Shifted, 1-step"),
             "crn": (C_CRN, "o", "CRN"), "s1crn": (C_CRN, "^", "CRN, 1-step")}
    for kind, (c, mk, lab) in style.items():
        rows = [r for r in R["rows"] if r["kind"] == kind]
        if rows:
            ax.scatter([r["pred_per_obs"] for r in rows], [r["captured"] for r in rows], s=10, marker=mk, facecolor=c,
                       edgecolor="white", linewidth=0.4, alpha=0.75, label=lab)
    ax.plot([0, 1.02], [0, 1.02], color=INK2, lw=0.8, ls="--", zorder=1)
    bk = R["pred_per_obs"]["by_kind"]
    ax.text(0.98, 0.03, f"MAE: CRN {bk['crn']['mae']:.3f},\nshifted {bk['off']['mae']:.3f}", transform=ax.transAxes,
            va="bottom", ha="right", color=INK)
    ax.set_xlabel("Predicted captured headroom (Gaussian model)")
    ax.set_ylabel("Measured")
    ax.set_xlim(0.2, 1.02)
    ax.set_ylim(0.2, 1.02)
    ax.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.1, labelspacing=0.25)
    save(fig, "fig_noise_model")


# ---------------------------------------------------------------- 前緣（dev、held-out、確認集）
def fig_frontier():
    runs = (("pool", "outputs/ar5/pool/allocation.json", "(a) Development, 20 states"),
            ("heldout", "outputs/ar5/heldout/allocation.json", "(b) Held-out, 20 states"),
            ("scale", "outputs/ar5/scale/allocation_scale.json", "(c) Confirmation, 100 states"))
    # 確認集的官方 planner 用 paper_numbers.allocations()：舊的 allocation_scale.json 早於 majority_mean 修正
    from paper_numbers import allocations
    fixed = {"pool": "Dev", "heldout": "Held", "scale": "Conf"}
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.35), sharey=True)
    for ax, (run, path, title) in zip(axes, runs):
        P = allocations()[fixed[run]]["policies"]
        pts = {}
        for name, v in P.items():
            f = family(name)
            if f is not None:
                pts.setdefault(f, []).append((v["est_wall_s"], v["captured"]))
        style = {("ind", "full"): (C_IND, "o", "Shifted seeds"), ("ind", "1step"): (C_IND, "^", "Shifted, 1-step"),
                 ("crn", "full"): (C_CRN, "o", "CRN"), ("crn", "1step"): (C_CRN, "^", "CRN, 1-step")}
        for f_ in style:
            if f_ in pts:
                x, y = np.array(pts[f_]).T
                c, mk, lab = style[f_]
                ax.scatter(x, y, s=8, marker=mk, facecolor=c, edgecolor="white", linewidth=0.3, alpha=0.5, label=lab,
                           zorder=2)
        for coup, c in (("ind", C_IND), ("crn", C_CRN)):
            xy = np.array(sum((pts.get((coup, s), []) for s in ("full", "1step")), []))
            ex, ey = envelope(xy[:, 0], xy[:, 1])
            ax.step(ex, ey, where="post", color=c, linewidth=1.4, zorder=3)
        off, key = P["official (8 cand, 15 members)"], P["crn J=(0, 1) I=(0,)"]
        ax.scatter([off["est_wall_s"]], [off["captured"]], s=55, marker="*", color=INK, zorder=5, label="Official")
        # 數值標在星號與菱形正上方（圖例已標明符號）：避開散點與橘色包絡線
        ax.annotate(f"{off['captured']:.2f}", (off["est_wall_s"], off["captured"]), xytext=(0, 7),
                    textcoords="offset points", ha="center", va="bottom", color=INK)
        ax.scatter([key["est_wall_s"]], [key["captured"]], s=34, marker="D", facecolor=C_CRN, edgecolor=INK,
                   linewidth=0.8, zorder=5, label="Lockstep allocation")
        ax.annotate(f"{key['captured']:.2f}", (key["est_wall_s"], key["captured"]), xytext=(0, 6),
                    textcoords="offset points", ha="center", va="bottom", color=INK)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_title(title, loc="left")
        ax.set_xlim(0, 75)
        ax.set_xlabel("Modeled time per decision (s)")
    axes[0].set_ylabel("Captured headroom")
    axes[0].set_ylim(-0.1, 1.13)
    axes[0].set_yticks(np.arange(0, 1.01, 0.2))
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=6, handletextpad=0.2, columnspacing=0.9)
    save(fig, "fig_frontier")


# ---------------------------------------------------------------- 端到端時間（瀑布）
def fig_latency():
    """Figure 5：每一條都在同一批狀態（obs 040–049，RTX 3090）上量（X3）。
    Unmodified official 來自 ar0（--start 40，2 次重複；action＝get_action，planning＝future＋value 階段），
    其餘來自 rx3_aloha_fig5_timing.py（5 次重複）。加速都相對 Batched official。"""
    b = json.load(open("outputs/rx3/main_x3/summary.json"))["bars"]
    st = json.load(open("outputs/ar0/main_x3_unmod/summary.json"))["stage_gpu_ms_mean"]
    keys = (("Batched official", "official_batched"), ("+ CRN 2×1", "crn2x1"), ("+ batched actions", "batched_actions"),
            ("+ shared action cond.", "shared_action"), ("+ shared future (Lockstep)", "shared_future"),
            ("Lockstep, N = 16", "n16"))
    rows = [("Unmodified official", (st["action"] / 1e3, (st["future"] + st["value"]) / 1e3), False)]
    rows += [(lab, (b[k]["t_action_s"], b[k]["t_plan_s"]), True) for lab, k in keys]
    base = sum(rows[1][1])
    fig, ax = plt.subplots(figsize=(COL, 2.45))
    y = np.arange(len(rows))[::-1]
    for i, (yi, (lab, (a, p), speed)) in enumerate(zip(y, rows)):
        ax.barh(yi, a, height=0.66, color=C_CRN, edgecolor="white", linewidth=1.5,
                label="Action stage" if i == 0 else None)
        ax.barh(yi, p, left=a, height=0.66, color=C_IND, edgecolor="white", linewidth=1.5,
                label="Planning (futures + values)" if i == 0 else None)
        total = a + p
        lab_t = f"{total:.1f} s ({base / total:.1f}×)" if speed else f"{total:.1f} s"
        ax.text(total + 1.5, yi, lab_t, va="center", color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("Measured time per decision (s)")
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.grid(axis="y", visible=False)
    fig.legend(loc="outside upper center", ncol=2, handlelength=1.0, columnspacing=0.8)
    save(fig, "fig_latency")


# ---------------------------------------------------------------- 決定性：批次形狀翻轉
def fig_determinism():
    s = json.load(open("outputs/ar14/main/summary.json"))
    B = ["1", "2", "4", "8", "16"]
    fr = [100 * s["by_chunk"][b]["flip_rate"] for b in B]
    rs = 100 * s["reseed_flip_rate_2x1"]
    fig, ax = plt.subplots(figsize=(COL, 1.6))
    xs = np.arange(len(B))
    ax.bar(xs, fr, width=0.62, color=[C_GRAY if b == "8" else C_CRN for b in B], edgecolor="white", linewidth=1.5,
           label="Batch shape only")
    ax.axhline(rs, color=C_IND, lw=1.4, ls="--", label=f"Reseeding ({rs:.0f}\\%)")
    for x, v, b in zip(xs, fr, B):
        if b == "8":
            ax.text(x, 1.0, "0\\%\n(canonical)", ha="center", va="bottom", color=INK)
        else:
            ax.text(x, v - 1.2, f"{v:.0f}\\%", ha="center", va="top", color="white")
    ax.set_xticks(xs)
    ax.set_xticklabels(["1 row" if b == "1" else f"{b} rows" for b in B])
    ax.set_ylabel("Decisions changed (\\%)")
    ax.set_ylim(0, 40)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2, handlelength=1.4, borderaxespad=0.1, columnspacing=1.0)
    save(fig, "fig_determinism")


# ---------------------------------------------------------------- 投影片備用頁：逐狀態的品質（不在論文裡）
def fig_per_state():
    """140 個狀態逐一比較：官方（majority_mean）與 CRN 2×1 的 captured headroom（離線重播，與表 2 同一份資料，
    官方的確認集值由 paper_numbers.allocations() 統一）。對角線以上是 CRN 較好的狀態。"""
    from paper_numbers import CRN2, OFF, allocations

    A = allocations()["All"]["policies"]
    o = np.array([x["captured"] for x in A[OFF]["per_obs"]])
    c = np.array([x["captured"] for x in A[CRN2]["per_obs"]])
    fig, ax = plt.subplots(figsize=(COL, 2.6))
    for lo, hi, mk, lab in ((0, 20, "o", "Development"), (20, 40, "s", "Held-out"), (40, 140, "^", "Confirmation")):
        ax.scatter(o[lo:hi], c[lo:hi], s=12, marker=mk, facecolor=C_CRN, edgecolor="white", linewidth=0.3, alpha=0.75,
                   label=lab, zorder=3)
    lim = (min(o.min(), c.min()) - 0.05, max(o.max(), c.max()) + 0.05)
    ax.plot(lim, lim, color=MUTED, lw=0.9, ls="--", zorder=2)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    better = int((c > o + 1e-12).sum())
    ax.text(0.97, 0.34, f"CRN $2\\times1$ better on\n{better} of {len(o)} states", transform=ax.transAxes, ha="right",
            va="bottom", color=INK)
    ax.set_xlabel("Official planner (488 passes)")
    ax.set_ylabel("CRN $2\\times1$ (128 passes)")
    ax.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.1)
    save(fig, "fig_per_state")


# ---------------------------------------------------------------- 附錄：候選數 N 的擴展
def fig_scaling():
    """附錄：N = 4–32 的每次決策時間，批次化官方 vs Lockstep（X2 --part scaling，obs 040–049，RTX 5090 與 H100）。
    兩軸都取對數，斜率 1 表示時間與 N 成正比；標籤是同一個 N 下 Lockstep 相對官方的加速。"""
    N = [4, 8, 16, 32]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.0), sharey=True)
    for ax, (run, title) in zip(axes, (("r5090", "RTX 5090"), ("rh100", "H100"))):
        sc = json.load(open(f"outputs/x2/{run}/summary.json"))["scaling"]
        off = [sc[f"official_{n}"]["total_mean"] for n in N]
        lock = [sc[f"lockstep_{n}"]["total_mean"] for n in N]
        kw = dict(markersize=5, markeredgecolor="white", markeredgewidth=0.7)
        ax.plot(N, off, color=C_IND, marker="s", label="Batched official", **kw)
        ax.plot(N, lock, color=C_CRN, marker="o", label="Lockstep", **kw)
        for n, a, b in zip(N, off, lock):  # 對數軸上兩線的中點
            ax.text(n, (a * b) ** 0.5, f"{a / b:.1f}×", ha="center", va="center", color=INK)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(N)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.get_xaxis().set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlim(3.2, 40)
        ax.set_title(title)
        ax.set_xlabel("Candidates $N$")
    axes[0].set_yticks([1, 3, 10, 30, 100])
    axes[0].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[0].get_yaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_ylim(1, 130)
    axes[0].set_ylabel("Seconds per decision")
    axes[0].legend(loc="upper left", handlelength=1.4, borderaxespad=0.1, labelspacing=0.25)
    save(fig, "fig_scaling")


FIGS = {"compute": fig_compute, "noise": fig_noise_model, "frontier": fig_frontier, "latency": fig_latency,
        "determinism": fig_determinism, "scaling": fig_scaling, "per_state": fig_per_state}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(FIGS))
    global OUT
    ap.add_argument("--portable", action="store_true", help="Use Matplotlib fonts and write to build/figures")
    a = ap.parse_args()
    if a.portable:
        OUT = "build/figures"
    for k in a.only.split(","):
        try:
            FIGS[k]()
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Cannot draw {k}: {e}") from e


if __name__ == "__main__":
    main()
