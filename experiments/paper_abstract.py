"""OpenReview 投稿用的純文字標題、摘要與關鍵字：從 paper/ppopp/main.tex 讀出，展開 paper/numbers.tex 的巨集。

    python experiments/paper_abstract.py            # 寫 paper/openreview.txt
    python experiments/paper_abstract.py --check    # 只比對；和 repo 裡的 openreview.txt 不同時 exit 1

OpenReview 的欄位不會排版 LaTeX，手抄巨集的數字容易出錯，所以由本腳本產生，改了摘要或數字後重跑。
"""

import argparse
import re
import sys

TEX = "paper/ppopp/main.tex"
# OpenReview 的 TL;DR 欄位（一句）。數字用 numbers.tex 的巨集，和論文同步。
TLDR = (r"Lockstep uses shared random numbers to rank candidate actions in 128 diffusion passes, "
        r"capturing more model-score headroom in replay and running \SpeedAllLo--\SpeedAllHi$\times$ faster "
        r"than the batched official planner on three GPUs.")
NUMBERS = "paper/numbers.tex"
OUT = "paper/openreview.txt"


def macros():
    """numbers.tex 與 main.tex 裡不帶參數的 \\newcommand。"""
    out = {}
    for path in (NUMBERS, TEX):
        for name, body in re.findall(r"^\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", open(path).read(), re.M):
            out[name] = body
    return out


def expand(s, defs):
    for _ in range(10):  # 巨集可能互相引用
        new = re.sub(r"\\(\w+)(\{\})?", lambda m: defs.get(m.group(1), m.group(0)) if m.group(1) in defs else m.group(0), s)
        if new == s:
            break
        s = new
    return s


def plain(s):
    """把摘要裡會出現的 LaTeX 換成 Unicode 純文字。"""
    s = re.sub(r"(?<!\\)%.*", "", s)  # 註解
    rep = [(r"\ensuremath", ""), (r"\xspace", ""), (r"$\times$", "×"), (r"\times", "×"), (r"\%", "%"),
           (r"\,", " "), ("---", "—"), ("--", "–"), ("~", " "), (r"\textbf", ""), (r"\emph", "")]
    for a, b in rep:
        s = s.replace(a, b)
    s = s.replace("$", "")
    s = re.sub(r"[{}]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r" ([,.;:)])", r"\1", s)
    s = re.sub(r"(\d) ×", r"\1×", s)
    return s


def build():
    tex = open(TEX).read()
    defs = macros()
    title = re.search(r"\\title\{(.*?)\}\n", tex, re.S).group(1)
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1)
    keywords = re.search(r"\\keywords\{(.*?)\}\n", tex, re.S).group(1)
    abstract = plain(expand(abstract, defs))
    left = re.findall(r"\\[A-Za-z]+", abstract)
    assert not left, f"摘要裡還有沒展開的 LaTeX 指令：{left}"
    tldr = plain(expand(TLDR, defs))
    assert not re.findall(r"\\[A-Za-z]+", tldr), tldr
    return (f"Title: {plain(title)}\n\nKeywords: {plain(keywords)}\n\nTL;DR: {tldr}\n\nAbstract "
            f"({len(abstract.split())} words, {len(abstract)} characters):\n\n{abstract}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = build()
    if a.check:
        try:
            old = open(OUT).read()
        except FileNotFoundError:
            old = ""
        if old != text:
            print(f"[check] {OUT} 與 {TEX} 的摘要不一致，請重跑 experiments/paper_abstract.py", file=sys.stderr)
            sys.exit(1)
        print(f"[check] {OUT} 與 {TEX} 一致")
        return
    open(OUT, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
