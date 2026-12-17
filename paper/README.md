# Paper

`ppopp/main.tex` is the camera-ready paper in the course's PPoPP 2026 format (acmart, `sigplan`).

- Every number in the text is a macro from `numbers.tex`, which `experiments/paper_numbers.py` generates from the
  records in `outputs/`; `./run.sh check` verifies it. Never edit `numbers.tex` by hand.
- `figures/*.pdf` are the typeset figures from `python experiments/paper_figs.py` (pgf backend; needs TeX with
  Libertine). `./run.sh figures` draws portable versions under `build/figures/` instead.
- `openreview.txt` is the plain-text abstract for the submission form; `experiments/paper_abstract.py --check`
  keeps it equal to the abstract in `main.tex`.
- Student IDs and e-mail addresses are not in the repository. Copy `ppopp/authors.local.tex.example` to
  `ppopp/authors.local.tex` (git-ignored) and fill it in before building the PDF to submit.

```bash
cd paper/ppopp && latexmk -g -pdf main.tex  # in place (-outdir breaks the bibliography path); -g also picks up a new authors.local.tex
bash paper/check_submission.sh              # tests, macros, abstract, build, page limit, front matter, fonts
```

The body, through the Conclusion, must end by page 10. The Workload Distribution section, the acknowledgments,
the references, and the appendices follow it.
