# Reproduction and data coverage

## What the CPU can verify

Run `./build.sh`, then `./run.sh`, `./run.sh check` and `./run.sh figures`. The pipeline deliberately keeps three populations distinct.

1. **140 states with the same candidates.** The replay reads per-state entries in `ar5/scale/allocation_pool_heldout_scale.json`, giving each state equal weight. Averaging individual decisions would give development states extra weight. The noise statistic is one minus the ratio of coupled to shifted single-member relative variances.
2. **100 confirmation states, IDs 040–139.** Recompute times from AR10 records. Official time adds serial action and off0 planning. Lockstep time adds shared action and eight-row final planning. The extra candidate set, reference and alternative seeds are excluded. The optional speedup intervals in `build/results.json` resample paired states 10,000 times (seed 38). They do not capture cluster variability or dependence among states from the same episode. AR13 supplies two-seed quality and cross-process reproducibility summaries.
3. **Ten-state factorial.** AR15 isolates scheduling from batching and condition sharing. Only configuration summaries are archived. The published ordering warms the CRN arms first. Use `./run.sh factorial` for this order. A direct call to `ar15_aloha_factorial.py` without `--legacy-order` warms all arms and rotates them.

## Additional controls on a second RTX 3090

The 100 files in `outputs/ar16/l3090rb/obs_*.json` store four schedules × two repeats per state. The replay checks all 800 trials, adds each measured action and planning time, averages repeats within states, and regenerates the paired bootstrap intervals. All four arms spend 128 forwards. Latencies include serial action generation. They are separate from the fully optimized AR10 timings.

The AR13 split control fixes candidates, seeds, row order and the 1+7 execution shape. Its archived selection agreements yield 107 changes in 400 decisions for sharing alone and 17 for shape alone. The per-candidate scores (`ar13/l3090rb_split/scores_*.npz`) and that run's member pools (`ar5/l3090rb_scale/*.npz`), about 6 MB together, are included, so `python experiments/control_analysis.py --tag l3090rb` recomputes `outputs/rb1/l3090rb/summary.json` on a CPU: the paired quality delta, the top-two gap analysis, the score shift diagnostics and a per-row check (outside the reference row, the 1+7 split gives the same scores as the 8-row batch, bitwise, in all 400 decisions). `./run.sh controls` regenerates the tensors on a GPU.

## Provenance and limits

- The original 3090 `scale/pipeline.jsonl` used a raw mean for the official choice. The later `l3090rb_scale` run retained both raw and official majority-mean choices. Before using the second run for agreement and regret, the replay checks the same tasks, reference statistics, both raw choices, coupled choices and their scores on every state. It also checks the corrected two-seed mean against AR13. Neither archive is overwritten.
- The older `allocation_scale.json` differs on three official state scores. The macro generator uses the corrected rows 40–139 of the combined allocation file and announces the correction. The missing RTX 5090 CUPTI trace is excluded along with its twelve unsupported macros. The H100 trace and the RTX 5090 throughput sweep are separate records. The release checks numerical macros with `--strict` and accepts no carried values.
- Full model weights, videos, the other member pools and profiler dumps are outside this release. The paper source is in `paper/`; student IDs and e-mail addresses stay in a git-ignored file (`paper/ppopp/authors.local.tex`), and the built PDF is not tracked. CPU verification does not run inference. The portable figures use Matplotlib fonts. For typeset figures, install pdfLaTeX with Libertine, newtx, zi4 and Poppler, then run `python experiments/paper_figs.py` in the CPU environment.

## Evidence map

Paths in the records column are relative to `outputs/`. Scripts are under `experiments/`.

| Paper element | Records in `outputs/` | Produced by (GPU) | Analysed by (CPU) |
|---|---|---|---|
| Fig. 2, Section 3.1 (throughput vs. batch size, FLOPs) | `ar14/{main,r5090,rh100}/perf.json` | `ar14_aloha_perf_flip.py` | `paper_figs.py` |
| Section 3.1 H100 kernel trace | `x4/rh100b/cupti.json` | `x4_aloha_profile.py --tool cupti` | `paper_numbers.py` |
| Table 1, Section 3.2 (noise structure) | `ar5/{pool,heldout,scale}/allocation*.json`, `ar12/main/summary.json` | `ar5_aloha_pool.py`, `ar10_aloha_scale.py`, `ar12_robocasa_crn.py` | `ar5_allocation.py` |
| Section 4.2 (two-stage rule), Fig. 6 in Appendix C (selection model) | `ar5/*/two_stage.json`, `ar5/*/noise_model.json` | (member pools above) | `ar5_noise_model.py` |
| Fig. 3, Table 2 (cost–quality of replayed configurations) | `ar5/{pool,heldout,scale}/allocation*.json` | `ar5_aloha_pool.py`, `ar10_aloha_scale.py` | `ar5_allocation.py` |
| Section 5.2 and Appendix F (i.i.d. reference) | `rx4/r5090/summary.json` | `ar5_aloha_pool.py --sets iid0,iid1,iid2` | `rx4_aloha_reference_validity.py` |
| Fig. 4 (latency breakdown, 10 states) | `rx3/main_x3/summary.json`, `ar0/main_x3_unmod/summary.json` | `rx3_aloha_fig5_timing.py`, `ar0_aloha_planning.py` | `paper_figs.py` |
| Table 3 (2×2 factorial, three GPUs) | `ar15/{main,r5090,rh100}/summary.json` | `ar15_aloha_factorial.py` | `paper_numbers.py` |
| Section 5.3 end-to-end quality, argmax agreement, regret | `ar5/{scale,r5090_scale,rh100b_scale}/pipeline.jsonl`, `ar10_summary.json`, `ar13/*/summary.json` | `ar10_aloha_scale.py`, `ar13_aloha_share_ablation.py` | `ar10_analysis.py`, `rx1_aloha_aggregate.py` |
| Section 5.3 per-state seeds | `rx1/r5090/summary.json` | `ar10_aloha_scale.py --per-state-seeds` | `rx1_aloha_aggregate.py` |
| Table 4, Section 5.3 (matched budget on all 100 states, top-two gap, score shift) | `rb1/l3090rb/summary.json` from `ar16/l3090rb/`, `ar5/l3090rb_scale/` | `./run.sh controls` | `control_analysis.py`, `replay.py`, `paper_numbers.py` |
| Table 6 in Appendix D (ten-state baselines, MARS) | `ar16/{main,r5090,rh100b}/summary.json` | `ar16_aloha_baselines.py` | `ar16_aloha_baselines.py --summarize` |
| Section 5.4 (condition sharing, split control, H100 switch) | `ar13/{main,r5090,rh100b}/summary.json`, `ar8/main/summary.json`, `ar5/{scale,r5090_scale,rh100b_scale}/pipeline.jsonl` (reference-row check), `rb1/l3090rb/summary.json` from `ar13/l3090rb_split/`, `ar15/rh100/summary.json` | `ar13_aloha_share_ablation.py [--split-control]`, `ar8_aloha_action_stage.py` | `control_analysis.py`, `paper_numbers.py` |
| Table 5, Fig. 7 in Appendix E (determinism) | `ar14/*/summary.json`, `ar11/*/summary.json`, `ar7/*/summary.json` | `ar14_aloha_perf_flip.py`, `ar11_aloha_cudnn_repro.py`, `ar7_aloha_batchinv.py` | `paper_figs.py`, `paper_numbers.py` |
| Table 5 last two rows, Section 5.5 and determinism appendix (second RTX 3090; SM count under MPS; batch-variant GEMMs; per-sample small GEMMs) | `x5/local3090/summary.json`, `rx5/local3090_vs_scale.json`, `ar5/local3090/pipeline.jsonl`, `x6/local3090/summary*.json`, `x7/local3090/summary.json` | `x5_aloha_smcount.py`, `run_x5_mps.sh`, `ar10_aloha_scale.py --run local3090`, `x6_aloha_batch_kernels.py [--rowwise]`, `x7_aloha_rowwise_flip.py --limit 0` | `x5_aloha_smcount.py --compare`, `rx5_crossmachine.py`, `paper_numbers.py` |
| Section 5.6 RoboCasa | `ar12/main/summary.json`; the split-half record is not included | `ar12_robocasa_crn.py` | `splithalf_oracle.py` |
| Appendix A, Fig. 5 (scaling with N) | `x2/{r5090,rh100}/summary.json` | `x2_aloha_scaling.py --part scaling` | `paper_figs.py` |
| Section 8 (CUDA Graphs estimate) | `ar15/rh100/summary.json`, `x4/rh100b/cupti.json` | — | `paper_numbers.py` |


## Additional environments

For the RoboCasa simulation, initialize both submodules, then create a separate environment. The simulator downloads several GB of assets.

```bash
git submodule update --init
(cd third_party/cosmos-policy && UV_PROJECT_ENVIRONMENT=.venv-robocasa uv sync --frozen --extra cu128 --group robocasa --python 3.10)
RC=third_party/cosmos-policy/.venv-robocasa/bin/python
uv pip install --python "$RC" --no-deps -e third_party/robocasa-cosmos-policy
uv pip install --python "$RC" lxml
"$RC" third_party/robocasa-cosmos-policy/robocasa/scripts/setup_macros.py
"$RC" third_party/robocasa-cosmos-policy/robocasa/scripts/download_kitchen_assets.py
```

Run H0, C0 and AR12 in that order using the [experiment catalog](experiments/README.md). The optional LIBERO experiments use `uv sync --frozen --extra cu128 --group libero --python 3.10` inside the Cosmos Policy submodule. For manual commands in the catalog, choose new output labels or use a disposable checkout to avoid overwriting saved summaries.
