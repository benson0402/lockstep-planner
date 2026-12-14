# Lockstep

**Coupled, Deterministic Planning with Diffusion World Models**

Ting-Wei Lin · Hsiang-Sheng Huang · Jui-Yu Wang · Li-Lun Tseng

National Taiwan University, Parallel Programming, Fall 2026

Cosmos Policy proposes eight robot actions, imagines their futures and ranks them. Sampling noise can decide which action wins. Lockstep compares candidates under the same random draws. It uses two futures with one value each, batches the eight candidates and reuses observation tokens. Fixed batch shapes and pinned cuDNN algorithms make decisions repeatable on a fixed setup.

## Reproduce the results on CPU

Use macOS or Linux with Bash, Git and either [uv](https://docs.astral.sh/uv/) or Python 3.12 with venv and pip. Run from a fresh checkout. The default path needs no weights, CUDA, LaTeX or submodules.

```bash
git clone https://github.com/benson0402/lockstep-planner.git
cd lockstep-planner
./build.sh
./run.sh
./run.sh check
./run.sh figures
```

The build creates a local environment. The replay writes `build/results.json`. The checks run the CPU tests and compare the numerical macros with their sources. The last command draws seven figures as PNG and PDF in `build/figures/`. See [the evidence map](ARTIFACT.md) for data coverage and the scoring correction printed during verification.

## Measurements

Mean seconds per decision on the same 100 ALOHA confirmation states, eight candidates and one GPU per run. The batched official baseline generates actions serially and batches the future and value evaluations. Speedup divides the two means before rounding.

| GPU | Batched official | Lockstep | Speedup | Captured headroom, official → Lockstep | Exact replay |
|---|---:|---:|---:|---:|---:|
| RTX 3090 | 68.05 s | 12.88 s | 5.28× | 0.655 → 0.890 | 100/100 |
| RTX 5090 | 24.29 s | 4.68 s | 5.19× | 0.638 → 0.911 | 100/100 |
| H100 SXM | 12.07 s | 2.36 s | 5.11× | 0.640 → 0.916 | 100/100 |

For one state, captured headroom **C** is the reference score of the selected action minus the candidate mean, divided by the best score minus that mean. Random choice has expected C = 0. The best reference choice has C = 1. Each pipeline generates its own candidates in this table. Quality averages two seed sets. Exact replay compares a fresh process on the same GPU model, SM count and software stack.

- **Work per decision.** The schedule reduces 488 row-level transformer forwards to 128. With the same candidates on 140 states, mean C rises from 0.657 to 0.941. Common random numbers reduce pooled candidate-relative noise variance by 92.27%.
- **What coupling adds.** With 128 forwards and serial actions on a second RTX 3090, independent and shared seeds each cost 20.12 s. Sharing raises C by 0.206 (paired 95% bootstrap interval 0.137–0.276). Halving reaches 0.928 at 20.43 s, compared with 0.900 for the fixed schedule.
- **What execution adds.** A separate ten-state factorial study compares both schedules with action batching and sharing enabled. Lockstep retains 4.61×, 4.54× and 4.23× speedups. The H100 result of 5.79× uses the original batched baseline in that smaller study.
- **Scope.** C measures the planner’s model score. On 11 RoboCasa states with mixed outcomes, observed success was 0.32 with coupling, 0.33 with independent seeds and 0.40 with random choice. Closed-loop ALOHA success remains untested. CUDA Graphs and compiled execution were also untested.

## Rerun inference on an NVIDIA GPU

Use a Linux x86-64 CUDA host and one idle device. Archived setups used RTX 3090 (24 GB, 82 SMs, driver 595.99), RTX 5090 (32 GB, 170 SMs, 580.178) and H100 SXM (80 GB, 132 SMs, 550.127). Runs used Python 3.10, PyTorch 2.7.0+cu128 in eager mode, CUDA 12.8, cuDNN 9.7.1, FlashAttention 2.7.3, Transformer Engine 2.2 and bf16. The upstream lockfile supplies the GPU environment. The original installations used uv 0.8.12.

Obtain access to [Cosmos Predict2](https://huggingface.co/nvidia/Cosmos-Predict2-2B-Video2World) under its terms. Weights and demonstrations are downloaded separately. Run the following from the repository root.

```bash
./build.sh gpu
AL=third_party/cosmos-policy/.venv-aloha/bin
"$AL/hf" auth login
"$AL/python" experiments/fetch_aloha.py
./run.sh smoke
```

The smoke run exercises both planners and a fresh reference on state 040. It takes longer than a single decision because it also constructs the member pools. The full runs are independent.

| Command | Experiment | Output under `outputs/` |
|---|---|---|
| `./run.sh factorial trial1` | Four configurations on ten states in the original order | `ar15/rerun_factorial_trial1/` |
| `./run.sh confirm trial1` | 100 states, N = 8 and 16, then a separate process for reproducibility and sharing | `ar5/rerun_confirm_trial1_scale/` and `ar13/rerun_confirm_trial1_split/` |
| `./run.sh controls trial1` | Matched budget, fixed batch shape, selection gaps and schedule shifts | `rb1/rerun_controls_trial1/summary.json` plus intermediate AR10, AR13 and AR16 runs |

The initial 100-state AR10 pass alone took roughly 14, 5 and 2 GPU-hours respectively. Use a fresh label when changing hardware or software. Reusing a label resumes completed states for the long runs. Omit the label for a timestamp. The wrappers isolate new outputs from the measurements distributed with this release.

## Hardware and environment

Every run used one GPU with no other work on it, in PyTorch eager mode with bf16.

| GPU | Driver | Host | Used for |
|---|---|---|---|
| RTX 3090 (Ampere, 82 SMs, 24 GB) | 595.99 | not recorded | development, held-out and confirmation runs |
| Second RTX 3090 | 595.99 | Core i7-9700 (8 cores), 32 GB RAM, Linux 7.0 | cross-machine and SM-count checks, matched budget, split control |
| RTX 5090 (Blackwell, 170 SMs, 32 GB) | 580.178 | Core Ultra 7 265K (20 cores), 64 GB RAM, Linux 6.17 | cross-hardware runs, per-state seeds, i.i.d. reference |
| H100 SXM (Hopper, 132 SMs, 80 GB) | 550.127 | 2× Xeon Platinum 8480+ (112 cores), 2 TB RAM, Linux 4.18 | cross-hardware runs, kernel trace |

All machines ran Python 3.10.18 with PyTorch 2.7.0+cu128, cuDNN 9.7.1.26, cuBLAS 12.8.3.14, FlashAttention 2.7.3, Transformer Engine 2.2, NATTEN 0.21.0, Triton 3.3.0, xFormers 0.0.30 and NumPy 2.2.6, all pinned by the upstream lockfile; CUDA comes from the pip wheels, so no system toolkit is needed. The checkpoints were `nvidia/Cosmos-Policy-ALOHA-Predict2-2B` at revision `68e3f92`, `nvidia/Cosmos-Policy-ALOHA-Planning-Model-Predict2-2B` at `160f84b` and the tokenizer of `nvidia/Cosmos-Predict2-2B-Video2World` at `f50c09f`. `outputs/x0/<run>/environment.json` keeps the full record of each machine: packages, cuDNN and TF32 flags, checkpoint hashes and bf16 kernel checks against an fp64 CPU reference.

Future-stage condition sharing is a switch: `experiments/ar10_aloha_scale.py --share-future on|off|auto`. The archived runs keep it on. On the H100 it lowers C by 0.040, so `auto` turns it off there; this adds about 0.16 s per decision.

## Source map

| Component | Entry points |
|---|---|
| Batched planner and common random numbers | [Batching](experiments/ar2_aloha_lossless.py), [sampling](experiments/ar5_aloha_pool.py), [decision pipeline](experiments/ar10_aloha_scale.py) |
| Shared observation tokens and reproducibility | [Condition sharing](experiments/e7_cond_share.py), [fresh-process test](experiments/ar13_aloha_share_ablation.py), [batch dependence](experiments/x6_aloha_batch_kernels.py) |
| Timing and selection controls | [Factorial design](experiments/ar15_aloha_factorial.py), [equal budgets](experiments/ar16_aloha_baselines.py), [paired analysis](experiments/control_analysis.py) |
| Offline verification | [CPU replay](experiments/replay.py), [tests](tests/), [experiment catalog in Chinese](experiments/README.md) |
| Paper | [LaTeX source](paper/ppopp/main.tex), [build notes](paper/README.md) |

The GPU build checks out [Cosmos Policy](https://github.com/NVlabs/cosmos-policy/tree/18a2accadf4e7a3531e56754102af5a24d2316da) at the measured revision. [RoboCasa](https://github.com/moojink/robocasa-cosmos-policy/tree/edd9a328b3ec98050f42d194c1419307a79c4d87) is optional. Our code is released under the [MIT License](LICENSE). Upstream code, checkpoints and datasets remain subject to their own licenses.
