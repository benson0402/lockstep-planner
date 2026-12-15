# 實驗程式

各實驗的程式與原始執行指令。若要重跑，請用新的 run 名稱或獨立工作目錄，避免改寫封存的結果。

**環境安裝與快速重現見 [README](../README.md)，實驗與數據對照見 [ARTIFACT](../ARTIFACT.md)。**

## 環境摘要

| 項目 | 設定 |
|---|---|
| 官方程式碼 | `third_party/cosmos-policy`（git submodule，固定 commit `18a2acc`） |
| RoboCasa | `third_party/robocasa-cosmos-policy`（git submodule，固定 commit `edd9a32`） |
| 套件 | 官方 `uv.lock`：torch 2.7.0+cu128、flash-attn 2.7.3、transformer-engine 2.2、natten 0.21.0；uv 0.8.12；Python 3.10 |
| venv | LIBERO：`third_party/cosmos-policy/.venv`；RoboCasa：`third_party/cosmos-policy/.venv-robocasa`（robosuite 1.5.1、mujoco 3.2.6）；ALOHA：`third_party/cosmos-policy/.venv-aloha` |
| 開發用 GPU | RTX 3090 24 GB，sm_86；同時驅動顯示器 |

`common.py` 在匯入時自動處理兩件事：

- **`CUDA_HOME`**：機器上沒有 CUDA toolkit 時，transformer_engine 會找不到 `libnvrtc`；改指向 venv 內 pip 安裝的 `nvidia/` 函式庫。
- **`LIBERO_CONFIG_PATH`**：指向 `third_party/libero_config`，避免 LIBERO 匯入時互動詢問。

## 程式一覽

| 檔案 | 實驗 | 推論模式 | 用途 |
|---|---|---|---|
| `common.py` | — | — | 設定、模型載入、範例觀測、`StageTimer`（CUDA event＋NVTX）、`instrument_model` |
| `fastpath.py` | — | parallel | 無損加速：encode 一次（`EncodeCache`）、每候選噪聲、從 latent 讀 value、只 decode 勝出者 |
| `e0_smoke.py` | E0 | parallel | 載入、模型結構、單次決策、決定性 |
| `e1_stage_breakdown.py` | E1 | parallel | N=1 階段拆解、FLOPs、profiler、GEMM 微基準 |
| `e3_e2_bon.py` | E3＋E2 | parallel | 無損冗餘消除與批次化，N=1..16 |
| `e3f_causal_encode.py` | E3f | parallel | VAE encode 是否只需編條件 frame |
| `e5_feature_similarity.py` | E5 | parallel | 跨候選／跨步的 block 特徵相似度 |
| `e6_substitution.py` | E6 | parallel | 條件 frame 特徵替換的敏感度 |
| `e7_cond_share.py` | E7 | parallel | 條件 token 跨候選共用的實際加速 |
| `h0_value_discrimination.py` | H0-LIBERO | parallel＋AR value | LIBERO snapshot replay：value 能否分辨候選好壞 |
| `h0_robocasa.py` | H0-RoboCasa | parallel＋AR value | 同上，RoboCasa 版（檔名必須含 `robocasa`） |
| `ar0_aloha_planning.py` | AR0 | AR planning | 官方 ALOHA AR planning（`PolicyServer`）的成本、決定性與選擇基準 |
| `ar1_aloha_breakdown.py` | AR1 | AR planning | 各階段生成的 frame、sigma、FLOPs、kernel 組成；非官方配置的成本與一致性 |
| `ar1_libero_ar_cost.py` | AR1 | parallel＋AR 1+1 | LIBERO 上 PD 與 1+1 步 AR 的 Best-of-8 成本 |
| `ar2_aloha_lossless.py` | AR2 | AR planning | 去 decode、encode 一次（逐位元相同）與依步數批次化；和 AR0 比對保真度 |
| `pd_aloha_cost.py` | PD-ALOHA | parallel | PD Best-of-8 在 ALOHA（與 AR0 同觀測）上的官方、無損、批次、條件共用、減步成本 |
| `ar6_existing_methods.py` | AR6 | AR planning | 移植 MARS 殘差重用、cross-attention 跳算，和同成本減步比較保真度 |
| `c0_robocasa_dump.py` | C0 | parallel | 重播 H0-RoboCasa 存檔點，保存候選、PD 草稿影像、latent、相機參數 |
| `geobon_robocasa_score.py` | GeoBoN | — | GeoBoN 評分（原版：VGGT 估位姿；校正相機版：模擬器校正＋預測 proprio）；PD 草稿的離線評估 |
| `geobon_ar_robocasa.py` | GeoBoN-AR | 同 checkpoint AR | 為每個候選生成 3 個 AR 未來，驗證評分（真實影像），比較幾何、value、一致性評估器 |
| `h0_seed_debias.py` | H0 補充 | — | 讀 `snapshots.jsonl`：seed 一致性、扣除 seed 偏差後的選擇品質、成敗混合點上選中候選的成功率 |
| `div_robocasa.py` | DIV | parallel | RoboCasa 存檔點上調高候選多樣性（sigma_min 等），看 oracle 與平均成功率 |
| `splithalf_oracle.py` | split-half | — | 用一次後續挑最好的候選、另一次後續評估：Best-of-N headroom 能重現多少（條件 A） |
| `ar5_aloha_pool.py` | AR5 | AR planning | 成員池：每個觀測多組 8 候選 × 3 future × 5 value（官方 seed、CRN、全 1 步）；檔名必須含 `aloha` |
| `ar5_allocation.py` | AR5 | — | 離線：成本–捕獲率前緣（靜態子集、減步、CRN、SH、racing、篩選、候選數）、交叉驗證、線上 vs 離線對照 |
| `ar5_noise_model.py` | AR5 | — | 離線：捕獲率的高斯雜訊模型、future／value 兩階段變異分解與最佳配置 |
| `ar5_aloha_batchscale.py` | AR5 | AR planning | planning forward 的 batch 大小 vs 每列時間 |
| `ar5_aloha_adaptive.py` | AR5 | AR planning | 線上執行自適應／CRN 配置並量 wall-clock；`--ref-sets` 在同一個 process 內算參考成員組（held-out） |
| `ar7_aloha_batchinv.py` | AR7 | AR planning | batch invariance：同一列的 future／value 是否只取決於 batch 大小（位置、內容、大小分開測） |
| `ar8_aloha_action_stage.py` | AR8 | AR planning | action 階段批次化、條件共用、減步，接上 CRN planning 的端到端時間；所有候選共用噪聲的 planner 評價 |
| `ar9_aloha_future_share.py` | AR9 | AR planning | planning future 階段的觀測 frame 跨候選共用（`Planner.share_future`），計時與選擇品質 |
| `ar10_aloha_scale.py` | AR10 | AR planning | 大規模（obs 040–139）：官方候選的成員池、最終 pipeline（N=8、N=16）、全新 CRN 噪聲的共同評價 |
| `ar10_analysis.py` | AR10 | — | 官方 vs 最終 pipeline 的配對比較、分任務、時間、標準形狀不變性 |
| `ar11_aloha_cudnn_repro.py` | AR11 | AR planning | cudnn.benchmark 開／關各 5 個新 process，比較 action 是否逐位元相同 |
| `ar12_robocasa_crn.py` | AR12 | 同 checkpoint AR | RoboCasa 42 個存檔點：獨立 seed vs CRN 的雜訊結構、自我一致、選中候選的成功率 |
| `ar13_aloha_share_ablation.py` | AR13 | AR planning | AR10 的 100 個狀態：{S, A} × {crn0, crn1} × {future 共用, 不共用}；跨 process 重現；公平端到端比較 |
| `ar14_aloha_perf_flip.py` | AR14 | AR planning | FLOPs、達成的 TFLOP/s、決定性設定的時間成本；100 個狀態的批次形狀翻轉研究 |
| `ar15_aloha_factorial.py` | AR15 | AR planning | 隨機數耦合 × 條件耦合的 2×2 因子實驗（時間、峰值顯存） |
| `ar16_aloha_baselines.py` | AR16 | AR planning | 同預算 seed 消融、一步 future、CRN sequential halving、MARS 殘差重用與直接減步 |
| `x0_env_record.py` | X0（跨硬體 E0） | — | 記錄 GPU、套件、cuDNN 設定、checkpoint 雜湊，並以 fp64 CPU 參考值檢查 bf16 matmul、各 attention backend、TE Linear |
| `x1_aloha_steam_ab.py` | X1 | AR planning | 背景程式（Steam）開／關對計時的影響（只跑了「開」） |
| `x2_aloha_scaling.py` | X2（跨硬體 E4） | AR planning | `--part scaling`：N=4／8／16／32 的官方與 Lockstep；`--part s3x1`：CRN 2×1 vs 3×1 |
| `x3_aloha_lossless_sameproc.py` | X3 | AR planning | 同一個 process 內比較官方與無損路徑是否逐位元相同（`--cudnn official／fixed`） |
| `x4_aloha_profile.py` | X4（跨硬體 E7） | AR planning | kernel 層級 profiling：`--tool cupti`（torch.profiler）或 `--tool ncu`（NVTX range 供 Nsight Compute 篩選） |
| `run_gpu_queue.sh` | 跨硬體 | — | 在任一張 GPU 上依序重跑實驗，`GPU_TAG` 決定 run 名稱；群組 p0、p1、p2、quality、all |
| `rx1_aloha_aggregate.py` | 補做 X1 | — | 離線：per-state seed 三輪（`ar10_aloha_scale.py --per-state-seeds`）的 argmax 一致率、regret 比、captured，與共用 seed 的對照；`--drop` 做去掉單一狀態的敏感度 |
| `rx3_aloha_fig5_timing.py` | 補做 X3 | AR planning | Fig. 5 的每一條在同一批 10 個狀態（obs 040–049）上重量 action 與 planning 時間 |
| `rx4_aloha_reference_validity.py` | 補做 X4 | — | 離線：CRN 建的 reference 是否不偏；只用 i.i.d. 成員（`ar5_aloha_pool.py --sets iid0,iid1,iid2`）重建 reference 後的主要品質數字 |
| `x5_aloha_smcount.py` | X5（12/01，第二張 3090） | AR planning | 只改可用 SM 數：Lockstep final8 在 100 個確認狀態上，整張 GPU 兩次、MPS 50%／25% 各一次；`--compare` 比 action、分數、決策，並和隊友 3090 的 AR10 argmax 對照 |
| `run_x5_mps.sh` | X5 | — | 啟動 CUDA MPS（`.mps/`）、設定 active thread percentage，跑一次 `x5_aloha_smcount.py` |
| `x6_aloha_batch_kernels.py` | X6（12/01） | AR planning | 一次 value 步的 DiT forward 改 batch size 重跑：第一個分歧的模組、block 0 每個運算單獨的 batch invariance 與 CUDA kernel；`--rowwise` 讓 batch-variant 的小 GEMM 逐樣本計算 |
| `x7_aloha_rowwise_flip.py` | X7（12/01） | AR planning | 決策層級：X6 的小 GEMM 改成逐樣本後，CRN 2×1 在 chunk 1、2、4、8、16 的分數是否逐位元相同（對照未修改的 chunk 1、8），並量 chunk 8 的計分時間 |
| `rx5_crossmachine.py` | RX5（12/01） | — | 離線：兩台機器的 AR10 `pipeline.jsonl` 逐位元比較（本機 3090 `local3090` vs 隊友 3090 `scale`） |
| `control_analysis.py` | RB1（第二張 3090） | — | 離線：彙整 `./run.sh controls` 的輸出（AR13 split control 與逐列比對、AR16 同預算四種配置、依參考前兩名差距分組、短 schedule 的分數位移）→ `outputs/rb1/<tag>/summary.json` |
| `replay.py` | 重現 | — | 離線、不需 CUDA：從封存的量測重算 README 的表格與對照（`./run.sh`）→ `build/results.json` |
| `fetch_aloha.py` | 安裝 | — | 取得 NVIDIA 模型授權後，下載 Cosmos Predict2 tokenizer、ALOHA policy／planning checkpoint 與示範資料 |
| `paper_figs.py` | 論文 | — | 讀 AR5／AR8／AR10／AR14（三張 GPU）的輸出，經 pgf＋pdflatex 畫 `paper/figures/`（印刷尺寸、字體 ≥ 8 pt） |
| `paper_numbers.py` | 論文 | — | 從實驗輸出產生 `paper/numbers.tex`（論文中所有數字與表格列） |
| `paper_abstract.py` | 論文 | — | 從 `paper/ppopp/main.tex` 的摘要產生 `paper/openreview.txt`（純文字；`--check` 只比對） |

## CPU 測試

分析程式（AR5 的配置重播與 captured、高斯選擇模型、兩階段分解、AR10／X1 的一致率與 regret、`paper_numbers.py`）與論文數據的一致性，可以在沒有 GPU、權重與 submodule 的機器上檢查：

```bash
python -m pip install -r tests/requirements.txt   # numpy、pytest、matplotlib
python -m pytest tests                             # 在 repo 根目錄
```

`tests/test_paper_sources.py` 會確認`paper/numbers.tex` 與 `outputs/` 一致（等同 `paper_numbers.py --check`），並在不需要 TeX 的情況下把每張圖畫一次（缺輸入檔時失敗、檢查印刷寬度）。

## 執行

```bash
PY=third_party/cosmos-policy/.venv/bin/python
$PY experiments/e0_smoke.py
$PY experiments/e1_stage_breakdown.py
$PY experiments/e3_e2_bon.py                # 約 15 分鐘
$PY experiments/e3f_causal_encode.py
$PY experiments/e5_feature_similarity.py    # N=8，3 組 seed
$PY experiments/e6_substitution.py
$PY experiments/e7_cond_share.py
$PY experiments/h0_value_discrimination.py --tasks 0-9 --episodes 0 --cont-seeds 195,196 --run libero10_ep0   # 約 4 小時
$PY experiments/h0_value_discrimination.py --run libero10_ep0 --analyze-only

RC=third_party/cosmos-policy/.venv-robocasa/bin/python
# 篩選：24 個任務 × 2 個場景的官方 N=1 基準成功率（約 45 分鐘）
$RC experiments/h0_robocasa.py --episodes 0,20 --max-snaps 0 --no-ar --run robocasa_screen \
    --tasks PnPCounterToCab,PnPCabToCounter,PnPCounterToSink,PnPSinkToCounter,PnPCounterToMicrowave,PnPMicrowaveToCounter,PnPCounterToStove,PnPStoveToCounter,OpenSingleDoor,CloseSingleDoor,OpenDoubleDoor,CloseDoubleDoor,OpenDrawer,CloseDrawer,TurnOnStove,TurnOffStove,TurnOnSinkFaucet,TurnOffSinkFaucet,TurnSinkSpout,CoffeeSetupMug,CoffeeServeMug,CoffeePressButton,TurnOnMicrowave,TurnOffMicrowave
# H0 正式實驗：7 個成敗混合任務（約 11 小時，可中斷續跑）
$RC experiments/h0_robocasa.py --episodes 0,20 --cont-seeds 195,196 --max-snaps 3 --run robocasa_h0 \
    --tasks PnPCounterToCab,OpenDrawer,TurnOnSinkFaucet,PnPSinkToCounter,TurnOffSinkFaucet,PnPCabToCounter,PnPStoveToCounter
$RC experiments/h0_robocasa.py --run robocasa_h0 --analyze-only
$RC experiments/h0_seed_debias.py outputs/h0/robocasa_h0/snapshots.jsonl   # 扣除 seed 偏差
```

```bash
AL=third_party/cosmos-policy/.venv-aloha/bin/python
$AL experiments/ar0_aloha_planning.py --n-obs 20 --repeat 2 --run base20       # 約 65 分鐘
$AL experiments/ar1_aloha_breakdown.py --run main --n-obs 10 --n-obs-paper 3    # 約 25 分鐘，需要 base20
$PY experiments/ar1_libero_ar_cost.py --repeats 5
$AL experiments/ar2_aloha_lossless.py --run main --n-obs 20 --modes serial_lossless,batched_fv,batched,batched_b8:10,batched_merge12:3   # 約 90 分鐘
```

```bash
$AL experiments/pd_aloha_cost.py --run main --n-obs 20                         # 需要 ar0/base20
$AL experiments/ar6_existing_methods.py --run main --n-obs 20                  # 約 3.5 小時，需要 ar0/base20
RC=third_party/cosmos-policy/.venv-robocasa/bin/python
$RC experiments/c0_robocasa_dump.py --h0-run robocasa_h0 --run h0_replay       # 需要 h0/robocasa_h0
HF_HUB_OFFLINE=1 $RC experiments/geobon_ar_robocasa.py --run h0 --phase all    # 約 35 分鐘，需要 c0/h0_replay
$PY experiments/splithalf_oracle.py --div outputs/div/mixed11/outcomes.jsonl outputs/div/mixed11_b/outcomes.jsonl
```

```bash
# AR5：AR planning 的 ensemble 計算分配（ALOHA）
export HF_HUB_OFFLINE=1
$AL experiments/ar5_aloha_pool.py --run pool --n-obs 20 --sets off0,off1,off2,off3,crn0,crn1,s1off0,s1off1   # 約 2.2 小時
$AL experiments/ar5_aloha_pool.py --run pool --n-obs 20 --add --sets crn2,crn3,s1crn0,s1crn1               # 約 55 分鐘
$PY experiments/ar5_allocation.py --run pool                    # 離線前緣，數秒
$PY experiments/ar5_noise_model.py --run pool                   # 雜訊模型，約 10 分鐘
$AL experiments/ar5_aloha_batchscale.py --run batchscale         # 約 5 分鐘
$AL experiments/ar5_aloha_adaptive.py --run online --n-obs 20 \
    --policies official,static:012:01234:crn0,static:01:0:crn0,static:0:0:crn0,static:01:0:crn0:6,static:01:0:crn0:4,static:01:0:s1crn0,static:0:0,race:cheap_first:2.0:crn0
$PY experiments/ar5_allocation.py --run pool --online online     # 線上 vs 成本模型
# held-out（obs 020–039）：同一個 process 內線上執行＋參考成員組，關掉 cudnn.benchmark（約 2.6 小時）
$AL experiments/ar5_aloha_adaptive.py --run heldout --n-obs 40 --start 20 --cudnn-fixed \
    --ref-sets off0,off1,crn0,crn1,crn2,crn3,s1crn0 \
    --policies official,static:0:0,static:0:0:crn0,static:01:0:crn0,static:01:0:s1crn0,race:cheap_first:2.0:crn0,static:01:0:crn0:6,static:01:0:crn0:4
$PY experiments/ar5_allocation.py --run heldout                  # held-out 的離線重播
$AL experiments/ar7_aloha_batchinv.py --run main --n-obs 5         # batch invariance，約 15 分鐘
$AL experiments/ar8_aloha_action_stage.py --run main --n-obs 10    # action 階段＋CRN 端到端
$AL experiments/ar9_aloha_future_share.py --run main --n-obs 10    # future 階段條件共用，約 12 分鐘
$PY experiments/paper_figs.py                                     # 論文圖表 → paper/figures/
$PY experiments/paper_numbers.py                                  # 論文數字 → paper/numbers.tex
HF_HUB_OFFLINE=1 $RC experiments/ar12_robocasa_crn.py --run main      # RoboCasa CRN，約 50 分鐘
HF_HUB_OFFLINE=1 $AL experiments/ar13_aloha_share_ablation.py --run main  # future 共用消融，約 2 小時
# 控制組：加 --split-control 另算「1＋7 列、不共用」，analyze 會報 split_control_same_selection，分開共用與批次形狀的效果。
# 第二張 3090 已跑（ar13/l3090rb_split）；完整的對照流程是 ./run.sh controls，CPU 上用 control_analysis.py --tag l3090rb 彙整
HF_HUB_OFFLINE=1 $AL experiments/ar14_aloha_perf_flip.py --run main  # 效能特性＋形狀翻轉，約 1.7 小時
HF_HUB_OFFLINE=1 $AL experiments/ar15_aloha_factorial.py --run main  # 2×2 因子實驗，約 30 分鐘
# 加 --batched-cells：另量「action 批次化、不共用」的官方與 CRN（全批次化 baseline）；預設會 warm up 全部格子、輪換順序（--legacy-order 重現舊流程）
HF_HUB_OFFLINE=1 $AL experiments/ar16_aloha_baselines.py --run main  # 10 個確認狀態 × 2 組 seed，可續跑
$PY experiments/ar16_aloha_baselines.py --run main --summarize      # 從每個狀態的 JSON 重算配對統計
$PY experiments/ar5_noise_model.py --run scale --two-stage-only   # 每個狀態的兩階段分解
for t in 1 2 3 4 5; do for m in official fixed; do $AL experiments/ar11_aloha_cudnn_repro.py --mode $m --tag $t; done; done
$AL experiments/ar11_aloha_cudnn_repro.py --compare                # cudnn 受控實驗，約 20 分鐘
# 分開兩個 cuDNN 開關（只關 benchmark、deterministic 維持 False）：同樣的迴圈把 official/fixed 換成 nobench，再 --compare
$AL experiments/ar10_aloha_scale.py --run scale --n-obs 140 --start 40   # 100 個狀態，約 14 小時，可續跑
# future 階段的條件共用可依 GPU 開關：--share-future on|off|auto（auto 在 H100 上關掉）。封存的紀錄都是 on，其他設定請用新的 --run 名稱
$PY experiments/ar10_analysis.py --run scale                       # 另存 official_majority.json（官方 majority_mean 重播）
$PY experiments/ar5_allocation.py --run scale --runs scale          # 確認集 100 個狀態 → allocation_scale.json
$PY experiments/ar5_noise_model.py --run scale --alloc allocation_scale.json   # 確認集上的高斯模型
$PY experiments/ar5_allocation.py --run scale --runs pool heldout scale # 140 個狀態合併的前緣
```

補充實驗：

```bash
AL=third_party/cosmos-policy/.venv-aloha/bin/python
export HF_HUB_OFFLINE=1
# X4（RTX 5090）：在 AR10 的成員池補三組 i.i.d. 成員（每個 (狀態, 候選, future, value) 各自的 seed），約 2 小時
$AL experiments/ar5_aloha_pool.py --run r5090_scale --start 40 --n-obs 140 --add --sets iid0,iid1,iid2 --cudnn-fixed
$AL experiments/rx4_aloha_reference_validity.py --run r5090_scale --out r5090        # 離線，數分鐘
# X1（RTX 5090）：每個狀態各自的 base seed，三輪，每輪約 2.5 小時，可續跑
for K in 0 1 2; do
  $AL experiments/ar10_aloha_scale.py --run r5090_x1r$K --start 40 --n-obs 140 --pool-sets off0,crn0 \
      --per-state-seeds --replicate $K --no-n16
done
$AL experiments/rx1_aloha_aggregate.py --runs r5090_x1r0,r5090_x1r1,r5090_x1r2 --baseline r5090_scale --out r5090
# X3（RTX 3090）：Fig. 5 的各條在同一批狀態上重量，再量未修改的官方程式
$AL experiments/rx3_aloha_fig5_timing.py --run main_x3 --start 40 --n-obs 10 --repeats 5
$AL experiments/ar0_aloha_planning.py --n-obs 10 --start 40 --repeat 2 --warmup 1 --run main_x3_unmod
# X8、X2(a)（H100）：100 個確認狀態的品質與決定性，以及 CUPTI profiling
GPU_TAG=rh100b bash experiments/run_gpu_queue.sh quality
$AL experiments/x4_aloha_profile.py --run rh100b --tool cupti
```

輸出寫到 `outputs/<實驗>/`，長時間實驗的 log 放 `logs/`，新產生的檔案預設不進 git。

AR16 讀取 AR10 的 `outputs/ar5/scale/obs_*.npz` 與 `pipe_*.npz`，先驗證候選 action
逐位元一致，再重用獨立的參考評分。以相同參數重跑會從第一個尚未完成的狀態接續。只重跑計時對照
或同預算對照時，可用 `--suite engineering` 或 `--suite matched` 搭配新的 `--run`。

## 量測規則

- 每組設定先 warmup，再重複量測；報 mean／p50／p95。
- GPU 時間用 CUDA event，host 時間用 `perf_counter`；每個階段同時有 NVTX range，可直接用 `nsys` 看時間軸。
- 每次結果都記錄 GPU 狀態（`nvidia-smi` 的頻率、溫度、功耗、其他程序）。開發用的卡同時驅動顯示器，數值會受桌面負載影響。
- 計時實驗期間 GPU 上不能有其他實驗。
- 加速版本一律和官方實作比對輸出（action、value、勝出者），並以官方批次化本身的數值誤差為底線。
