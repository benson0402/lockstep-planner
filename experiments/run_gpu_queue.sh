#!/usr/bin/env bash
# 跨硬體實驗佇列：在任一張 GPU 上依序重跑 Lockstep 的實驗，run 名稱由 GPU_TAG 決定（例如 r5090、rh100）。
# 每步的 log 在 logs/<GPU_TAG>_<step>.log，進度寫在 logs/<GPU_TAG>_queue.status。
#
#   GPU_TAG=rh100 nohup bash experiments/run_gpu_queue.sh p0 p1 > logs/rh100_queue.log 2>&1 &
#   GPU_TAG=rh100 bash experiments/run_gpu_queue.sh ar15 x2scaling     # 只跑指定步驟
#
# 群組：
#   p0      x0 ar14perf batchscale ar15            環境、計算特性（E1）、2×2 因子（E3）
#   p1      ar8 x2scaling ar7 ar11                 Figure 5 C–F（E2）、N 擴展（E4）、batch invariance 與 cudnn（E6）
#   p2      ar0 ar2 x3                             Figure 5 A、B（E2）、無損在同一個 process 內成立
#   quality ar10 ar13 ar14flip ar16 x2s3x1         100 個狀態的品質實驗（E5、E6、E8），5090 上約 7 小時
#   all     p0 p1 p2 quality
#   followup ar15b ar11nobench ar13split           12/01 審稿後的補量：
#                                                  全批次化官方 baseline、分開 cuDNN 兩個開關、共用 vs. 1＋7 批次形狀
#                                                  （3090 的 run 名稱是 main／scale，佇列會拒絕；在 3090 上照 experiments/README.md 手動跑）
#
# 5090 的結果（GPU_TAG=r5090）是依序跑 ar14perf batchscale ar15 ar8 x2scaling ar7 ar0 ar2 ar10 ar13 ar14flip ar16
# x2s3x1 ar11 x3 得到的；當時 batchscale 的 future 只到 B=16（run r5090_batchscale），之後以新版補跑成
# r5090_batchscale_v2。x0 是另外手動執行的。
#
# 注意：多數實驗腳本的 --run 預設是 main，也就是 3090 的結果（有進 git）。這裡一律明確傳 --run，
# 並拒絕和 3090 run 名稱相同的 GPU_TAG。
set -u
cd "$(dirname "$0")/.."

TAG=${GPU_TAG:-}
case "$TAG" in
  "") echo "請設定 GPU_TAG（例如 GPU_TAG=rh100）" >&2; exit 2 ;;
  main|scale|pool|heldout|batchscale|base20|smoke|online) echo "GPU_TAG=$TAG 和 3090 的 run 名稱相同，會覆蓋原結果" >&2; exit 2 ;;
esac
[ $# -eq 0 ] && { echo "請指定群組或步驟，例如 p0 p1" >&2; exit 2; }

AL=third_party/cosmos-policy/.venv-aloha/bin/python
export HF_HUB_OFFLINE=1
STATUS=logs/${TAG}_queue.status
mkdir -p logs

# 展開群組
STEPS=()
for x in "$@"; do
  case $x in
    p0)      STEPS+=(x0 ar14perf batchscale ar15) ;;
    p1)      STEPS+=(ar8 x2scaling ar7 ar11) ;;
    p2)      STEPS+=(ar0 ar2 x3) ;;
    quality) STEPS+=(ar10 ar13 ar14flip ar16 x2s3x1) ;;
    all)     STEPS+=(x0 ar14perf batchscale ar15 ar8 x2scaling ar7 ar11 ar0 ar2 x3 ar10 ar13 ar14flip ar16 x2s3x1) ;;
    followup) STEPS+=(ar15b ar11nobench ar13split) ;;
    *)       STEPS+=("$x") ;;
  esac
done
echo "$(date '+%F %T') QUEUE START tag=$TAG steps=[${STEPS[*]}] commit=$(git rev-parse --short HEAD)" | tee -a $STATUS

failed=()
run() {  # run <step> <cmd...>
  local name=$1; shift
  echo "$(date '+%F %T') START $name: $*" | tee -a $STATUS
  nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,memory.used --format=csv,noheader >> logs/${TAG}_$name.log
  "$@" >> logs/${TAG}_$name.log 2>&1
  local rc=$?
  echo "$(date '+%F %T') END   $name rc=$rc" | tee -a $STATUS
  [ $rc -ne 0 ] && failed+=("$name")
  return $rc
}
has_failed() { local x; for x in "${failed[@]:-}"; do [ "$x" = "$1" ] && return 0; done; return 1; }
need() {  # need <file> <step>：前置輸出不存在就跳過
  [ -e "$1" ] && return 0
  echo "$(date '+%F %T') skip $2 (missing $1)" | tee -a $STATUS
  return 1
}

for s in "${STEPS[@]}"; do
  case $s in
    x0)         run x0         $AL experiments/x0_env_record.py --run $TAG ;;
    ar14perf)   run ar14perf   $AL experiments/ar14_aloha_perf_flip.py --run $TAG --part perf ;;
    batchscale) run batchscale $AL experiments/ar5_aloha_batchscale.py --run ${TAG}_batchscale_v2 ;;
    ar15)       run ar15       $AL experiments/ar15_aloha_factorial.py --run $TAG ;;
    ar8)        run ar8        $AL experiments/ar8_aloha_action_stage.py --run $TAG --n-obs 10 ;;
    x2scaling)  run x2scaling  $AL experiments/x2_aloha_scaling.py --run $TAG --part scaling ;;
    ar7)        run ar7        $AL experiments/ar7_aloha_batchinv.py --run $TAG --n-obs 5 ;;
    ar11)       for t in 1 2 3 4 5; do for m in official fixed; do
                  run ar11_${m}_$t $AL experiments/ar11_aloha_cudnn_repro.py --run $TAG --mode $m --tag $t; done; done
                run ar11compare $AL experiments/ar11_aloha_cudnn_repro.py --run $TAG --compare ;;
    ar0)        run ar0        $AL experiments/ar0_aloha_planning.py --n-obs 20 --repeat 2 --run ${TAG}_base20 ;;
    ar2)        need outputs/ar0/${TAG}_base20/decisions.jsonl ar2 || continue
                run ar2 $AL experiments/ar2_aloha_lossless.py --run $TAG --n-obs 20 --official-run ${TAG}_base20 \
                  --modes serial_lossless,batched_fv,batched,batched_b8:10,batched_merge12:3 ;;
    x3)         for m in official fixed; do
                  run x3_$m $AL experiments/x3_aloha_lossless_sameproc.py --run $TAG --cudnn $m; done ;;
    ar10)       run ar10 $AL experiments/ar10_aloha_scale.py --run ${TAG}_scale --n-obs 140 --start 40 \
                  && run ar10analysis $AL experiments/ar10_analysis.py --run ${TAG}_scale ;;
    ar13)       need outputs/ar5/${TAG}_scale/ar10_summary.json ar13 || continue
                run ar13 $AL experiments/ar13_aloha_share_ablation.py --run $TAG --ar10-run ${TAG}_scale \
                  && run ar13analyze $AL experiments/ar13_aloha_share_ablation.py --run $TAG --ar10-run ${TAG}_scale --analyze ;;
    ar14flip)   need outputs/ar13/$TAG/summary.json ar14flip || continue
                run ar14flip $AL experiments/ar14_aloha_perf_flip.py --run $TAG --part flip --ar10-run ${TAG}_scale --ar13-run $TAG \
                  && run ar14analyze $AL experiments/ar14_aloha_perf_flip.py --run $TAG --analyze --ar10-run ${TAG}_scale --ar13-run $TAG ;;
    ar16)       need outputs/ar5/${TAG}_scale/ar10_summary.json ar16 || continue
                run ar16 $AL experiments/ar16_aloha_baselines.py --run $TAG --reference-run ${TAG}_scale \
                  && run ar16summ $AL experiments/ar16_aloha_baselines.py --run $TAG --reference-run ${TAG}_scale --summarize ;;
    x2s3x1)     need outputs/ar5/${TAG}_scale/ar10_summary.json x2s3x1 || continue
                run x2s3x1 $AL experiments/x2_aloha_scaling.py --run $TAG --part s3x1 --ar10-run ${TAG}_scale ;;
    ar15b)      run ar15b      $AL experiments/ar15_aloha_factorial.py --run ${TAG}_batched --batched-cells ;;
    ar11nobench) for t in 1 2 3 4 5; do
                  run ar11_nobench_$t $AL experiments/ar11_aloha_cudnn_repro.py --run $TAG --mode nobench --tag $t; done
                run ar11compare $AL experiments/ar11_aloha_cudnn_repro.py --run $TAG --compare ;;
    ar13split)  need outputs/ar5/${TAG}_scale/ar10_summary.json ar13split || continue
                run ar13split $AL experiments/ar13_aloha_share_ablation.py --run ${TAG}_split --ar10-run ${TAG}_scale --split-control \
                  && run ar13splitanalyze $AL experiments/ar13_aloha_share_ablation.py --run ${TAG}_split --ar10-run ${TAG}_scale --analyze ;;
    wait:*)     pid=${s#wait:}; echo "$(date '+%F %T') WAIT pid $pid" | tee -a $STATUS
                while kill -0 $pid 2>/dev/null; do sleep 20; done
                echo "$(date '+%F %T') END   wait:$pid (exit status not available)" | tee -a $STATUS ;;
    *) echo "unknown step $s" | tee -a $STATUS; failed+=("$s") ;;
  esac
done
echo "$(date '+%F %T') QUEUE DONE tag=$TAG failed=[${failed[*]:-}]" | tee -a $STATUS
