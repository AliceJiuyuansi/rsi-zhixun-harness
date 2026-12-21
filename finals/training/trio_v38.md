# lora_ver38 复现

[算法报告](../records/lora_ver38.md) · [LoRA 训练记录](../records/lv38-abc-fleet-r16-e3-s3829.md)

在当前提交的 finals 下运行。实验环境为 Python 3.11.18、NumPy 1.26.4、官方现场赛 v4 SDK 1.0.10。DATA 指向官方公开数据根目录，CHECKPOINTS 包含按官方配置从零训练的 fit-A、fit-B、fit-C。OUT 使用仓库外空目录。R7 指向队内保留的基线目录，包含原始 R7.zip、policy 下的 audit.json 和 meta.json、以及 paired 下的完整回放。私有依赖不放入公开仓库。仅构建、预检和公开设备留出无需旧策略面板。

## 构建和工业模型检查

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BASELINE_CPU_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT/trio"
python package.py all
(cd dist && sha256sum -c ../SHA256SUMS)
python check_inputs.py "$DATA" "$CHECKPOINTS"
python training/bench_response_v38.py "$DATA" > "$OUT/cold.json"
python training/start_v38.py "$DATA" > "$OUT/zip-check.json"
python training/bench_rate_v38.py "$DATA" "$OUT/rate-final.json"
python training/check_ab_v38.py "$DATA" "$R7/R7.zip" > "$OUT/ab.json"
python training/bench_random_v34.py "$DATA" "$OUT/reference" --make-baseline --workers 5
for spec in arrival rate; do
    python training/bench_random_v34.py "$DATA" "$OUT/$spec" --reference "$OUT/reference" \
        --candidate v38 --initial clock --update "$spec" --workers 5
done
```

完整回放可直接复用已经核对起点及释放计划的 v33 reference。所有历史测试脚本按 [ver37 环境步骤](trio_v37.md)运行。本次在支持 Haswell 指令的主机上仅对测试脚本设置 OPENBLAS_CORETYPE=Haswell。test_renew_v36.py 分别检查旧版第二档 0.75 与 R7 第二档 0.875。

## 生成监督

```sh
python training/freeze_ab_v38.py "$R7" "$OUT/abpanel"
python training/panel_v36.py "$DATA" "$OUT/abpanel" "$OUT/fold-run" \
    --seed 38107 --folds 6 --draws 12 --workers 6 --collect-only
python training/panel_v36.py "$DATA" "$OUT/abpanel" "$OUT/policy" \
    --seed 38107 --folds 6 --draws 12 --workers 6 --cached "$OUT/fold-run/folds.json"
```

先核对 costs.json 的可用空间和 teacher.json 的分组风险，再启动计费任务。公共验证只供评估和选择，监督生成不读取正式评测结果。相同提示去重后再按策略抽样。保留源面板、原始反事实记录、训练面板及其摘要。

## 训练与实采

以下带 --execute 的命令会使用 PyTRiO 账户。PT 为已配置的 PyTRiO Python 解释器，TOK 指向兼容分词器及聊天模板。复验已有记录时不要重复发起训练，同名目录不能覆盖。

```sh
export TOKENIZERS_PARALLELISM=false
NAME=lv38-abc-fleet-r16-e3-s3829
RUN="$OUT/trio/$NAME"
PANEL="$OUT/policy"
"$PT" training/sampler.py train "$PANEL" "$TOK" "$OUT/trio" "$NAME" \
    --rank 16 --epochs 3 --batch 32 --lr .00016 --seed 3829 --execute
"$PT" training/sampler.py compare "$PANEL" "$TOK" "$OUT/trio" "$NAME" --only sampler --spot36 --execute
python training/audit_v35.py --spot36 "$PANEL" "$RUN" dist/lora_ver38.zip
python training/start_v38.py "$DATA" --weights "$RUN/weights.json" --python "$PT" --tokenizer "$TOK" --execute
python training/route_v37.py "$DATA" "$OUT/rate" "$RUN/weights.json" "$PT" "$TOK" "$RUN/route.jsonl" --version 38 --execute
python training/live_ab_v25.py "$DATA" "$OUT/ab-live" "$RUN/weights.json" "$TOK" "$PT" --version 38 --execute
python training/live_v37.py "$DATA" "$OUT/rate" "$RUN/weights.json" "$PT" "$TOK" "$OUT/live" --version 38 --execute
python training/paired_v38.py "$DATA" "$R7/paired" "$OUT/arrival" "$OUT/rate" \
    "$RUN/weights.json" "$PT" "$TOK" "$RUN/conditional.jsonl" --follow "$RUN/remaining.jsonl" --execute
```

最后一步核对 R7 和两个 v38 动作的来源、起点、各轮数据哈希及更新前的提示。首次更新逐窗实采，其他轮次相同提示只抽一次。这项复核在离线工具中进行，现场入口每轮都调用模型。此次第 23 个零基索引的第 5 轮发生分歧，补跑其完整轨迹后用以下命令重新合并。不同运行的分歧位置可能不同。

```sh
python training/live_v37.py "$DATA" "$OUT/rate" "$RUN/weights.json" "$PT" "$TOK" "$OUT/live23" --version 38 --job 23 --execute
python training/paired_v38.py "$DATA" "$R7/paired" "$OUT/arrival" "$OUT/rate" \
    "$RUN/weights.json" "$PT" "$TOK" "$RUN/conditional.jsonl" --follow "$RUN/remaining.jsonl" --resolve "$OUT/live23"
```

只在其余动作一致或差异已经由完整实采回放补全时读取 checked。routed 固定后续动作，仅用来隔离首次更新的作用。
