# lora_ver42 复现实验

[实验结论](../records/lora_ver42.md) · [LoRA 原始训练记录](../records/lv40-abc-evidence-r16-e3-s4031.md) · [ver40 训练流程](trio_v40.md)

在本版 finals 运行。环境为 Python 3.11、NumPy 1.26.4 和官方 SDK 1.0.10。DATA 指向 v4 公开数据，CHECKPOINTS 含按官方源码从零拟合的 fit-A、fit-B 和 fit-C。OUT 指向新的私有目录。所有训练和统计量仅使用训练数据，验证行只供验收与评估。

## 本地工业回放

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BASELINE_CPU_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
python package.py all
(cd dist && sha256sum -c ../SHA256SUMS)
python check_inputs.py "$DATA" "$CHECKPOINTS"
python test_launch_v42.py
python test_fingerprint_v42.py
python test_modes_v42.py
python training/bench_modes_v42.py "$DATA/A/public" > "$OUT/modes.log"
python training/bench_launch_v42.py "$DATA" > "$OUT/launch.json"
python training/bench_overlay_v40.py "$DATA" "$OUT/direct.json"
python training/bench_shift_v41.py "$DATA" > "$OUT/shift42.json"
python training/bench_shift_v41.py "$DATA" --fresh > "$OUT/shift42-fresh.json"
```

在独立的 lora_ver41 检出中运行 bench_overlay_v40.py 和两条 bench_shift_v41.py 命令，结果写入另一目录。每台留出设备施加 3 个来源方向、4 种强度和 18 组抽样种子，第二组只更换种子。bench_launch_v42 内的 replay4 字段为来源设备回看，不能当作未见设备的证据。A 的分组来自训练序列顺序，只能近似区分工况。线上预测不使用行序、ID 或相邻预测。

回归环境中设 OPENBLAS_CORETYPE=Haswell 后逐个执行 test_*.py。test_v5.py 接收 DATA 和 CHECKPOINTS，test_v6.py 接收 DATA，其他脚本不带参数。

## 回放配对

```sh
python training/bench_random_v34.py "$DATA" "$OUT/reference" --make-baseline --workers 4
python training/bench_random_v34.py "$DATA" "$OUT/extra_ref" --make-baseline --group new --fresh --workers 4
```

两个 v33 reference 仅用于核对父模型和数据释放计划。配对基准采用已留存的 ver41 实采。若没有留存，请在该版本检出下按 [ver41 的复现步骤](trio_v41.md) 生成。可选的固定动作基准使用 v37、flight 和 arrival-balance，或 v41、clock 和 rate-balance。两组分别是 36 条常用轨迹和 12 条追加轨迹，已在历史开发中使用过。

## 真实采样

以下命令产生 PyTRiO 费用。PT 是安装 PyTRiO 的 Python，TOK 指向本地分词器。RUN40 是原始微调目录，内有 weights.json 和 config.json。PREV 是使用同一权重生成的 ver41 目录，包含 ab-live、live36 和 extra_live。本次沿用已登记的 ver40 权重，训练记录仍指向原提交。所有评估输出写到新的私有目录，不覆盖原训练文件。

```sh
cp "$RUN40/weights.json" "$OUT/weights.json"
python training/start_v42.py "$DATA" --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute > "$OUT/start.json"
python training/live_ab_v25.py "$DATA" "$OUT/ab-live" "$RUN40/weights.json" "$TOK" "$PT" --version 42 --execute
python training/verify_ab_v42.py "$PREV/ab-live" "$OUT" > "$OUT/ab-comparison.json"
python training/bench_random_v34.py "$DATA" "$OUT/live36" --candidate v42 --reference "$OUT/reference" --workers 5 --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute
python training/bench_random_v34.py "$DATA" "$OUT/extra_live" --candidate v42 --reference "$OUT/extra_ref" --group new --fresh --workers 3 --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute
python training/verify_v42.py "$PREV/live36" "$OUT/live36" --weights "$RUN40/weights.json" > "$OUT/resolved.json"
python training/verify_v42.py "$PREV/extra_live" "$OUT/extra_live" --weights "$RUN40/weights.json" > "$OUT/resolved12.json"
```

verify_v42.py 读取逐轮 SDK 记录和权重回执，核对 ZIP、请求摘要、返回原文、训练选择、父子关系、临时采用和服务检查点。已完成的回放可直接运行核验脚本，无需重新采样。对照中的固定策略 Token 记为零，资源比较应读取两个版本各自的实采统计。
