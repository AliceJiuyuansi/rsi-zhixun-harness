# lora_ver41 复现实验

[实验结论](../records/lora_ver41.md) · [LoRA 原始训练记录](../records/lv40-abc-evidence-r16-e3-s4031.md) · [ver40 训练流程](trio_v40.md)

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
python test_consensus_v41.py
python test_condition_v41.py
python test_spectral_v41.py
PYTHONPATH=src python training/audit_a41.py "$DATA/A/public" > "$OUT/a-audit.txt"
PYTHONPATH=src python training/verify_a41.py "$DATA/A/public" > "$OUT/a-verify.txt"
python training/bench_consensus_v41.py "$DATA" > "$OUT/launch.json"
python training/bench_overlay_v40.py "$DATA" "$OUT/direct.json"
python training/bench_shift_v41.py "$DATA" > "$OUT/shift41.json"
python training/bench_shift_v41.py "$DATA" --fresh > "$OUT/shift41-fresh.json"
```

在独立的 lora_ver40 检出中运行同一个 bench_overlay_v40.py。将本版 bench_shift_v41.py 复制到该检出的 finals/training 后，运行相同命令并写到独立目录，得到 ver40 的两个工况偏移对照。每个留出设备施加 3 个训练设备方向、4 种强度和 18 组抽样种子，逐条预测，第二组只更换种子。bench_consensus_v41 内的 replay4 字段为来源设备回看，不能当作未见设备的证据。A 的分组来自训练序列顺序，只是工况代理。线上预测不使用行序、ID 或相邻预测。

回归环境中设 OPENBLAS_CORETYPE=Haswell 后逐个执行 test_*.py。test_v5.py 接收 DATA 和 CHECKPOINTS，test_v6.py 接收 DATA，其他脚本不带参数。

## 回放配对

```sh
python training/bench_random_v34.py "$DATA" "$OUT/reference" --make-baseline --workers 4
python training/bench_random_v34.py "$DATA" "$OUT/extra_ref" --make-baseline --group new --fresh --workers 4
python training/bench_random_v34.py "$DATA" "$OUT/paired" --candidate v40 --reference "$OUT/reference" --initial clock --update rate-balance --workers 4
python training/bench_random_v34.py "$DATA" "$OUT/extra" --candidate v40 --reference "$OUT/extra_ref" --initial clock --update rate-balance --group new --fresh --workers 4
```

v33 的两个 reference 仅用于核对父模型和数据释放计划。ver40 的对照使用固定动作。发布时另外逐条核对了 ver40 已保存的真实采样轨迹，动作、选中模型、候选摘要和阶段误差均匹配。若改用 ver37 固定基准，替换为 v37、flight 和 arrival-balance。两组分别是 36 条常用轨迹和 12 条追加轨迹，已在历史开发中使用过。

## 真实采样

以下命令产生 PyTRiO 费用。PT 是安装 PyTRiO 的 Python，TOK 指向本地分词器。RUN40 是原始微调目录，内有 weights.json 和 config.json。AB40 是该权重保存的 ver40 A/B 实采目录。本次沿用已登记的 ver40 权重，训练记录仍指向原提交。所有评估输出写到新的私有目录，不覆盖原训练文件。

```sh
cp "$RUN40/weights.json" "$OUT/weights.json"
python training/start_v41.py "$DATA" --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute > "$OUT/start.json"
python training/live_ab_v25.py "$DATA" "$OUT/ab-live" "$RUN40/weights.json" "$TOK" "$PT" --version 41 --execute
python training/verify_ab_v41.py "$AB40" "$OUT" > "$OUT/ab-comparison.json"
python training/bench_random_v34.py "$DATA" "$OUT/live36" --candidate v41 --reference "$OUT/reference" --workers 5 --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute
python training/bench_random_v34.py "$DATA" "$OUT/extra_live" --candidate v41 --reference "$OUT/extra_ref" --group new --fresh --workers 3 --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute
python training/verify_v41.py "$OUT/paired" "$OUT/live36" --weights "$RUN40/weights.json" > "$OUT/resolved.json"
python training/verify_v41.py "$OUT/extra" "$OUT/extra_live" --weights "$RUN40/weights.json" > "$OUT/resolved12.json"
```

verify_v41.py 读取逐轮 SDK 记录和权重回执，核对 ZIP、请求摘要、返回原文、训练选择、父子关系、临时采用和服务检查点。已完成的回放可直接运行核验脚本，无需重新采样。对照中的固定策略 Token 记为零，资源比较应读取两个版本各自的实采统计。
