# lora_ver45 复现实验

[实验结论](../records/lora_ver45.md) · [LoRA 原始训练记录](../records/lv40-abc-evidence-r16-e3-s4031.md) · [ver40 训练流程](trio_v40.md)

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
python test_carrier_v45.py
python test_trend_v45.py
python training/verify_races_v45.py "$DATA/A/public" > "$OUT/a-serving.json"
python training/bench_carrier_v45.py "$DATA/A/public" > "$OUT/races.log"
python training/verify_carrier_v45.py "$DATA/A/public" > "$OUT/carrier.log"
python training/bench_shapes_v45.py "$DATA/A/public" > "$OUT/shapes.log"
python training/bench_fleet_v45.py "$DATA" > "$OUT/fleet45.json"
python training/bench_fleet_v45.py "$DATA" --start 8790101 > "$OUT/fleet45-extra.json"
python training/bench_release_v44.py "$DATA" --seeds 461003 461017 461021 461033 461039 461047 461057 461059 461089 > "$OUT/third-release.json"
python training/bench_overlay_v40.py "$DATA" "$OUT/direct45.json"
python training/bench_shift_v41.py "$DATA" > "$OUT/shift45.json"
python training/bench_shift_v41.py "$DATA" --fresh > "$OUT/shift45-fresh.json"
python training/bench_gate_v44.py "$DATA" > "$OUT/gate45-exact.json"
python training/bench_gate_v44.py "$DATA" --count 10 --shifted > "$OUT/gassplit45-exact.json"
python training/bench_release_v44.py "$DATA" > "$OUT/raw-release.json"
python training/bench_release_v44.py "$DATA" --seeds 104101 183201 739009 813311 753201 967677 390041 511261 981331 > "$OUT/fresh-release.json"
```

bench_carrier_v45 读取 variants/lora_ver44 的分类器，按实际入口使用所有可用训练行。bench_shapes_v45 用类内主成分将各类分成两组，分别交换训练与留出部分。分组信息仅归测试脚本使用。

C 的基线在独立 ver44 检出中运行相同的 bench_overlay、bench_shift、bench_gate 与 bench_release 命令，使用独立输出目录。将 bench_fleet_v45.py 单独复制到该检出的 training 下做相同的两次变权试验，依赖的模块均来自该检出。每次留出一台设备，将剩余三台中一台的来源曲线计两票，重建蒸馏表，叠加训练来源间的气路差和不同验证点位置。这只模拟来源构成变化。readout 比较同一已选强度下移除方向和寿命修正的效果，独立版本对照则重新执行整个验收。

回归环境中设 OPENBLAS_CORETYPE=Haswell 后逐个执行 test_*.py。test_v5.py 接收 DATA 和 CHECKPOINTS，test_v6.py 接收 DATA，其他脚本不带参数。

## 回放配对

```sh
python training/bench_random_v34.py "$DATA" "$OUT/reference" --make-baseline --workers 4
python training/bench_random_v34.py "$DATA" "$OUT/extra_ref" --make-baseline --group new --fresh --workers 4
```

两个 v33 reference 仅用于核对父模型和数据释放计划。主要基准采用已留存的 ver44 实采，另对照 ver41 和 ver43 实采。若没有留存，请在该版本检出下按 [ver44 的复现步骤](trio_v44.md) 生成。可选的固定动作基准使用 v37、flight 和 arrival-balance，或 v41、clock 和 rate-balance。两组分别是 36 条常用轨迹和 12 条追加轨迹，已在历史开发中使用过。

## 真实采样

以下命令产生 PyTRiO 费用。PT 是安装 PyTRiO 的 Python，TOK 指向本地分词器。RUN40 是原始微调目录，内有 weights.json 和 config.json。PREV 是使用同一权重生成的 ver41 目录，PREV43 和 PREV44 分别为 ver43 和 ver44 目录，均包含 ab-live、live36 和 extra_live。本次沿用已登记的 ver40 权重，训练记录仍指向原提交。所有评估输出写到新的私有目录，不覆盖原训练文件。

```sh
cp "$RUN40/weights.json" "$OUT/weights.json"
python training/start_v45.py "$DATA" --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute > "$OUT/start.json"
python training/live_ab_v25.py "$DATA" "$OUT/ab-live" "$RUN40/weights.json" "$TOK" "$PT" --version 45 --execute
python training/verify_ab_v45.py "$PREV44/ab-live" "$OUT" > "$OUT/ab-comparison.json"
python training/bench_random_v34.py "$DATA" "$OUT/live36" --candidate v45 --reference "$OUT/reference" --workers 5 --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute
python training/bench_random_v34.py "$DATA" "$OUT/extra_live" --candidate v45 --reference "$OUT/extra_ref" --group new --fresh --workers 3 --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute
python training/verify_v45.py "$PREV44/live36" "$OUT/live36" --weights "$RUN40/weights.json" > "$OUT/resolved.json"
python training/verify_v45.py "$PREV44/extra_live" "$OUT/extra_live" --weights "$RUN40/weights.json" > "$OUT/resolved12.json"
python training/verify_v45.py "$PREV/live36" "$OUT/live36" --weights "$RUN40/weights.json" > "$OUT/vs41-36.json"
python training/verify_v45.py "$PREV/extra_live" "$OUT/extra_live" --weights "$RUN40/weights.json" > "$OUT/vs41-12.json"
python training/verify_v45.py "$PREV43/live36" "$OUT/live36" --weights "$RUN40/weights.json" > "$OUT/vs43-36.json"
python training/verify_v45.py "$PREV43/extra_live" "$OUT/extra_live" --weights "$RUN40/weights.json" > "$OUT/vs43-12.json"
```

verify_v45.py 读取逐轮 SDK 记录和权重回执，核对 ZIP、请求摘要、返回原文、训练选择、父子关系、临时采用和服务检查点。已完成的回放可直接运行核验脚本，无需重新采样。对照中的固定策略 Token 记为零，资源比较应读取两个版本各自的实采统计。

## 实包定向测试

常规配对中很少出现来源寿命投票分歧。以下命令另付费调用两个版本各 30 次。先从第三组原始扰动中按设备选出首个有弱票响应的工况，再用完整 ZIP 独立执行各十轮并核对两边的起始模型、请求、返回和逐轮采用。脚本只改写临时目录内留出训练设备的传感器增益，来源设备及公开验证数据不变。样本按激活条件挑选，不能用于估计总体表现。

```sh
python training/probe_trend_v45.py "$DATA" "$OUT/probe" --python "$PT" --tokenizer "$TOK" --weights "$RUN40/weights.json" --execute
```
