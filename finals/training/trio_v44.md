# lora_ver44 复现实验

[实验结论](../records/lora_ver44.md) · [LoRA 原始训练记录](../records/lv40-abc-evidence-r16-e3-s4031.md) · [ver40 训练流程](trio_v40.md)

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
python test_races_v44.py
python test_reserve_v44.py
python test_thermal_v44.py
python training/verify_races_v44.py "$DATA/A/public" > "$OUT/a-serving.json"
python training/bench_races_v44.py "$DATA/A/public" > "$OUT/all-a.log"
python training/bench_races_v44.py "$DATA/A/public" --representatives > "$OUT/races.log"
python training/bench_reserve_v44.py "$DATA" > "$OUT/launch.json"
python training/bench_gas_v44.py "$DATA" > "$OUT/gas.json"
python training/bench_sensor_v43.py "$DATA" > "$OUT/sensor44.json"
python training/bench_sensor_v43.py "$DATA" --gain 0.0006 > "$OUT/sensor44-alt.json"
python training/bench_overlay_v40.py "$DATA" "$OUT/direct44.json"
python training/bench_shift_v41.py "$DATA" > "$OUT/shift44.json"
python training/bench_shift_v41.py "$DATA" --fresh > "$OUT/shift44-fresh.json"
python training/bench_gate_v44.py "$DATA" > "$OUT/gate44-exact.json"
python training/bench_gate_v44.py "$DATA" --count 10 --shifted > "$OUT/gassplit44-exact.json"
python training/bench_release_v44.py "$DATA" > "$OUT/raw-release.json"
python training/bench_release_v44.py "$DATA" --seeds 104101 183201 739009 813311 753201 967677 390041 511261 981331 > "$OUT/fresh-release.json"
```

在 ver43 的独立工作区复制 bench_gate_v44.py 和 bench_release_v44.py 到 training 下，重复从 bench_sensor_v43 开始的命令并更换 OUT。除训练路径和输出名外，保持参数一致。按旧版本复测时输出文件也应改名以便区分。每次在空目录执行。bench_overlay_v40 中 996 个普通随机窗口与固定窗口分开汇总。

bench_races_v44 默认用每折全部训练行，另一个分支显式选择代表子集。训练记录的顺序只用于构造评估分组。bench_reserve_v44 和 bench_gas_v44 使用同一投影比较三种读数，其中 ver41 列不能等同于独立运行旧 ZIP。前者的 replay4 字段只表示来源设备回看。bench_release_v44 先对原始测量施加增益，再重新计算状态。bench_gate_v44 轮换首批验证点，固定长期拟合，分别把临时增量置零、减半或保持原值，比较下一批五条的误差。这里使用训练集精确投影和部署端蒸馏投影。

回归环境中设 OPENBLAS_CORETYPE=Haswell 后逐个执行 test_*.py。test_v5.py 接收 DATA 和 CHECKPOINTS，test_v6.py 接收 DATA，其他脚本不带参数。

## 回放配对

```sh
python training/bench_random_v34.py "$DATA" "$OUT/reference" --make-baseline --workers 4
python training/bench_random_v34.py "$DATA" "$OUT/extra_ref" --make-baseline --group new --fresh --workers 4
```

两个 v33 reference 仅用于核对父模型和数据释放计划。主要基准采用已留存的 ver41 实采，另对照 ver42 和 ver43 实采。若没有留存，请在该版本检出下按 [ver41 的复现步骤](trio_v41.md) 生成。可选的固定动作基准使用 v37、flight 和 arrival-balance，或 v41、clock 和 rate-balance。两组分别是 36 条常用轨迹和 12 条追加轨迹，已在历史开发中使用过。

## 真实采样

以下命令产生 PyTRiO 费用。PT 是安装 PyTRiO 的 Python，TOK 指向本地分词器。RUN40 是原始微调目录，内有 weights.json 和 config.json。PREV 是使用同一权重生成的 ver41 目录，PREV42 和 PREV43 分别为 ver42 和 ver43 目录，均包含 ab-live、live36 和 extra_live。本次沿用已登记的 ver40 权重，训练记录仍指向原提交。所有评估输出写到新的私有目录，不覆盖原训练文件。

```sh
cp "$RUN40/weights.json" "$OUT/weights.json"
python training/start_v44.py "$DATA" --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute > "$OUT/start.json"
python training/live_ab_v25.py "$DATA" "$OUT/ab-live" "$RUN40/weights.json" "$TOK" "$PT" --version 44 --execute
python training/verify_ab_v44.py "$PREV43/ab-live" "$OUT" > "$OUT/ab-comparison.json"
python training/bench_random_v34.py "$DATA" "$OUT/live36" --candidate v44 --reference "$OUT/reference" --workers 5 --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute
python training/bench_random_v34.py "$DATA" "$OUT/extra_live" --candidate v44 --reference "$OUT/extra_ref" --group new --fresh --workers 3 --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute
python training/verify_v44.py "$PREV43/live36" "$OUT/live36" --weights "$RUN40/weights.json" > "$OUT/resolved.json"
python training/verify_v44.py "$PREV43/extra_live" "$OUT/extra_live" --weights "$RUN40/weights.json" > "$OUT/resolved12.json"
python training/verify_v44.py "$PREV/live36" "$OUT/live36" --weights "$RUN40/weights.json" > "$OUT/vs41-36.json"
python training/verify_v44.py "$PREV/extra_live" "$OUT/extra_live" --weights "$RUN40/weights.json" > "$OUT/vs41-12.json"
python training/verify_v44.py "$PREV42/live36" "$OUT/live36" --weights "$RUN40/weights.json" > "$OUT/vs42-36.json"
python training/verify_v44.py "$PREV42/extra_live" "$OUT/extra_live" --weights "$RUN40/weights.json" > "$OUT/vs42-12.json"
```

verify_v44.py 读取逐轮 SDK 记录和权重回执，核对 ZIP、请求摘要、返回原文、训练选择、父子关系、临时采用和服务检查点。已完成的回放可直接运行核验脚本，无需重新采样。对照中的固定策略 Token 记为零，资源比较应读取两个版本各自的实采统计。
