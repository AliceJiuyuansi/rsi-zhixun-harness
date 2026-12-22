# lora_ver49 复现实验

[实验结论](../records/lora_ver49.md) · [LoRA 原始训练记录](../records/lv40-abc-evidence-r16-e3-s4031.md) · [ver40 训练流程](trio_v40.md)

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
python test_transition_v49.py
python test_progress_v48.py
python test_reconcile_v48.py
python training/verify_races_v49.py "$DATA/A/public" > "$OUT/a-serving.json"
python training/bench_fleet_v45.py "$DATA" --start 7743411 > "$OUT/fleet49-unseen.json"
python training/bench_cross_v46.py "$DATA" "$OUT/hold-cross49.json" --seed 3721498
python training/bench_cross_v46.py "$DATA" "$OUT/cross49.json"
for seed in 461231 1033137 4827113
do
    python training/bench_cross_v46.py "$DATA" "$OUT/check-49-$seed.json" --seed "$seed"
done
python training/bench_fleet_v45.py "$DATA" > "$OUT/fleet49.json"
python training/bench_fleet_v45.py "$DATA" --start 8790101 > "$OUT/fleet49-extra.json"
python training/bench_release_v44.py "$DATA" --seeds 461003 461017 461021 461033 461039 461047 461057 461059 461089 > "$OUT/third-release.json"
python training/bench_overlay_v40.py "$DATA" "$OUT/direct49.json"
python training/bench_shift_v41.py "$DATA" > "$OUT/shift49.json"
python training/bench_shift_v41.py "$DATA" --fresh > "$OUT/shift49-fresh.json"
python training/bench_release_v44.py "$DATA" > "$OUT/raw-release.json"
python training/bench_release_v44.py "$DATA" --seeds 104101 183201 739009 813311 753201 967677 390041 511261 981331 > "$OUT/fresh-release.json"
```


在独立的 ver48 检出中运行相同的 bench_overlay、bench_shift、bench_release、bench_fleet、bench_cross 命令，使用独立输出目录。bench_release 改变原始传感器响应，弱票子组按训练行设备票均值的绝对值低于 0.85 选取。bench_fleet 给来源机群中的一台设备重复计票，并重建对应的蒸馏表，弱票子组按 weak44 大于 0.5 选取。bench_cross 在特征提取前对多个传感器同时施加增益扰动，跟踪 S2 至 S5，起点为 A16，首次更新为 A15，后续按持久状态选 A15 或 A10。所有分组只用于评价。

回归时设置 OPENBLAS_CORETYPE=Haswell。运行所有 test_*.py。test_v5.py 传入 DATA 和 CHECKPOINTS，test_v6.py 传入 DATA，其他脚本无参数。

## 互斥样本的跨阶段回放

PREV_SRC 指向另行检出的 lora_ver48 的 finals。将同一评估脚本复制到该独立检出中，运行时从各自的 src 导入工业模型。每条轨迹抽取不重复的 50 个航次，按相同种子分成两组。每个阶段先对五个计分航次预测，再从另外五个航次中划分训练和验证，用于下一次更新。最后一组计分后无需更新。开发组 720 条，排查逆向时间问题的第二组 1,500 条。第三组 1,920 条使用独立的释放计划和扰动种子，在定版后核验。每组都包含原始传感器输入以及四种增益偏移。

```sh
cp training/bench_disjoint_v49.py "$PREV_SRC/training/"
for pair in 24973203/12 59712913/25 90480733/32
do
    seed=${pair%/*}
    count=${pair#*/}
    python "$PREV_SRC/training/bench_disjoint_v49.py" "$DATA" "$OUT/base-$seed.json" --seed "$seed" --count "$count"
    python training/bench_disjoint_v49.py "$DATA" "$OUT/new-$seed.json" --seed "$seed" --count "$count" --reference "$OUT/base-$seed.json" > "$OUT/disjoint-$seed.json"
done
```

输出 effects 在相同的已选模型上分别关闭新读数、逆向时间估计或短寿命机群分量，统计与实际输出相差超过 1e-7 的计分样本数。分量可能同时生效，不能把次数相加。weak、short、active 等分组由旧版状态确定。final 为第四次更新后在 25 个计分样本上的回评。

## 短寿命专项检查

预先按训练行温度、设备投票、陌生度以及寿命上界的必要条件缩小范围，再以旧版实际选用 progress48 的短寿命窗口做配对。三个起始种子为 69074311、69075411 和 69076511，各取 20 个释放计划，并移动验证位置。各窗口的未来五条只计分。多个窗口可能共用相同的航次和设备。

```sh
cp training/bench_short_v49.py "$PREV_SRC/training/"
python "$PREV_SRC/training/bench_short_v49.py" "$DATA" "$OUT/short-old.json"
python training/bench_short_v49.py "$DATA" "$OUT/short-new.json" --reference "$OUT/short-old.json" > "$OUT/short-results.json"
```

## 验证位置与选择上限

两版都自带以下比较脚本。两边的数据、扰动计划和五个验证位置相同。每个方案从三台来源设备训练，保留第四台供分批回放。未来标签仅计算离线误差和事后选择上限，不能进入生产决策。原始逐窗文件只在私有实验目录保留。

```sh
for seed in 4890271 17763715 9021041
do
    python "$PREV_SRC/training/bench_oracle_v48.py" "$DATA" "$OUT/old-$seed.json" --start "$seed"
    python training/bench_oracle_v48.py "$DATA" "$OUT/new-$seed.json" --start "$seed"
    python training/verify_oracle_v48.py "$OUT/old-$seed.json" "$OUT/new-$seed.json" > "$OUT/report-$seed.json"
    python training/group_oracle_v48.py "$OUT/old-$seed.json" "$OUT/new-$seed.json" > "$OUT/groups-$seed.json"
done
```


三组都来自同四台设备，窗口存在相关性。

## 回放配对

```sh
python training/bench_random_v34.py "$DATA" "$OUT/reference" --make-baseline --workers 4
python training/bench_random_v34.py "$DATA" "$OUT/extra_ref" --make-baseline --group new --fresh --workers 4
```

两个 v33 reference 仅用于核对父模型和数据释放计划。主要基准采用已留存的 ver48 实采，另对照 ver47。若没有留存，按相应版本的复现步骤生成。可选的固定动作基准使用 v37、flight 和 arrival-balance，或 v41、clock 和 rate-balance。两组分别是 36 条常用轨迹和 12 条追加轨迹，已在历史开发中使用过。

## 真实采样

以下命令产生 PyTRiO 费用。PT 是安装 PyTRiO 的 Python，TOK 指向本地分词器。RUN40 是原始微调目录，内有 weights.json 和 config.json。PREV 和 PREV48 分别为使用同一权重生成的 ver47 和 ver48 目录，均包含 ab-live、live36 和 extra_live。本次沿用已登记的 ver40 权重，训练记录仍指向原提交。所有评估输出写到新的私有目录，不覆盖原训练文件。

```sh
cp "$RUN40/weights.json" "$OUT/weights.json"
python training/start_v49.py "$DATA" --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute > "$OUT/start.json"
python training/live_ab_v25.py "$DATA" "$OUT/ab-live" "$RUN40/weights.json" "$TOK" "$PT" --version 49 --execute
python training/verify_ab_v49.py "$PREV48/ab-live" "$OUT" > "$OUT/ab-comparison.json"
python training/verify_labels_v49.py "$DATA" "$PREV48/ab-live" 48 > "$OUT/labels48.json"
python training/verify_labels_v49.py "$DATA" "$OUT/ab-live" 49 > "$OUT/labels49.json"
python training/bench_random_v34.py "$DATA" "$OUT/live36" --candidate v49 --reference "$OUT/reference" --workers 8 --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute
python training/bench_random_v34.py "$DATA" "$OUT/extra_live" --candidate v49 --reference "$OUT/extra_ref" --group new --fresh --workers 4 --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute
python training/verify_v49.py "$PREV48/live36" "$OUT/live36" --weights "$RUN40/weights.json" > "$OUT/resolved.json"
python training/verify_v49.py "$PREV48/extra_live" "$OUT/extra_live" --weights "$RUN40/weights.json" > "$OUT/resolved12.json"
python training/verify_v49.py "$PREV/live36" "$OUT/live36" --weights "$RUN40/weights.json" > "$OUT/vs47-36.json"
python training/verify_v49.py "$PREV/extra_live" "$OUT/extra_live" --weights "$RUN40/weights.json" > "$OUT/vs47-12.json"
```

verify_v49.py 读取逐轮 SDK 记录和权重回执，核对 ZIP、请求摘要、返回原文、训练选择、父子关系、临时采用和服务检查点。已完成的回放可直接运行核验脚本，无需重新采样。对照中的固定策略 Token 记为零，资源比较应读取两个版本各自的实采统计。

## 实包定向测试

常规配对中很少出现来源寿命投票分歧。以下命令另付费调用 ver48 和 ver49 各 30 次。先从第三组原始扰动中按设备选出首个有弱票响应的工况，再用完整 ZIP 独立执行各十轮并核对两边的起始模型、请求、返回和逐轮采用。脚本只改写临时目录内留出训练设备的传感器增益，来源设备及公开验证数据不变。样本按激活条件挑选，不能用于估计总体表现。

```sh
python training/probe_trend_v49.py "$DATA" "$OUT/probe" --python "$PT" --tokenizer "$TOK" --weights "$RUN40/weights.json" --execute
```

再用独立目录运行短寿命路径检查。开发窗口中原始机群、首个位置验证且启用短寿命路径的三个样例都来自同一台设备和同一释放计划，仅原始通道扰动不同。本组另外调用 60 次，不参与选型。

```sh
python training/probe_trend_v49.py "$DATA" "$OUT/short-probe" --short-plan --python "$PT" --tokenizer "$TOK" --weights "$RUN40/weights.json" --execute
```
