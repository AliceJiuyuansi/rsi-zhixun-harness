# lora_ver46 复现实验

[实验结论](../records/lora_ver46.md) · [LoRA 原始训练记录](../records/lv40-abc-evidence-r16-e3-s4031.md) · [ver40 训练流程](trio_v40.md)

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
python test_harmonics_v46.py
python test_cadence_v46.py
python training/verify_races_v46.py "$DATA/A/public" > "$OUT/a-serving.json"
python training/bench_carrier_v46.py "$DATA/A/public" > "$OUT/races.log"
python training/verify_carrier_v46.py "$DATA/A/public" > "$OUT/carrier.log"
python training/bench_shapes_v46.py "$DATA/A/public" > "$OUT/shapes.log"
python training/bench_translate_v46.py "$DATA/A/public" > "$OUT/translate.log"
python training/bench_cross_v46.py "$DATA" "$OUT/cross46.json"
for seed in 461231 1033137 4827113
do
    python training/bench_cross_v46.py "$DATA" "$OUT/check-46-$seed.json" --seed "$seed"
done
python training/bench_fleet_v45.py "$DATA" > "$OUT/fleet46.json"
python training/bench_fleet_v45.py "$DATA" --start 8790101 > "$OUT/fleet46-extra.json"
python training/bench_release_v44.py "$DATA" --seeds 461003 461017 461021 461033 461039 461047 461057 461059 461089 > "$OUT/third-release.json"
python training/bench_overlay_v40.py "$DATA" "$OUT/direct46.json"
python training/bench_shift_v41.py "$DATA" > "$OUT/shift46.json"
python training/bench_shift_v41.py "$DATA" --fresh > "$OUT/shift46-fresh.json"
python training/bench_gate_v44.py "$DATA" > "$OUT/gate46-exact.json"
python training/bench_gate_v44.py "$DATA" --count 10 --shifted > "$OUT/gassplit46-exact.json"
python training/bench_release_v44.py "$DATA" > "$OUT/raw-release.json"
python training/bench_release_v44.py "$DATA" --seeds 104101 183201 739009 813311 753201 967677 390041 511261 981331 > "$OUT/fresh-release.json"
```

bench_carrier_v46 用 variants/lora_ver45 下冻结的旧频谱分类器重跑训练分折。按类别顺序分半仅用作开发集代理，不能由此认定有独立的新设备。bench_shapes_v46 在类别内部对四种频谱表示做主成分分组，各做 16 个交叉留出折。bench_translate_v46 人工平移共振频带，分偏移量记录改判和损失。训练行只参与相应折的拟合或留出，分组、扰动与留出标签均不会成为模型输入。

C 在独立 ver45 检出中运行相同的 bench_overlay、bench_shift、bench_gate、bench_release、bench_fleet、bench_cross 命令。将 bench_cross_v46.py 复制到该检出的 training 下，其他模块用该检出的文件，使用独立输出目录。每次只留出一台训练设备。bench_fleet 将剩余三台的一台来源曲线计两票并重建蒸馏表，叠加气路偏移和不同验证点位置。bench_cross 先对十个传感器施加组合增益偏移再做特征提取。每组 4 台设备、每台 15 个抽样计划和 6 种扰动，共 360 条轨迹。起步固定为 A16，首次更新为 A15，之后按持久模型状态选 A15 或 A10。评估 S2 至 S5，S1 用 SDK 回放核对。前三组参与开发，最后一组在定版后才运行。

bench_release 的 weak 子组按设备投票均值绝对值小于 0.85 选取，bench_fleet 的 weak 按 weak44 大于 0.5 选取。两者不等同于新机制的使用次数。readout 中方向修正的总数包括旧读数，须另查 cadence_active。组件消融和两版本各自重新验收时选用的强度可能不同。

回归环境中设 OPENBLAS_CORETYPE=Haswell 后逐个执行 test_*.py。test_v5.py 接收 DATA 和 CHECKPOINTS，test_v6.py 接收 DATA，其他脚本不带参数。

## 回放配对

```sh
python training/bench_random_v34.py "$DATA" "$OUT/reference" --make-baseline --workers 4
python training/bench_random_v34.py "$DATA" "$OUT/extra_ref" --make-baseline --group new --fresh --workers 4
```

两个 v33 reference 仅用于核对父模型和数据释放计划。主要基准采用已留存的 ver45 实采，另对照 ver41 和 ver44 实采。若没有留存，请在该版本检出下按 [ver45 的复现步骤](trio_v45.md) 生成。可选的固定动作基准使用 v37、flight 和 arrival-balance，或 v41、clock 和 rate-balance。两组分别是 36 条常用轨迹和 12 条追加轨迹，已在历史开发中使用过。

## 真实采样

以下命令产生 PyTRiO 费用。PT 是安装 PyTRiO 的 Python，TOK 指向本地分词器。RUN40 是原始微调目录，内有 weights.json 和 config.json。PREV 是使用同一权重生成的 ver41 目录，PREV44 和 PREV45 分别为 ver44 和 ver45 目录，均包含 ab-live、live36 和 extra_live。本次沿用已登记的 ver40 权重，训练记录仍指向原提交。所有评估输出写到新的私有目录，不覆盖原训练文件。

```sh
cp "$RUN40/weights.json" "$OUT/weights.json"
python training/start_v46.py "$DATA" --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute > "$OUT/start.json"
python training/live_ab_v25.py "$DATA" "$OUT/ab-live" "$RUN40/weights.json" "$TOK" "$PT" --version 46 --execute
python training/verify_ab_v46.py "$PREV45/ab-live" "$OUT" > "$OUT/ab-comparison.json"
python training/verify_labels_v46.py "$DATA" "$PREV45/ab-live" 45 > "$OUT/labels45.json"
python training/verify_labels_v46.py "$DATA" "$OUT/ab-live" 46 > "$OUT/labels46.json"
python training/bench_random_v34.py "$DATA" "$OUT/live36" --candidate v46 --reference "$OUT/reference" --workers 8 --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute
python training/bench_random_v34.py "$DATA" "$OUT/extra_live" --candidate v46 --reference "$OUT/extra_ref" --group new --fresh --workers 4 --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute
python training/verify_v46.py "$PREV45/live36" "$OUT/live36" --weights "$RUN40/weights.json" > "$OUT/resolved.json"
python training/verify_v46.py "$PREV45/extra_live" "$OUT/extra_live" --weights "$RUN40/weights.json" > "$OUT/resolved12.json"
python training/verify_v46.py "$PREV/live36" "$OUT/live36" --weights "$RUN40/weights.json" > "$OUT/vs41-36.json"
python training/verify_v46.py "$PREV/extra_live" "$OUT/extra_live" --weights "$RUN40/weights.json" > "$OUT/vs41-12.json"
python training/verify_v46.py "$PREV44/live36" "$OUT/live36" --weights "$RUN40/weights.json" > "$OUT/vs44-36.json"
python training/verify_v46.py "$PREV44/extra_live" "$OUT/extra_live" --weights "$RUN40/weights.json" > "$OUT/vs44-12.json"
```

verify_v46.py 读取逐轮 SDK 记录和权重回执，核对 ZIP、请求摘要、返回原文、训练选择、父子关系、临时采用和服务检查点。已完成的回放可直接运行核验脚本，无需重新采样。对照中的固定策略 Token 记为零，资源比较应读取两个版本各自的实采统计。

## 实包定向测试

常规配对中很少出现来源寿命投票分歧。以下命令另付费调用 ver45 和 ver46 各 30 次。先从第三组原始扰动中按设备选出首个有弱票响应的工况，再用完整 ZIP 独立执行各十轮并核对两边的起始模型、请求、返回和逐轮采用。脚本只改写临时目录内留出训练设备的传感器增益，来源设备及公开验证数据不变。样本按激活条件挑选，不能用于估计总体表现。

```sh
python training/probe_trend_v46.py "$DATA" "$OUT/probe" --python "$PT" --tokenizer "$TOK" --weights "$RUN40/weights.json" --execute
```
