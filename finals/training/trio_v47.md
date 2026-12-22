# lora_ver47 复现实验

[实验结论](../records/lora_ver47.md) · [LoRA 原始训练记录](../records/lv40-abc-evidence-r16-e3-s4031.md) · [ver40 训练流程](trio_v40.md)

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
python test_burst_v47.py
python test_interval_v47.py
python training/verify_races_v47.py "$DATA/A/public" > "$OUT/a-serving.json"
python training/bench_transfer_v47.py "$DATA/A/public" > "$OUT/transfer.log"
python training/bench_burst_sdk_v47.py "$DATA/A/public" > "$OUT/sdk-final.log"
for seed in 4210073 47261 74931 3271881
do
    python training/bench_channel_v47.py "$DATA/A/public" --seed "$seed" > "$OUT/channel-$seed.json"
done
python training/bench_cross_v46.py "$DATA" "$OUT/cross47.json"
for seed in 461231 1033137 4827113
do
    python training/bench_cross_v46.py "$DATA" "$OUT/check-47-$seed.json" --seed "$seed"
done
python training/bench_fleet_v45.py "$DATA" > "$OUT/fleet47.json"
python training/bench_fleet_v45.py "$DATA" --start 8790101 > "$OUT/fleet47-extra.json"
python training/bench_release_v44.py "$DATA" --seeds 461003 461017 461021 461033 461039 461047 461057 461059 461089 > "$OUT/third-release.json"
python training/bench_overlay_v40.py "$DATA" "$OUT/direct47.json"
python training/bench_shift_v41.py "$DATA" > "$OUT/shift47.json"
python training/bench_shift_v41.py "$DATA" --fresh > "$OUT/shift47-fresh.json"
python training/bench_gate_v44.py "$DATA" > "$OUT/gate47-exact.json"
python training/bench_gate_v44.py "$DATA" --count 10 --shifted > "$OUT/gassplit47-exact.json"
python training/bench_release_v44.py "$DATA" > "$OUT/raw-release.json"
python training/bench_release_v44.py "$DATA" --seeds 104101 183201 739009 813311 753201 967677 390041 511261 981331 > "$OUT/fresh-release.json"
```

bench_transfer_v47 的交叉滤波刻意根据训练折中的类别构造相反的频带增益。bench_channel_v47 的随机传感器响应不依赖类别。两项都以相同训练折拟合，比较启用与移除 burst47 的输出。按类别顺序形成的两个块只用于代理分组，设备身份未知。bench_burst_sdk_v47 另取能覆盖改判的固定波形扰动，在各自子进程中加载 ver46、ver47 的 ZIP 和模型，逐条调用参赛入口并比对诊断。该样例只检查执行链路。

C 在独立 ver46 检出中运行相同的 bench_overlay、bench_shift、bench_gate、bench_release、bench_fleet、bench_cross 命令。其他模块用该检出的文件，使用独立输出目录。每次只留出一台训练设备。bench_fleet 将剩余三台的一台来源曲线计两票并重建蒸馏表，叠加气路偏移和不同验证点位置。bench_cross 先对十个传感器施加组合增益偏移再做特征提取。每组 4 台设备、每台 15 个抽样计划和 6 种扰动，共 360 条轨迹。起步固定为 A16，首次更新为 A15，之后按持久模型状态选 A15 或 A10。评估 S2 至 S5，S1 用 SDK 回放核对。四组均作为开发压力测试。

bench_release 的 weak 子组按设备投票均值绝对值小于 0.85 选取，bench_fleet 的 weak 按 weak44 大于 0.5 选取。两者不等同于新机制的使用次数。readout 中方向修正的总数包括旧读数，须另查 interval_active。组件消融和两版本各自重新验收时选用的强度可能不同。

回归环境中设 OPENBLAS_CORETYPE=Haswell 后逐个执行 test_*.py。test_v5.py 接收 DATA 和 CHECKPOINTS，test_v6.py 接收 DATA，其他脚本不带参数。

## 回放配对

```sh
python training/bench_random_v34.py "$DATA" "$OUT/reference" --make-baseline --workers 4
python training/bench_random_v34.py "$DATA" "$OUT/extra_ref" --make-baseline --group new --fresh --workers 4
```

两个 v33 reference 仅用于核对父模型和数据释放计划。主要基准采用已留存的 ver45 实采，另对照 ver41 和 ver44 实采。若没有留存，请在该版本检出下按 [ver45 的复现步骤](trio_v45.md) 生成。可选的固定动作基准使用 v37、flight 和 arrival-balance，或 v41、clock 和 rate-balance。两组分别是 36 条常用轨迹和 12 条追加轨迹，已在历史开发中使用过。

## 真实采样

以下命令产生 PyTRiO 费用。PT 是安装 PyTRiO 的 Python，TOK 指向本地分词器。RUN40 是原始微调目录，内有 weights.json 和 config.json。PREV 是使用同一权重生成的 ver45 目录，PREV44 和 PREV46 分别为 ver44 和 ver46 目录，均包含 ab-live、live36 和 extra_live。本次沿用已登记的 ver40 权重，训练记录仍指向原提交。所有评估输出写到新的私有目录，不覆盖原训练文件。

```sh
cp "$RUN40/weights.json" "$OUT/weights.json"
python training/start_v47.py "$DATA" --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute > "$OUT/start.json"
python training/live_ab_v25.py "$DATA" "$OUT/ab-live" "$RUN40/weights.json" "$TOK" "$PT" --version 47 --execute
python training/verify_ab_v47.py "$PREV46/ab-live" "$OUT" > "$OUT/ab-comparison.json"
python training/verify_labels_v47.py "$DATA" "$PREV46/ab-live" 46 > "$OUT/labels46.json"
python training/verify_labels_v47.py "$DATA" "$OUT/ab-live" 47 > "$OUT/labels47.json"
python training/bench_random_v34.py "$DATA" "$OUT/live36" --candidate v47 --reference "$OUT/reference" --workers 8 --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute
python training/bench_random_v34.py "$DATA" "$OUT/extra_live" --candidate v47 --reference "$OUT/extra_ref" --group new --fresh --workers 4 --weights "$RUN40/weights.json" --python "$PT" --tokenizer "$TOK" --execute
python training/verify_v47.py "$PREV46/live36" "$OUT/live36" --weights "$RUN40/weights.json" > "$OUT/resolved.json"
python training/verify_v47.py "$PREV46/extra_live" "$OUT/extra_live" --weights "$RUN40/weights.json" > "$OUT/resolved12.json"
python training/verify_v47.py "$PREV/live36" "$OUT/live36" --weights "$RUN40/weights.json" > "$OUT/vs45-36.json"
python training/verify_v47.py "$PREV/extra_live" "$OUT/extra_live" --weights "$RUN40/weights.json" > "$OUT/vs45-12.json"
python training/verify_v47.py "$PREV44/live36" "$OUT/live36" --weights "$RUN40/weights.json" > "$OUT/vs44-36.json"
python training/verify_v47.py "$PREV44/extra_live" "$OUT/extra_live" --weights "$RUN40/weights.json" > "$OUT/vs44-12.json"
```

verify_v47.py 读取逐轮 SDK 记录和权重回执，核对 ZIP、请求摘要、返回原文、训练选择、父子关系、临时采用和服务检查点。已完成的回放可直接运行核验脚本，无需重新采样。对照中的固定策略 Token 记为零，资源比较应读取两个版本各自的实采统计。

## 实包定向测试

常规配对中很少出现来源寿命投票分歧。以下命令另付费调用 ver46 和 ver47 各 30 次。先从第三组原始扰动中按设备选出首个有弱票响应的工况，再用完整 ZIP 独立执行各十轮并核对两边的起始模型、请求、返回和逐轮采用。脚本只改写临时目录内留出训练设备的传感器增益，来源设备及公开验证数据不变。样本按激活条件挑选，不能用于估计总体表现。

```sh
python training/probe_trend_v47.py "$DATA" "$OUT/probe" --python "$PT" --tokenizer "$TOK" --weights "$RUN40/weights.json" --execute
```
