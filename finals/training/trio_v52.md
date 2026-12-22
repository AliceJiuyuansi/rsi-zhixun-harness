# lora_ver52 复现

[实验报告](../records/lora_ver52.md) · [LoRA 训练记录](../records/lv52-atlas-r16-e3-s5253.md)

在 finals 目录执行，使用 Python 3.11、NumPy 1.26.4 和官方 SDK 1.0.10。DATA 指向官方 v4 数据，CHECKPOINTS 指向从零训练的公开 CPU 起点，OUT 为新的私有实验目录。原始数据、样本清单、评测记录和权重仅留在私有环境。

## 构建和验证

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BASELINE_CPU_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
python package.py all
(cd dist && sha256sum -c ../SHA256SUMS)
python check_inputs.py "$DATA" "$CHECKPOINTS"
python test_atlas_v52.py
```

## 先测独立专家

仅用公开训练集的四台设备轮流留出，每次在另外三台设备上学习轨迹。每个窗口四条训练航次，单独保留一个验证位置，再用互斥的五条航次计分。next 按顺序释放，independent 将两条独立抽样流分别排序。两者都轮换验证位置。输出依次是经原验收的 T01、联合轨迹、动态响应、独立相位。最后一项 oracle 使用事后最小平方误差，不能用于上线决策。

```sh
for mode in next independent blind confirm reserved
do
    python training/oracle_v52.py "$DATA" "$OUT/$mode.json" "$mode" > "$OUT/$mode-result.json"
done
```

blind 固定新种子 9575361 起的五组日程、原始设备投票、一对相反的波形增益扰动及无扰动输入，保留第一个和第四个验证位置。该面板在第一轮实采时暴露了验收问题，随后用于改进验收。confirm 从 12051479 起取五组新种子，诊断设备距离问题。两组均用于开发。最终 reserved 使用 15793619 起的六组新种子，共 144 个窗口，固定验收代码后才开启。按相同父模型执行完整候选验收，私有文件保留各动作误差，采样器仅接收动作菜单和当前批次的训练摘要。

## 五阶段配对回放

```sh
python training/bench_v52.py "$DATA" "$OUT/reference.json" --action A15
for a in A17 A18 A19
do
    python training/bench_v52.py "$DATA" "$OUT/$a.json" --action "$a" \
        --reference "$OUT/reference.json" > "$OUT/$a-result.json"
done
```

固定 A16 起步，首次新数据使用指定动作，后续固定请求 A10。首批若只采用临时读数，下次仍由原更新逻辑处理待拟合标签。A15 路径已和原始 T01 同种子 960 条轨迹逐项核对。脚本复用旧回放器，choices 的首项标记基础更新请求 A15，实际送入拟合器的策略取自 --action。旧脚本中的 transition 字段仅适用于 ver49。实际模型调用与采用情况用下节实包回放核对。额外复验对照和候选都加上 --seed 12526543，并使用另一组输出文件名。

## 监督、训练和真实采样

微调后补充了临时预测的独立验收。为准确复现训练时的代码摘要，以下命令使用隔离副本还原微调时的两个文件。两版提示、独立专家、训练面板及目标完全相同。后续实采须回到最终版 finals 目录。

T01_META 是团队私有的 T01 训练样本清单，SHA-256 为 `f90b8dae884eb67ccc22c0b401e71dca6755552375f374dc28bc03e10f9f6afb`。PT 指向已配置 PyTRiO 的解释器，TOK 指向 Qwen3.5-4B 分词器。以下 --execute 命令产生服务费用。运行时会分配新的训练 ID。

```sh
name=lv52-atlas-r16-e3-s5253
mkdir "$OUT/sft"
cp -R src training variants harness.toml packages.json package.py "$OUT/sft/"
(
cd "$OUT/sft"
cp variants/lora_ver52-sft/src/*.py src/
python package.py lora_ver52
python training/panel_v52.py "$DATA" "$T01_META" "$OUT/policy"
"$PT" -B training/sampler.py train "$OUT/policy" "$TOK" "$OUT/trio" "$name" \
    --rank 16 --epochs 3 --batch 128 --lr .00016 --seed 5253 --execute
)
export REPLAY_SAMPLE_RETRIES=2
cp "$OUT/trio/$name/weights.json" "$OUT/weights.json"
python training/oracle_v52.py "$DATA" "$OUT/reserved.json" reserved --execute \
    --python "$PT" --tokenizer "$TOK" --weights "$OUT/weights.json"
python training/live_ab_v25.py "$DATA" "$OUT/ab-live" "$OUT/weights.json" "$TOK" "$PT" --version 52 --execute
python training/verify_ab_v52.py "$AB_REF" "$OUT"
```

AB_REF 指向 T01 的实采 A/B 目录，T01_WEIGHTS 指向对应权重回执。队友 T01 的内部版本名是 lora_ver47。只在隔离目录按该内部名加载 T01，原始发布包和主清单保持不变。脚本检查 T01 的指定摘要。

```sh
mkdir "$OUT/sdk"
cp -R training src dist SHA256SUMS "$OUT/sdk/"
cd "$OUT/sdk"
cp dist/T01.zip dist/lora_ver47.zip
sed -i '/  lora_ver47.zip$/d' SHA256SUMS
sha256sum dist/T01.zip | sed 's|dist/T01.zip|lora_ver47.zip|' >> SHA256SUMS
for group in original stress
do
    flag=""
    if [ "$group" = original ]; then flag=--original; fi
    python training/probe_trend_v52.py "$DATA" "$OUT/$group" $flag --execute \
        --python "$PT" --tokenizer "$TOK" --weights "$OUT/weights.json" --incumbent "$T01_WEIGHTS"
done
```

检查 checked.json 的 actions、observer.mode、observer.reason、observer.gain 以及 next_batch。next_batch 只在上一批已接受长期更新且本次有新训练数据时生成。纯临时覆盖仍有待拟合样本，不计算可能包含已见标签的跟踪误差。
