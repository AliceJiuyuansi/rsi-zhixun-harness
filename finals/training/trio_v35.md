# lora_ver35 复现说明

[版本报告](../records/lora_ver35.md) · [公开训练轨迹面板](panel_v35.py) · [训练和采用记录核验](audit_v35.py)

## 数据与边界

从 finals 目录执行。使用 Python 3.11、NumPy 1.26.4、官方 v4 数据与 contest-harness 1.0.10。DATA 指向含 A、B、C 的目录，CHECKPOINTS 含用官方起点源码重新训练的 fit-A、fit-B、fit-C。OUT 是仓库外的空白私有路径。AB32 指向 [ver32 训练](trio_v32.md) 的 d3 面板 meta.json，仅导入 A、B 并校验摘要。以下同名产物请勿覆盖。

构造 C 决策训练样本时，使用公开训练文件的前三台设备。每次用两台拟合起点，另一台模拟数据释放。第四台仅用作开发目标，连训练决策用的来源模型也看不到第四台。另做四折工业模型评估，每次使用其余三台训练。这两种评估的含义不同。开发设备已用于算法比较，不能视为完全未知的测试设备。

每台设备分别用 8 个来源划分和 8 种连续或不规则释放节奏。每条轨迹按时间顺序取 25 次飞行。每批测量后有四条进入训练，一条留作复核。按同一父模型独立拟合六个更新候选，验收未通过的代价按实际保留父模型计算。未来各批均方误差按 0.37 的等比权重衰减，加权平均占 85%，最差批占 15%，求和后开方。未来标签只来自公开训练文件，在构造离线代价时使用。正式程序一次只执行所选的一种训练动作。

首轮对各训练划分独立计分。更新标签参考本状态相对最优动作的代价差与另外两台训练设备上各八个近邻的代价差，两者各占一半。近邻距离只用更新前可测的物理量。误差接近时，优先考虑保留父模型，其他动作按磨损可辨程度和寿命进度选取。仅对有实测改善且接近最优的弱信号 balance 和末期 pace 样本增加两次曝光。B 常规更新沿用 ver34 中 track 胜出的样本，保留重试与停止样本。

## 构建与无云端调用的实验

```bash
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BASELINE_CPU_THREADS=1
mkdir -p "$OUT"
python package.py all
(cd dist && sha256sum -c ../SHA256SUMS)
python check_inputs.py "$DATA" "$CHECKPOINTS"
for t in test*.py; do
  case "$t" in
    test_v5.py) python "$t" "$DATA" "$CHECKPOINTS" ;;
    test_v6.py) python "$t" "$DATA" ;;
    *) python "$t" ;;
  esac
done
python training/bench_cold_v35.py "$DATA" > "$OUT/cold.json"
python training/renew_v35.py "$DATA" "$OUT/update.json" --cold A12 --action A10
python training/bench_b_v35.py "$DATA" --interleaved --repeats 4 > "$OUT/time.json"
python training/bench_b_v35.py "$DATA" --repeats 2 > "$OUT/sdk.json"
python training/probe_full_v34.py "$DATA" "$OUT/full" --version 35
python training/bench_random_v34.py "$DATA" "$OUT/reference" --make-baseline --workers 4
python training/bench_random_v34.py "$DATA" "$OUT/fixed" --candidate v35 --reference "$OUT/reference" --initial scale --update balance --workers 4
python training/panel_v35.py "$DATA" "$AB32" "$OUT/panel2" --workers 8
python training/stratify_v35.py "$OUT/panel2" "$OUT/balanced"
```

## 小规模云端微调与真实采样

PT 指安装了 PyTRiO、tokenizers 与 Jinja2 的解释器，TOK 指基础模型分词器目录。REFAB 指向 ver32 d3 的已核对 A/B 回放，REF33 是 ver33 的四种节奏和背景提示回执。带 --execute 的命令会消耗云端额度。重新训练请改成新的实验名称。

```bash
export DATA PT TOK REFAB REF33 VERSION=35 JOBS=5
BASE="$OUT"
NAME=lv35-abc-regime-r16-e2-s3529
PANEL="$BASE/balanced"
"$PT" training/sampler.py train "$PANEL" "$TOK" "$BASE/trio" "$NAME" --rank 16 --epochs 2 --batch 28 --lr 0.00018 --seed 3529 --execute
RUN="$BASE/trio/$NAME"
export WEIGHTS="$RUN/weights.json"
"$PT" training/sampler.py compare "$PANEL" "$TOK" "$BASE/trio" "$NAME" --only sampler --execute
python training/audit_v35.py "$PANEL" "$RUN" dist/lora_ver35.zip
python training/probe_full_v34.py "$DATA" "$BASE/full-live" --version 35 --weights "$WEIGHTS" --tokenizer "$TOK" --python "$PT" --execute --brief
OUT="$BASE/live/$NAME" bash training/eval_live_v34.sh smoke --execute
OUT="$BASE/live/$NAME" bash training/eval_live_v34.sh all --execute
python training/bench_random_v34.py "$DATA" "$BASE/random-live" --candidate v35 --reference "$BASE/reference" --group new --workers 4 --weights "$WEIGHTS" --tokenizer "$TOK" --python "$PT" --execute
```

额外三种随机节奏与上一版使用相同的种子。原始请求、训练文件、检查点路径和回执仅保存在私有实验目录。比赛平台仍需绑定发布权重。

## 完整配对比较

用旧的六组种子补全 36 条随机轨迹。PREV34 指向 ver34 发布权重的九种随机回放目录，WEIGHTS34 为对应私有权重登记文件。对比命令只读取回执，检查两版父模型和数据释放是否一致。

```bash
python training/bench_random_v34.py "$DATA" "$BASE/random-old" --candidate v35 --reference "$BASE/reference" --group old --workers 6 --weights "$WEIGHTS" --tokenizer "$TOK" --python "$PT" --execute
python training/compare_v35.py "$PREV34" "$WEIGHTS34" "$WEIGHTS" "$BASE/random-old" "$BASE/random-live"
```
