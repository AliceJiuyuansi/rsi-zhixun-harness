# lora_ver37 复现

[算法和离线结果](../records/lora_ver37.md) · [权重记录](../records/lv37-abc-signal-r16-e2-s3731.md)

## 环境与范围

从本提交的 finals 目录运行。Python 3.11、NumPy 1.26.4、官方 v4 SDK 1.0.10。环境变量 DATA 指向有 A、B、C 子目录的公开数据根目录，CHECKPOINTS 保存官方代码从头训练的 fit-A、fit-B、fit-C。OUT 取仓库外新目录。训练和重放数据、分词器和任何凭据都留在仓库外。

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BASELINE_CPU_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT/trio"
python package.py all
(cd dist && sha256sum -c ../SHA256SUMS)
python check_inputs.py "$DATA" "$CHECKPOINTS"
for test in test*.py; do
    case "$test" in
        test_v5.py) python "$test" "$DATA" "$CHECKPOINTS" ;;
        test_v6.py) python "$test" "$DATA" ;;
        *) python "$test" ;;
    esac
done
```

旧实验 lab60_brisk 的 test_field_gas.py 对浮点结果进行逐位比较。此次默认向量内核出现过约 2.17×10⁻¹⁹ 的单元素差异。在支持 Haswell 指令集的测试机上以 OPENBLAS_CORETYPE=Haswell 复核，保持断言原样。计时实验单独运行。

## 工业模型

```sh
python training/bench_a_sample_v37.py "$DATA" "$CHECKPOINTS" --repeats 5 > "$OUT/a.json"
python training/bench_b_sample_v37.py "$DATA" --repeats 5 > "$OUT/b.json"
python training/cold_v33.py "$DATA" --flight37 > "$OUT/cold.json"
python training/bench_random_v34.py "$DATA" "$OUT/reference" --make-baseline --workers 5
python training/bench_random_v34.py "$DATA" "$OUT/release37" --reference "$OUT/reference" \
  --candidate v37 --initial flight --update arrival --workers 5
```

首窗工具用真实 ZIP 重新拟合每折起点，核对起点、来源、验收和逐样本预测。uniform 按不放回抽取 25 条、按时间排序后前 5 条的精确入选概率积分。完整回放按原有九个种子、四台训练设备，先预测再释放标签。固定动作使用 flight、arrival、local，可用动作中没有相应选项时保留父件。复用此前已核对的 reference 也可。额外的 bench_renew_v37.py 在相同的旧版冷启动下隔离首次更新，无法替代完整回放。

## 监督构造

V35 指向此前私有实验目录，balanced 提供 A/B 的抽样计划和空闲提示。A 和 B 的非空闲动作重新计算代价。C 每轮从公开训练数据的四台设备中留出一台作预测目标，其他三台分别作初始拟合和内部复核。设备索引 3 不作训练目标，可以作其他折的来源。开发指标不具有设备完全独立性。每个可见状态按实际可部署结果选动作，失败按沿用父件计算。按提示去重后，保留有明显差异的 C 决策，只有至少一种实际候选造成损失且无候选更好才学习主动保留。只有 hold 可选的空闲轮另行保留。工作流不读取正式报告和隐藏数据。

```sh
python training/ab_panel_v37.py "$DATA" "$V35/balanced" "$OUT/abpanel"
python training/panel_v36.py "$DATA" "$OUT/abpanel" "$OUT/cold-folds" \
  --seed 37107 --folds 5 --draws 8 --workers 6 --collect-only
python training/panel_v36.py "$DATA" "$OUT/abpanel" "$OUT/policy" \
  --seed 37107 --folds 5 --draws 8 --cached "$OUT/cold-folds/folds.json"
```

## 微调与真实路由检查

PT 是安装 PyTRiO、Jinja2、tokenizers 的 Python，TOK 为 Qwen3.5-4B 的分词器目录。以下带 --execute 的命令产生费用。复现训练请另取唯一名称。--spot36 使用既有的七条抽查规则。route_v37.py 对完整回放第一个种子的四台设备，复用固定的启动和首次更新提示并核对输入摘要。更新提示来自固定父件，不能用来替代闭环表现。

```sh
NAME=lv37-abc-signal-r16-e2-s3731
PANEL="$OUT/policy"
RUN="$OUT/trio/$NAME"
"$PT" training/sampler.py train "$PANEL" "$TOK" "$OUT/trio" "$NAME" \
  --rank 16 --epochs 2 --batch 33 --lr .00018 --seed 3731 --execute
"$PT" training/sampler.py compare "$PANEL" "$TOK" "$OUT/trio" "$NAME" --only sampler --spot36 --execute
python training/audit_v35.py --spot36 "$PANEL" "$RUN" dist/lora_ver37.zip > "$OUT/audit.json"
python training/route_v37.py "$DATA" "$OUT/release37" "$RUN/weights.json" "$PT" "$TOK" "$RUN/route.jsonl" --execute
```

对首个种子的第 4 台训练设备还可进行一次完整闭环。以下命令产生十次真实请求。随后去掉 --execute 可离线核对已有调用、解析、验收和父件链。

```sh
python training/live_v37.py "$DATA" "$OUT/release37" "$RUN/weights.json" "$PT" "$TOK" "$OUT/live" --execute
```
