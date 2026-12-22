# lora_ver50 复现

[实验报告](../records/lora_ver50.md) · [T01 训练记录](../records/top22-t01-r16-s4031.md)

使用 Python 3.11、NumPy 1.26.4 和官方 SDK 1.0.10。在 finals 目录执行。DATA 指向官方 v4 数据，CHECKPOINTS 存放从零训练的三个公开起点，OUT 使用新建的私有实验目录。两版采用同一批训练设备和释放顺序。

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BASELINE_CPU_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT/ref"
python package.py all
(cd dist && sha256sum -c ../SHA256SUMS)
python check_inputs.py "$DATA" "$CHECKPOINTS"
python test_local_v50.py
python -m zipfile -e dist/T01.zip "$OUT/ref"
cp -R training "$OUT/ref/"
for side in ref new
do
    dir="$OUT/ref/training"
    if [ "$side" = new ]; then dir=training; fi
    for seed in 9843361 5243111 63539131
    do
        python "$dir/bench_oracle_v48.py" "$DATA" "$OUT/$side-$seed.json" --start "$seed"
    done
    python "$dir/bench_short_v49.py" "$DATA" "$OUT/$side-short.json" --start 7480197 --count 14
    python "$dir/bench_cross_v46.py" "$DATA" "$OUT/$side-cross.json" --seed 3721498
    python "$dir/bench_fleet_v45.py" "$DATA" > "$OUT/$side-fleet.json"
done
for panel in 9843361 5243111 63539131 short
do
    python training/paired_v50.py "$OUT/ref-$panel.json" "$OUT/new-$panel.json" > "$OUT/$panel-summary.json"
done
python "$OUT/ref/training/bench_disjoint_v49.py" "$DATA" "$OUT/ref-split.json" --seed 527347 --count 16
python training/bench_disjoint_v49.py "$DATA" "$OUT/new-split.json" --seed 527347 --count 16 --reference "$OUT/ref-split.json" > "$OUT/disjoint.json"
```

三个面板分别用于开发、选型和独立种子复验。短寿命补充面板按四条训练样本预筛，配对分组取 T01 的 interval、short、weak 和 gain。互斥回放仅使用误差汇总，脚本中的 transition 字段是 ver49 专用。各版本的 test_*.py 在独立进程运行，test_v5.py 传入 DATA 和 CHECKPOINTS，test_v6.py 传入 DATA，其他脚本无参数。历史临时读数测试使用归档源码。

## 真实采样

以下操作产生服务费用。WEIGHTS 指向 T01 的 weights.json，TOK 是对应分词器目录，PT 为 PyTRiO 解释器，AB_REF 是 T01 的实采 A/B 目录。T01 的内部版本号为 ver47，定向回放只在临时副本中设置此别名，原 ver47 不变。模型检查点及原始输出不进入公开仓库。

```sh
cp "$WEIGHTS" "$OUT/weights.json"
python training/live_ab_v25.py "$DATA" "$OUT/ab-live" "$WEIGHTS" "$TOK" "$PT" --version 50 --execute
python training/verify_ab_v50.py "$AB_REF" "$OUT" > "$OUT/ab-comparison.json"
mkdir "$OUT/sdk"
cp -R training src dist SHA256SUMS "$OUT/sdk/"
cd "$OUT/sdk"
cp dist/T01.zip dist/lora_ver47.zip
sed -i '/  lora_ver47.zip$/d' SHA256SUMS
sha256sum dist/T01.zip | sed 's|dist/T01.zip|lora_ver47.zip|' >> SHA256SUMS
python training/probe_trend_v50.py "$DATA" "$OUT/probe" --python "$PT" --tokenizer "$TOK" --weights "$WEIGHTS" --execute
python training/probe_trend_v50.py "$DATA" "$OUT/short-probe" --short-plan --python "$PT" --tokenizer "$TOK" --weights "$WEIGHTS" --execute
```
