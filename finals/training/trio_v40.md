# lora_ver40 复现与验收

[工业模型与回放](../records/lora_ver40.md) · [LoRA 训练记录](../records/lv40-abc-evidence-r16-e3-s4031.md)

在本次提交的 finals 目录运行。使用 Python 3.11、NumPy 1.26.4、官方 SDK 1.0.10。DATA 是 v4 公开数据根目录，CHECKPOINTS 内含从官方源码训练的 fit-A、fit-B、fit-C，OUT 指向新的私有工作目录。R7 是保存 R7.zip、policy/audit.json、policy/meta.json 的私有基线目录。历史 A/B 对比与复用策略样本需要该目录。另一个可选输入 AB39 为 ver39 的 ab-live 实采目录。训练样本只来自公开训练数据及回放中已经释放的训练记录。公开验证用于验收与评估。

## 工业模型

```sh
set -eu
umask 077
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BASELINE_CPU_THREADS=1
mkdir -p "$OUT/trio"
python package.py all
(cd dist && sha256sum -c ../SHA256SUMS)
python check_inputs.py "$DATA" "$CHECKPOINTS"
python test_steady_v40.py
python test_overlay_v40.py
python test_terminal_v40.py
python training/start_v40.py "$DATA" > "$OUT/zip-check.json"
python training/bench_steady_v40.py "$DATA" > "$OUT/steady.json"
python training/fit_v40.py "$OUT/snapshot"
python "$OUT/snapshot/training/bench_overlay_v40.py" "$DATA" "$OUT/tight.json" --strict-history
python "$OUT/snapshot/training/bench_overlay_v40.py" "$DATA" "$OUT/before-terminal.json"
python training/bench_overlay_v40.py "$DATA" "$OUT/adaptive.json"
python training/check_ab_v40.py "$DATA" "$R7/R7.zip" > "$OUT/ab.json"
```

fit_v40.py 将 lora_ver40-fit.zip 中的开发快照还原至独立目录，核对两个包仅差末段读出及其接入点。正式的两组微调都用最终包重算监督。完整测试逐个执行 test_*.py，test_v5.py 需要 DATA 和 CHECKPOINTS，test_v6.py 需要 DATA。回归环境指定 OPENBLAS_CORETYPE=Haswell。复测 ver39 的首次更新时，将本次的 bench_overlay_v40.py 放到 lora_ver39 标签另一个检出的 finals/training 目录，再用该检出的代码运行，不加 --strict-history。两版本用相同设备划分、相同释放计划、相同动作和各自的实际验收。996 个随机窗口包含 9 组常用种子、40 组复测种子和两组各 100 个种子，另有 16 个固定节奏窗口。窗口与下面的 SDK 实验有重叠。

## 相同父模型和动作的 SDK 回放

```sh
python training/bench_random_v34.py "$DATA" "$OUT/reference" --make-baseline --workers 4
python training/bench_random_v34.py "$DATA" "$OUT/extra_ref" --make-baseline --group new --fresh --workers 4
schedule() {
    python training/bench_random_v34.py "$DATA" "$OUT/$1" --candidate "$2" --reference "$OUT/reference" \
        --initial "$3" --update "$4" --workers 4
    python training/bench_random_v34.py "$DATA" "$OUT/extra_$1" --candidate "$2" --reference "$OUT/extra_ref" \
        --initial "$3" --update "$4" --workers 4 --group new --fresh
}
schedule baseline37 v37 flight arrival-balance
schedule baseline39 v39 clock rate-balance
schedule test40 v40 clock rate-balance
for b in baseline37 baseline39; do
    python training/verify_v40.py "$OUT/$b" "$OUT/test40" > "$OUT/fixed36-$b.json"
    python training/verify_v40.py "$OUT/extra_$b" "$OUT/extra_test40" > "$OUT/fixed12-$b.json"
done
```

reference 和 extra_ref 由 v33 创建，供回放器核对初始父件与样本摘要。verify_v40.py 直接比较 ver37、ver39 与本版，分别核对父件、模型采用、发布样本与实际预测。临时预测通过且长期更新被拒时，上一批标签仍待吸收，因此下一次拟合看到两批数据。

## 反事实、微调与真实采样

```sh
python training/freeze_ab_v40.py "$R7" "$OUT/abpanel"
python training/panel_v36.py "$DATA" "$OUT/abpanel" "$OUT/policy" --seed 39107 --folds 8 --draws 16 --workers 6 --continuation balance --stratified
python training/confident_v40.py "$OUT/policy" "$OUT/robust"
```

先查看 policy 下的 costs.json、teacher.json 及 audit.json。每个目标设备由另外三台作为来源，留出第 4 台作为开发目标，其他折可用其训练样本作为来源。只在训练角色上构造策略标签，按提示摘要隔离开发集。首次更新保留不同工况与候选，后期在前向误差近似时优先 balance。PT 是已配置 PyTRiO 的 Python，TOK 是本地分词器和对话模板目录。以下带 --execute 的步骤产生计费调用，复现训练请指定新的唯一名称，每次把回执保存在独立目录。

```sh
# 两轮候选使用 NAME=lv40-abc-wear-r16-e2-s4031、PANEL=$OUT/policy、EPOCHS=2
NAME=lv40-abc-evidence-r16-e3-s4031
PANEL=$OUT/robust
EPOCHS=3
RUN=$OUT/trio/$NAME
"$PT" training/sampler.py train "$PANEL" "$TOK" "$OUT/trio" "$NAME" \
    --rank 16 --epochs "$EPOCHS" --batch 64 --lr .00016 --seed 4031 --execute
"$PT" training/sampler.py compare "$PANEL" "$TOK" "$OUT/trio" "$NAME" --only sampler --spot36 --execute
python training/audit_v35.py --spot36 "$PANEL" "$RUN" dist/lora_ver40.zip > "$OUT/audit.json"
python training/start_v40.py "$DATA" --weights "$RUN/weights.json" --python "$PT" --tokenizer "$TOK" --execute > "$RUN/start.json"
python training/live_ab_v25.py "$DATA" "$RUN/ab-live" "$RUN/weights.json" "$TOK" "$PT" --version 40 --execute
python training/bench_random_v34.py "$DATA" "$RUN/live36" --candidate v40 --reference "$OUT/reference" \
    --workers 4 --weights "$RUN/weights.json" --python "$PT" --tokenizer "$TOK" --execute
python training/bench_random_v34.py "$DATA" "$RUN/extra_live" --candidate v40 --reference "$OUT/extra_ref" \
    --group new --fresh --workers 2 --weights "$RUN/weights.json" --python "$PT" --tokenizer "$TOK" --execute
```

采样服务中断时，先确认同目录的写入进程已停止。用 `python training/resume_v40.py "$DATA" "$OUT/reference" "$RUN/weights.json" "$PT" "$TOK"` 检查两组中还缺哪些完整轨迹。若存在缺项且需要付费补采，在同一命令后加 --execute。该工具保留已通过核验的轨迹，另存未产生回执的中断目录。若已经有部分回执但整条轨迹不完整，将中止以免混用不同会话。终版的实采汇总由下列核验命令直接读取逐轮文件，不依赖原批处理完成标志。

仅复核已有回执时执行下列命令。除拟合时的代码包与监督摘要外，检查 Sampler 归属、每次原始回复和对应提示、合法候选、验收、实际采用及使用的检查点。每组比较只使用一份实采，变更基准不重复请求。

```sh
python training/verify_ab_v40.py "$AB39" "$RUN"
for b in baseline37 baseline39; do
    python training/verify_v40.py "$OUT/$b" "$RUN/live36" --weights "$RUN/weights.json" > "$RUN/live36-$b.json"
    python training/verify_v40.py "$OUT/extra_$b" "$RUN/extra_live" --weights "$RUN/weights.json" > "$RUN/live12-$b.json"
done
```

单设备会出现在多个种子中。比较时应同时检查分设备 RMSE、分段偏差、最坏窗口、最终模型和动作是否生效。完整数据、训练回执、Sampler 路径与正式评测材料保存在队内。
