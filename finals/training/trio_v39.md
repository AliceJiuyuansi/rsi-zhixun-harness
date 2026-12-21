# lora_ver39 复现与验收

[实验报告](../records/lora_ver39.md) · [局部延续权重](../records/lv39-abc-exposure-r16-e3-s3929.md) · [平衡延续权重](../records/lv39-abc-balance-r16-e3-s3931.md) · [扩大状态覆盖的权重](../records/lv39-abc-wide-r16-e3-s3931.md)

从本次提交的 finals 目录运行。Python 3.11、NumPy 1.26.4、现场赛 SDK 1.0.10。DATA 是官方 v4 公开数据根，CHECKPOINTS 包含按官方配置从零训练的 fit-A、fit-B、fit-C。OUT 是仓库外的空工作区。R7 为队内保存的 R7.zip、policy 下的 audit.json 和 meta.json，以及 paired 下的完整回放。公开包的构建、官方接口检查、气路干预和首次更新消融均可在无需 R7、无需模型服务的条件下运行。只有冻结历史监督和与历史方案逐轮对比需要对应私有产物。

## 先核验工业模型

```sh
set -eu
umask 077
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BASELINE_CPU_THREADS=1
mkdir -p "$OUT/trio"
python package.py all
(cd dist && sha256sum -c ../SHA256SUMS)
python check_inputs.py "$DATA" "$CHECKPOINTS"
python test_censor_v39.py
python test_update_v39.py
python training/start_v39.py "$DATA" > "$OUT/zip-check.json"
python training/stress_v39.py "$DATA" > "$OUT/stress.json"
python training/bench_update_v39.py "$DATA" "$OUT/events.json"
python training/bench_update_v39.py "$DATA" "$OUT/extra.json" \
    --seeds 32117 32147 32189 741803 1269971 5689223 5100347 7200593 9300679 $(seq 991001 991100)
python training/check_ab_v39.py "$DATA" "$R7/R7.zip" > "$OUT/ab.json"
```

全量历史测试见 [ver37](trio_v37.md)。本次测试脚本在支持 Haswell 的主机上设置 OPENBLAS_CORETYPE=Haswell。压力测试只扰动训练设备留出的解码特征。消融共用相同首轮父件，再分别跑各自的真实验收和后续递推。额外种子增加的是采样窗口，设备仍然是相同四台。

## 固定动作与反事实

```sh
python training/bench_random_v34.py "$DATA" "$OUT/reference" --make-baseline --workers 5
run_schedule() {
    python training/bench_random_v34.py "$DATA" "$OUT/$1" --candidate "$2" \
        --reference "$OUT/reference" --initial "$3" --update "$4" --workers 5
}
run_schedule balance37 v37 flight arrival-balance
run_schedule arrival39 v39 clock arrival
run_schedule release39 v39 clock rate
run_schedule balanced14 v39 clock arrival-balance
run_schedule balanced39 v39 clock rate-balance
python training/freeze_ab_v39.py "$R7" "$OUT/abpanel"
python training/panel_v36.py "$DATA" "$OUT/abpanel" "$OUT/policy" \
    --seed 39107 --folds 8 --draws 16 --workers 6
python training/panel_v36.py "$DATA" "$OUT/abpanel" "$OUT/policy2" \
    --seed 39107 --folds 8 --draws 16 --workers 6 \
    --cached "$OUT/policy/folds.json" --continuation balance
python training/panel_v36.py "$DATA" "$OUT/abpanel" "$OUT/policy3" \
    --seed 39107 --folds 8 --draws 16 --workers 6 \
    --cached "$OUT/policy/folds.json" --continuation balance --stratified
```

额外 12 条窗口按下列命令独立运行。首次校验不指定 --execute，只比较固定动作。三组新种子在 --fresh 的实现中固定，和前 36 条的释放记录不重复。

```sh
python training/bench_random_v34.py "$DATA" "$OUT/extra_ref" --make-baseline --group new --fresh --workers 6
for arg in "37 flight arrival-balance" "39 clock rate-balance" "39_local clock rate"; do
    set -- $arg
    python training/bench_random_v34.py "$DATA" "$OUT/extra_$1" --candidate "v${1%_local}" \
        --reference "$OUT/extra_ref" --initial "$2" --update "$3" --group new --fresh --workers 6
done
```

每份反事实以三个来源和一个被留设备构成。只从训练文件建立监督。成本记录见 costs.json，分组选择见 teacher.json。后两套监督使用同一份有摘要校验的反事实。第三套与第二套保持相同的后续偏好、训练种子和批大小，第一批标签到达时改用 160 条不同记录，arrival、rate、hold 分别为 36、108、16 条。除首次更新外，对后续前向损失接近且优于保留父模型的样本，分别优先 local 或 balance。若原始读数不能通过审核，监督使用回退后的实测损失。

## 训练与实采

以下含 --execute 的命令产生计费调用。PT 为已配置 PyTRiO 的 Python，TOK 为分词器及聊天模板。每个训练名只用一次，重放已有回执时跳过训练与 compare，按需去掉 paired_v39.py 的 --execute。

```sh
train_and_replay() {
    NAME=$1
    PANEL=$OUT/$2
    RUN=$OUT/trio/$NAME
    "$PT" training/sampler.py train "$PANEL" "$TOK" "$OUT/trio" "$NAME" \
        --rank 16 --epochs 3 --batch "$3" --lr .00016 --seed "$4" --execute
    "$PT" training/sampler.py compare "$PANEL" "$TOK" "$OUT/trio" "$NAME" --only sampler --spot36 --execute
    python training/audit_v35.py --spot36 "$PANEL" "$RUN" dist/lora_ver39.zip
    python training/route_v37.py "$DATA" "$OUT/release39" "$RUN/weights.json" "$PT" "$TOK" "$RUN/route.jsonl" --version 39 --execute
    python training/start_v39.py "$DATA" --weights "$RUN/weights.json" --python "$PT" --tokenizer "$TOK" --execute > "$RUN/start.json"
    python training/live_ab_v25.py "$DATA" "$RUN/ab-live" "$RUN/weights.json" "$TOK" "$PT" --version 39 --execute
    python training/paired_v39.py "$DATA" "$OUT/balance37" "$R7/paired" \
        "$OUT/release39" "$OUT/arrival39" "$OUT/balanced39" "$OUT/balanced14" \
        "$RUN/weights.json" "$PT" "$TOK" "$RUN/paired" --execute > "$RUN/paired-report.json"
}
train_and_replay lv39-abc-exposure-r16-e3-s3929 policy 32 3929
train_and_replay lv39-abc-balance-r16-e3-s3931 policy2 64 3931
train_and_replay lv39-abc-wide-r16-e3-s3931 policy3 64 3931
```

paired_v39.py 校验同设备、种子、样本释放顺序、数据与父件摘要，按每一步实际 Sampler 答案匹配已运行的 SDK 路径。相同请求离线只采一次，另有分歧时单独执行整条交互轨迹。checked 是实采决策对应的结果，不代表每个窗口都独立调用了十次云模型。现场仍由平台逐轮调用。正式成绩、原始日志、账号信息、数据和权重路径不写入公开仓库。

## 额外 12 条完整交互

用上述额外窗口分别验证两套偏好 balance 的权重。每个权重实际发起 120 次请求。最后一条命令仅核验磁盘上的配对和调用，不产生计费请求。第三套训练在第二套额外窗口回放之后启动，因此这些窗口只提供重复检验，不能算作第三套的独立盲测。

```sh
for NAME in lv39-abc-balance-r16-e3-s3931 lv39-abc-wide-r16-e3-s3931; do
    RUN=$OUT/trio/$NAME
    python training/bench_random_v34.py "$DATA" "$RUN/extra_live" --candidate v39 \
        --reference "$OUT/extra_ref" --group new --fresh --workers 3 \
        --weights "$RUN/weights.json" --python "$PT" --tokenizer "$TOK" --execute
    python training/verify_fresh_v39.py "$OUT/extra_37" "$RUN" > "$RUN/verified12.json"
done
```
