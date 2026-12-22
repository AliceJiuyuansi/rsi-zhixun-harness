# 训练和实验记录

## lora_ver52

[实验报告](../records/lora_ver52.md) · [复现](trio_v52.md) · [训练记录](../records/lv52-atlas-r16-e3-s5253.md)

oracle_v52 检查独立专家上限和真实采样决定。bench_v52 对比五阶段互斥数据流，panel_v52 从训练设备生成策略标签，probe_trend_v52 和 verify_ab_v52 核对实包预测和验收。

## lora_ver51

[实验报告](../records/lora_ver51.md) · [复现](trio_v51.md) · [训练记录](../records/top22-t01-r16-s4031.md)

actions_v51 对比相同父模型上的三种决定，使用模型可见的数值摘要测试跨设备预测动作代价的可行性。probe_trend_v51 在两个独立进程中启动 ver50 和 ver51 源码包。

## lora_ver50

[报告](../records/lora_ver50.md) · [训练记录](../records/top22-t01-r16-s4031.md) · [复现](trio_v50.md)

paired_v50 对齐 T01 和 ver50 的逐窗结果，按 T01 的验收状态分组。probe_trend_v50 用真实采样执行两版完整提交包，复核首次更新和下一批拟合前的输出。

## lora_ver49

[实验报告](../records/lora_ver49.md) · [原始训练记录](../records/lv40-abc-evidence-r16-e3-s4031.md) · [复现命令](trio_v49.md)

bench_disjoint_v49 在四台来源设备间逐台留出，比较三种时间安排。所有计分行与更新行互斥。verify_v49、probe_trend_v49 核验实包实际采用的模型和预测变化，verify_ab_v49 和 verify_labels_v49 检查 A、B 路径和标签。

## lora_ver48

[实验报告](../records/lora_ver48.md) · [原始训练记录](../records/lv40-abc-evidence-r16-e3-s4031.md) · [复现命令](trio_v48.md)

bench_oracle_v48 逐台留出原始训练波形，轮换首批样本中的验证位置。verify_oracle_v48 比较单点验证、实际采用和事后最优候选。group_oracle_v48 核对设备分组和最差一成。verify_v48、probe_trend_v48 使用实采回执核对状态延续和临时修正。

## lora_ver47

[实验报告](../records/lora_ver47.md) · [原始训练记录](../records/lv40-abc-evidence-r16-e3-s4031.md) · [复现命令](trio_v47.md)

A 用 bench_transfer_v47 与 bench_channel_v47 独立评估有类别条件和无类别条件的扰动，用 bench_burst_sdk_v47 核对两个 ZIP 的真实服务输出。C 用 verify_v47 和 probe_trend_v47 分别核查常规窗口与弱票条件。

## lora_ver46

[实验报告](../records/lora_ver46.md) · [原始训练记录](../records/lv40-abc-evidence-r16-e3-s4031.md) · [复现命令](trio_v46.md)

A 用 bench_carrier_v46 对比原分类器，用 bench_shapes_v46、bench_translate_v46 检查形态留出和共振漂移。C 用 bench_cross_v46 跟踪多通道扰动后的 S2 到 S5，用 verify_v46 和 probe_trend_v46 核对新修正是否实际采用。

## lora_ver45

[实验报告](../records/lora_ver45.md) · [原始训练记录](../records/lv40-abc-evidence-r16-e3-s4031.md) · [复现命令](trio_v45.md)

bench_carrier_v45 对照 A 的两个分类器，bench_shapes_v45 用另一套分组复查。bench_fleet_v45 变更 C 的来源投票比例。verify_v45 核查真实采样回放，probe_trend_v45 用实际 ZIP 重放触发首次修正和临时保留的三种工况。

## lora_ver44

[实验报告](../records/lora_ver44.md) · [原始训练记录](../records/lv40-abc-evidence-r16-e3-s4031.md) · [复现命令](trio_v44.md)

bench_races_v44 默认执行 A 的全量训练流程。bench_reserve_v44 和 bench_gas_v44 检查冷启动。bench_release_v44 从原始传感器信号生成设备偏移，bench_gate_v44 轮换首批验证样本。verify_v44 逐轮核验实采结果。

## lora_ver43

[实验报告](../records/lora_ver43.md) · [原始训练记录](../records/lv40-abc-evidence-r16-e3-s4031.md) · [复现命令](trio_v43.md)

bench_orders_v43 检查 A 的跨形态识别。bench_sensor_v43 和 bench_gas_v43 从原始输入施加扰动，bench_transient_v43 对照冷端读数。verify_v43 将实采回执与 ver41、ver42 逐轮配对。

## lora_ver42

[实验记录](../records/lora_ver42.md) · [沿用的训练记录](../records/lv40-abc-evidence-r16-e3-s4031.md) · [复现命令](trio_v42.md)

bench_modes_v42 和 bench_launch_v42 比较 A 的故障分类和 C 的冷启动。verify_v42 核对与 ver41、ver40 同权重的实采轨迹，也支持 ver37 固定动作对照。

## lora_ver41

[实验报告](../records/lora_ver41.md) · [沿用 ver40 权重](../records/lv40-abc-evidence-r16-e3-s4031.md) · [复现命令](trio_v41.md)

通过已登记的 ver40 训练包确认采样器来源，独立核对 ver41 发布包、原始回执、逐轮动作、采用结果及下一轮父模型。bench_consensus_v41、bench_shift_v41 和 audit_a41 分别检查 C 冷启动、首次更新的偏移敏感性和 A 分类稳健性。

## lora_ver40

[工业模型与配对回放](../records/lora_ver40.md) · [训练记录](../records/lv40-abc-evidence-r16-e3-s4031.md) · [复现命令](trio_v40.md)

先核验工业模型、采样规律与临时预测验收，再重训 LoRA。verify_v40.py 支持以 ver39 或 ver37 固定动作作为基准，通过回执核对真实采样和检查点。

## lora_ver39

[工业模型与配对回放](../records/lora_ver39.md) · [推荐权重](../records/lv39-abc-wide-r16-e3-s3931.md) · [复现命令](trio_v39.md)

先做设备留出和速率消融，再训练三套 LoRA。paired_v39.py 比对 36 条 SDK 轨迹和实采动作，verify_fresh_v39.py 核验另 12 条完整交互。基线为 ver37 固定动作，R7 单列。

## lora_ver38

[复现](trio_v38.md) · [算法报告](../records/lora_ver38.md) · [训练记录](../records/lv38-abc-fleet-r16-e3-s3829.md)

A、B 沿用 R7。训练前评估逐台留出的气路响应、退化速率与可部署候选上限。用同一父模型上的配对结果训练选择器，分开核对固定策略、真实权重回复与验收后的预测。

## lora_ver37

[复现](trio_v37.md) · [模型报告](../records/lora_ver37.md) · [训练记录](../records/lv37-abc-signal-r16-e2-s3731.md)

初始候选拟合前按任务筛选。A 保留弱故障与各类工况，B 保留时间段内真实原型，C 使用全量训练和逐样本专家。按候选实际采用结果重算监督，过滤无区分力的平局。

## lora_ver36

[复现](trio_v36.md) · [模型报告](../records/lora_ver36.md) · [微调记录](../records/lv36-abc-flight-r16-e2-s3617.md)

先比较 lifetime、scale、独立寿命与有界融合，再在相同起点下比较首次更新和后续策略。固定动作的前向 RMSE 与抽查的模型动作分别记录。

## lora_ver35

[实验复现](trio_v35.md) · [模型报告](../records/lora_ver35.md) · [所选权重训练](../records/lv35-abc-regime-r16-e2-s3529.md)

使用公开训练集生成按状态区分的更新代价。对照时同时看随机窗口、固定节奏、整台留出、短期读数、令牌和 CPU。私有训练回执、权重路径及数据保留在仓库外。

## lora_ver34

[复现手册](trio_v34.md) · [模型对照和验收](../records/lora_ver34.md) · [实采样核验](audit_policy_v34.py)

用公开训练轨迹模拟每次信息释放。先检验冷启动估计和增量动作，再构建同父反事实样本。Qwen 决定当前使用的参数配置，工业模型依据单条飞行计算修正。模型输出、实际训练、验收及部署分别核验。公开验证仅用于评价和模型选择。

## lora_ver33

[实验与边界](../records/lora_ver33.md) · [沿用的 LoRA 训练记录](../records/lv32-abc-frontier-r16-e5-s3030.md)

在 finals 下使用 Python 3.11、NumPy 1.26.4、contest-harness 1.0.10。DATA 为公开 v4 数据根目录，CHECKPOINTS 为按官方配置从零训练的起点目录，OUT 为仓库外的新目录。下面的固定动作实验不调用云服务。

```bash
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
python package.py all
(cd dist && sha256sum -c ../SHA256SUMS)
python check_inputs.py "$DATA" "$CHECKPOINTS"
python test_v33.py
python training/cold_v33.py "$DATA" > "$OUT/cold.json"
python training/verify_host_v33.py "$DATA" "$OUT/host" --workers 3
python training/bench_random_v32.py "$DATA" "$OUT/pairs" --workers 3 --baseline v32 --challenger v33
python training/bench_random_v32.py "$DATA" "$OUT/reference" --workers 3 --challenger v33
```

逐条复核实验同时跑旧版教师复核、旧版逐条复核、新版逐条复核。三组均先选 lifetime，再选 carry，重试时若可用则优先 offset。随机窗口按原六个种子，固定首次 lifetime 和更新 carry，动作不可用时保留父模型。单独回放旧包时设置 `RSI_REPLAY_V32_C_ONLINE=1` 可重现真实逐条复核。重现历史训练实验时，使用对应标签的工作树与原始说明。

实采样复核需已有的 ver32 持久化权重回执和授权的 PyTRiO 环境。以下命令会调用付费服务。WEIGHTS 为私有 weights.json，TOK 为分词器目录，PT 为安装 PyTRiO 的 Python 路径。

```bash
for kind in native brief early middle late; do
    mode=$kind
    flags=--native
    case "$kind" in
        native) mode=sparse ;;
        brief) mode=sparse; flags="" ;;
    esac
    for i in 0 1 2 3; do
        python training/brief_sdk_v21.py "$DATA" "$OUT/$kind/v33-$i" "$WEIGHTS" "$TOK" "$PT" v33 --device "$i" --schedule "$mode" $flags --execute
    done
    python training/audit_folds_v22.py "$OUT/$kind" "$WEIGHTS" --versions 33 > "$OUT/$kind.json"
done
python training/live_ab_v25.py "$DATA" "$OUT/ab" "$WEIGHTS" "$TOK" "$PT" --version 33 --execute
```

## lora_ver32

[实验报告](../records/lora_ver32.md) · [LoRA 训练与逐轮回放](trio_v32.md) · [C 的蒸馏与计算](../records/distill_v32.md) · [B 的无损计算](../records/b_speed_v32.md)

在 finals 下，使用 Python 3.11、NumPy 1.26.4、contest-harness 1.0.10。DATA 是公开数据根目录，CHECKPOINTS 是按官方配置从零训练所得的起点目录，OUT 是仓库外新建的绝对路径。以下回放固定动作，不需要云端接口。

```bash
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
python package.py all
(cd dist && sha256sum -c ../SHA256SUMS)
python check_inputs.py "$DATA" "$CHECKPOINTS"
for f in test_*.py; do
    case "$f" in
        test_v5.py) python "$f" "$DATA" "$CHECKPOINTS" ;;
        test_v6.py) python "$f" "$DATA" ;;
        *) python "$f" ;;
    esac
done
python training/lifetime_oracle_v32.py "$DATA" "$OUT/oracle.json"
python training/bench_random_v32.py "$DATA" "$OUT/random32" --workers 3
for mode in sparse early middle late; do
    python training/replay_c_v23.py "$DATA" "$OUT/control-$mode" "$mode" --versions v31 v32 --actions A6 A1
done
```

先核对每个父件的固定候选和事后上限。相同状态下选择器的机会由一步对照衡量，连续部署收益用 SDK 回放。后者每个窗口留出一整台，其余三台重新训练，五批各预测五条，下一批来临前释放四条给训练、一条给验收。验证文件只用于验收。真实采样另见训练说明，ORACLE 可直接使用上面的 oracle.json。若已生成该文件，请跳过重复生成步骤。

## lora_ver31

[实验报告](../records/lora_ver31.md) · [B 资源开销与复测](../records/b_cpu_v31.md) · [LoRA 三次独立训练及云端核对](trio_v31.md)

在仓库的 finals 下执行。DATA 指向官方 v4 数据目录，LOG 是仓库外的新目录。使用 Python 3.11、NumPy 1.26.4、官方 SDK 1.0.10。公开训练文件内按时间划分，公开验证只做验收和评估。

```bash
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$LOG"
python package.py lora_ver30
python package.py lora_ver31
python test_v31.py
python test_v30_b.py
python test_b_cpu_v31.py
python training/bearing_oracle_v31.py "$DATA" "$LOG" --sdk
python training/bearing_stress_v31.py "$DATA" "$LOG/stress.json"
python training/bearing_stress_v31.py "$DATA" "$LOG/shifted.json" --shifted
python training/bearing_live_v31.py "$DATA" "$LOG/shifted.json" "$LOG/dry"
```

1. [候选实验](bearing_oracle_v31.py)从 ZIP 加载算法。基础模型用 B 配置的 seed 42 训练。训练集尾部 390 条不参与提示训练。启动监督使用前缀训练、后续 120 条内部验收、再往后 78 条打分。更新监督按 9 种批宽和不同截点模拟释放。各批轮换 5 种留验位置，同一父件比较所有合法动作和保留。预测后才能将对应训练行加入下一步。动作风险是下一批、其余全部未来行和已留验行的 MSE 按 60%、10%、30% 加权后开平方。按风险最小的合格动作生成标签，相对保留不足 1% 则标保留。
2. 为模拟两种安装增益，只对训练前缀中预留的原始验收行做 0.7 或 1.4 倍振幅变换，功率谱在对数域做等价平移。来批和训练行均不变。另保留增益 1 的同源压力对照，不进入监督。纯训练文件模拟中的起点固定为 forward，可单独定位更新差异。公开验证文件只在写完监督和 Oracle 后通过 `--sdk` 读取，用于复算固定动作和验收。真实启动选择另由 SDK 核对。
3. `oracle.json` 汇总未审核和审核后单步上限。`counterfactual.json` 保存父件、候选和各项风险。`bpanel.json` 是去重后的 B 提示候选集。实际抽样需继续执行[LoRA 说明](trio_v31.md)。`sdk-fixed.json` 为相同公开数据日程的固定动作模拟。实验目录保留各自输入、回执、样本摘要和全过程记录，均不放进参赛包。
4. [随机留验](bearing_stress_v31.py)的第一组在每个窗口的末尾划 5 批，每批宽度为 39、52、65、78、91、104、117、130、156 之一，每批随机留出约五分之一。第二组将终点提前半批，改用 46、58、71、85、99、114、122、139、148 和五个新种子。窗口互相重叠。两组都是开发压力测试。旧版控制共用冻结起点，切回原先的校准和验收。模拟比较每批一次候选，不执行下一轮重试。单独的真实 SDK 十轮回放保留重试。
5. [跨窗口实际选项](bearing_live_v31.py)先用固定 track 确认每个窗口逐项复现，随后使用发布模型的权重回执。保持 forward 起点不变，动态调用四次并将部署结果传给下一批。TOK、PT、权重 JSON 与正式训练记录使用同一配置。执行以下命令会调用计费推理。只在同一组数据、权重和提示下复用上次中断前的原始请求与响应。

```bash
python training/bearing_live_v31.py "$DATA" "$LOG/shifted.json" "$LOG/online" \
  --weights "$weights" --tokenizer "$TOK" --python "$PT" --execute
```

若要复现早期两次训练，先用 `python training/rebuild_rc2_v31.py "$CONTROL"` 创建隔离目录，再在其中的 finals 重新生成控制版监督和摘要。控制版的历史否决直接保留父件，发布版会先检查较短的预测跨度。不得将控制版 ZIP 作为发布版提交。

## lora_ver30

[配对实验](../records/lora_ver30.md) · [B 的分批计算与耗时](../records/ims_v30.md) · [C 的辨识消融](../records/sysid_v30.md) · [三次 LoRA 微调、监督构造与在线复核](trio_v30.md)

从仓库根目录开始，使用 Python 3.11、NumPy 1.26.4、官方 SDK 1.0.10。先将 DATA 指向解压的 v4 数据根目录、CHECKPOINTS 指向由官方训练代码从零训练的三套起点、LOG 指向全新的私有输出目录。均使用绝对路径。各版本在独立进程解包，不共享解码模块。

```bash
set -eu
umask 077
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$LOG"
cd finals
python package.py all
(cd dist && sha256sum -c ../SHA256SUMS)
python check_inputs.py "$DATA" "$CHECKPOINTS"
for f in test_*.py; do
  case "$f" in
    test_v5.py) python "$f" "$DATA" "$CHECKPOINTS" ;;
    test_v6.py) python "$f" "$DATA" ;;
    *) python "$f" ;;
  esac
done
python training/health_oracle_v30.py "$DATA" > "$LOG/health.json"
python training/bench_a25.py "$DATA" --versions lora_ver29 lora_ver30 --include-b --repeats 1 > "$LOG/bench.json"
python training/stress_c_v27.py "$DATA" --versions 29 30 --actions A4 A6 > "$LOG/stress.json"
python training/stress_c_v27.py "$DATA" --versions 29 30 --actions A4 A6 --coherent > "$LOG/coherent.json"
```

以下为固定动作 SDK 回放。对照两种冷启动策略，后续都优先联合更新。逐项核对配对随机种子、留出设备、窗口和父件。真实采样单独见[选择器实验](trio_v30.md)。压力测试只改变派生后的气路读数，不会重新生成 512 个分箱的原始波形。

```bash
seeds="62361 62362 270331 270332 281001 281002 281003 281004"
fresh="290171 290172 290173 290174"
for mode in sparse early middle late; do
  python training/replay_c_v23.py "$DATA" "$LOG/A6-$mode" "$mode" --versions v29 v30 --actions A3 A6
done
for v in 29 30; do
  act=A3
  if [ "$v" = 30 ]; then act=A6; fi
  python training/transfer_v22.py "$DATA" "lora_ver$v" --action "$act" --full-only > "$LOG/full-$v-$act.json"
  for seed in $seeds $fresh; do
    python training/robust_v21.py "$DATA" "lora_ver$v" --action "$act" --blocks --seed "$seed" > "$LOG/$act-$seed-$v.jsonl"
  done
done
for seed in $seeds $fresh; do
  python training/robust_v21.py --blocks --compare "$LOG/A3-$seed-29.jsonl" "$LOG/A6-$seed-30.jsonl" > "$LOG/A6-$seed-pair.json"
done
python training/summary_c_v27.py "$LOG" --versions 29 30 --pairs A3:A6 --seeds $seeds > "$LOG/primary.json"
python training/summary_c_v27.py "$LOG" --versions 29 30 --pairs A3:A6 --seeds $fresh > "$LOG/fresh.json"
```

第一版融合与首两次重训使用独立的对照包。在仓库外选择一个不存在的绝对路径 CONTROL，运行 `python training/rebuild_rc1_v30.py "$CONTROL"`，然后进入 `"$CONTROL/finals"` 复核。辨识消融与发布模型的冷启动门控不同，详见[消融说明](../records/sysid_v30.md)。第三次训练使用发布包。

## lora_ver29

[实验报告](../records/lora_ver29.md)汇总模型表现。三份训练记录分别对应[初次训练](../records/lv29-abc-pulse-r16-e5-s2929.md)、[重采样训练](../records/lv29-abc-joint-r16-e4-s3929.md)和[强化重试样本的训练](../records/lv29-abc-retry-r16-e5-s2929.md)。以下命令从仓库根目录开始，使用 Python 3.11、NumPy 1.26.4 和官方 SDK 1.0.10。DATA 指向解压后的 v4 数据目录，CHECKPOINTS 指向从零训练的三个起点检查点目录，LOG 是新的私有输出目录。使用绝对路径。历史测试脚本分别在独立进程中运行。

```bash
set -eu
umask 077
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$LOG"
cd finals
python package.py all
(cd dist && sha256sum -c ../SHA256SUMS)
python check_inputs.py "$DATA" "$CHECKPOINTS"
for f in test_*.py; do
  case "$f" in
    test_v5.py) python "$f" "$DATA" "$CHECKPOINTS" ;;
    test_v6.py) python "$f" "$DATA" ;;
    *) python "$f" ;;
  esac
done
python training/health_oracle_v29.py "$DATA" > "$LOG/health.json"
python training/starter_oracle_v26.py "$DATA" --versions lora_ver28 lora_ver29 --actions A4 A3 > "$LOG/oracle.json"
python training/stress_c_v27.py "$DATA" --versions 28 29 --actions A4 A3 > "$LOG/stress.json"
python training/stress_c_v27.py "$DATA" --versions 28 29 --actions A4 A3 --coherent > "$LOG/coherent.json"
python training/bench_a25.py "$DATA" --versions lora_ver28 lora_ver29 --include-b --repeats 1 > "$LOG/bench.json"
```

固定动作的配对回放不调用在线服务。ver28 的原生采样四折均为 typed 后联合更新，主对照用 A7 对 A3。另跑 A7 对 A4。消融对照用 A5 对 A3，可在新的输出目录将旧动作换成 A5。压力测试同时比较两组，两个槽位分别对应旧版 A7 和 A5。以下继续在 finals 目录运行。

```bash
seeds="62361 62362 270331 270332 281001 281002 281003 281004"
fresh="290171 290172 290173 290174"
for a in A3 A4; do
  subset="$seeds"
  if [ "$a" = A3 ]; then subset="$seeds $fresh"; fi
  for mode in sparse early middle late; do
    python training/replay_c_v23.py "$DATA" "$LOG/$a-$mode" "$mode" --versions v28 v29 --actions A7 "$a"
  done
  for v in 28 29; do
    act=A7
    if [ "$v" = 29 ]; then act="$a"; fi
    if [ "$a" = A4 ] && [ "$v" = 28 ]; then continue; fi
    python training/transfer_v22.py "$DATA" "lora_ver$v" --action "$act" --full-only > "$LOG/full-$v-$act.json"
    for seed in $subset; do
      python training/robust_v21.py "$DATA" "lora_ver$v" --action "$act" --blocks --seed "$seed" > "$LOG/$act-$seed-$v.jsonl"
    done
  done
  for seed in $subset; do
    python training/robust_v21.py --blocks --compare "$LOG/A7-$seed-28.jsonl" "$LOG/$a-$seed-29.jsonl" > "$LOG/$a-$seed-pair.json"
  done
done
python training/summary_c_v27.py "$LOG" --versions 28 29 --pairs A7:A3 A7:A4 --seeds $seeds > "$LOG/primary.json"
python training/summary_c_v27.py "$LOG" --versions 28 29 --pairs A7:A3 --seeds $fresh > "$LOG/fresh.json"
```

基准版本的真实采样另用 ver28 当时登记的 ver25 权重。以下会调用 PyTRiO，V28_WEIGHTS 为对应的私有 weights.json，PT 和 TOK 的定义见下方。

```bash
for i in 0 1 2 3; do
  python training/brief_sdk_v21.py "$DATA" "$LOG/native28/v28-$i" "$V28_WEIGHTS" "$TOK" "$PT" v28 --device "$i" --native --execute
done
python training/audit_folds_v22.py "$LOG/native28" "$V28_WEIGHTS" --versions 28 > "$LOG/native28.json"
```

LoRA 监督仅来自公开训练数据。V25_PANEL 为按[第 25 版流程](#lora_ver25)产生的私有 panel 目录，仅取 A、B 标签。先做 Oracle，再用 [trio_panel_v29.py](../training/trio_panel_v29.py) 生成监督。使用绝对路径，LOG 应位于仓库之外，当前工作目录为 finals。

[最终模型训练](../records/lv29-abc-bridge-r16-e5-s2929.md)使用发布 ZIP 重新生成监督，单独执行以下步骤即可复现最终训练数据。[重采样](../training/trio_resample_v29.py)保留有实测收益的联合更新与优势明显的其他动作。B 原有的 12 条训练重试样本各重复一次，保持类别比例。以下命令使用前文生成的 `$LOG/health.json`。

```bash
python training/trio_panel_v29.py "$DATA" "$V25_PANEL" "$LOG/d5/initial" --seed 2929
python training/trio_resample_v29.py "$LOG/d5/initial" "$LOG/d5/panel" --repeat-b-retries
python training/trio_probe_v29.py "$DATA" "$LOG/d5/panel" "$LOG/d5/dry-full"
```

另有三组使用原型 ZIP 的训练对照。复现这些对照时，在单独目录重建同一原型的源码和 ZIP。初次训练使用完整监督，第二组只筛选 C 增量训练样本，第三组再对 B 的 12 条训练重试样本各重复一次。各组均保留诊断提示。

```bash
python training/rebuild_probe_v29.py "$LOG/control"
(
  cd "$LOG/control/finals"
  python package.py lora_ver28
  python training/health_oracle_v29.py "$DATA" > "$LOG/control/health.json"
  python training/trio_panel_v29.py "$DATA" "$V25_PANEL" "$LOG/d4/panel" --seed 2929
  python training/trio_probe_v29.py "$DATA" "$LOG/d4/panel" "$LOG/d4/dry-full"
  python training/trio_resample_v29.py "$LOG/d4/panel" "$LOG/d4b/panel"
  python training/trio_resample_v29.py "$LOG/d4/panel" "$LOG/d4c/panel" --repeat-b-retries
)
```

以下命令会产生 PyTRiO 费用。PT 为已配置 PyTRiO 的解释器，TOK 为对应 Qwen3.5-4B 的分词器目录，AB_REFERENCE 为包含 private.json 的 ver25 A、B 真实采样对照目录。训练环境使用 Python 3.12、PyTRiO 0.2.10、tokenizers 0.23.3 和 Jinja2 3.1.6。权重路径、原始提示与回执均留在私有目录。FINAL_NAME 为最终模型的未用训练名称，FIRST_NAME、SECOND_NAME 和 THIRD_NAME 分别对应原型对照的三个独立名称。下面的函数在子进程中运行，每组从同一基础模型新建 LoRA。

```bash
train_and_check_ver29() (
  run="$LOG/$1"
  name="$2"
  epochs="$3"
  seed="$4"
  batch="$5"
  oracle="$6"
  "$PT" -B training/sampler.py train "$run/panel" "$TOK" "$run" "$name" \
    --rank 16 --lr .0001 --epochs "$epochs" --batch "$batch" --seed "$seed" --execute
  "$PT" -B record_sampler.py "$run/$name" "$run/receipts" "$name"
  "$PT" -B training/sampler.py compare "$run/panel" "$TOK" "$run" "$name" --only sampler --execute
  weights="$run/$name/weights.json"
  live="$run/live-$name"
  mkdir -p "$live/native" "$live/brief"
  python training/trio_probe_v29.py "$DATA" "$run/panel" "$live/full" \
    --weights "$weights" --tokenizer "$TOK" --python "$PT" --execute
  python training/live_ab_v25.py "$DATA" "$live/ab" "$weights" "$TOK" "$PT" --version 29 --execute
  for i in 0 1 2 3; do
    python training/brief_sdk_v21.py "$DATA" "$live/native/v29-$i" "$weights" "$TOK" "$PT" v29 --device "$i" --native --execute
    python training/brief_sdk_v21.py "$DATA" "$live/brief/v29-$i" "$weights" "$TOK" "$PT" v29 --device "$i" --execute
  done
  python training/audit_folds_v22.py "$live/brief" "$weights" --versions 29 > "$live/brief-folds.json"
  python training/trio_audit_v29.py "$run/panel" "$run/$name" "$run/receipts/$name/record.json" \
    "$live" "$AB_REFERENCE" "$oracle" > "$run/audit.json"
)
train_and_check_ver29 d5 "$FINAL_NAME" 5 2929 50 "$LOG/health.json"
```

若还需复现三组原型的训练和实测，在同一 shell 内继续执行以下命令。不同 ZIP 的诊断风险分别核算。

```bash
(
  cd "$LOG/control/finals"
  train_and_check_ver29 d4 "$FIRST_NAME" 5 2929 48 "$LOG/control/health.json"
  train_and_check_ver29 d4b "$SECOND_NAME" 4 3929 48 "$LOG/control/health.json"
  train_and_check_ver29 d4c "$THIRD_NAME" 5 2929 50 "$LOG/control/health.json"
)
python training/decision_risk_v29.py "$LOG/d4" "$LOG/d4b" "$LOG/d4c" > "$LOG/decision-risk.json"
python training/decision_risk_v29.py "$LOG/d5" > "$LOG/d5/decision-risk.json"
```

原始提示对应发布入口。附加运维说明仅用于检验上下文敏感性。每组包含 120 次动作诊断、完整来源的 2 次初选、A/B 共 20 轮实测和 C 两组各 40 轮实测。原始提示的四折结果及 A/B 预测对照在各自的 audit.json 中。

## lora_ver28

[冷启动高估与更新验收对照](../records/lora_ver28.md)比较 ver27、ver28 两个发布包。沿用 [ver25 的微调权重](../records/lv25-abc-types-r16-e5-s2525.md)。配对回放采用固定动作回复，不调用在线服务。先分别选 A5、A7，之后优先选联合更新，不可用时保留父模型。每个版本自行拟合和验收。

从仓库根目录运行。使用 Python 3.11、NumPy 1.26.4 和官方 SDK 1.0.10。DATA 指向含 A、B、C 的 v4 数据目录，CHECKPOINTS 指向用官方起点代码从零训练的三份检查点所在目录，LOG 为新的私有输出目录，均使用绝对路径。不要把回放目录加入 Git。

```bash
set -eu
umask 077
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$LOG"
cd finals
python package.py all
(cd dist && sha256sum -c ../SHA256SUMS)
python check_inputs.py "$DATA" "$CHECKPOINTS"
for f in test_*.py; do
  case "$f" in
    test_v5.py) python "$f" "$DATA" "$CHECKPOINTS" ;;
    test_v6.py) python "$f" "$DATA" ;;
    *) python "$f" ;;
  esac
done
python training/stress_c_v27.py "$DATA" --versions 27 28 > "$LOG/stress.json"
python training/starter_oracle_v26.py "$DATA" --versions lora_ver27 lora_ver28 > "$LOG/oracle.json"
for a in A5 A7; do
  for mode in sparse early middle late; do
    python training/replay_c_v23.py "$DATA" "$LOG/$a-$mode" "$mode" --versions v27 v28 --action "$a"
  done
  for v in 27 28; do
    python training/transfer_v22.py "$DATA" "lora_ver$v" --action "$a" --full-only > "$LOG/full-$v-$a.json"
    for seed in 62361 62362 270331 270332 281001 281002 281003 281004; do
      python training/robust_v21.py "$DATA" "lora_ver$v" --action "$a" --blocks --seed "$seed" > "$LOG/$a-$seed-$v.jsonl"
    done
  done
  for seed in 62361 62362 270331 270332 281001 281002 281003 281004; do
    python training/robust_v21.py --blocks --compare "$LOG/$a-$seed-27.jsonl" "$LOG/$a-$seed-28.jsonl" > "$LOG/$a-$seed-pair.json"
  done
done
python training/summary_c_v27.py "$LOG" --versions 27 28 --seeds 62361 62362 270331 270332 281001 281002 281003 281004 > "$LOG/summary.json"
python training/summary_c_v27.py "$LOG" --versions 27 28 --seeds 281003 281004 > "$LOG/added.json"
python training/bench_a25.py "$DATA" --versions lora_ver27 lora_ver28 --include-b --repeats 1 > "$LOG/bench.json"
```

`summary.json` 的 `paired` 统计每个动作的分段胜负、首次更新共同采用次数和后续变化。按整条日程计数，单段 RMSE 相差超过 1e-7 视为变化。偏差是预测减真值。随机区间仅在公开训练文件内拆分。最后两组种子另外汇总到 `added.json`。受控偏移只针对解码后的统计量，不改变原始起点模型的输入。不可用它推算正式分数。

## lora_ver27

[冷启动对照报告](../records/lora_ver27.md)使用公开训练设备的逐台留出、随机区间、受控扰动及公开验证回放。沿用 [ver25 的微调权重](../records/lv25-abc-types-r16-e5-s2525.md)。以下固定动作回放不访问采样服务。各首轮动作独立运行，有新数据时选择联合更新，动作不可用时保留父模型，实际验收仍由包内代码执行。

从仓库根目录运行。使用 Python 3.11、NumPy 1.26.4 和官方 SDK 1.0.10。DATA 指向含 A、B、C 的 v4 数据目录，CHECKPOINTS 指向用官方起点代码从零训练的三份检查点所在目录，LOG 为新的私有输出目录，均使用绝对路径。不要把回放目录加入 Git。

```bash
set -eu
umask 077
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$LOG"
cd finals
python package.py all
(cd dist && sha256sum -c ../SHA256SUMS)
python check_inputs.py "$DATA" "$CHECKPOINTS"
for f in test_*.py; do
  case "$f" in
    test_v5.py) python "$f" "$DATA" "$CHECKPOINTS" ;;
    test_v6.py) python "$f" "$DATA" ;;
    *) python "$f" ;;
  esac
done
python training/stress_c_v27.py "$DATA" > "$LOG/stress.json"
python training/starter_oracle_v26.py "$DATA" --versions lora_ver26 lora_ver27 > "$LOG/oracle.json"
for a in A5 A7; do
  for mode in sparse early middle late; do
    python training/replay_c_v23.py "$DATA" "$LOG/$a-$mode" "$mode" --versions v26 v27 --action "$a"
  done
  for v in 26 27; do
    python training/transfer_v22.py "$DATA" "lora_ver$v" --action "$a" --full-only > "$LOG/full-$v-$a.json"
    for seed in 62361 62362 270331 270332; do
      python training/robust_v21.py "$DATA" "lora_ver$v" --action "$a" --blocks --seed "$seed" > "$LOG/$a-$seed-$v.jsonl"
    done
  done
  for seed in 62361 62362 270331 270332; do
    python training/robust_v21.py --blocks --compare "$LOG/$a-$seed-26.jsonl" "$LOG/$a-$seed-27.jsonl" > "$LOG/$a-$seed-pair.json"
  done
done
python training/summary_c_v27.py "$LOG" > "$LOG/summary.json"
python training/summary_c_v27.py "$LOG" --seeds 270331 270332 > "$LOG/added.json"
# Optional timing repeats, alternating the first package on each fold.
mkdir -p "$LOG/timing"
for a in A5 A7; do
  for i in 0 1 2 3; do
    order="v26 v27"
    if ((i % 2 == 0)); then order="v27 v26"; fi
    for v in $order; do
      python training/replay_c_v23.py "$DATA" "$LOG/timing/$a-$v-$i" sparse --worker "$v" "$i" --action "$a"
    done
  done
done
python training/bench_a25.py "$DATA" --versions lora_ver26 lora_ver27 --include-b --repeats 1 > "$LOG/bench.json"
```

压力实验只修改解码后的气路统计量，保持三个辅助方向、原始热通道及独立 MLP 输入不变。温度残差可以随磨损估计而变化。随机日程只使用训练文件，验证文件不参与特征拟合或残差估计。公开验证的前五条和等距起点都仅为诊断切片。

## lora_ver26

[版本报告](../records/lora_ver26.md)记录 C 的冻结起点消融、分段验收和真实推理结果。使用 ver25 的持久化适配器。本版没有训练新 LoRA。下列 Bash 命令在仓库根目录运行，依赖和 DATA、CHECKPOINTS 与 ver25 一致。LOG 和 OLD 分别指向两个全新的私有目录，均使用绝对路径。不要提交原始样本、私有路径、服务回执或模型。

```bash
set -e
umask 077
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$LOG" "$OLD"
python finals/package.py all
(cd finals/dist && sha256sum -c ../SHA256SUMS)
python finals/check_inputs.py "$DATA" "$CHECKPOINTS"
python finals/test_v25.py
python finals/test_v26.py
python finals/training/starter_oracle_v26.py "$DATA" > "$LOG/starter-ablation.json"
python finals/training/bench_a25.py "$DATA" --versions lora_ver25 lora_ver26 --include-b --repeats 1 > "$LOG/bench.json"
for n in 25 26; do
  out="$LOG"
  if [ "$n" = 25 ]; then out="$OLD"; fi
  python finals/training/oracle_v25.py "$DATA" --version "lora_ver$n" > "$out/oracle.json"
  python finals/training/transfer_v22.py "$DATA" "lora_ver$n" --action A5 > "$out/public-A5.json"
  python finals/training/transfer_v22.py "$DATA" "lora_ver$n" --action A7 > "$out/public-A7.json"
  for mode in sparse early middle late; do
    python finals/training/replay_c_v23.py "$DATA" "$out/sdk-$mode" "$mode" --versions "v$n"
  done
  for s in 41825 41826 41827 41828 41829 62361 62362; do
    dest="$out"
    if [ "$s" -gt 41829 ]; then dest="$LOG"; fi
    python finals/training/robust_v21.py "$DATA" "lora_ver$n" --blocks --seed "$s" > "$dest/stress-$s-$n.jsonl"
  done
done
python finals/training/clock_controls_v24.py "$DATA" "$LOG/sdk-sparse" "$LOG/controls" --version v26
```

下面的真实回放会产生付费调用。W 指向已登记的 lv25-abc-types-r16-e5-s2525 私有 weights.json，TOK 指向本地分词器，PT 为 PyTRiO 环境的 Python。原实验复用了已留存的 ver25 两组结果，审计时给最后一条命令附加 `--old-prefix types-`。从空目录复现两组版本共 160 次调用，只重跑 ver26 为 80 次。采样结果可能变化。

```bash
for n in 25 26; do
  out="$LOG"
  if [ "$n" = 25 ]; then out="$OLD"; fi
  for mode in native live; do
    opts=()
    if [ "$mode" = native ]; then opts=(--native); fi
    for i in 0 1 2 3; do
      python finals/training/brief_sdk_v21.py "$DATA" "$out/$mode/v$n-$i" "$W" "$TOK" "$PT" "v$n" "${opts[@]}" --device "$i" --execute
    done
  done
done
python finals/training/audit_v26.py "$OLD" "$LOG" "$W" > "$LOG/paired-audit.json"
```

原提示和附加运维说明分开报告，不能混用。审计程序核对两版的起始检查点、训练与验证的每次释放、ZIP 和采样回执，并标出固定动作与真实选择的差异。压力测试的额外种子只改变窗口和拆分，设备仍来自同一个公开训练文件。

## lora_ver25

[版本报告](../records/lora_ver25.md)记录了设备分型、验收、四折对照与资源实测。复现时先查看同父模型 Oracle 的候选差距，再决定是否花费额度训练。以下命令从仓库根目录运行。使用 Python 3.11、NumPy 1.26.4 和官方 SDK 1.0.10。DATA 指向 v4 数据，CHECKPOINTS 指向三项官方起点的本地训练产物，LOG 为全新私有目录。AB_LABELS 为此前从公开训练文件生成的 risk 反事实标签目录，构建方法见 ver20 段落。只读取校验过的 A、B 标签，C 从原始训练文件重新生成。各变量均使用绝对路径。

```bash
set -e
umask 077
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$LOG"
python finals/package.py all
(cd finals/dist && sha256sum -c ../SHA256SUMS)
python finals/test_v25.py
python finals/test_v25_a.py
python finals/check_inputs.py "$DATA" "$CHECKPOINTS"
python finals/training/oracle_v25.py "$DATA" > "$LOG/oracle.json"
for schedule in sparse early middle late; do
  python finals/training/replay_c_v23.py "$DATA" "$LOG/sdk-$schedule" "$schedule" --versions v25
done
python finals/training/clock_controls_v24.py "$DATA" "$LOG/sdk-sparse" "$LOG/controls" --version v25
python finals/training/transfer_v22.py "$DATA" lora_ver25 --action A7 > "$LOG/public-A7.json"
python finals/training/bench_a25.py "$DATA" --include-b --repeats 3 > "$LOG/bench.json"
for seed in 41825 41826 41827 41828 41829; do
  for v in 24 25; do
    python finals/training/robust_v21.py "$DATA" "lora_ver$v" --blocks --seed "$seed" > "$LOG/stress-$seed-$v.jsonl"
  done
  python finals/training/robust_v21.py --blocks --compare "$LOG/stress-$seed-24.jsonl" "$LOG/stress-$seed-25.jsonl" > "$LOG/stress-$seed.json"
done
python finals/training/panel_v25.py "$DATA" "$AB_LABELS" "$LOG/panel"
```

Oracle 的比较动作共用同一父模型，下一步固定沿主动作继续。每段事后择优的结果只用于量化单步选择空间。随机窗口压力测试每次只尝试 joint，不重试。单设备与混流的误差各按设备等权汇总。交错组只剩两台训练设备，因此也测试了来源不足时的退路。

推荐权重 lv25-abc-types-r16-e5-s2525 训练时使用了分型实验最早的源码快照。最终发布增加两台来源时的偏态退路和验收逻辑，只有 [device_prior.py](../variants/lora_ver25_types/src/device_prior.py) 与 [device_state.py](../variants/lora_ver25_types/src/device_state.py) 两个文件发生变化。两次生成的 meta.json 逐字节相同，Oracle 除 ZIP 标识外也完全一致。下面可在单独目录重建训练源码快照，SHA-256 应为 `9c743176eaa970606941830ef81d3ce1931fb039eef8f32f7d889003208401d4`。提交时请使用发布包，校验值见 SHA256SUMS。

```bash
(cd finals && python - "$LOG/training-source" <<'PY'
from pathlib import Path
import package
import sys
for f in ("device_prior", "device_state"):
    path = f"src/{f}.py"
    package.PACKAGES["lora_ver25"][path] = "variants/lora_ver25_types/"+path
package.build("lora_ver25", Path(sys.argv[1]))
PY
)
```

以下按最终包复现五遍训练所用的同一批监督样本和提示。复现另一组 fleet 实验时改用批量 56、种子 3525、3 遍，另建实验目录和名称。

下面是收费操作。PT 指向装有 PyTRiO 并完成登录的解释器，TOK 为基础模型分词器目录。运行时设置未使用过的 NAME。不要把实验目录、数据、身份信息或真实回执放入公开仓库。

```bash
name="$NAME"
"$PT" -B finals/training/sampler.py train "$LOG/panel" "$TOK" "$LOG" "$name" \
  --rank 16 --lr .0001 --epochs 5 --seed 2525 --batch 48 --execute
"$PT" -B finals/record_sampler.py "$LOG/$name" "$LOG/samplers" "$name"
"$PT" -B finals/training/sampler.py compare "$LOG/panel" "$TOK" "$LOG" "$name" --only sampler --execute
weights="$LOG/$name/weights.json"
for mode in live native; do
  opts=()
  if [ "$mode" = native ]; then opts=(--native); fi
  for i in 0 1 2 3; do
    python finals/training/brief_sdk_v21.py "$DATA" "$LOG/$mode/v25-$i" "$weights" "$TOK" "$PT" v25 --device "$i" "${opts[@]}" --execute
  done
  python finals/training/audit_folds_v22.py "$LOG/$mode" "$weights" --versions 25 > "$LOG/$mode-folds.json"
done
python finals/training/live_ab_v25.py "$DATA" "$LOG/live-ab" "$weights" "$TOK" "$PT" --execute
```

live 加入合成运维说明以匹配 ver24 的实验设置。native 直接使用 ZIP 原始提示。每组都重新请求新 Sampler。只有正式平台能够给出真实分数。

## lora_ver24

[版本报告](../records/lora_ver24.md)包含新架构、两次新微调的选择和局限。只在训练文件内构造动作监督。A/B 标签来自已有的公开训练反事实缓存，AB_LABELS 指向包含 meta.json 和 audit.json 的 risk 目录。只取 A、B 记录，缓存的来源和构造方法见下方 ver20 实验。PT 为已安装 PyTRiO 且已登录的 Python 解释器，TOK 指向 Qwen3.5-4B 分词器目录。DATA、CHECKPOINTS 和 LOG 使用绝对路径。

从仓库根目录开始，在新建的私有目录中保存记录。Python 3.11、NumPy 1.26.4、官方 SDK 1.0.10。各 ZIP 单独启动进程，避免导入不同版本的同名文件。历史 C 接口测试使用冻结的模块。新 C 接口、序列化、重复更新和顺序独立性由 test_v24.py 覆盖。

```bash
set -e
umask 077
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$LOG"
python finals/package.py all
(cd finals/dist && sha256sum -c ../SHA256SUMS)
python finals/test_v24.py
python finals/check_inputs.py "$DATA" "$CHECKPOINTS"
python finals/training/check_ab_v23.py "$DATA" --versions 23 24
for schedule in sparse early middle late; do
  python finals/training/replay_c_v23.py "$DATA" "$LOG/sdk-$schedule" "$schedule" --versions v24
done
for a in A7 A5; do
  python finals/training/transfer_v22.py "$DATA" lora_ver24 --action "$a" > "$LOG/public-24-$a.json"
done
python finals/training/panel_v24.py "$DATA" "$AB_LABELS" "$LOG/panel"
python finals/training/margin_v24.py "$LOG/panel" "$LOG/margin"
```

下面命令会产生费用。两组训练独立从基础模型创建适配器。重新运行时分配未使用过的名称。新权重的开发评估只执行 sampler 一侧。离线 SDK 每台训练设备保留 25 条等距样本，五组各五条，每组预测后才释放。合成上下文来自 context_v21.py，用于测试指令干扰。回放记录包含模型原始输出和私有标识，不得提交到公开仓库。

```bash
run_clock_experiment() {
  local panel="$1" name="$2" rate="$3" epochs="$4" seed="$5" batch="$6" out="$7"
  python_runner=finals/training/sampler.py
  "$PT" -B "$python_runner" train "$LOG/$panel" "$TOK" "$LOG" "$name" \
    --rank 16 --lr "$rate" --epochs "$epochs" --seed "$seed" --batch "$batch" --execute
  "$PT" -B finals/record_sampler.py "$LOG/$name" "$LOG/samplers" "$name"
  "$PT" -B "$python_runner" compare "$LOG/$panel" "$TOK" "$LOG" "$name" --only sampler --execute
  local weights="$LOG/$name/weights.json"
  for i in 0 1 2 3; do
    python finals/training/brief_sdk_v21.py "$DATA" "$LOG/$out/v24-$i" "$weights" "$TOK" "$PT" v24 --device "$i" --execute
  done
  python finals/training/audit_folds_v22.py "$LOG/$out" "$weights" --versions 24 > "$LOG/$out-folds.json"
}
run_clock_experiment panel lv24-abc-clock-r16-e4-s1224 .0001 4 1224 56 live
run_clock_experiment margin lv24-abc-margin-r16-e6-s2424 .00015 6 2424 48 margin-live
python finals/training/clock_controls_v24.py "$DATA" "$LOG/live" "$LOG/controls"
```

## lora_ver23

[结果与局限](../records/lora_ver23.md) · [原训练回执](../records/lv20-abc-life-r16-e3-s1220.md)。在仓库根目录运行以下 Bash 命令。DATA 为官方 v4 数据目录，CHECKPOINTS 存放按官方配置从头训练的起点，LOG 为本次私有实验目录。按包逐进程隔离。前向回放先测后释放。变起点与消融只使用训练文件。

```bash
set -e
umask 077
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$LOG/scale" "$LOG/live-folds"
python finals/package.py all
(cd finals/dist && sha256sum -c ../SHA256SUMS)
python finals/test_v23.py
python finals/check_inputs.py "$DATA" "$CHECKPOINTS"
python finals/training/check_ab_v23.py "$DATA"
for schedule in sparse early middle late; do
  python finals/training/replay_c_v23.py "$DATA" "$LOG/sdk-$schedule" "$schedule"
done
for a in A5 A7; do
  for v in 22 23; do
    python finals/training/transfer_v22.py "$DATA" lora_ver$v --action "$a" > "$LOG/public-$v-$a.json"
    python finals/training/unseen_v22.py "$DATA" lora_ver$v --action "$a" --seed 271822 > "$LOG/unseen-$v-$a.jsonl"
  done
  python finals/training/unseen_v22.py --compare "$LOG/unseen-22-$a.jsonl" "$LOG/unseen-23-$a.jsonl" > "$LOG/unseen-$a.json"
done
seeds=(7683199 9413765 6335209 77231007 75311903)
tool=finals/training/robust_v21.py
for seed in "${seeds[@]}"; do
  base="$LOG/scale/$seed"
  python "$tool" "$DATA" lora_ver22 --action A5 --blocks --seed "$seed" > "$base-old.jsonl"
  python "$tool" "$DATA" lora_ver23 --action A5 --blocks --seed "$seed" > "$base-on.jsonl"
  python "$tool" "$DATA" lora_ver23 --action A5 --blocks --seed "$seed" --without-scale > "$base-off.jsonl"
  python "$tool" --blocks --compare "$base-old.jsonl" "$base-on.jsonl" > "$base-paired.json"
done
python finals/training/audit_scale_v23.py "$LOG/scale" "${seeds[@]}" > "$LOG/scale-summary.json"
```

真实推理会产生费用。W 是原持久化 Sampler 的私有 weights.json，TOK 为配套分词器目录，PT 是已登录 PyTRiO 的 Python。可复用同一权重、同一数据的 ver22 完整回执，放入对应的 v22 目录，跳过该版本的调用。核验会检查起点、每轮数据、ZIP、权重路径、决策及原始回复。

```bash
for v in 22 23; do
  for i in 0 1 2 3; do
    python finals/training/brief_sdk_v21.py "$DATA" "$LOG/live-folds/v$v-$i" "$W" "$TOK" "$PT" "v$v" --device "$i" --execute
  done
done
python finals/training/audit_folds_v22.py "$LOG/live-folds" "$W" --versions 22 23 > "$LOG/live-folds/paired.json"
```

## lora_ver22

[验证结果与限制](../records/lora_ver22.md) · [沿用的权重记录](../records/lv20-abc-life-r16-e3-s1220.md)。在仓库根目录用 Bash 运行。DATA 为 v4 数据目录，CHECKPOINTS 为官方 CPU 起点目录，LOG 为新建的私有实验目录。冻结时仅用剩余训练设备拟合，单独保留内部验收行。公开验证设备作为独立评估项，不参与校准。两种日程的序号仅用于离线复现。各次采样都来自同一小组设备。

```bash
umask 077
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$LOG/eval"
python finals/package.py all
(cd finals/dist && sha256sum --check ../SHA256SUMS)
python finals/test_v22.py
python finals/check_inputs.py "$DATA" "$CHECKPOINTS"
for v in 21 22; do
  run_cohort() {
    python finals/training/replay_engines.py "$DATA" "lora_ver$v" --matched "$@"
  }
  run_cohort --stress 20 > "$LOG/eval/$v-primary.jsonl"
  run_cohort --stress 20 --action A5 > "$LOG/eval/$v-cautious.jsonl"
  run_cohort --stress 20 --alternate --seed-base 32027 > "$LOG/eval/$v-confirm.jsonl"
  run_cohort --stress 8 --irregular --seed-base 72413 > "$LOG/eval/$v-irregular.jsonl"
  run_cohort --stress 10 --alternate --seed-base 108037 --final-audit > "$LOG/eval/$v-retention.jsonl"
done
for a in A5 A7; do
  for v in 21 22; do
    python finals/training/transfer_v22.py "$DATA" lora_ver$v --action "$a" > "$LOG/public-$v-$a.json"
  done
  for pair in unseen:271822 fresh:162791 extra:260731 robust:102721 blocks:7683199 sealed:9413765 lock:6335209; do
    name=${pair%:*}
    seed=${pair#*:}
    options=()
    tool=finals/training/unseen_v22.py
    case "$name" in
      robust) tool=finals/training/robust_v21.py ;;
      blocks|sealed|lock) tool=finals/training/robust_v21.py; options=(--blocks) ;;
    esac
    for v in 21 22; do
      python "$tool" "$DATA" lora_ver$v --seed "$seed" --action "$a" "${options[@]}" > "$LOG/$name-$v-$a.jsonl"
    done
    python "$tool" "${options[@]}" --compare "$LOG/$name-21-$a.jsonl" "$LOG/$name-22-$a.jsonl" > "$LOG/$name-$a.json"
  done
done
```

真实推理会产生费用。PT 指向已认证的 PyTRiO Python，TOK 是配套分词器目录。V20 和 V21 分别指向私有的历史实验目录。无原始权重回执时只做离线实验。汇总脚本会读取 V21 已完成的真实调用，并检查每条调用是否与 ZIP、提示及绑定一致。

```bash
W="$V20/lv20-abc-life-r16-e3-s1220/weights.json"
args=(--weights "$W" --tokenizer "$TOK" --python "$PT" --execute)
python finals/training/evaluate_v15.py "$DATA" "$LOG/fleet" --version v22 --policy live "${args[@]}"
python finals/training/evaluate_v15.py "$DATA" "$LOG/fleet-sparse" --version v22 --policy live --sparse "${args[@]}"
python finals/training/audit_v15.py --v22 "$W" "$LOG/fleet" "$LOG/fleet-sparse" "$LOG/fleet-trace.csv" > "$LOG/fleet-sdk.json"
python finals/training/probe_v17.py "$DATA" "$CHECKPOINTS" "$LOG/initial" --version 22 "${args[@]}"
python finals/training/bench_a_v17.py "$DATA" "$LOG/a-22" 22 "${args[@]}"
python finals/training/report_v21.py "$LOG" "$V21" "$W" --v22
python finals/training/brief_sdk_v21.py "$DATA" "$LOG/brief-v22" "$W" "$TOK" "$PT" v22 --execute
for v in 21 22; do
  for i in 0 1 2 3; do
    python finals/training/brief_sdk_v21.py "$DATA" "$LOG/live-folds/v$v-$i" "$W" "$TOK" "$PT" "v$v" --device "$i" --execute
  done
done
python finals/training/audit_folds_v22.py "$LOG/live-folds" "$W" > "$LOG/live-folds.json"
python "$PT" -B finals/training/retry_v22.py "$V20/risk" "$TOK" "$W" "$LOG/retry.jsonl" --execute > "$LOG/retry-summary.json"
```

## lora_ver21

[实验报告](../records/lora_ver21.md)与[原权重训练记录](../records/lv20-abc-life-r16-e3-s1220.md)。本版不产生新权重。以下命令在仓库根目录执行。DATA、CHECKPOINTS 分别为 v4 数据与 CPU 起点目录，LOG 为一个新的私有目录。不要把源码目录加到 PYTHONPATH，避免加载其他版本的模块。离线验收与真实采样分开运行。

```bash
umask 077
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$LOG/eval"
python finals/package.py all
(cd finals/dist && sha256sum --check ../SHA256SUMS)
python finals/test_v21.py
python finals/check_inputs.py "$DATA" "$CHECKPOINTS"
python finals/training/fault_v21.py "$DATA" "$LOG/fault"
for v in 20 21; do
  run_cohort() {
    python finals/training/replay_engines.py "$DATA" "lora_ver$v" --matched "$@"
  }
  run_cohort --stress 20 > "$LOG/eval/$v-primary.jsonl"
  run_cohort --stress 20 --action A5 > "$LOG/eval/$v-cautious.jsonl"
  run_cohort --stress 20 --alternate --seed-base 32027 > "$LOG/eval/$v-confirm.jsonl"
  run_cohort --stress 8 --irregular --seed-base 72413 > "$LOG/eval/$v-irregular.jsonl"
  run_cohort --stress 10 --alternate --seed-base 108037 --final-audit > "$LOG/eval/$v-retention.jsonl"
done
for a in A5 A7; do
  tool=finals/training/robust_v21.py
  for v in 20 21; do
    python "$tool" "$DATA" "lora_ver$v" --action "$a" > "$LOG/base-$v-$a.jsonl"
    python "$tool" "$DATA" "lora_ver$v" --action "$a" --blocks --seed 743293 > "$LOG/block-$v-$a.jsonl"
  done
  python "$tool" --compare "$LOG/base-20-$a.jsonl" "$LOG/base-21-$a.jsonl" > "$LOG/robust-$a.json"
  python "$tool" --blocks --compare "$LOG/block-20-$a.jsonl" "$LOG/block-21-$a.jsonl" > "$LOG/blocks-$a.json"
done
```

下列命令会调用付费服务。V20 为保留原训练面板及回执的私有实验目录，PT 为已认证的 PyTRiO 环境的 Python，TOK 为匹配的 Qwen 分词器目录。原权重路径不能放到源码包或公开日志。report_v21.py 同时核对 ver20 的原始回执，缺少时可单独运行离线实验。

```bash
W="$V20/lv20-abc-life-r16-e3-s1220/weights.json"
args=(--weights "$W" --tokenizer "$TOK" --python "$PT" --execute)
python finals/training/evaluate_v15.py "$DATA" "$LOG/fleet" --version v21 --policy live "${args[@]}"
python finals/training/evaluate_v15.py "$DATA" "$LOG/fleet-sparse" --version v21 --policy live --sparse "${args[@]}"
python finals/training/audit_v15.py --v21 "$W" "$LOG/fleet" "$LOG/fleet-sparse" "$LOG/fleet-trace.csv" > "$LOG/fleet-sdk.json"
python finals/training/probe_v17.py "$DATA" "$CHECKPOINTS" "$LOG/initial" --version 21 "${args[@]}"
python finals/training/bench_a_v17.py "$DATA" "$LOG/a-21" 21 "${args[@]}"
python finals/training/report_v21.py "$LOG" "$V20" "$W"
python "$PT" -B finals/training/context_v21.py "$V20/risk" "$TOK" "$W" "$LOG/context.jsonl" --execute > "$LOG/context-summary.json"
for v in v20 v21; do
  python finals/training/brief_sdk_v21.py "$DATA" "$LOG/brief-$v" "$W" "$TOK" "$PT" "$v" --execute
  python finals/training/brief_sdk_v21.py "$DATA" "$LOG/neutral-$v" "$W" "$TOK" "$PT" "$v" --execute --neutral
done
```

## lora_ver20

以仓库根目录为工作目录。使用下文的 v4 公开数据和官方 CPU 起点。LOG 指向一个新的私有目录。将同一抽样计划的 ver16、17、18、19 输出依次放在 LOG/eval 下。V19、V18、V17、V16 指向已保存历史权重及真实回执的实验目录。缺历史记录时只运行独立实验，不用模拟输出替代。

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$LOG/eval" "$LOG/controls"
python finals/package.py all
(cd finals/dist && sha256sum --check ../SHA256SUMS)
python finals/test_v20.py
for arm in full anchor no_speed single_review; do
  python finals/training/ablate_v20.py "$DATA" "$arm" > "$LOG/$arm.json"
done
python finals/check_inputs.py "$DATA" "$CHECKPOINTS"
run_cohort() {
  python finals/training/replay_engines.py "$DATA" lora_ver20 --matched --action A7 "$@"
}
run_cohort --stress 20 > "$LOG/eval/20-primary.jsonl"
run_cohort --stress 20 --alternate --seed-base 32027 > "$LOG/eval/20-confirm.jsonl"
run_cohort --stress 8 --irregular --seed-base 72413 > "$LOG/eval/20-irregular.jsonl"
run_cohort --stress 10 --alternate --seed-base 108037 --final-audit > "$LOG/eval/20-retention.jsonl"
mkdir -p "$LOG/cautious"
for v in 19 20; do
  python finals/training/replay_engines.py "$DATA" "lora_ver$v" --matched --action A5 --stress 20 > "$LOG/cautious/$v.jsonl"
done
for v in 20 19 19 20 20 19; do
  python finals/training/bench_ims.py "$DATA" "$CHECKPOINTS" "$v" >> "$LOG/ims.jsonl"
done
# 在支持 taskset 的 Linux 上选择一颗可用核复测
for v in 19 20 20 19 19 20; do
  taskset -c "$CORE" python finals/training/bench_ims.py "$DATA" "$CHECKPOINTS" "$v" >> "$LOG/pinned.jsonl"
  taskset -c "$CORE" python finals/training/bench_ims.py "$DATA" "$CHECKPOINTS" "$v" --entry >> "$LOG/entry.jsonl"
done
taskset -c "$CORE" python finals/training/paired_ims_v20.py "$DATA" "$CHECKPOINTS" > "$LOG/entry-paired.json"
for v in 19 20; do
  python finals/training/evaluate_v15.py "$DATA" "$LOG/controls/$v-dense" --version "v$v" --policy fixed
  python finals/training/evaluate_v15.py "$DATA" "$LOG/controls/$v-sparse" --version "v$v" --policy fixed --sparse
done
python finals/training/panel_v14.py "$DATA" "$LOG/panel" --v20
python finals/training/risk_v16.py "$LOG/panel" "$LOG/risk"
```

后续命令实际调用 PyTRiO。PT 为已经登录的 Python，TOK 为 Qwen3.5-4B 分词器目录，NAME 使用新的唯一编号。本版发布编号为 lv20-abc-life-r16-e3-s1220。

```bash
"$PT" -B finals/training/sampler.py train "$LOG/risk" "$TOK" "$LOG" "$NAME" --rank 16 --lr .0001 --epochs 3 --seed 1220 --batch 60 --execute
"$PT" -B finals/record_sampler.py "$LOG/$NAME" "$LOG/samplers" "$NAME"
weights="$LOG/$NAME/weights.json"
live_cohort() {
  python finals/training/evaluate_v15.py "$DATA" "$LOG/$1" --version v20 --policy live --weights "$weights" --python "$PT" --tokenizer "$TOK" --execute "${@:2}"
}
live_cohort fleet
live_cohort fleet-sparse --sparse
python finals/training/audit_v15.py --v20 "$weights" "$LOG/fleet" "$LOG/fleet-sparse" "$LOG/fleet-trace.csv" > "$LOG/fleet-sdk.json"
python finals/training/probe_v17.py "$DATA" "$CHECKPOINTS" "$LOG/initial" --version 20 --weights "$weights" --tokenizer "$TOK" --python "$PT" --execute
python finals/training/bench_a_v17.py "$DATA" "$LOG/a-20" 20 --weights "$weights" --tokenizer "$TOK" --python "$PT" --execute
"$PT" -B finals/training/sampler.py compare "$LOG/risk" "$TOK" "$LOG" "$NAME" --execute
python finals/training/diagnose_v20.py "$LOG"
python finals/training/report_v20.py "$LOG" "$NAME" "$V19" "$V18" "$V17" "$V16"
```

旧权重对照使用相同 v20 包，将 weights 改为 V19 目录中 lv19-abc-gate-r16-e3-s1219 的 weights.json，分别运行 live_cohort previous 和 live_cohort previous-sparse --sparse。所有历史训练复现均使用对应标签检出的训练脚本及提示模板。

## lora_ver19

以仓库根目录为工作目录。使用下文的 v4 公开数据和官方 CPU 起点。LOG 指向一个新的私有目录。将同一抽样计划的 ver16、17、18 输出依次放在 LOG/eval 下。V18、V17、V16 指向已保存历史权重及真实回执的实验目录。缺历史记录时只运行独立实验，不用模拟输出替代。

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$LOG/eval" "$LOG/controls"
python finals/package.py all
(cd finals/dist && sha256sum --check ../SHA256SUMS)
python finals/test_v19.py
python finals/training/ablate_v19.py "$DATA" > "$LOG/ablation.json"
python finals/check_inputs.py "$DATA" "$CHECKPOINTS"
run_cohort() {
  python finals/training/replay_engines.py "$DATA" lora_ver19 --matched --action A7 "$@"
}
run_cohort --stress 20 > "$LOG/eval/19-primary.jsonl"
run_cohort --stress 20 --alternate --seed-base 32027 > "$LOG/eval/19-confirm.jsonl"
run_cohort --stress 8 --irregular --seed-base 72413 > "$LOG/eval/19-irregular.jsonl"
run_cohort --stress 10 --alternate --seed-base 108037 --final-audit > "$LOG/eval/19-retention.jsonl"
for v in 19 18 18 19 19 18; do
  python finals/training/bench_ims.py "$DATA" "$CHECKPOINTS" "$v" >> "$LOG/ims.jsonl"
done
# 在支持 taskset 的 Linux 上选择一颗可用核复测
for v in 18 19 19 18 18 19; do
  taskset -c "$CORE" python finals/training/bench_ims.py "$DATA" "$CHECKPOINTS" "$v" >> "$LOG/pinned.jsonl"
done
for v in 18 19; do
  python finals/training/evaluate_v15.py "$DATA" "$LOG/controls/$v-dense" --version "v$v" --policy fixed
  python finals/training/evaluate_v15.py "$DATA" "$LOG/controls/$v-sparse" --version "v$v" --policy fixed --sparse
done
python finals/training/panel_v14.py "$DATA" "$LOG/panel" --v19
python finals/training/risk_v16.py "$LOG/panel" "$LOG/risk"
```

后续命令实际调用 PyTRiO。PT 为已经登录的 Python，TOK 为 Qwen3.5-4B 分词器目录，NAME 使用新的唯一编号。本版发布编号为 lv19-abc-gate-r16-e3-s1219。

```bash
"$PT" -B finals/training/sampler.py train "$LOG/risk" "$TOK" "$LOG" "$NAME" --rank 16 --lr .0001 --epochs 3 --seed 1219 --batch 60 --execute
"$PT" -B finals/record_sampler.py "$LOG/$NAME" "$LOG/samplers" "$NAME"
weights="$LOG/$NAME/weights.json"
live_cohort() {
  python finals/training/evaluate_v15.py "$DATA" "$LOG/$1" --version v19 --policy live --weights "$weights" --python "$PT" --tokenizer "$TOK" --execute "${@:2}"
}
live_cohort fleet
live_cohort fleet-sparse --sparse
python finals/training/audit_v15.py --v19 "$weights" "$LOG/fleet" "$LOG/fleet-sparse" "$LOG/fleet-trace.csv" > "$LOG/fleet-sdk.json"
python finals/training/probe_v17.py "$DATA" "$CHECKPOINTS" "$LOG/initial" --version 19 --weights "$weights" --tokenizer "$TOK" --python "$PT" --execute
python finals/training/bench_a_v17.py "$DATA" "$LOG/a-19" 19 --weights "$weights" --tokenizer "$TOK" --python "$PT" --execute
"$PT" -B finals/training/sampler.py compare "$LOG/risk" "$TOK" "$LOG" "$NAME" --execute
"$PT" -B finals/training/instruct_v19.py "$LOG" "$TOK" "$NAME" --execute
python finals/training/report_v19.py "$LOG" "$NAME" "$V18" "$V17" "$V16"
```

## lora_ver18

与下节相同的环境和数据。以仓库根目录为工作目录。先创建私有 LOG，执行下节版本对照所需的 16、17 回放命令，保存到同一个 LOG/eval 下。下面演示 fusion 初始动作。对照时将 A7 换为 A4，分别保留目录。其它更新按默认动作。使用 report_v18.py 时 V17、V16 是保留了旧版真实调用回执的实验目录。配对单位为同设备、同起点、同抽样计划，跨版本不共享模型状态。

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$LOG/eval"
python finals/package.py all
(cd finals/dist && sha256sum --check ../SHA256SUMS)
python finals/test_v18.py
python finals/check_inputs.py "$DATA" "$CHECKPOINTS"
run_cohort() {
  python finals/training/replay_engines.py "$DATA" lora_ver18 --matched --action A7 "$@"
}
run_cohort --stress 20 > "$LOG/eval/18-primary.jsonl"
run_cohort --stress 20 --alternate --seed-base 32027 > "$LOG/eval/18-confirm.jsonl"
run_cohort --stress 8 --irregular --seed-base 72413 > "$LOG/eval/18-irregular.jsonl"
run_cohort --stress 10 --alternate --seed-base 108037 --final-audit > "$LOG/eval/18-retention.jsonl"
for v in 18 17 17 18 18 17; do
  python finals/training/bench_ims.py "$DATA" "$CHECKPOINTS" "$v" >> "$LOG/ims.jsonl"
done
python finals/training/panel_v14.py "$DATA" "$LOG/panel" --v18
python finals/training/risk_v16.py "$LOG/panel" "$LOG/risk"
```

后续命令实际调用 PyTRiO。PT 为已经登录的 Python，TOK 为 Qwen3.5-4B 分词器目录，NAME 使用新的唯一编号。发布记录为 lv18-abc-cohort-r16-e2-s1218，研究权重使用更早的实验快照和种子 1118。

```bash
"$PT" -B finals/training/sampler.py train "$LOG/risk" "$TOK" "$LOG" "$NAME" --rank 16 --lr .0001 --epochs 2 --seed 1218 --batch 60 --execute
"$PT" -B finals/record_sampler.py "$LOG/$NAME" "$LOG/samplers" "$NAME"
weights="$LOG/$NAME/weights.json"
live_cohort() {
  python finals/training/evaluate_v15.py "$DATA" "$LOG/$1" --version v18 --policy live --weights "$weights" --python "$PT" --tokenizer "$TOK" --execute "${@:2}"
}
live_cohort fleet
live_cohort fleet-sparse --sparse
python finals/training/audit_v15.py --v18 "$weights" "$LOG/fleet" "$LOG/fleet-sparse" "$LOG/fleet-trace.csv" > "$LOG/fleet-sdk.json"
python finals/training/probe_v17.py "$DATA" "$CHECKPOINTS" "$LOG/initial" --version 18 --weights "$weights" --tokenizer "$TOK" --python "$PT" --execute
python finals/training/bench_a_v17.py "$DATA" "$LOG/a-18" 18 --weights "$weights" --tokenizer "$TOK" --python "$PT" --execute
"$PT" -B finals/training/sampler.py compare "$LOG/risk" "$TOK" "$LOG" "$NAME" --execute
python finals/training/report_v18.py "$LOG" "$NAME" "$V17" "$V16"
```

## lora_ver17

使用 Python 3.11、NumPy 1.26.4 和现场赛 SDK 1.0.10。以下命令从仓库根目录运行。DATA 为 v4 三个公开包解压目录，CHECKPOINTS 为按官方命令生成的 CPU 初始模型目录，LOG 指向新的私有目录。先检查全部版本的摘要和 v4 输入输出，再用同一组训练设备及种子对比 C。

```sh
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$LOG/eval"
python finals/package.py all
(cd finals/dist && sha256sum --check ../SHA256SUMS)
python finals/test_v17.py
python finals/check_inputs.py "$DATA" "$CHECKPOINTS"
for v in 16 17; do
  run_engine_pair() {
    python finals/training/replay_engines.py "$DATA" "lora_ver$v" --matched "$@"
  }
  run_engine_pair --stress 20 > "$LOG/eval/$v-primary.jsonl"
  run_engine_pair --stress 20 --alternate --seed-base 32027 > "$LOG/eval/$v-confirm.jsonl"
  run_engine_pair --stress 8 --irregular --seed-base 72413 > "$LOG/eval/$v-irregular.jsonl"
  run_engine_pair --stress 10 --alternate --seed-base 108037 --final-audit > "$LOG/eval/$v-retention.jsonl"
  python finals/training/bench_cache_v16.py "$DATA" "$CHECKPOINTS" "$v" > "$LOG/cache-$v.jsonl"
  python finals/training/evaluate_v15.py "$DATA" "$LOG/control$v" --version "v$v" --policy fixed
done
python finals/training/compare_v17.py "$LOG/eval" primary confirm irregular retention > "$LOG/paired.json"
python finals/training/bench_a_v17.py "$DATA" "$LOG/partial17-fixed" 17 --partial
python finals/training/panel_v14.py "$DATA" "$LOG/panel" --v17
python finals/training/risk_v16.py "$LOG/panel" "$LOG/risk"
```

复现原始训练摘要时，另建工作树检出 5ed9bc54d6d8651528e976c58017ffeaa10d9e23，在其中构建 ZIP、生成 panel 和 risk、训练、登记、运行 compare 和 old-direct 旧权重对照。其余对照和报告在发布提交下执行。两个工作树共用绝对路径 LOG。发布版增加 A 缺类保护，报告脚本会用发布版重建全部训练面板提示并逐条校验。partial17-fixed 用 60% 的 A 起点覆盖缺类场景，正常对照用 80% 起点。

下列命令会产生实际 PyTRiO 用量。PT 指向已登录的 Python 环境，TOK 指向 Qwen3.5-4B 分词器。为新训练使用尚未占用的 NAME。发布实验为 lv17-abc-guard-r16-e2-s1017。VER16_WEIGHTS 指向旧模型的私有 weights.json。

```sh
"$PT" -B finals/training/sampler.py train "$LOG/risk" "$TOK" "$LOG" "$NAME" \
  --rank 16 --lr .0001 --epochs 2 --seed 1017 --batch 60 --execute
"$PT" -B finals/record_sampler.py "$LOG/$NAME" "$LOG/samplers" "$NAME"
"$PT" -B finals/training/sampler.py compare "$LOG/risk" "$TOK" "$LOG" "$NAME" --execute
weights="$LOG/$NAME/weights.json"
run_live_pair() {
  python finals/training/evaluate_v15.py "$DATA" "$LOG/$1" --version v17 --policy live \
    --weights "$2" --python "$PT" --tokenizer "$TOK" --execute
  python finals/training/evaluate_v15.py "$DATA" "$LOG/$1-sparse" --version v17 --policy live \
    --weights "$2" --python "$PT" --tokenizer "$TOK" --execute --sparse
  python finals/training/audit_v15.py --v17 "$2" "$LOG/$1" "$LOG/$1-sparse" \
    "$LOG/$1-trace.csv" > "$LOG/$1-sdk.json"
}
run_live_pair guard "$weights"
run_live_pair old-direct "$VER16_WEIGHTS"
for v in 16 17; do
  w="$weights"
  if [ "$v" = 16 ]; then w="$VER16_WEIGHTS"; fi
  python finals/training/bench_a_v17.py "$DATA" "$LOG/a-$v" "$v" --weights "$w" \
    --tokenizer "$TOK" --python "$PT" --execute
done
python finals/training/probe_v17.py "$DATA" "$CHECKPOINTS" "$LOG/initial" \
  --weights "$weights" --tokenizer "$TOK" --python "$PT" --execute
# PREVIOUS 指向 ver16 自有风险权重逐轮直连的 22 轮目录 risk-direct
python finals/training/report_v17.py "$LOG" "$NAME" "$PREVIOUS" "$VER16_WEIGHTS" > "$LOG/scorecard.json"
```

训练面板仅从各任务 train.jsonl 抽取样本。每轮实际决策仍需请求模型。调用原文、权重 URI、原始回执、数据和逐轮记录保存在私有工作区。主对照从四台设备依次留出一台。复验改变起始位置和采样种子，设备本身保持不变。最终模型回看覆盖已释放的数据，应与先预测后释放的逐段结果分开解释。

## lora_ver16

沿用下方环境约定。LOG 使用新的私有目录，DATA 指向现场赛 v4 的 A、B、C。CHECKPOINTS 指向 CPU 从零生成的起点目录，含 `fit-A/checkpoint.npz` 等。运行前使用对应的 SDK 1.0.10 与 NumPy 1.26.4。

```sh
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$LOG/eval"
python finals/package.py all
python finals/test_v16.py
python finals/check_inputs.py "$DATA" "$CHECKPOINTS" --dist finals/dist
for v in 15 16; do
  engine_v16_replay() {
    python finals/training/replay_engines.py "$DATA" "lora_ver$v" --matched "$@"
  }
  engine_v16_replay --stress 20 > "$LOG/eval/$v-primary.jsonl"
  engine_v16_replay --stress 20 --alternate > "$LOG/eval/$v-extra.jsonl"
  engine_v16_replay --stress 20 --alternate --seed-base 32027 > "$LOG/eval/$v-confirm.jsonl"
  engine_v16_replay --stress 8 --irregular --seed-base 72413 > "$LOG/eval/$v-irregular.jsonl"
  python finals/training/replay_bearings.py "$DATA" "lora_ver$v" > "$LOG/b$v.jsonl"
  python finals/training/bench_cache_v16.py "$DATA" "$CHECKPOINTS" "$v" > "$LOG/cache-$v.jsonl"
done
python finals/training/compare_v15.py "$LOG/eval" --v16 > "$LOG/paired.json"
python finals/training/panel_v14.py "$DATA" "$LOG/panel" --v16
python finals/training/risk_v16.py "$LOG/panel" "$LOG/risk"
python finals/training/evaluate_v15.py "$DATA" "$LOG/fixed" --version v16 --policy fixed
python finals/training/evaluate_v15.py "$DATA" "$LOG/fixed-sparse" --version v16 --policy fixed --sparse
```

以下命令使用已登录的 PyTRiO 环境 PT 和本地 Qwen 分词器目录 TOK。带 `--execute` 的步骤产生实际用量。重新训练应换用独立名称并保留原回执。

```sh
train_policy_v16() {
  "$PT" -B finals/training/sampler.py train "$LOG/$1" "$TOK" "$LOG" "$2" \
    --rank 16 --lr .0001 --epochs 2 --seed "$3" --batch "$4" --execute
  "$PT" -B finals/record_sampler.py "$LOG/$2" "$LOG/samplers" "$2"
  python finals/training/prefetch_v16.py "$DATA" "$LOG/$1-live" --weights "$LOG/$2/weights.json" \
    --python "$PT" --tokenizer "$TOK" --execute --plan "$LOG/fixed" "$LOG/fixed-sparse"
  python finals/training/audit_v15.py --v16 "$LOG/$2/weights.json" "$LOG/$1-live" \
    "$LOG/$1-live-sparse" "$LOG/$1-trace.csv" > "$LOG/$1-sdk.json"
}
train_policy_v16 panel lv16-abc-window-r16-e2-s916 916 32
train_policy_v16 risk lv16-abc-risk-r16-e2-s917 917 60
# SHIELD 为旧权重在队内保存的回执，含 uri
"$PT" -B finals/training/sampler.py compare "$LOG/risk" "$TOK" "$LOG" lv16-abc-risk-r16-e2-s917 --reference "$SHIELD" --execute
```

离线预取只复用相同权重、相同解码设置、相同消息的真实回答。实际选择改变后，缺失提示另行请求。资源表按每轮请求求和，重复提示仍计入。若需全部逐轮调用，改用下方 `evaluate_v15.py` 的 `--policy live --version v16`。所有离线工具均排除在参赛 ZIP 之外。正式运行每轮向平台请求一次模型决策。

发布复核另从同一个起点逐轮请求风险加权模型，不加载离线提示缓存。

```sh
risk_direct_v16() {
  python finals/training/evaluate_v15.py "$DATA" "$@" --version v16 --policy live --tokenizer "$TOK" --python "$PT" --execute --weights "$LOG/lv16-abc-risk-r16-e2-s917/weights.json"
}
risk_direct_v16 "$LOG/risk-direct"
risk_direct_v16 "$LOG/risk-direct-sparse" --sparse
python finals/training/audit_v15.py --v16 "$LOG/lv16-abc-risk-r16-e2-s917/weights.json" "$LOG/risk-direct" "$LOG/risk-direct-sparse" "$LOG/risk-direct-trace.csv" > "$LOG/risk-direct-sdk.json"
```

## lora_ver15

从主仓库根目录开始。DATA 指向官方 v4 数据，LOG 为新的私有实验目录，SHIELD 指向 ver14 的 Shield 权重回执，包含匹配的 uri。PT、TOK 采用下文 ver14 的约定。脚本使用本次发布的 ZIP，历史版本按各自映射重建。

```sh
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$LOG/eval"
python finals/package.py all
python finals/test_v15.py
for v in 14 15; do
  python finals/training/replay_engines.py "$DATA" "lora_ver$v" --matched --stress 20 > "$LOG/eval/$v-primary.jsonl"
  python finals/training/replay_engines.py "$DATA" "lora_ver$v" --matched --stress 20 --alternate > "$LOG/eval/$v-extra.jsonl"
  python finals/training/replay_engines.py "$DATA" "lora_ver$v" --matched --stress 20 --alternate --seed-base 32027 > "$LOG/eval/$v-confirm.jsonl"
  python finals/training/replay_bearings.py "$DATA" "lora_ver$v" > "$LOG/b$v.jsonl"
done
python finals/training/compare_v15.py "$LOG/eval" > "$LOG/paired.json"
cmp "$LOG/b14.jsonl" "$LOG/b15.jsonl"
for mode in hold fixed; do
  python finals/training/evaluate_v15.py "$DATA" "$LOG/$mode" --policy "$mode"
done
for mode in probe fixed; do
  python finals/training/evaluate_v15.py "$DATA" "$LOG/$mode-sparse" --policy "$mode" --sparse
done
```

hold 模拟每批主动保留。probe 强制 C 先尝试 blend 以复现误采纳。fixed 首轮用 balanced、forward、fusion，后续优先 track 或 envelope，被拒时保留。以上均不调用模型服务。新增的候选反事实按下一段误差评价，验收本身看不到该段答案。

以下命令会调用计费服务。仅离线复核时可增加 `--reuse 历史目录`，逐轮检查相同的权重、提示及顺序，只用于同解码设置下的日志。线上每轮都调用模型。私有 CSV 包含权重地址和原始响应，不上传版本库。

```sh
run_v15() {
  python finals/training/evaluate_v15.py "$DATA" "$@" --policy live --tokenizer "$TOK" --python "$PT" --weights "$SHIELD" --execute
}
run_v15 "$LOG/release"
run_v15 "$LOG/release-sparse" --sparse
python finals/training/audit_v15.py "$SHIELD" "$LOG/release" "$LOG/release-sparse" "$LOG/trace.csv" > "$LOG/sdk.json"
```

## lora_ver14

从仓库根目录开始。准备好[比赛 SDK 及 NumPy](../README.md)、解压后的官方数据 DATA、私有空目录 LOG、与 Qwen3.5-4B 匹配的分词器目录 TOK、安装好 pytrio、tokenizers、jinja2 的 Python 解释器 PT 及旧权重回执 LV4。PT 和目录使用绝对路径。模型认证通过私有环境提供。

```sh
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$LOG/oracle"
python finals/package.py all
python finals/test_v14.py
for action in A0 A7 A2 A3; do
  python finals/training/replay_engines.py "$DATA" lora_ver14 --matched --stress 20 --update "$action" > "$LOG/oracle/$action.jsonl"
done
python finals/training/panel_v14.py "$DATA" "$LOG/panel"
python finals/training/panel_v14.py "$DATA" "$LOG/guard" --forward
python finals/training/panel_v14.py "$DATA" "$LOG/horizon" --horizon
python finals/training/shield_v14.py "$LOG"
python finals/training/retry_v14.py "$LOG"
python finals/training/replay_transfer.py "$DATA" v14 "$LOG/fixed" --tail 390
```

以上命令只使用 CPU。以下命令在传入 `--execute` 时访问计费的模型服务。训练可去掉该开关以预检提示、掩码和 token 数量。不要将实验输出目录放入公开仓库。

```sh
train_run() {
  "$PT" finals/training/sampler.py train "$LOG/$1" "$TOK" "$LOG" "$2" --rank "$3" --epochs "$4" --batch "$5" --seed "$6" --lr "$7" --step-timeout "${8:-900}" --execute &&
  "$PT" finals/record_sampler.py "$LOG/$2" "$LOG/samplers" "$2"
}
evaluate_run() {
  name="$1"
  shift
  python finals/training/evaluate_v14.py "$DATA" "$LOG/panel" "$TOK" "$PT" "$LOG/$name" "$@" --execute
}
mix=lv14-abc-mix-r16-e2-s417-01
long=lv14-abc-horizon-r16-e2-s731-03
shield=lv14-abc-shield-r16-e2-s821-04
retry=lv14-abc-retry-r16-e1-s932-06
train_run panel "$mix" 16 2 16 417 .00008
train_run horizon "$long" 16 2 40 731 .00012
train_run shield "$shield" 16 2 36 821 .00012
train_run retry "$retry" 16 1 48 932 .00018 300
evaluate_run base
evaluate_run lv4 --weights "$LV4"
evaluate_run mix --weights "$LOG/$mix/weights.json"
evaluate_run long --weights "$LOG/$long/weights.json"
evaluate_run safe --weights "$LOG/$shield/weights.json"
evaluate_run retry6 --weights "$LOG/$retry/weights.json"
python finals/training/trace_v14.py "$LOG/base" "$LOG/lv4" "$LOG/mix" "$LOG/long" "$LOG/safe" "$LOG/retry6" > "$LOG/private.csv"
python finals/training/compare_v14.py "$LOG" base lv4 mix long safe retry6 > "$LOG/summary.csv"
python finals/training/audit_v14.py "$LOG" panel mix "$mix"
python finals/training/audit_v14.py "$LOG" horizon long "$long"
python finals/training/audit_v14.py "$LOG" shield safe "$shield"
python finals/training/audit_v14.py "$LOG" retry retry6 "$retry"
```

额外运行 `evaluate_run long-sparse --sparse --weights "$LOG/$long/weights.json"` 可检查 C 第四台 25 个等距观测的五段轨迹。替换名称和权重回执可比较其他配置。用 `evaluate_run v13-sparse --sparse --previous --weights "$LV4"` 复核旧版本。离线进程异常终止时，核实上一次请求状态后用新输出目录和 `--prior 旧目录` 复用逐条相同的已有响应。正式入口没有重放逻辑。各命令的原始结果、输入、服务回执、权重地址留在队内。数据切分、误差口径与限制见[实验报告](../records/lora_ver14.md)。

## lora_ver13

从仓库根目录运行。环境见[构建说明](../README.md)。DATA 为 v4 解压根目录，LOG 为新建的队内实验目录。不要将 LOG、数据或权重加入 Git。

```sh
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$LOG"
python finals/package.py all
python finals/test_v13.py
python finals/training/replay_engines.py "$DATA" lora_ver12 --matched --stress 20 > "$LOG/previous.jsonl"
for mode in thermal thermal_fade signed signed_fade transfer release; do
  python finals/training/replay_engines.py "$DATA" lora_ver13 --matched --stress 20 --strategy "$mode" > "$LOG/$mode.jsonl"
done
python finals/training/compare_v13.py "$LOG" > "$LOG/summary.jsonl"
for v in 12 13; do
  python finals/training/replay_engines.py "$DATA" "lora_ver$v" --matched --alternate --stress 20 > "$LOG/extra-$v.jsonl"
  python finals/training/replay_transfer.py "$DATA" "v$v" "$LOG/sdk$v" --tail 780
done
```

各组从对应 ZIP 加载。previous 和 release 保持各自发布状态。thermal、signed 分别表示旧方向校正和实际残差加寿命跨度预测，后缀 fade 表示渐退。这四组在离线拟合后关闭新版首段校正，thermal 必须与 ver12 配对复现。transfer 单独打开新版首段。消融开关不在参赛入口暴露。每个方案在线推进时只采用 A7 或按验收保留父模型。同父件的其他分支只用于离线比较下一段，未通过的分支按保留父件计。

默认 4 台 × 5 起点 × 21 个稀疏日程，另列 schedule 0 作为全长对照。alternate 使用 5% 至 45% 的中间起点，扰动种子从 9017 起。追加检查只统计 schedule 2 至 21，共 400 组。命令均不访问模型服务。真实适配器的 SDK 复核单独记录于[发布报告](../records/lora_ver13.md)。

## lora_ver12

在仓库根目录设置 DATA 和 LOG，分别指向 v4 数据根目录和新建的私有实验目录。每个进程解压一个指定散列的 ZIP。以下脚本使用固定主动作，真实推理对照单独记录。

```sh
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$LOG"
python finals/package.py all
for v in 11 12; do
  for s in 0 .1 .2 .3 .4; do
    python finals/training/replay_engines.py "$DATA" "lora_ver$v" --stress 20 --skip "$s" > "$LOG/engine-$v-$s.jsonl"
  done
  for n in 390 780; do
    python finals/training/replay_transfer.py "$DATA" "v$v" "$LOG/sdk$v-$n" --tail "$n"
  done
done
python finals/training/compare_origins.py "$LOG"
```

skip 仅改变训练文件中留出轨迹的观测起点。原始留出机的所有行都排除在起始拟合之外。汇总脚本核对版本、样本数及配对位置，每个起点使用 4 台 ×（1 组等距 + 20 组扰动）。schedule 0 另作全长对照，不参与 25 点汇总。详见[发布实验](../records/lora_ver12.md)。

## lora_ver11

从根目录使用 v4 数据和私有输出目录。以下命令按固定动作验证，可与[实验记录](../records/lora_ver11.md)对照。单独启动进程以隔离不同版本的导入。没有远程模型调用。

```sh
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$LOG"
python finals/package.py all
for v in 10 11; do
  for a in A2 A0; do
    python finals/training/replay_bearings.py "$DATA" "lora_ver$v" --action "$a" > "$LOG/b$v-$a.jsonl"
  done
  python finals/training/replay_engines.py "$DATA" "lora_ver$v" --stress 50 > "$LOG/stress$v.jsonl"
  for n in 390 780; do
    python finals/training/replay_transfer.py "$DATA" "v$v" "$LOG/sdk$v-$n" --tail "$n"
  done
done
```

B 的滚动窗口按 extra 分组，逐窗口、逐偏移、逐阶段等权合并均方误差再开方。检查 initial_pass 以区分有条件的增量对照与真实首轮验收。C 的 schedule 0 和 1 对应完整和等距轨迹，2–16 为原 15 组扰动，17–51 为新增 35 组扰动。完整轨迹要按每段的实际样本数加权。SDK 回放每段两轮，若主动作不再可用，按菜单回退。真实权重回放以持久化 Sampler 返回的合法动作替换固定选择，保留每次输入、原始决定、审核和最终采用记录。私有日志及绑定信息不随代码分发。

## lora_ver10

从仓库根目录执行。DATA 为 v4 数据根目录，LOG 为新的私有实验目录。回放只在训练文件中切分待预测的序列，官方验证只作评估和候选选择。每台另外生成 15 组扰动抽样，按 25 个区间各取 1 点，每段用于验收的样本在五个位置间轮换。以下命令使用固定动作。

```sh
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python finals/package.py all
for v in 9 10; do
  python finals/training/replay_engines.py "$DATA" "lora_ver$v" --stress 15 > "$LOG/perturb$v.jsonl"
  python finals/training/replay_transfer.py "$DATA" "v$v" "$LOG/sdk$v"
done
python finals/training/cohort_panel.py "$DATA" "$LOG/panel"
```

仅 C 的新增训练样本决策用于本次 SFT。保留 panel 原目录，供检查点登记时重建训练批次。下方涉及付费调用，TOKENIZER 为同型号的本地分词器目录，PREVIOUS 为含 uri 字段的原 Sampler 私有回执，NAME 必须是本次新分配的实验名。SDK 认证使用本地配置。公开仓库不保存私有回执。

```sh
python finals/training/sampler.py train "$LOG/panel" "$TOKENIZER" "$LOG" "$NAME" --execute
python finals/record_sampler.py "$LOG/$NAME" "$LOG/samplers" "$NAME"
python finals/training/sampler.py compare "$LOG/panel" "$TOKENIZER" "$LOG" "$NAME" --reference "$PREVIOUS" --execute
python finals/training/compare_cohorts.py "$LOG/panel" "$LOG/$NAME"
```

配对比较按面板提示摘要验证输入，使用验收后的下一窗口 RMSE。各窗口权重相同，窗口可能重叠。该诊断与整条轨迹逐段部署的口径不同。见[实验报告](../records/lora_ver10.md)。

## lora_ver9

从仓库根目录运行。DATA 指向官方 v4 数据目录，LOG 为私有空目录。以下命令独立加载两版 ZIP，不需要调用模型服务。B、C 每段两轮的脚本动作优先选 A2、A7，遇到拒绝优先保留，否则使用菜单剩余项。逐台留出只执行一次 A7 更新。真实 Sampler 与固定动作回放分开记录。见[版本报告](../records/lora_ver9.md)。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python finals/package.py all
python finals/test_v9.py
for version in lab60_bgas lora_ver9; do
  python finals/training/replay_gain.py "$DATA" "$version" > "$LOG/gain-$version.jsonl"
  python finals/training/replay_engines.py "$DATA" "$version" > "$LOG/engines-$version.jsonl"
done
for policy in bgas v9; do
  for tail in 390 780; do
    python finals/training/replay_transfer.py "$DATA" "$policy" "$LOG/$policy-$tail" --tail "$tail"
  done
done
```

## lora_ver8

在仓库根目录使用下方的环境，DATA 指向 v4 数据根目录，LOG 指向空的私有输出目录。A、B、C 各两轮真实推理的原始返回和回执仅作队内留档。以下命令使用固定动作，不发起网络请求。第一项回放包含 B 和 C，第二项逐台留出 C 的四台发动机。两个版本各用独立进程加载对应 ZIP。第二项只比较模型和验证门槛，运行时只给出已经释放的训练行。输出中的 adopted_after 以已完成的段号标记更新。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python finals/package.py all
for n in 7 8; do
  python finals/training/replay_transfer.py "$DATA" "v$n" "$LOG/v$n"
  python finals/training/replay_engines.py "$DATA" "lora_ver$n" > "$LOG/engines$n.jsonl"
done
```

[本版对照与限制](../records/lora_ver8.md)

## lora_ver7

沿用下方环境、数据和已登记的 lv4 权重。此版本没有新建大模型训练任务。对比 v6 与 v7 的固定动作回放时，先运行 `python finals/package.py all`，再分别执行以下命令。strong 与 v7 均优先选择 B 的 A2、C 的 A7。版本对应的参数由各自 ZIP 决定。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python finals/training/replay_transfer.py "$DATA" strong "$LOG/replay-v6"
python finals/training/replay_transfer.py "$DATA" v7 "$LOG/replay-v7"
```

## lora_ver6

在仓库根目录使用下文的 DATA、LOG、TOKENIZER 和两套 Python 环境。LOG 指向空的私有记录目录。第一组命令只做 CPU 反事实实验和训练输入检查。若已生成其他版本的同名包，先将旧制品单独归档。

```sh
umask 077
python finals/package.py lora_ver6
python finals/training/transfer_panel.py "$DATA" "$LOG/panel"
NAME=lv6-bc-transfer-r16-e2-s417-02
# 以下使用 PyTRiO 环境
python finals/training/sampler.py train "$LOG/panel" "$TOKENIZER" "$LOG" "$NAME"
```

每次创建训练任务使用新的名称。下列带 --execute 的步骤会产生平台费用。通过不同的 weights.json 和输出文件可配对比较已有权重。逐行记录原始回复、动作、回退、输入摘要和验收后的下一段误差。

```sh
python finals/training/sampler.py train "$LOG/panel" "$TOKENIZER" "$LOG" "$NAME" --execute
python finals/record_sampler.py "$LOG/$NAME" "$LOG/samplers" "$NAME"
python finals/training/compare_transfer.py "$LOG/panel" "$TOKENIZER" "$LOG/$NAME/weights.json" "$LOG/$NAME-dev.jsonl" --execute
```

两任务仅从公开训练集生成动作标签。B 留出连续段，C 留出一台发动机。每折使用两个种子，按五阶段构造决策，先预测、后释放标签。用本阶段候选在下一批上的结果标注当前动作。按场景划分 70 条训练和 20 条对照，折间底层样本有交集。实验设置及已知局限见[版本记录](../records/lora_ver6.md)。

已有两份配对推理日志时，可离线校验输入摘要、行动解析、标签命中和实际误差。五段回放使用固定动作，分别为 v5、较强校正和较轻校正。每种策略在独立进程中从源码包加载对应版本，按官方配置从零训练。脚本会核对 ZIP 校验值，需要使用与发布清单一致的构建环境。工作目录中只保留每轮报告与分段指标。

```sh
python finals/training/summarize_transfer.py "$LOG/panel" "$REFERENCE_LOG" "$LOG/$NAME-dev.jsonl"
python finals/package.py all
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for policy in v5 strong light; do
  python finals/training/replay_transfer.py "$DATA" "$policy" "$LOG/replay-$policy"
done
```

## lora_ver4

训练数据只从各任务的 public/train.jsonl 读取。候选对照仅用于离线构造监督标签。现场每轮仍只训练一个分支。相对增益按同一父模型和同一数据划分计算，回归任务取 RMSE 相对下降，分类取 Macro-F1 增量。动作监督标注程序在每个父件上切换两套训练随机种子；每套中的所有候选共用种子。

在仓库根目录执行。将 DATA 指向含 A、B、C 的 v4 目录，LOG 指向仓库外的私有记录目录，TOKENIZER 指向基础 Qwen 对应的 tokenizer.json 和 tokenizer_config.json 所在目录。先使用项目 Python 3.11、NumPy 1.26.4 和比赛 SDK 1.0.10 构建及准备训练面板，远程训练另用安装 pytrio 0.2.10、tokenizers 0.23.3、Jinja2 3.1.6 和 NumPy 的环境。所有密钥仅由本机 PyTRiO 认证配置提供。

```sh
umask 077
python finals/package.py lora_ver4
python finals/training/make_examples.py "$DATA" "$LOG/panel"
# 切换至已认证的 PyTRiO 环境。每次训练使用新的编号，防止覆盖已有回执。
NAME=lv4-abc-cmix-r16-e3-s417-02
python finals/training/sampler.py train "$LOG/panel" "$TOKENIZER" "$LOG" "$NAME"
```

上面只创建训练面板并检查序列，未发送付费任务。确认要运行后，以下两条带 --execute 的命令分别启动真实训练和配对推理，会产生平台费用。

```sh
python finals/training/sampler.py train "$LOG/panel" "$TOKENIZER" "$LOG" "$NAME" --execute
python finals/record_sampler.py "$LOG/$NAME" "$LOG/samplers" "$NAME"
python finals/training/sampler.py compare "$LOG/panel" "$TOKENIZER" "$LOG" "$NAME" --execute
python finals/training/summarize.py "$LOG/panel" "$LOG/$NAME" "$LOG/$NAME.md"
```

命名顺序为代码代次、覆盖任务、策略、秩、遍数、随机种子、实验序号。训练目录保留参数、任务 ID、每步损失、训练样本编号、Sampler 回执、基础模型和微调模型逐条推理。record_sampler.py 将训练日志和云端任务及检查点相互核对，写入独立目录。其中 sampler.txt 的整行才是绑定路径。若已有经确认的训练记录 HTTPS 地址，可在归档时通过 --record-url 登记。

只发布脱敏训练说明和校验值。私有凭据、Sampler 原始 URI、公开数据行、模型权重和逐条提示均不得提交。发布后在私有台账补记固定提交链接、ZIP SHA-256、代码标签和正式运行 ID。微调贡献以现场平台的绑定审核和测量为准。
