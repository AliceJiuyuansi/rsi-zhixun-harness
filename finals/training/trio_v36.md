# lora_ver36 复现说明

[算法与回放](../records/lora_ver36.md) · [微调记录](../records/lv36-abc-flight-r16-e2-s3617.md) · [历史版本的训练面板](trio_v35.md)

## 环境与数据边界

从本次提交的 finals 目录执行。使用 Python 3.11、NumPy 1.26.4、官方 v4 数据、官方起点源码和 contest-harness 1.0.10。DATA 含 A、B、C。CHECKPOINTS 含用官方代码重新训练的 fit-A、fit-B、fit-C。OUT 指向仓库外的私有新目录，PREV 指向复现 ver35 所用的私有目录，含 balanced、两组随机回放和推荐权重记录。PT 是单独安装 PyTRiO、tokenizers、Jinja2 的 Python 解释器，TOK 是基础分词器目录。数据、权重路径、凭据、回放逐行输入输出都保留在仓库外。

仅使用公开训练文件拟合。冷启动基准每次完整留出一台发动机，其余三台作为来源。首次更新试验按时间顺序模拟到达，每五条先全部评分，再把四条释放给训练、一条用于复核。C 的真实公开验证文件仅用来评估和选择。固定策略可在完全没有云端访问的情况下运行。

## 先复核独立模型与资源

```bash
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BASELINE_CPU_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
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
python training/bench_cold_v36.py "$DATA" --stress > "$OUT/cold.json"
python training/bench_renew_v36.py "$DATA" "$OUT/update.json" --cold A13
python training/probe_full_v34.py "$DATA" "$OUT/probe-release" --version 36
python training/bench_random_v34.py "$DATA" "$OUT/reference" --make-baseline --workers 5
for method in arrival balance arrival-balance; do
  python training/bench_random_v34.py "$DATA" "$OUT/$method" --candidate v36 \
    --reference "$OUT/reference" --initial flight --update "$method" --workers 5
done
python training/check_ab_v23.py "$DATA" --versions 35 36
for v in 35 36; do
  python training/bench_rpc_v36.py "$DATA" "$CHECKPOINTS" "$v" --delay .2 --repeats 5 > "$OUT/repeat$v.json"
done
for task in A B; do
  taskset -c "$CORE" python training/bench_speed_v36.py "$DATA" --release --task "$task" \
    --together --repeats 3 > "$OUT/$task-release.json"
done
python training/panel_v36.py "$DATA" "$PREV/balanced" "$OUT/policy"
```

CORE 为 Linux 上允许使用的一颗逻辑核。完整包在同一核上交错回放，含十轮训练、每次候选的逐条复核和五段评估。计时包括本地 SDK 的模拟工作量，排除起点训练和网络。省略 --release 可单独测三个振动处理文件。重复轮实验则在全新子进程中执行每轮任务，用资源统计区分 CPU 和经过时间。为复现慢请求，可给 bench_rpc_v36.py 分别传入 `--tasks A --delay 136.63 --repeats 1` 与 `--tasks C --delay 118.78 --repeats 1`。延迟由测试宿主模拟。

## 生成决策监督

每台目标设备 5 个来源划分，每个划分 8 种采样，包含连续、等距、随机与不规则节奏。训练目标来自前三台，第四台从这些决策的来源训练和目标中同时排除，只用于开发评估。于是训练阶段的冷启动只剩两条来源，无法辨识寿命偏态，flight 自动采用旧的尺度校正。线上只保留 lifetime、flight、hold 三种合法首轮选项。第四台的三来源开发实验能评估完整融合。它也参与过算法比较，不能视作未见过的盲测。

同一父件上独立执行合法动作，验收未通过的候选按实际保留父件的误差计算。启动按可见来源对应的多个首窗计分。更新时，各未来批次均方误差按公比 0.37 加权，取其均值的 85% 与最大值的 15% 求和后开方。前推父件按事先确定的顺序选择，与未来代价无关。每条轨迹的未来训练标签只用于离线造标签。真实程序仅执行所选分支。

按可见提示合并重复状态。训练标签使用相对同状态最优动作的归一化损失，启动本状态占 85%，更新占 80%，其余来自同阶段其他训练设备。若候选无法改善父件，优先保留。A/B 与 C 的空闲提示从已核对的 ver35 面板继承。稀少状态有重复曝光，训练行数不能解释为独立设备数。costs.json 记录未重复曝光的分阶段候选均值和事后最优下界。第四台不参与训练标签生成。

## 微调与最小路由检查

带 --execute 的两条命令分别产生微调和最多七次采样费用。重新训练时另取唯一名称。复用历史回放的汇总命令完全离线，按相同来源、相同父件和相同释放顺序校验，无法访问已有回执时可直接使用各固定策略的 paired.json。

```bash
NAME=lv36-abc-flight-r16-e2-s3617
OLD=lv35-abc-regime-r16-e2-s3529
PANEL="$OUT/policy"
mkdir -p "$OUT/trio"
"$PT" training/sampler.py train "$PANEL" "$TOK" "$OUT/trio" "$NAME" \
  --rank 16 --epochs 2 --batch 28 --lr 0.00018 --seed 3617 --execute
RUN="$OUT/trio/$NAME"
"$PT" training/sampler.py compare "$PANEL" "$TOK" "$OUT/trio" "$NAME" --only sampler --spot36 --execute
python training/audit_v35.py "$PANEL" "$RUN" dist/lora_ver36.zip --spot36 > "$OUT/audit.json"
python training/report_v36.py "$OUT/arrival" "$OUT/report" "$PREV/trio/$OLD/weights.json" \
  --previous "$PREV/random-old2" "$PREV/random-live2"
```

spot_v36.py 按面板保存顺序选出 A 一条，B 启动与更新各一条，C 启动一条、首次更新两条和后续更新一条。抽取不读模型回复和候选误差。只核对权重、提示摘要、真实返回及解析选择，无法据此估计真实策略在四台设备上的效果。固定策略回放另核对合法动作、实际采用的检查点及下一轮父件。相同挂载的重复轮还需验证只有 hold 可选、确实调用模型、无候选且父件不变。最终回看包含已释放数据，用于衡量遗忘风险。
