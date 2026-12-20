# lora_ver30 动作选择器复现

训练和回放使用两份独立的源码快照。每份源码下先生成并核对 ZIP，按对应的 `health_oracle_v30.py` 计算四台训练设备的折外误差。选择器只读取已释放的训练状态和允许的动作。A、B 的标签沿用 [ver25](README.md#lora_ver25) 的已核对训练集。发布 ZIP 不包含下列训练程序、数据、回执或权重。

| 训练记录 | 源码快照 | STRATEGY | BATCH | 每遍抽样 | 监督 token |
|---|---|---|---:|---:|---:|
| [dynamics](../records/lv30-abc-dynamics-r16-e5-s3030.md) | 第一版 | contrast | 61 | 303 | 615 |
| [risk](../records/lv30-abc-risk-r16-e5-s3030.md) | 第一版 | conservative | 53 | 261 | 531 |
| [focus](../records/lv30-abc-focus-r16-e5-s3030.md) | 第二版 | focused | 43 | 211 | 431 |

第一版为对照，使用 `python training/rebuild_rc1_v30.py "$CONTROL"` 在仓库外新建独立目录，再进入 `"$CONTROL/finals"` 运行以下命令。第二版为当前发布代码，增加两项限制。来源不足三台时保留 pulse 参照，磨损明显时逐渐去除向上修正。第二版重新构建标签及监督，两个版本的风险值应在各自的同一组提示内比较。

两份第一版对照的 SDK 回放对 C 的所有请求和 B 的重试请求都使用 40 token 的输出上限。第二版改为 C 所有请求和 B 重试最多 10 token，A 与 B 常规请求仍为 40 token。三组开发提示的采样上限一致，C 和 B 重试最多 10 token，其余 40 token。该上限只控制最长输出，各组的 token 消耗均按实际回执统计。

## 如何构造监督

- [反事实标签](trio_panel_v30.py)对 C 的四台训练设备逐台留出，用其他三台设备从零训练同一父模型。分别从最早 25 条及整条轨迹等距 25 条取前两段，计算四台设备、两种起点、两段和六项动作共 96 个均方误差。六项为 typed、pooled、pulse、range、dynamic 和保留起点。此处冻结第二段以隔离冷启动影响。两个起点等权，S1、S2 按 0.50 和 0.26 的比例加权。初始提示只描述来源设备，单台留出风险向四折平均风险收缩三分之二。四台完整来源提示使用四折平均风险。每个初始提示另有五条缺少一项拟合动作的模拟重试。初始监督共有 30 个提示。
- 增量监督先从训练文件中留出一台或两台设备。其余来源内部每五条约留一条验收。训练候选仅用拟合子集。每个日程有五批，每批先预测再释放四条训练与一条验收样本。每次从同一父模型出发，比较 joint、offset、hold。保留正式的验收和拒绝。被拒候选的实际预测与保留父模型一致。固定的 joint 路径提供下一状态，各分支以冻结读数对尚未释放的后续段评分。未来损失只用于构造离线标签，不进入候选更新、验收、状态或提示。
- 后续各段的均方误差按每向前一步减半的权重归一化。额外加上该动作相对保留父模型最差一次均方误差增量的正部乘 0.20，同一提示的多次观测取平均后开平方。若拟合后的风险降幅不超过 1%，则标签为 hold。这是对额外训练成本设置的门槛。平台 CPU 到资源分的换算未知。
- 九种日程包括连续早期、晚期、不同区间的带间隔抽样、等距或混合起点，以及三种随机区间。包含第 4 台留出设备的四种组合，各用九种日程一次作为增量诊断。其余六种组合各用九种日程及三次抽样生成增量监督。完整初始监督和交叉拟合仍用到全部四台，因此开发提示只能检验策略，不能证明对新设备的泛化。
- [重采样](trio_resample_v30.py)剔除优势不可区分的更新标签，按动作与留出组合分组，从每组优先抽取超过次优动作最多的样本。A 的 13 条和 B 的 57 条既有训练提示及其标签不变，每遍再抽取原有 12 条 B 训练重试提示各一次。C 的一部分训练提示按照摘要预定规则附加合成运维说明。只监督动作英文名和结束标记。
- [风险核对](decision_risk_v29.py)比较真实选择、固定 joint、固定 offset、全部保留和逐状态事后选优。所有方法用相同状态，包含全部拒绝导致风险相同的提示。这里的风险带有最差劣化惩罚，与 SDK 端到端前向 RMSE 分开报告。

## 生成与复核

使用 Python 3.11、NumPy 1.26.4、官方 SDK 1.0.10。另用 PT 指向已有登录配置的 PyTRiO 环境解释器，训练环境为 Python 3.12、PyTRiO 0.2.10、tokenizers 0.23.3、Jinja2 3.1.6。TOK 为对应 Qwen3.5-4B 的分词器目录。DATA 指向官方 v4 解压目录，V25_PANEL 为已核对的 ver25 私有训练面板，AB_REFERENCE 为 ver29 的真实 A/B 回放目录，含 private.json。绝对路径 LOG 为本次试验新建私有目录。每次独立复现需在对应源码的 finals 下执行，选择从未使用的模型保存名称。复现已存档的训练时，实测输出可能随服务和硬件有所变化。

```bash
set -eu
umask 077
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$LOG"
python package.py lora_ver29
python package.py lora_ver30
python training/health_oracle_v30.py "$DATA" > "$LOG/health.json"
python training/trio_panel_v30.py "$DATA" "$V25_PANEL" "$LOG/raw" --seed 3030 --draws 3
python training/trio_resample_v30.py "$LOG/raw" "$LOG/panel" --strategy "$STRATEGY"
python training/trio_probe_v29.py "$DATA" "$LOG/panel" "$LOG/dry-full"
PYTHONPATH=training python - "$LOG" <<'PY'
from pathlib import Path
import sys
from trio_audit_v29 import check_oracle, digest, load
root = Path(sys.argv[1])
archive = digest(Path("dist/lora_ver30.zip"))
assert check_oracle(root/"health.json", load(root/"panel/traces.json"), archive, "lora_ver30") == 96
PY
```

以下命令会产生 PyTRiO 费用。训练过程和所有请求保存在私有目录。每项试验都从同一基础模型创建新的 LoRA，NAME 为新训练编号。记录文件同时校验训练顺序、监督量、云端检查点、权重来源、逐步原始输出及动作采用情况。公开记录不含私有访问路径。

```bash
"$PT" -B training/sampler.py train "$LOG/panel" "$TOK" "$LOG" "$NAME" \
  --rank 16 --epochs 5 --batch "$BATCH" --seed 3030 --lr .0001 --execute
"$PT" -B record_sampler.py "$LOG/$NAME" "$LOG/receipts" "$NAME"
"$PT" -B training/sampler.py compare "$LOG/panel" "$TOK" "$LOG" "$NAME" --only sampler --execute
weights="$LOG/$NAME/weights.json"
live="$LOG/live-$NAME"
mkdir -p "$live/native" "$live/brief"
python training/trio_probe_v29.py "$DATA" "$LOG/panel" "$live/full" \
  --weights "$weights" --tokenizer "$TOK" --python "$PT" --execute
python training/live_ab_v25.py "$DATA" "$live/ab" "$weights" "$TOK" "$PT" --version 30 --execute
for i in 0 1 2 3; do
  python training/brief_sdk_v21.py "$DATA" "$live/native/v30-$i" "$weights" "$TOK" "$PT" v30 --device "$i" --native --execute
  python training/brief_sdk_v21.py "$DATA" "$live/brief/v30-$i" "$weights" "$TOK" "$PT" v30 --device "$i" --execute
done
python training/audit_folds_v22.py "$live/brief" "$weights" --versions 30 > "$live/brief-folds.json"
python training/trio_audit_v29.py "$LOG/panel" "$LOG/$NAME" "$LOG/receipts/$NAME/record.json" \
  "$live" "$AB_REFERENCE" "$LOG/health.json" > "$LOG/audit.json"
python training/decision_risk_v29.py "$LOG" > "$LOG/risk.json"
```
