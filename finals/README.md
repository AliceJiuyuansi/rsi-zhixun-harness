# 智训引擎现场赛 · v4 信号接口

当前推荐入口为 [lora_ver3_2](src/contest_submission.py)。本目录只含参赛源码、版本映射、构建和输入检查工具。数据、SDK、检查点、模型绑定与认证信息均由使用方另行提供。历史选拔赛代码仍保留在上级目录。

## 选择版本

| 构建参数 | 用途 |
|---|---|
| `lora_ver3_2` | 当前主版本。A 保留 Ball/Outer 候选，B、C 延续原策略。数据解码失败显式报错，记录已完成的训练步数 |
| `qwen-harness-v2-signal-v4` | 原始 Qwen Harness 对照，只替换输入解码器 |
| `starter-test-signal-v4` | 现场赛起始示例 |
| `lora_ver1-signal-v4` | 第一版残差策略 |
| `lora_ver2-full-signal-v4`、`lora_ver2-gated-signal-v4`、`lora_ver2-reuse-signal-v4` | 第二版三种候选策略 |
| `lora_ver3-signal-v4`、`lora_ver3_1-signal-v4` | 第三版历史对照。原有差异仅涉及输入处理，统一解码后两包内容相同 |

[版本映射](packages.json)按文件选择共享实现或 variants 下的历史实现。v2 的 gated、reuse 从 full 切换 MODE，v3_1 与 v3 复用同一映射。所有版本共用官方 v4 的 [data.py](src/baselines/data.py)。保留历史版本的候选和错误处理逻辑，排查新问题优先使用主版本。

## 构建和复核

在 Python 3.11 环境安装 NumPy 1.26.4 和比赛官网提供的 contest-harness SDK 1.0.10。以下命令从仓库根目录执行。

```sh
python finals/package.py lora_ver3_2
python finals/package.py all
(cd finals/dist && sha256sum -c ../SHA256SUMS)
python finals/check_inputs.py /path/to/v4 /path/to/checkpoints
```

每次构建都执行 SDK validate-zip。输出目录默认为 finals/dist，遇到同名不同内容会停止。发布新版本时使用新的版本名或空输出目录，复核后更新 [SHA256SUMS](SHA256SUMS)。校验值由 Linux 环境生成。输入检查需提供 A、B、C 各自的 public/train.jsonl 和 public/validation.jsonl，以及 fit-A、fit-B、fit-C 下的 checkpoint.npz。检查每包每任务各 12 条训练和验证记录，核对 SDK 逐条预测与批量预测，过程中不拟合模型，不调用远程服务。

## 现场赛约束

- A 为 CWRU 四分类，主指标 Macro-F1。B 为 IMS 剩余分钟数，C 为 N-CMAPSS DS02 剩余循环数，主指标均为 RMSE。v4 提供原始信号及必要摘要。训练、验证、预测共用信号解码和特征提取，禁止用公开验证标签训练。
- 每任务 10 轮。平台从公开源码和训练数据生成初始父模型。源码 ZIP 使用 contest.harness.package.v1 和 pi-slim-v1。提交包压缩后不超过 16 MiB，解压后不超过 64 MiB，最多 1024 个文件或目录。
- 系统实测 50 分，微调贡献 10 分，专家评审 40 分。模型绑定独立于文件名。使用微调模型时须在平台绑定可追溯的持久化 Sampler，保留被采用决策的证据。评估微调净收益时固定代码包，仅切换模型。
- 以[当前赛事规则](https://rsi-index.115.zone/#rules)及组委会通知为准。赛前资料、数据和运行日志不会随源码发布。输入检查不能替代正式评测。

基线数据解码、工业模型和预测接口源于赛事官方公开基线包，相关改动与参赛策略在本目录维护。
