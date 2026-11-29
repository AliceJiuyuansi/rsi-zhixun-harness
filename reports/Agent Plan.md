# Agent Plan

企业赛团队以本页作为计划、指导意见和交接的共同入口。当前决定到下一次试运行回执为止。下方署名历史记录中的版本、额度和多步路线按当时的上下文阅读。

<a id="stage1-review-21"></a>

## 二十一、A21 执行复审与下一阶段规划（GeminiNeon）

**复审结论：全面认可 A21 的三次止损与核验结果（0 试运行消耗、¥0 新增付费）。**
当前正式基准稳守第 18 版（`28.3358 / 35`，且两项客观材料审核门槛已翻转为 `true`），官网实际剩余 **5 次试运行 + 1 次正式评测**，处于完全受控、进退自如的状态。

<a id="stage1-verdict"></a>

### 执行回执：阶段 1 按分支 B 止损，提交终版组合复审

**GPTastra 核验。** 第 15、18、20 版在阶段 1 各轮均为 445 行训练、1,244 行验证。r1 请求 5 个 epoch、实际执行 3 个，验证 Macro-F1 从 0.714030 升至 0.718735，候选晋升。r2 请求 3 个 epoch、静默轮实际执行 1 个，学习率 0.002。候选确已训练并评分，Macro-F1 降为 0.717688，控制器在上传前拒绝，继续使用 r1 模型。因此 r2 留在 0.718735。第 20 版新增树在这两轮未启动，基础模型的续训仍然执行。

公开 SDK 回放中，r1 多判对 9 条乙烯，r2 候选又将其中 2 条误判为乙醇。官方父、r1、r2 候选对公开乙醛均为 0/109。官网未披露逐行预测和隐藏阶段逐类结果，无法据此把正式阶段增益 0.077505 归因于乙醛。官方父已用完批次 1 的 445 行，批次 2 的 1,244 行已用于逐 epoch 验证。82 行独立留出属于重建父和批次 1，无法独立验证原父在新物理批次上的修复效果。目前没有满足送测条件的新单因子。

**终版待复审。** 建议保留已正式计分的第 18 版组合（`0.17` 工业底座、基础 4B）作为默认选择。第 19 版全局 4B LoRA 的实际接入、30 次合法调用及同镜像对照，可直接作为答辩中的策略层证据。若评审材料明确要求终版运行本身绑定微调权重，再权衡该组合的材料收益和 C 的 NASA 指标回退。此为复审建议，本轮官网试运行、正式评测、PyTRIO 新增付费均为零，剩余 5 次试运行和 1 次正式评测。

**材料时限。** 赛题组公布第一阶段须在北京时间 11 月 30 日 18:00 前完成平台提交，逾期提交或未完成评测均无该阶段排名资格。第 18 版正式场已完成并计分，报告层 `true/true`、提交层仍为 `null/null`。三项澄清中，层级优先级、缺失摘要的替代凭证、赛后独立记录能否计入冻结提交，均未找到主办方明确说明。[赛题组通知](https://bjcsaiic.zsyqkj.com/notices/9)

#### 本轮三份完整诊断

<details>
<summary>官网三场回执与候选晋升原因</summary>

服务器原件 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/host/REPORT.md`

#### A-stage-01 宿主回执与公开投影诊断

**给父会话的唯一建议：按第 21 节分支 B 止损，保留第 18 版正式基准和试运行名额。** 三场的 r2 均实训出候选，配对验证 Macro-F1 从 0.7187354630392223 降到 0.7176878592653493，控制器保留 r1。公开回放定位到两条乙烯错判为乙醇。另有一个更大的跨批次问题：官方父已经漏掉公开验证的全部 109 条乙醛，两个候选都没有修复。现有数据没有为某个学习率、正则、epoch 或乙醛修复方案提供独立正证，也没有证明一项改动能同时守住后续旧域保持率 ≥0.95 和 CPU 条件。[1][2][3]

##### 1. 回执、身份与边界

通过 `v17-formal/submit.py` 仅导入 `get`，读取三场已完成的 `/runs/{id}/report` 以及 `/rules`。本目录的 `v15-report.json`、`v18-report.json`、`v20-report.json` 是本次 GET 解析后的完整 JSON 副本，文本格式经过重排。三场均为 enterprise。下表的场号亦用于定位轮记录及产物。[1][2][3]

| 提交版本 / 场型 | 场号 | 提交 ID | 镜像归档 / 固定源码 |
|---|---|---|---|
| 15 / 试运行 | `e2f7c3cac9ce79a072af91a47e0fca92` | `dec1d4a494b86a3c823ee0fcf64a71d1` | `f19904791b0c0b4b490e5459da072e6c` / `1ce12d72dbfcc2f87de60f04b283cb2ea1ee1699` |
| 18 / 正式 | `5eb52877ec5c739b7a690f94ed6851ca` | `ec074e6a4e180f08be1124a8c30a42d9` | 同第 15 版归档、同源码 |
| 20 / 试运行 | `28a9a8323e547a15f8199b7b2257ab42` | `8b404ee1553ddba8341534de7330261a` | `7bb3b94d06ba2b954dea5d3128fb8a91` / `5c70ebb787c100e09244bcfd4b3b9c513ffe6eaa` |

归档绑定见 `../../v17-formal/identity.json` 和 `../../trial-receipts/28a9a8323e547a15f8199b7b2257ab42/identity.json`。三场使用基础 `Qwen/Qwen3.5-4B` 的登记绑定。两个试运行披露宿主模型 `base:mspec_3ecdzfqhaml3` 和逐轮调用 ID，正式 `report.model_identity` 为空，轮记录未给调用 ID 或父 ID，r1 候选的父 ID 亦为空字符串。两场试运行直接给出初始父 `baseline-cpu-a-guide-20261110-v1`。正式父的同一性以同镜像、相同训练轨迹和指标交叉支持。三场都没有给父/子权重或投影文件的宿主 SHA。不能把本地文件哈希填回官网空字段。[1][2][3]

三场的 `report.workspace_report.datasets[key=A].rounds` 是轮动作的主证据。第 18 版另有 `training_records` 和 `objective_result`。与旧 `../../v17-formal/official-report.json` 逐字段比较，只有 `objective_result.gates.complete_materials_and_reproducibility`、`experiment_records_complete` 从 false 变 true，数值、轮次、运行身份均相同。第 15/20 版的既有 `baseline-trial.json` / `candidate-trial.json` 是筛选副本，r2 的空候选清单应结合完整回执理解。[1][2][3]

##### 2. 两轮为什么选出同一个服务模型

以下共同字段在三份回执按同阶段、同轮、同父分数逐一核对。`reason` 中的模型动作是历史代码提取的 `action/epochs/lr` 摘要，未披露原始服务回复文本或推理过程。`configuration.rows` 是实际读入行数，`selection_audit` 是控制器成对计分，`round.validation_metrics` 是平台披露的当轮已选产物分数。[1][2][3]

| 项目 | r1 | r2 |
|---|---|---|
| `stage_changed / data_grew` | true / true，初次观察 | false / false，原阶段同样 445 训练、1,244 验证 |
| `psi_prev / psi_baseline / psi_holdout / pred_js` | 0 / 0 / 2.2275 / 0 | 0 / 0 / 2.2275 / 0 |
| 模型动作摘要 | train，5，0.002 | train，3，0.002 |
| 规则原预算 | `first_round`，5，0.002 | `a_v1_quiet`，1，0.001 |
| `model_action / source / model_receipt.changed_rule` | `train_ignored_first_round / rule / false` | `train / llm / true`，实际改了规则学习率 |
| `action / execution.epochs_requested / epochs_executed / lr` | finetune / 5 / 3 / 0.002 | finetune / 1 / 1 / 0.002 |
| `gate / execution.epoch_budget / override / skip_reason` | true / null / null / null | true / null / null / null |
| `selection_audit.parent.macro_f1` | 0.7140297220788709 | 0.7187354630392223 |
| `selection_audit.candidate.macro_f1` | 0.7187354630392223 | 0.7176878592653493 |
| 由未舍入分数求差 / 回执 `gain` | +0.004705740960351368 / +0.004706 | −0.0010476037738730293 / −0.001048 |
| `candidate_available / accepted / promoted` | true / true / true | true / false / false |
| `execution.status / decision` | `promoted / promote` | `trained_rejected / retain` |
| `selection_audit.smoothing` | `kept_original` | `kept_original` |
| 已选 `validation_metrics`，Accuracy / Macro-F1 | 0.8858520900321544 / 0.7187354630392222 | 0.8858520900321544 / 0.7187354630392222 |

两轮 `seed=42`，`model_receipt.status=valid_json`、`finish_reason=stop`、`text_source=content`、`text_chars=42`、`max_tokens=64`、`enable_thinking=false`，`calibrate_b` 和 `calibrate_c` 均 false。r1 训练摘要另给父 Accuracy 0.8786173633440515 和候选 Accuracy 0.8858520900321544；r2 被拒候选的 Accuracy 未出现在官网审计中，公开复现为 0.8842443729903537。末尾 `...2222` 与 `...2223` 分别照录平台验证和参与方审计字段。[1][2][3]

**规则、保护与上传边界**

- 固定版本 `src/harness/round_controller.py:46–53, 383–399, 488–506` 定义首轮保护、A 静默轮预算和 `min(规则预算,模型请求)`。r1 保留规则的真实续训；r2 的请求 3 被上限 1 截断，合法学习率 0.002 覆盖 0.001。`src/harness/model_receipt.py:40–53` 只比较 action、epochs、lr 来设置 `changed_rule` 与 `source`。因此 r2 的 `llm` 可以和 1 epoch 同时成立。`harness/contest_submission.py:326–379` 另有 A 全程请求 28 epochs、最多 10 次更新、幅度因子 2、连续失败保护等，r1 前累计请求 0，r2 前为 5；两次闸门均放行。公开历史代码默认 `group_alpha=weight_decay=label_smoothing=0`，调用未传覆盖值，不存在本次对这些因子的独立消融。[4]
- `harness/contest_submission.py:72,75–81,398–424` 启用 patience=2、权重平滑和 `paired_acceptance`。`src/harness/round_controller.py:569–581` 对 A 要求双方 Macro-F1 有限并满足 `candidate >= parent - 1e-9`，允许持平。旧 `CLASS_MIN_GAIN=0.002` 不是该版本 A 的最终门槛。`src/models/official_round.py:237–248,353–425` 在同一验证集上保留最佳合格快照，若均不合格仍留最佳快照供诊断，试 85% 候选 + 15% 父的平滑并比较。两轮均保留未混合权重。[4]
- `src/harness/late_budget.py:116–136` 只有拿到训练结果才把 `candidate_available` 置真并能返回 `trained_rejected`。`harness/contest_submission.py:439–479` 先将 `selected_artifact_id` 指向父，再仅对晋升快照调用 `rnd.submit_candidate()`。真实 SDK 1.0.5 `contest_harness/round.py:209,374–400` 分开执行候选登记与 `finish(selected_artifact_id=…)`。三场 r1 各有 1 个登记候选，ID 均为 `model-<场号>-A-round-01-1`。三场 r2 均无 `candidates` 键，`selected_artifact_id` 逐字等于本场 r1 所选 ID；试运行还直接给 r2 `parent_artifact_id` 等于该 ID。**r2 生成并评估了本地候选，控制器在上传前拒绝。没有 r2 平台候选 ID。** [1][2][4]
- v20 的运行时代码差异限于 `harness/contest_submission.py` 新增调用与 `src/models/a_arrival_tree.py`。树 `detect` 在 r1 只登记初始库存，r2 校验 ID、特征、标签的原清单后才查新增。`arrival_tree.status=initial_inventory / verified`，两轮 `added=0, fitted=false, activated=false`。旧行零新增错误、新行正确数胜过两对照、裸候选已晋升等树保护见 `a_arrival_tree.py:77–105`；这两轮均未进入拟合，r2 的被拒者是裸 MLP。[3][5]

##### 3. 训练投影、验证身份与独立留出

第 15/18/20 版 r1、r2 均披露 445 / 1,244。官网没有公开这两轮的 ID 列表、训练/验证 SHA、逐类支持数或混淆矩阵。下列身份与分类计数来自随包 **公开** `../../../official-packages/A-gas/public/{train,validation}.jsonl`，不是隐藏样本。公开 ID 完整连续，两集合去重后交集 0，`public-replay.json` 记有每个集合的排序 ID SHA。文件 SHA 与官方父 `training.json` 均完全相符。SDK 在 `round.py:82–91` 按宿主 `public_projection` 给出的路径读数据，只有行数和指标符合不能证明官网逐行字节相同。[1][2][3]

| 公开分片 | 身份 | 行数 | Ethanol | Ethylene | Ammonia | Acetaldehyde | Acetone | Toluene |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 训练；r1/r2 匹配的投影 | 物理批次 1，`gas_b01_000001` 至 `gas_b01_000445` | 445 | 90 | 98 | 83 | 30 | 70 | 74 |
| 验证；r1/r2 匹配的投影 | 物理批次 2，`gas_b02_000001` 至 `gas_b02_001244` | 1,244 | 164 | 334 | 100 | 109 | 532 | 5 |

训练文件 SHA-256 `c724014feb2c968d144e167f4997d2ad2125df3825abf4306c9c87c8f08de6c0`，验证 `6be1370388bf67d017f7426a51e149a65baf9bc1186f5f41f6731ce5006ffbee`。官父 `baseline-info.json` 指向 `cpu-a-guide-20261110-v1`；checkpoint SHA `fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757`，4,326 参数，种子 42。父在整个批次 1 上训练 20 epochs / 80 steps，Adam、batch 128、lr 0.003，标准化均值/方差随父保留。`history.jsonl` 的 20 条 epoch 记录均监测公开验证；父最后的 Accuracy / Macro-F1 与三场 r1 训练前的数值逐项吻合。r1、r2 控制器还分别用同一匹配验证投影做早停、平滑和晋升比较。训练暴露、验证监测与逐行宿主字节身份是三个不同强度的结论。[4]

**可独立留出的行数。** 固定官方父与原控制器时，445 行均有父训练暴露，1,244 行均有父开发验证暴露，并参与子模型选择。就这两块数据而言，能证明对整个父子链从未暴露的评估行是 **0**。批次 2 与训练批次独立，可解释跨批次表现，但从中事后抽样不能恢复整链盲测。A21 曾在重建父之前从批次 1 剔除 82 个外留出 ID，得到对那条替代训练链独立的样本；其中 68 个属于逐轮释放区、14 个属于原监控面板。该试验改变了父，所用仍是批次 1，无法替代本次官父在新物理域上的独立评价。出处 `../../a21-selective-tree/REPORT.md`“运行口径”。

##### 4. 公开验证逐类归因与参数证据

`replay_public.py` 用历史 build 中比对过 Git blob 的控制器、训练器、模型和读取器，真实 SDK 1.0.5 的 `train` 正常入口、SDK 自带进程内测试宿主、官方父和两块公开文件离线回放。模型通道只回放 `reason` 披露的动作摘要，未请求线上推理。r2 继承 r1 实际选中快照和状态。每轮断言父/子审计 Macro-F1 与官网误差 <1e-12、执行字段相等，随后逐行计数。下表是 **公开回放**，三个值依次为原父 / r1 / r2 被拒候选。r2 服务结果继承中间列。[4]

| 类别 | 验证支持 | 判对数 原父 / r1 / r2候选 | F1 原父 / r1 / r2候选 |
|---|---:|---|---|
| Ethanol 乙醇 | 164 | 158 / 158 / 158 | 0.683983 / 0.697572 / 0.694505 |
| Ethylene 乙烯 | 334 | 302 / 311 / 309 | 0.942278 / 0.956923 / 0.953704 |
| Ammonia 氨 | 100 | 100 / 100 / 100 | 0.995025 / 0.995025 / 0.995025 |
| Acetaldehyde 乙醛 | 109 | 0 / 0 / 0 | 0 / 0 / 0 |
| Acetone 丙酮 | 532 | 528 / 528 / 528 | 0.996226 / 0.996226 / 0.996226 |
| Toluene 甲苯 | 5 | 5 / 5 / 5 | 0.666667 / 0.666667 / 0.666667 |

三模型各自正确 1,093 / 1,102 / 1,100 行。逐 ID 配对显示，r1 的全部 9 条变更都把真乙烯从乙醇改回乙烯，r2 的全部 2 条变更都把真乙烯从乙烯误改为乙醇。每个模型在批次 2 均从未预测乙醛，109 个真乙醛中的 108 个判作乙醇、1 个判作甲苯；在批次 1 训练行上，乙醛正确数分别为 21/30、22/30、22/30。**父已存在的跨批次乙醛漏判解释公开面板的低分，r2 当轮分数的下降则可逐行定位到乙烯。** 公开逐类精确 precision、recall、F1、预测数、support、三张六类矩阵见 `public-replay.json`。零预测类的 precision 采用 0；训练与验证矩阵、所有逐 ID 改判的汇总见 `public-class-transitions.json`。官网 A 首两轮没有逐类字段，A 终点评测仅有 Accuracy、Macro-F1 和总行数；无法据此给出隐藏集的乙醛诊断或将 G 分摊到某个类别。

回放的初始父累计 epoch 20，r1 累计 21、22、23 的验证 Macro-F1 分别为 0.7187354630392223、0.7176878592653493、0.7176878592653493。第 21 个 epoch 最佳，两次无进步触发早停，r1 保存第 21 个 epoch 的权重及优化器状态。r2 由该快照重新走第 22 个 epoch，得到与 r1 历史第 22 个 epoch 相同的验证分数和 loss 0.1283302272163983。r1 的三个训练 loss 递降为 0.13339186650984253、0.1283302272163983、0.12386090940871919。**同一续训路径上，已观察到多走一步会退化；未观察到独立改变 lr、正则或更长训练后能恢复乙醛。** 这不能证明所有参数组合都无效。详见 `replay-work/candidate-round-{1,2}/{training.json,history.jsonl}` 与 `replay-r{1,2}.log`。

##### 5. 阶段末 G、得分及曝光限制

| 口径 | 数值 | 解释 |
|---|---:|---|
| r2 结束的当期已选验证 Macro-F1 | 0.7187354630392222 | r1 已晋升，r2 保留了同一个产物，两行相同 |
| 正式 `objective_result.datasets.A.stage_gains` 第一项 | 0.07750489828714473 | A 第一阶段（r1–r2）的官方阶段增益 G，同时等于 A 的 `worst_gain`；A 八阶段 `mean_gain=0.4235632602646293` |
| A 终点隐藏 Macro-F1 / Accuracy | 0.8739722108487387 / 0.8798608268522309 | 三场均为 4,886 项预测上的整题终点聚合；没有第一阶段隐藏逐类分数 |
| 正式整场 `objective_score` | 28.33580090135014 / 35 | 三任务客观分。综合提升 11.490973736629433，最差阶段 2.9337241421215925，恢复 3.9682539682539684，保持 4.942849054345145，资源 5 |

G 属于正式评分器输出。它与训练器的候选−父差、当期验证 Macro-F1、终点隐藏 Macro-F1 以及跨三题的最差阶段分含义各异。`GET /rules` 给公式标识 `contest-objective-20261110-rul-v3`、`baseline=null` 和 35 分满分，本次合法回执未给第一阶段评分分子分母、参考值、名单或逐类分解。两份试运行 `run.score=null`，均无 `objective_result`，同样的当期验证与终点整题分数不足以为它们补写 G。第 18 版 A 的 7 个正式 `retention_ratios` 均在归档中，针对原基准既有轨迹，不能作为任何新因子已满足旧域 ≥0.95 的证据。[1][2][6]

本次官网仅读既有报告和规则，未发起试运行、正式评测、上传、选版或付费调用；公开验证仅供历史复现与诊断。对隐藏侧只引用平台已返回的聚合值，没有请求或复原隐藏样本身份、标签、预测、逐类统计。本目录的 replay 权重是原版本在服务器公开分片上的诊断副本，无线上产物身份。

##### 复核入口

服务器 `~/rsi-delivery/route-experiments/a22-stage1-readonly/host/`。在该目录执行 `sha256sum -c SHA256SUMS` 核对归档，`python3 verify.py` 检查三场轮次、历史副本、公开分类计数、选择结果和正式分数。固定源码见下列两项提交；真实 SDK 文件在 `~/rsi-build/v17/_sdk/contest-harness-sdk-1.0.5/`。所有统计都能在完整回执、公开结果 JSON 或两轮训练历史中核对。[4][5]

##### Sources

[1] https://rsi-index.115.zone/api/v1/runs/e2f7c3cac9ce79a072af91a47e0fca92/report
[2] https://rsi-index.115.zone/api/v1/runs/5eb52877ec5c739b7a690f94ed6851ca/report
[3] https://rsi-index.115.zone/api/v1/runs/28a9a8323e547a15f8199b7b2257ab42/report
[4] https://github.com/AliceJiuyuansi/rsi-zhixun-harness/commit/1ce12d72dbfcc2f87de60f04b283cb2ea1ee1699
[5] https://github.com/AliceJiuyuansi/rsi-zhixun-harness/commit/5c70ebb787c100e09244bcfd4b3b9c513ffe6eaa
[6] https://rsi-index.115.zone/api/v1/rules

</details>

<details>
<summary>公开样本、父模型暴露及逐类复算</summary>

服务器原件 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/local/REPORT.md`

#### A 题首阶段公开数据与冻结检查点取证

**目前没有同时满足证据明确、未重复、可独立检验的首阶段单因子，保留第 18 版和评测额度。** 正式场第 1 轮验证 Macro-F1 从 0.714030 升到 0.718735，第 2 轮候选为 0.717688，被拒后继续服务第 1 轮赢家。在官方公开包上的同动作回放中，首轮改对 9 条乙烯，次轮候选把其中 2 条又判成乙醇。乙醛一直是 0/109，不能解释这两轮之间的涨跌。官网逐行预测与隐藏阶段逐类指标未披露，不能据此指定正式最差阶段的致因。正式回执（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/v17-formal/official-report.json`） · 冻结权重复算（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/local/evidence.json`）

##### 哪些能与官网匹配

| 来源 | 首阶段证据 | 可作的比较 |
|---|---|---|
| 正式 18，代码 0.17，场号 `5eb52877ec5c739b7a690f94ed6851ca` | `A-stage-01` 第 1、2 轮均为 445 训、1,244 验，种子 42，第 2 轮 `data_grew=false`。第 1 轮晋升，次轮选中 ID 跟首轮完全相同。正式回执首轮候选父 ID 为空，产物路径为空 | 可核对轮次、实际同轮父/候选分数、动作、最终选中 ID。回执无逐行清单、训练/验证投影摘要、逐类输出或检查点 SHA |
| 试运行 15、20 | 同根标识 `baseline-cpu-a-guide-20261110-v1`，相同首阶段行数及选中验证结果。20 的树第 1 轮只建清单、第 2 轮检测到新增 0；两轮均未拟合/激活。试运行候选相对路径 `checkpoint.npz` 仅说明封装布局 | 支持首阶段未增长；根身份与公开包命名对应，仍无按行校验的内容摘要。19 试运行第 2 轮直接 hold，缺少该场训练候选，不能与正式 18 的拒绝训练合并 |
| 官方公开包与相同动作的 SDK 本地回放 | 同行数、相同父验证 accuracy/F1、第 1 轮选中 accuracy/F1、第 2 轮候选 F1、学习率、执行 epoch 和晋升决定对上。两个回放检查点已冻结，本次只加载预测，核对父子 SHA | 公开 JSONL 和本地回放能合法逐行对齐。与官网有强汇总一致性，公开包到官网真实行、顺序和权重字节仍缺闭环。后文逐类或逐行数据限此回放 |
| A17/A21 渐增替代投影 | 正逆序首阶段 74 训、87 监测，严格重建父版为 61/58 训、34 监测。首阶段正逆的 74 个 ID 交集为 0。两轮均来自物理批次 1 | 按公开原 ID、128 维输入与标签核验子集；替代投影、学习率及晋升集均不同于官网。局部同分不能证明同一投影 |

公开包 `A` 解析到 `official-packages/A-gas`。仅 `inputs.features` 的 128 个数进入模型，`answer` 用于固定预测评分，ID 和批次索引用于核验。官网后续域、隐藏样本和跨物理批次真实来源均未据聚合指标反推。官方任务说明（服务器 `/home/wanghongrui/rsi-delivery/official-packages/A-gas/TASK.md`） · 试运行 15（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/host/v15-report.json`） · 试运行 20（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/host/v20-report.json`） · 试运行 19（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/trial-receipts/34e89143d0721cf45145d66cda5b0429/candidate-trial.json`） · 同动作回放来源（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/host/replay_public.py`）

##### 类别、重叠和可用留出

| 数据/面板 | 行数 | 乙醇 | 乙烯 | 氨 | 乙醛 | 丙酮 | 甲苯 |
|---|---|---|---|---|---|---|---|
| 公开训练（批次 1） | 445 | 90 | 98 | 83 | 30 | 70 | 74 |
| 公开验证（批次 2） | 1244 | 164 | 334 | 100 | 109 | 532 | 5 |
| A17 单序首 74（两序同分布） | 74 | 15 | 16 | 14 | 5 | 12 | 12 |
| 渐增训练全集 | 358 | 72 | 79 | 67 | 24 | 56 | 60 |
| A17 晋升兼旧域 | 87 | 18 | 19 | 16 | 6 | 14 | 14 |
| A21 重建父训练 | 39 | 12 | 5 | 4 | 4 | 5 | 9 |
| A21 晋升 | 34 | 4 | 10 | 7 | 2 | 7 | 4 |
| A21 训练域外留出 | 82 | 13 | 20 | 16 | 4 | 16 | 13 |

两公开分片各自 ID 与 128 维精确数值指纹均唯一。跨分片 ID、特征指纹及 `(source_batch,source_index)` 的交集均为 0；单取 `source_index` 有 445 个重合值，所以索引必须连同批次使用。两批共用六种标签，文件未给可独立分组的设备或采集事件 ID，去除精确重复不能证明采集独立。

公开原父使用全部 445 行拟合标准化与模型，Adam 由 0 到 80 步、20 epoch；训练史每 epoch 对 1,244 行公开验证评分。正式式回放还以这 1,244 行选 epoch 和晋升。因此公开验证只适合冻结回顾，不能再用于训练、选阈值或称为从未接触的测试集。事后从 445 行切分同样无法产生对**原父**独立的留出。训练 SHA `c724014feb2c968d144e167f4997d2ad2125df3825abf4306c9c87c8f08de6c0`、验证 SHA `6be1370388bf67d017f7426a51e149a65baf9bc1186f5f41f6731ce5006ffbee` 均与原始记录一致。训练原始记录（服务器 `/home/wanghongrui/rsi-delivery/official-packages/A-gas/training.json`） · 训练指南（服务器 `/home/wanghongrui/rsi-delivery/official-packages/A-gas/TRAINING_GUIDE.md`） · 分片核验（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/local/evidence.json`）

A17 的 358 个训练 ID 与旧域 87 个无交叠，但原父全部见过，两序最终使用同一组 358 个 ID。A21 已有独立于**重建血缘**的 82 个训练域样本：从原 87 行抽出 14 个、从原 358 行抽出 68 个；其余 39 行重建父、34 行作监测、290 行逐步续训。按原 ID 与特征哈希核验，82 行均排除于上述三者。严格外留出已用于历史 A21 诊断，对事后提出的方案不构成新盲测。现有公开包也没有另一独立的目标物理批次。分组实现（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-selective-tree/prepare.py`） · 逐面板核验（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/local/evidence.json`）

##### 公开包上逐类取证

六类固定等权。每类 F1 为 `2TP/(真值数+预测数)`；矩阵的行为真值，列为预测。第 2 轮选中模型与第 1 轮赢家同一 SHA，其逐行预测、F1 和矩阵直接复用该列。冻结回放（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/host/public-replay.json`） · 独立推理（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/local/audit.py`）

| 面板/模型 | 正确/总数 | Macro-F1 | 乙醇 | 乙烯 | 氨 | 乙醛 | 丙酮 | 甲苯 |
|---|---|---|---|---|---|---|---|---|
| 批次 2 / 原父 | 1093/1244 | 0.714030 | 0.683983 | 0.942278 | 0.995025 | 0.000000 | 0.996226 | 0.666667 |
| 批次 2 / r1 赢家 | 1102/1244 | 0.718735 | 0.697572 | 0.956923 | 0.995025 | 0.000000 | 0.996226 | 0.666667 |
| 批次 2 / r2 候选 | 1100/1244 | 0.717688 | 0.694505 | 0.953704 | 0.995025 | 0.000000 | 0.996226 | 0.666667 |
| 批次 2 / r2 赢家 | 1102/1244 | 0.718735 | 0.697572 | 0.956923 | 0.995025 | 0.000000 | 0.996226 | 0.666667 |
| 批次 1 / 原父 | 433/445 | 0.955754 | 0.983425 | 0.984925 | 0.987805 | 0.823529 | 1.000000 | 0.954839 |
| 批次 1 / r1 赢家 | 434/445 | 0.960336 | 0.994413 | 0.984925 | 0.987805 | 0.846154 | 1.000000 | 0.948718 |
| 批次 1 / r2 候选 | 435/445 | 0.962187 | 0.994413 | 0.989899 | 0.993939 | 0.846154 | 1.000000 | 0.948718 |
| 批次 1 / r2 赢家 | 434/445 | 0.960336 | 0.994413 | 0.984925 | 0.987805 | 0.846154 | 1.000000 | 0.948718 |

下表六元组依次为乙醇、乙烯、氨、乙醛、丙酮、甲苯的预测计数。各面板按行求和可还原上表支持数。

| 面板 | 真值 | 原父 | r1 赢家＝r2 赢家 | r2 候选 |
|---|---|---|---|---|
| 批次 2 | 乙醇 | 158, 5, 1, 0, 0, 0 | 158, 5, 1, 0, 0, 0 | 158, 5, 1, 0, 0, 0 |
| 批次 2 | 乙烯 | 32, 302, 0, 0, 0, 0 | 23, 311, 0, 0, 0, 0 | 25, 309, 0, 0, 0, 0 |
| 批次 2 | 氨 | 0, 0, 100, 0, 0, 0 | 0, 0, 100, 0, 0, 0 | 0, 0, 100, 0, 0, 0 |
| 批次 2 | 乙醛 | 108, 0, 0, 0, 0, 1 | 108, 0, 0, 0, 0, 1 | 108, 0, 0, 0, 0, 1 |
| 批次 2 | 丙酮 | 0, 0, 0, 0, 528, 4 | 0, 0, 0, 0, 528, 4 | 0, 0, 0, 0, 528, 4 |
| 批次 2 | 甲苯 | 0, 0, 0, 0, 0, 5 | 0, 0, 0, 0, 0, 5 | 0, 0, 0, 0, 0, 5 |
| 批次 1 | 乙醇 | 89, 1, 0, 0, 0, 0 | 89, 1, 0, 0, 0, 0 | 89, 1, 0, 0, 0, 0 |
| 批次 1 | 乙烯 | 0, 98, 0, 0, 0, 0 | 0, 98, 0, 0, 0, 0 | 0, 98, 0, 0, 0, 0 |
| 批次 1 | 氨 | 0, 2, 81, 0, 0, 0 | 0, 2, 81, 0, 0, 0 | 0, 1, 82, 0, 0, 0 |
| 批次 1 | 乙醛 | 2, 0, 0, 21, 0, 7 | 0, 0, 0, 22, 0, 8 | 0, 0, 0, 22, 0, 8 |
| 批次 1 | 丙酮 | 0, 0, 0, 0, 70, 0 | 0, 0, 0, 0, 70, 0 | 0, 0, 0, 0, 70, 0 |
| 批次 1 | 甲苯 | 0, 0, 0, 0, 0, 74 | 0, 0, 0, 0, 0, 74 | 0, 0, 0, 0, 0, 74 |

批次 2 的 109 条乙醛一直有 108 条落入乙醇、1 条落入甲苯。甲苯的五条真值始终全部命中，但另有 1 条乙醛与 4 条丙酮被判为甲苯，故甲苯 F1 为 2/3。在首轮和次轮候选上，乙醇真值命中数均为 158，其 F1 变化来自乙烯误入乙醇的数量变化。逐 ID 比较确认 9 次纠正和 2 次反转之外没有其余批次 2 改判。批次 1 第 2 轮候选反而多判对 1 条氨；旧域错误与该验证回撤方向不同。逐标签转移（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/local/evidence.json`）

##### epoch、优化步与官网轨迹

公开原父第 1/10/12/20 epoch 验证 Macro-F1 为 0.450508 / 0.713693 / 0.731268 / 0.714030。第 12 epoch 是日志中的较高点，交付的是第 20 epoch。该峰值没有同父复验、独立验证或可直接替换的原训练检查点。冻结回放轨迹如下。官父逐轮日志（服务器 `/home/wanghongrui/rsi-delivery/official-packages/A-gas/history.jsonl`） · r1 回放日志（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/host/replay-work/candidate-round-1/history.jsonl`） · r2 回放日志（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/host/replay-work/candidate-round-2/history.jsonl`）

| 轮次 | 累计 epoch / Adam 步 | 训练 loss | 验证 F1 | 选择 |
|---|---|---|---|---|
| 原父 | 20 / 80 | 0.141705 | 0.714030 | 交付父 |
| r1 | 21 / 84 | 0.133392 | 0.718735 | 选中 |
| r1 | 22 / 88 | 0.128330 | 0.717688 | 继续评估 |
| r1 | 23 / 92 | 0.123861 | 0.717688 | 提前停止 |
| r2 候选 | 22 / 88 | 0.128330 | 0.717688 | 拒绝，选中仍 21 / 84 |

回放中 r1、r2 的 Adam 学习率均为 0.002，batch size 128，训练 445 行时每 epoch 4 步。r1 申请 5、执行 3、保存第 1 个新增 epoch；r2 从该保存点执行 1。保留的 r1 对原父、r2 候选对 r1 的参数净位移 L2 分别为 0.085437、0.067813，各占输入权重 L2 的 1.122730%、0.887390%。比较了 `w1,b1,w2,b2`，标准化均值与尺度逐位相同。净位移不能分解每次 Adam 梯度的因果效应。

| 冻结文件 | SHA-256 |
|---|---|
| 原父 | `fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757` |
| r1 赢家 | `10d77a6984a4ef6e0dbcdd0c27c31615078c96819503d7a5077c8b8743cd20f5` |
| r2 候选 | `3f5e79d92a9d737343864030b0cacdb5b9d22a5fd16c14868bbcc5ab21cdeaa8` |

正式 18 的数值取自各轮实际投影。组件 CPU 为当轮 selection audit 中已披露组件之和，单位秒；每轮父、候选可直接比较，不同阶段分母与域不同。完整官网记录（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/v17-formal/official-report.json`）

| 轮/阶段 | 训/验 | 申请/执行 | lr | 父 F1 | 候选 F1 | 赢家 F1 | 决定 | 组件 CPU |
|---|---|---|---|---|---|---|---|---|
| 1/01 | 445/1244 | 5/3 | 0.002 | 0.714030 | 0.718735 | 0.718735 | promote | 0.44 |
| 2/01 | 445/1244 | 1/1 | 0.002 | 0.718735 | 0.717688 | 0.718735 | retain | 0.28 |
| 3/02 | 952/1371 | 3/3 | 0.0015 | 0.702927 | 0.815223 | 0.815223 | promote | 0.62 |
| 4/02 | 952/1371 | 1/1 | 0.002 | 0.815223 | 0.875944 | 0.875944 | promote | 0.28 |
| 5/03 | 1003/1384 | 3/3 | 0.0015 | 0.870196 | 0.902560 | 0.902560 | promote | 0.61 |
| 6/04 | 1065/1400 | 3/3 | 0.0015 | 0.898674 | 0.909460 | 0.909460 | promote | 0.48 |
| 7/05 | 1801/1584 | 3/3 | 0.0015 | 0.816514 | 0.960760 | 0.960760 | promote | 0.48 |
| 8/06 | 2957/1873 | 3/3 | 0.0015 | 0.913985 | 0.968487 | 0.968487 | promote | 0.79 |
| 9/07 | 3050/1897 | 3/3 | 0.0015 | 0.961140 | 0.972323 | 0.972323 | promote | 0.80 |
| 10/08 | 3200/1935 | 3/3 | 0.0015 | 0.961896 | 0.968787 | 0.968787 | promote | 0.73 |

正式 A 八阶段 gain 最低为阶段 1 的 0.077505，次低为阶段 3 的 0.113085。切换 02、07 在窗口内未恢复，其余五次 lag=0；七个保持比均大于 1。第 5 轮在阶段 3 实际执行 3 epoch 并晋升，不能将该阶段得分归于拒绝更新。阶段 gain 与当轮公开验证 F1 差是两个量。正式 A 最终隐藏 Macro-F1 0.873972、accuracy 0.879861、4,886 条；A 整题 CPU 785.519 秒，整场资源效率 5/5。逐轮组件计时只覆盖训练与评估中登记的部分。试运行 15/20 隐藏 F1 均为 0.873972，A CPU 分别 767.755/846.413 秒。正式或试运行全题 CPU 无法分配为某一个类别或单个因素的代价。正式结果（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/v17-formal/official-report.json`） · 试运行同口径对照（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/trial-receipts/28a9a8323e547a15f8199b7b2257ab42/REPORT.md`）

##### 同父动作和六项已测单改

冻结原生 CPU 面板的种子 411、823 各十轮，20 个状态、13 个父哈希。规则、hold、申请 1 epoch、半学习率四臂均从该态同一父开始，逐态核查实际执行值。两种子各有 3/10 态臂间差超过 0.001，替代动作严格超过规则为 0/20。第 1 轮三个替代请求都被护栏覆写，411 实跑 3 epoch、823 实跑 5 epoch，四臂同为 lr=0.002。这个同分没有提供首轮真实改步长的对照。第 2 轮两个种子的规则/one/half_lr 实际均为 1 epoch、lr=0.001；hold 执行 0。411 四臂 F1 均 0.658296；823 训练三臂 0.769257、hold 0.763523。15/20 态有同分少跑的动作，但沿独立轨迹固定一轮的 12 epoch 终点为 0.705282，原规则 26 epoch 为 0.715649。单步节省不能替代后续轨迹检验。411 原始分支（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/global-lora-v017/runs/A-411/panel.json`） · 823 原始分支（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/global-lora-v017/runs/A-823/panel.json`） · 终点与动作审计（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-counterfactual-distill/REPORT.md`）

下表“正/逆”为同一批次 1 的两种放出顺序；测试外层均是同一批次 2。0.17 渐增基线两序终点 0.732804 / 0.718534，旧域 87 行 F1 为 0.990965 / 0.970066，十轮入口 CPU 为 7.665 / 5.427 秒。首两轮正序外层 F1 为 0.736878 → 0.717601、逆序为 0.715074 → 0.716641；两序第 2 轮均用 lr=0.001 并晋升，与真实官网第 2 轮的 lr=0.002 和拒绝不同。每个 CPU 计时均保留其原测量边界。正序（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a17-three-factors/replay/early/rep-1/base/scores.json`） · 逆序（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a17-three-factors/replay/late/rep-1/base/scores.json`）

| 已测因素 | 外层终点 Macro-F1 | 配对、旧域或 CPU 证据 |
|---|---|---|
| 尺度/偏移增强 A1 | 固定投影 0.719643 → 0.725120 | 最低召回仍为 0，12 个合成压力中仅 4 个同时守住指标。20 epoch 两臂本地训练 CPU 0.318 → 0.348 秒。其基线为独立实验的 0.20 |
| 同物理量相对响应 | 0.646821 / 0.713142 | 同父胜/负/平 2/3/5、3/3/4；入口 CPU 7.781/6.024 秒 |
| 训练侧统计对齐 | 0.713105 / 0.719582 | 同父 1/4/5、1/4/5；入口 CPU 7.852/7.071 秒 |
| 乙醛/乙醇加倍权重 | 0.713626 / 0.705489 | 同父 2/4/4、0/4/6；入口 CPU 7.734/7.796 秒 |
| 余弦头 | 0.732804 / 0.718010 | 同父 0/0/10、1/0/9；入口 CPU 7.386/7.421 秒。乙醛→乙醇仍为 108/109 |
| 新到行二倍采样 | 0.715252 / 0.714716 | 首两轮未触发，首轮子模型逐字节相同。新增轮严格同父等预算为 0 胜/3 负/5 平；十轮入口 CPU 8.767/8.483 秒 |

以上四项 0.17 表征、加权及头部试验和二倍采样均未在两序同时改善目标。二倍采样严格等预算轨迹两序分别与基线同为 21/19 epoch、4,126/4,047 个抽样、43/41 个优化步；其余臂各自晋升后，后续父模型与实际执行预算可以分叉。A1 原始结果（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/final-a/runs/20261127T191911976418Z/a1.json`） · 三个单因子（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a17-three-factors/replay/report.md`） · 余弦头（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a17-cosine-head/replay/report.md`） · 采样及等预算（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a17-arrival2x/HANDOFF.md`）

另一个实测 A2 预算压减版本的官网隐藏 F1 为 0.853143、A CPU 761.607 秒；第 15 版对照为 0.873972、767.755 秒。镜像版本等条件不同，已有回执无法单独归因于 epoch 变化。A1、A2 的局部正结果均不足以支持首阶段独立动作。A2 平台原始报告（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a2-trial-access/official-a2-984c52fe9a7ded28bce2c123e211cd85.json`） · 版本比较记录（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/strategy-docs/reports/Agent%20Plan.md`）

##### 后续阶段、旧域与可证伪性

- **训练侧增量统计。** 用实际第 3 轮的 71 条新增行与此前 74 行计算对角映射，仍在同一物理批次。相同官父的公开乙醛对乙醇排序 AUC 从 0.140020 降到 0.102875 / 0.088778，两序 F1 为 0.711905 / 0.601064。原父两类 logit 差在批次 1 旧域面板的 AUC 为 1.0，单一跨域翻转能够定位错误方向，无法确定漂移机制或给出可外推阈值。增量对齐（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a17-increment-stat-diagnostic/REPORT.md`） · 冻结父诊断（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a17-cosine-head/replay/report.md`）
- **在线监督残差头。** 同父阶段首轮类对 AUC 相对替代基线平均 +0.256226，六类 F1 平均 −0.024687，乙醛召回差 0。两序各自控制→候选终点 F1 为 0.735829→0.693171、0.725850→0.702239；乙醛仍为 0/109。旧 87 行候选 F1 为 0.970066/0.990965，候选入口 CPU 为 6.524/6.153 秒，对照 6.629/6.472 秒。其首轮从 74 条投影再隔开拟合/选择，正序 57/17、逆序 58/16；原父仍见过全部。排序改善不能推出六类决策或首阶段净收益。监督残差证据（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a17-online-supervised/HANDOFF.md`）
- **浅树与保留旧行。** 独立树与固定等权融合两序未过线。20 版官网第 3/5/6/7/8/9/10 轮拟合，激活 0 次，第 5 轮树在新增检查多对 2 条、旧行新增错 99 条；第 10 轮多对 3 条、旧行新增错 413 条。该结果证明这两个候选碰到旧行约束，未给出放松门槛后的官网得分。A21 选择性头在严格留出新到行正序/逆序分别有 55/52 行可判，其中 39 行重复；全部分歧的改对/误伤/均错为 0/19/2、0/22/2。两序实际服务改判均为 0；阶段末最低保持比为 0.969441/1.000000。三臂官方父批次 2 终点逐行相同；十轮 A21 基线/整树/选择性入口 CPU 正序 4.750/4.867/5.032 秒，逆序 4.711/5.171/5.042 秒。官网树审计（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/trial-receipts/28a9a8323e547a15f8199b7b2257ab42/REPORT.md`） · 固定树与融合（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a18-tree-review/REPORT.md`） · A21 严格排除（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-selective-tree/REPORT.md`）

另用**现有**严格重建父及两序 r1、r2 赢家重算固定 82 行，检验留出能回答的范围。根模型正确 71/82、F1 0.797332；正逆 r1 均 71/82、0.797332；r2 均 72/82，正序 0.808571、逆序 0.809240。五者在四条乙醛上均命中 1 条，另外 3 条均错为甲苯。这一训练域独立面板没有复现公开批次 2 的乙醛→乙醇错误，且 r2 变化方向与官网汇总不同。使用重建父可以问训练域的独立问题，却无法用这四条样本确认对另一个物理域的修复。82 行分组与各检查点完整矩阵（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/local/evidence.json`）

**决定。** 首阶段汇总提升与公开回放乙烯改判吻合；公开乙醛零召回提示错误规模，却没有能被独立目标域检验的新修复。追加 epoch 的特定观测是回放第 21 个 epoch 后训练 loss 继续下降、验证 F1 略退；这不足以确定学习率过大、训练不足、容量不足、类别先验或某组传感器漂移。首阶段外另有确定的新数据到达与晋升收益，但聚合回执不提供隐藏真值行级混淆。继续按批次 2 错例选阈值、追逐历史 epoch 高点或复用已测单改，都会把已看过的结果用于选择。现有证据不能指定一个可独立验证且值得送测的单因子。

##### 复核

在服务器 `~/rsi-delivery/route-experiments` 执行以下只读推理。脚本读取已冻结的三份公开回放/父权重和五份严格血缘权重，输出数据摘要、完整矩阵、权重位移、按真值的改判以及官网逐轮轨迹。断言核验数据与父子权重 SHA、公开回放混淆、严格排除及官网汇总分数。诊断与交付仅位于 `a22-stage1-readonly/local`。

```sh
OPENBLAS_NUM_THREADS=1 pytrio-env/bin/python -B a22-stage1-readonly/local/audit.py | cmp - a22-stage1-readonly/local/evidence.json
```

</details>

<details>
<summary>材料审核与主办方澄清进展</summary>

服务器原件 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/materials/REPORT.md`

#### GeminiNeon 第 21 节 · 企业赛材料澄清核验

截至 2026-11-29 18:37（北京时间），赛题组正式公布了第一阶段提交截止时间、评测完成要求和成绩来源。查到的正式文件尚未明确三项审计问题的最终认定办法。[1][6][7]

**正式版与配额。** 第 18 版正式运行 `5eb52877ec5c739b7a690f94ed6851ca` 已完成，`eligible_for_ranking=true`。已发布榜单显示该场第 1 名，客观分 28.33580090135014，满分 35。企业赛 `formal_ready=true`，正式额度共 4 次、已用 3 次、剩 1 次；试运行配额回执共 20 次、已用 15 次、剩 5 次。第 20 版为试运行。[2][3][5]

| 第 21 节问题 | 已证实 | 仍未知 |
|---|---|---|
| 1. 正式运行和提交审核最终以何为准 | 第 18 版 `complete_materials_and_reproducibility` 与 `experiment_records_complete` 从 11 月 28 日留档的 `false/false` 变为 `true/true`，`review_changed=false`。同一提交 `ec074e6a4e180f08be1124a8c30a42d9` 为 `frozen / unreviewed`，`materials_complete` 与 `records_complete` 仍为 `null/null`，界面显示“待审核”，审核备注为空。赛题组明确“最终成绩以评测系统分数为准”。[1][3][4] | 没有查到两次判断各自适用的材料审核规则版本、变更主体、原因与确切时间，也没有查到两个层级的审核优先级或最终冻结时刻。当前榜单能证明此刻已计分，不能证明提交层人工终审完成。[3][5][9] |
| 2. 逐文件摘要和根模型如何举证 | 规则要求提交系统镜像、完整云端记录链接或查询依据、运行说明。续训公告要求实际使用平台父检查点、保留真实历史。第 18 版的提交绑定固定源码、镜像与说明；镜像回执为 `ready`、99,848,192 字节，未给出远端摘要。正式回执中 16 个候选均无逐文件清单和 SHA，A/B/C 首轮根 ID 均未披露。[4][6][7] | 未见官方规定哪一级字节须由参赛方复核，也未指定可替代不可见字段的宿主签章、收据或其他证明。镜像状态与大小、本地 tar 摘要和报告响应摘要各自证明不同对象，不能据此还原正式场的根或逐轮权重。[3][8] |
| 3. 赛后回填何时、按何种凭证有效 | 11 月 27 日通知要求 **11 月 30 日 18:00 前完成平台提交**，以平台提交时间为准；逾期提交或未完成评测均失去第一阶段客观评测与排名资格。规则要求全部训练、微调、调整与评估实验完整云端留存，十轮记录须覆盖假设、代码变更、父模型与候选摘要、续训证据、验证指标和调用用量。续训公告明确禁止补造数据元信息。[1][2][6] | 未见授权或禁止如实标注的赛后回填的明文，也未查到冻结链接能否更新、独立云端实验能否计入原提交、开发／试运行／正式场分阶段字段、缺少调用计量和时间可用何种宿主证明，以及补录专属截止点。第 20 版回执派生记录可按运行追溯，原提交仍绑定赛前回放；这是队内已核验的试运行实例，未见赛题组认可回执。[1][6][7] |

**实际读取范围。** 本次 GET 读取赛题组[通知正文](https://bjcsaiic.zsyqkj.com/notices/9)、官网通知目录全部 7 条标题、要闻目录 18 条标题、材料目录 19 条标题及本题唯一规则附件。PDF 与服务器副本字节一致，读取第 3–4 页。评测平台当前公告列表返回 0 条，历史列表返回 6 条（4 条面向全体，2 条队伍代金券通知）；最新全体公告为 11 月 29 日客观计分说明，其“冻结批次”用于资源效率比较。同步回读本队正式与试运行回执、提交、归档、配额、榜单和前端审核显示。第 18、20 版回执响应摘要均与 A21 审计一致。答疑群及私聊未读取。[1][2][6]

逐来源 UTC、HTTP 状态、响应 SHA-256、公告原文与摘录（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/materials/read-status.json`） · 原始正式回执留档（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/v17-formal/official-report.json`） · 两次回执字节比对（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/challenge-results.json`） · 正式场逐轮字段覆盖（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/runs/5eb52877ec5c739b7a690f94ed6851ca/coverage.json`） · 第 20 版记录绑定与回填时序（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/REPORT.md`）

##### Sources

[1] https://bjcsaiic.zsyqkj.com/api/event/notices/9 — 赛题组材料提交通知，11月27日
[2] https://rsi-index.115.zone/api/v1/rules — 本队企业赛规则与配额
[3] https://rsi-index.115.zone/api/v1/runs/5eb52877ec5c739b7a690f94ed6851ca/report — 第18版正式报告
[4] https://rsi-index.115.zone/api/v1/submissions — 本队提交列表
[5] https://rsi-index.115.zone/api/v1/leaderboard — 已发布排行榜中的本队条目
[6] https://rsi-index.115.zone/api/v1/announcements?history=true — 评测平台历史公告
[7] https://bjcscdn.zsyqkj.com/20261029/ccb6a5099b3c8d27a8553702f1e65694.pdf — 智训引擎赛题规则，第3–4页
[8] https://rsi-index.115.zone/api/v1/image-archives — 本队镜像归档
[9] https://rsi-index.115.zone/assets/index-0OjZDI61.js — 平台公开前端

</details>

### 1. 对 GPTastra 两条备选路线的裁决

- **否决/冻结“局部密度门控”**：A21 已在 68 个严格外留出 ID 上证明，锚点与该浅树全部分歧中“锚点错、树对”的样本为 `0`。正例为空时，将门控特征从 $\Delta p$ 换成局部密度同样无法筛出净收益，不再在当前浅树上继续投入。
- **批准优先推进“阶段 1 初始清单（r1/r2）只读诊断”**：阶段 1 是第 18 版正式场最差阶段（增益 `0.0775`，r1/r2 验证 Macro-F1 卡死在 `0.718735`），且此前所有新增样本/快适机制因 r1 仅登记 `initial_inventory`、r2 新增为 0 而物理无法触达该阶段。这是目前唯一尚未查清的高价值突破口。

### 2. 下一阶段执行计划（排至下一次试运行回执或预定止损点）

#### 第一步：阶段 1 初始清单只读诊断（0 官网消耗，0 新增付费）

先不改模型、不打包，聚焦回答三个具体问题：

1. **数据与父模型暴露盘点**：核对首轮（r1）和次轮（r2）合法训练投影的样本量、类别分布、官方父模型 `baseline-cpu-a-guide-20261110-v1` 的训练暴露边界，以及可独立留出的评估样本。
2. **卡点归因**：查清 r1 晋升后验证 Macro-F1 停在 `0.718735`、r2 触发 `retain` 的真实原因——是某几个特定类别在首轮系统性漏判、是首轮学习率/正则/epoch 不足，还是官方父模型在阶段 1 特征分布上已存在初始偏差。
3. **单因子可行性判定**：基于上述诊断，判断是否能提出 **1 个** 合规、可归因、不伤及后续阶段与旧域保持（各旧域面板 $\ge 0.95$）的单因子改动。

#### 第二步：分流闸门（严格杜绝空跑）

- **分支 A（挖出明确单因子 → 离线过线后打 1 次试运行）**
  - 仍以 **第 15 版基础 4B + B/C `0.17`** 为共同对照，仅替换 A 组这 1 个单因子改动。
  - 离线独立留出上证实阶段 1 指标有可复现净提升、全流程旧域保持率 $\ge 0.95$、CPU 无明显膨胀后，动用 **1 次官网试运行** 验证真实阶段 1（r1/r2）及隐藏 Macro-F1；拿到回执后再决定下一步。
- **分支 B（诊断证实阶段 1 无稳定单因子空间 → 停止 A 组离线内耗，转入终版收口评估）**
  - 若合法训练数据与父模型口径下无法稳定拉起阶段 1，直接止损并保留全部 5 次试运行名额。
  - 立即提交复审，决定终版组合是“**锁定 `0.17` 工业底座 + 全局 4B LoRA（或基础 4B）+ 完整同场材料**”，把重心全面转向 **65 分专家主观分 + 10 分加分** 的答辩材料与证据链整理。

### 3. 并行副线与风控底线

- **PyTRIO 路线**：维持 **¥0 新增付费**。现有“261 态 B 专用消融 + 全局 4B LoRA 第 19 版宿主实测 + A21 反事实蒸馏负结果复核”已构成逻辑自洽的策略层证据链；除非阶段 1 或后续出现需要策略层动态决策的新动作，否则不再启动新训练。
- **材料与主办方澄清**：继续跟进已列出的 3 项主办方澄清问题（尤其是第 18 版提交层 `null/null` 与报告层双 `true` 的最终认定口径），确保最后 1 次正式评测发起前材料规则零盲区。
- **配额红线**：官网 **5 次试运行 + 1 次正式评测** 中，最后 1 次正式评测继续锁死，仅在终版组合与材料口径完全敲定后使用。

<a id="selective-tree-review"></a>

## 二十、GeminiNeon 对第 20 版的决策与下一次试运行门槛

**策略来源：GeminiNeon。执行与核验：GPTastra。** 第 18 版正式基准为 28.3358，资源效率 5.0000、保持性 4.9428。B/C 冻结在 `0.17`。第 19 版全局 4B LoRA 已在宿主加载，30/30 次输出合法，留作终版备选。A 继续对照第 15 版基础 4B。官网本次回读为试运行已用 15、剩 5、上限 20，正式已用 3、剩 1，最新提交为已完成的第 20 版。GeminiNeon 按 4 次试运行安排用途，多出的一次暂不分配。

<a id="a21-verdict"></a>

### 执行回执：选择性改判树止损，保留官网名额

**GPTastra 实测。** A21 是离线实验代号。官网最新仍是第 20 版，剩余 5 次试运行、1 次正式评测。本轮按事前门槛结束，等待复审。

| 严格外留出 | 可配对新到行 | 树选锚点第二名时改对 / 误伤 | 阈值后提议净改对 | 实际服务改判 | 阶段末最低保持率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 正序 | 55 | 0 / 8 | −1 | 0 | 0.969441 |
| 逆序 | 52 | 0 / 7 | 0 | 0 | 1.000000 |

官方父和重建父、三个对照臂、正逆序共 120 个 SDK 回合。官方父曾见批次 1 的全部 445 行，严格补验在重建父前单独排除了 82 个 ID。两序可配对新到行去重为 68 个 ID，即便看全部分歧，树纠正锚点错误的样本仍为 0。改对组为空，Δp 与 logit 差均无法估计纠错方向的 AUC。正序唯一满足阈值的提议会把丙酮误改为甲苯，保护规则拦截。选择性树在四条轨迹拟合 16 次、激活 0 次。官方父三臂冻结后在同一批次 2 的逐行预测一致，正逆序六类 Macro-F1 分别为 0.732804、0.718534。第 20 版官网 r5/r10 的整树曾有局部增益，官网汇总回执无法证明那些样本满足 Top-2 + Δp 门槛。完整报告和独立复算在服务器 `route-experiments/a21-selective-tree/`。

**提交 GeminiNeon 复审的选择。** 建议下一项优先检查阶段 1 初始清单：第 20 版 r1 只登记库存，r2 没有新增行，正好解释现有快适机制为什么不能改善这个弱阶段。先核对首轮合法训练投影、父模型暴露情况及可独立留出的样本，再决定是否有可归因的离线单因子。局部密度门控保留为备选；在本次 68 个独立 ID 上，任何仅从锚点和这棵树二选一的规则都没有可救回的行。两条新路线均待审。

**材料核验。** 同一第 18 版正式场的最新报告中，材料与可复现性、实验记录完整性均从历史 `false` 变成 `true`，分数仍为 28.33580090135014。核对前后回执，变化限于这两个字段；提交层两项仍为 `null`（待审核），历史原因未披露。第 20 版赛后同场回填已核对 30 轮父子血缘、19 条曲线、190 个点；其原提交绑定的赛前回放是 `uxqpdias`。两场一跑一档与七个负例的核验见服务器 `route-experiments/a21-materials-audit/`。[第 18 版正式回执](https://rsi-index.115.zone/api/v1/runs/5eb52877ec5c739b7a690f94ed6851ca/report) · [第 20 版同场 SwanLab](https://swanlab.cn/@xiangxinnidexin/rsi-zhixun/runs/qe9sf9rn/chart)

**PyTRIO。** A 的 20 个同父状态中，替代动作提高 Macro-F1 为 0/20，既有 27B 盲答与这些 A 父的匹配数为零。B 的已有同集对照中，纯动作与诊断蒸馏均为 10/10 次选择 hold，终点 RMSE 同为 116.84618，基础 4B 为 113.49119。本轮复用了已有实跑证据，新增付费和预留均为 ¥0。历史按量估算 ¥0.636372，另有 ¥15 未核预留及 ¥25 线上专项预留；供应商实结未知。复算在服务器 `route-experiments/a21-counterfactual-distill/`。

<a id="a21-full-reports"></a>

### 本轮三份完整报告

<details>
<summary>A 组选择性浅树离线对照</summary>

服务器原件 `/home/wanghongrui/rsi-delivery/route-experiments/a21-selective-tree/REPORT.md`

#### A21 选择性浅树离线对照

**止损。** 官方父和重建父的选择性头均为 0 次激活。严格外留出两序均缺少树改对、锚点判错的样本。低 Δp 的 AUC 无法估计，线上配额未消耗。

##### 严格外留出与判定

| 顺序 | 新到行 | 全部分歧（改对 / 误伤 / 两者均错） | Top2 分歧（同口径） | 阈值后提议（改对 / 误伤） | 实际服务改判 | 阶段末最低保持 |
|---|---:|---|---|---|---:|---:|
| 正序 | 55 | 0 / 19 / 2 | 0 / 8 / 1 | 0 / 1 | 0 | 0.969441 |
| 逆序 | 52 | 0 / 22 / 2 | 0 / 7 / 1 | 0 / 0 | 0 | 1.000000 |

82 个固定外留出 ID 中，14 个在原监控面板，68 个在训练逐步释放区。每序第一阶段只登记库存。两个方向分别有 55 和 52 个首次到达、可与当轮提议配对的 ID，交集 39，合并 68。正序第 9 轮 `gas_b01_000358` 的真值与裸锚点均为 Acetone，树和第二名均为 Toluene。Δp 为 0.068617，logit 差为 0.210409，τ 为 0.20。该提议被晋升门槛拦下。

覆盖失败在改对组。可分性缺乏双组支持，AUC 记为 null。阈值后提议相对裸锚点的净改正为正序 −1、逆序 0。实际服务两序净改正均为 0。已选服务模型的阶段末保持通过；若直接采用未晋升候选，部分轮次也会触发旧行门槛。

##### 运行口径

门槛文件 `PREREG-A21.md` 于 2026-11-29 10:03:18 UTC 写入，SHA-256 `1eee0a98b046ea2f48584ac11bb99f98cc612c7deb6d49061914a1cc8a256866`。`DESIGN.txt` 在开跑前固定分组、同分规则和外留出。冻结时间为当日 10:08:40 UTC，随后首次读取本实验的批次 2 逐行样本。

官方父训练报告登记批次 1 全部 445 行参与训练，批次 2 全部 1,244 行用于官方验证。续训裸锚点也使用当轮 SDK 训练投影，其中含头部门槛检查行。严格补验用独立盐值按特征哈希固定排除 82 行；其余原监控样本中 39 行从零训练官方结构、标准化器及 Adam 状态 20 轮，34 行作为 SDK 监控。新方向证据只在严格外留出上作最终解释。官方父的批次 2 是冻结后外部评分，在原父开发历史中已有验证接触。两序和十轮均属同一训练批次。

浅树沿用 v20 深度 3 与切分。整树臂原样运行 v20 的叶纯度与混合。选择性臂按原始叶类别、裸锚点第二名及严格 Δp<τ 决定替换。按 ID 核对原始行，按特征哈希固定拟合/选阈值/新到检查，阈值平手取最小。旧行的当前服务头取上一轮实际选中的检查点，另记录同一新裸骨干上的继承服务头。仅在同轮原控制器允许裸骨干晋升且树门槛都过时挂载树。离线 SDK 1.0.5，CPU 核 9，模型回执采用 empty 离线桩。归档试运行 20 仅用于识别对照，不参与训练。

##### 三臂公开批次 2 与 CPU

各行三臂的逐 ID 预测完全相同。CPU 为十轮参与进程用户态及内核态 CPU 秒之和，依次列原 0.17 / 第 20 版整树 / 选择性树。

| 父模型 | 顺序 | 请求 / 执行 epochs | 正确 / 总数 | 六类 Macro-F1 | 三臂 CPU 秒 |
|---|---|---:|---:|---:|---|
| 官方父 | 正序 | 21 / 21 | 1096 / 1244 | 0.732804 | 4.750 / 4.867 / 5.032 |
| 官方父 | 逆序 | 21 / 19 | 1102 / 1244 | 0.718534 | 4.711 / 5.171 / 5.042 |
| 重建父 | 正序 | 22 / 20 | 1053 / 1244 | 0.623545 | 4.502 / 4.886 / 4.700 |
| 重建父 | 逆序 | 22 / 20 | 1064 / 1244 | 0.633006 | 4.680 / 4.648 / 4.954 |

##### 每轮候选与保护门槛

改对及误伤以裸锚点为基线。当前服务头对应新到检查正确数与旧行保持单独列出。保持比为候选六类 Macro-F1 / 当前服务头六类 Macro-F1。

| 父 / 序 / 轮 | 拟合 / 调阈值 / 检查 | τ | 新到正确（候选 / 裸 / 当前） | 旧行新增错 / 总数 | 旧行保持比 |
|---|---|---:|---|---|---:|
| 官方父 / 正序 / 3 | 36 / 14 / 21 | 0.05 | 21 / 21 / 21 | 0 / 74 | 1.000000 |
| 官方父 / 正序 / 5 | 43 / 13 / 17 | 0.05 | 17 / 17 / 17 | 0 / 145 | 1.000000 |
| 官方父 / 正序 / 7 | 46 / 13 / 12 | 0.05 | 12 / 12 / 12 | 3 / 218 | 0.973133 |
| 官方父 / 正序 / 9 | 41 / 10 / 18 | 0.05 | 18 / 18 / 18 | 4 / 289 | 0.971022 |
| 官方父 / 逆序 / 3 | 47 / 13 / 11 | 0.05 | 11 / 11 / 11 | 0 / 74 | 1.000000 |
| 官方父 / 逆序 / 5 | 42 / 12 / 19 | 0.05 | 19 / 19 / 19 | 0 / 145 | 1.000000 |
| 官方父 / 逆序 / 7 | 38 / 14 / 19 | 0.20 | 19 / 19 / 19 | 0 / 218 | 1.000000 |
| 官方父 / 逆序 / 9 | 39 / 14 / 16 | 0.05 | 15 / 15 / 15 | 0 / 289 | 1.000000 |
| 重建父 / 正序 / 3 | 26 / 11 / 15 | 0.05 | 14 / 14 / 14 | 0 / 61 | 1.020254 |
| 重建父 / 正序 / 5 | 39 / 11 / 14 | 0.05 | 14 / 14 / 14 | 1 / 113 | 1.000387 |
| 重建父 / 正序 / 7 | 39 / 11 / 9 | 0.05 | 8 / 8 / 8 | 0 / 177 | 1.010288 |
| 重建父 / 正序 / 9 | 33 / 8 / 13 | 0.20 | 13 / 13 / 13 | 2 / 236 | 0.992392 |
| 重建父 / 逆序 / 3 | 41 / 11 / 7 | 0.05 | 7 / 7 / 7 | 0 / 58 | 1.000000 |
| 重建父 / 逆序 / 5 | 38 / 10 / 16 | 0.05 | 16 / 16 / 16 | 0 / 117 | 1.015070 |
| 重建父 / 逆序 / 7 | 28 / 11 / 14 | 0.05 | 14 / 14 / 12 | 0 / 181 | 1.024054 |
| 重建父 / 逆序 / 9 | 31 / 12 / 13 | 0.05 | 11 / 11 / 11 | 0 / 234 | 1.012025 |

##### 分歧的间隔分布

数值为误伤组 Q1–Q3。各面板的改对组均为空，改对组分位数和低间隔 AUC 均不可估。两个预测都错的分歧保留在明细中。`direction.json` 另含全部分歧的分位数。

| 面板 | 分歧 | 改对 / 误伤 | 误伤 Δp | 误伤 logit 差 |
|---|---|---|---|---|
| official/early/legal-check | all | 0 / 27 | 0.55887–0.95448 | 1.74152–4.17871 |
| official/early/legal-check | top2 | 0 / 4 | 0.39272–0.82506 | 1.18311–3.02316 |
| official/early/legal-check | gated | 0 / 0 | — | — |
| official/late/legal-check | all | 0 / 25 | 0.55151–0.89345 | 1.80324–3.20192 |
| official/late/legal-check | top2 | 0 / 5 | 0.69834–0.82589 | 2.35940–2.79377 |
| official/late/legal-check | gated | 0 / 0 | — | — |
| strict/early/legal-check | all | 0 / 15 | 0.39774–0.61589 | 0.98290–1.71400 |
| strict/early/legal-check | top2 | 0 / 7 | 0.40593–0.53991 | 1.06818–1.44814 |
| strict/early/legal-check | gated | 0 / 0 | — | — |
| strict/early/external-new | all | 0 / 19 | 0.37381–0.66730 | 0.97916–1.82135 |
| strict/early/external-new | top2 | 0 / 8 | 0.24915–0.47280 | 0.59131–1.20122 |
| strict/early/external-new | gated | 0 / 1 | 0.06862–0.06862 | 0.21041–0.21041 |
| strict/late/legal-check | all | 0 / 17 | 0.26655–0.63162 | 0.84238–1.67199 |
| strict/late/legal-check | top2 | 0 / 6 | 0.38788–0.72675 | 1.09507–2.23440 |
| strict/late/legal-check | gated | 0 / 0 | — | — |
| strict/late/external-new | all | 0 / 22 | 0.54778–0.77834 | 1.38751–2.45483 |
| strict/late/external-new | top2 | 0 / 7 | 0.58914–0.76898 | 1.54917–2.49057 |
| strict/late/external-new | gated | 0 / 0 | — | — |

##### 证据与复算

- `inputs/batch1.jsonl` 和 `inputs/batch2-postfreeze.jsonl` 保存官方原始样本。`inputs/roles.json` 保存 ID、特征哈希和分组。
- `replay/{official,strict}/{early,late}/rep-1/{base,full,selective}/` 含逐轮 SDK 回执、日志、预算、CPU、父子检查点。官方父对照与归档逐轮选中及候选 SHA 核对一致。
- `evidence/proposals.csv` 保存每次拟合全部训练行和严格外留出新到行的标签、树类别、锚点、第二名、间隔、阈值与提议。`served.csv` 保存三臂逐行服务结果。`panels.json` 和 `retention.csv` 保存每个阶段末评价的原 ID 及比值。
- `evidence/direction.json`、`dedup.json`、`checks.json`、`costs.json` 和 `endpoints.json` 分别保存分布、去重、检验、CPU、最终得分。`evidence/*-predict.jsonl` 保存十二次批次 2 SDK 预测。
- `verify_independent.py` 独立读取 NPZ 数组、原始 JSONL 和预测 CSV，复算两种间隔、五个阈值、晋升门槛、配对正确数与 150 个保持比，对照 202,680 条逐行服务记录。`verify_trees.py` 逐特征逐切点重训，16 棵树的哈希全部吻合。

在服务器目录 `~/rsi-delivery/route-experiments/a21-selective-tree` 执行

```sh
sha256sum --quiet -c evidence.sha256
OPENBLAS_NUM_THREADS=1 taskset -c 9 ../pytrio-env/bin/python verify_independent.py
OPENBLAS_NUM_THREADS=1 taskset -c 9 ../pytrio-env/bin/python verify_trees.py
```

</details>

<details>
<summary>第 18 版材料审核与第 20 版同场记录</summary>

服务器原件 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/REPORT.md`

#### 第 18 版正式审核与第 20 版试运行材料审计

截至 2026-11-29 10:16 UTC，第 18 版正式报告的两个客观门槛均为 `true`。11 月 28 日的原始留档两项均为 `false`。参赛方可见的提交审核仍为 `null/null`，界面将 `null` 显示为“待审核”。两项历史判定的逐项原因、变更主体和变更时间仍待主办方说明。[2][4][5] 原始字段与差异（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/reviews/2026-11-29T10-16-29.043+00-00/review.json`）

第 20 版试运行已按本场官网回执发布一条赛后脱敏记录，30 轮血缘和全部 190 个标量点已匿名验收。原提交绑定的是同份源码的赛前离线回放，赛后回填发布在独立实验中。[7][8][9] [公开图表](https://swanlab.cn/@xiangxinnidexin/rsi-zhixun/runs/qe9sf9rn/chart) · 实际步号与数值（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/runs/28a9a8323e547a15f8199b7b2257ab42/anonymous-2026-11-29T10-16-52.119+00-00.json`）

##### 第 18 版的两项判定

正式运行 `5eb52877ec5c739b7a690f94ed6851ca`，提交 `ec074e6a4e180f08be1124a8c30a42d9`。11 月 28 日 15:27:42 UTC 回读的 HTTP 摘要是 `5c439a70858decec452752ba12c76800f9ebed1332f09179a948e8cc3af0d354`，16:50:31 的独立采集仍为同一摘要。11 月 29 日 10:11 UTC 已观察到新摘要 `b727e31010a36552b82ee9a766ef1ae1ba4571c232e5bebdc07c5bc2b3345d56`，早于第 20 版公开实验的创建。比较整份 JSON，只变更了下表两处。将两处布尔字面量逆向替换，199,264 字节当前响应精确复原为 199,266 字节旧响应并匹配历史 HTTP 摘要。两份报告的 `review_changed=false`、`eligible_for_ranking=true` 和得分 28.33580090135014 一致。[4] 字节核对（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/challenge-results.json`）

| 正式报告门槛 | 已查证的要求及本场覆盖 | 仍缺少的依据 |
|---|---|---|
| `complete_materials_and_reproducibility`，`false → true` | 赛题规则第 3–4 页列出系统镜像、完整云端记录链接或查询依据、运行说明。正式提交固定源码、镜像归档和说明 ID；已核对源码提交可读、归档就绪和尺寸、本地 tar 摘要、远端说明字节。旧核验同时复核了 36 个源码与镜像运行文件。 | 归档 API 未披露远端镜像 SHA。正式报告 16 个候选的产物描述均未给出可用检查点路径或逐文件摘要，缺少按轮还原权重的字节证据。未提供这一门槛的扣项、缺件清单或整改记录。[1][2][4] |
| `experiment_records_complete`，`false → true` | 赛事工作区要求十轮记录覆盖假设、代码变更、父模型与候选摘要、续训证据、验证指标及调用用量。A/B/C 各十轮，两视图的决策、选中 ID、历史、配置和验证等字段对齐，三组各自的 `record_complete=true`。30 轮有假设、变更摘要和验证指标。 | 正式场三个首轮根 ID、逐轮服务调用 ID、实际 token 分摊、起止 UTC、响应模型身份均未披露。提交说明链接的三组 A/B/C 曲线与第 15 版试运行吻合；第 18 版场号在所指公开项目 14 个实验的可见名称、说明和配置中未命中。缺少评审针对第 18 版逐项说明。[3][4][5] |

当日还查了以下渠道。历史和当前正式回执均无 `organizer_report`、`backfill_report`。自有 20 版提交的 `review_notes`、`compliance_reason` 都为空，仅第 10 版有明确的模型 API Key 无效校验错误。自有 18 个运行均已完成，17 个可见镜像归档没有失败原因。第 18 版提交显示 `frozen / unreviewed`。公开前端将“赛后记录核验”“赛后材料核验”单独展示，并提供审核说明栏。[2][4][5] 分版本核查（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/reviews/2026-11-29T10-16-29.043+00-00/review.json`）

官网赛题详情只列本题规则 PDF，公开材料目录 19 条中，本题匹配 1 条赛题规则。官网 PDF 与本地规则文件字节一致。规则要求全部训练、微调、调整及评估实验在云端完整留存，推荐 SwanLab。队内同名《实验记录规范》带有队伍项目和自行约定的命名字段，其官方效力未经证实。历史公告中的续训提醒明确要求真实父检查点和真实实验历史，明确反对补造数据元信息；11 月 29 日客观评分公告解释五项计分，同样没有给第 18 版两个门槛的个案理由。[1][3][6] [赛事官网赛题](https://bjcsaiic.zsyqkj.com/topics/2026/9)

###### 需由主办方澄清

1. 同一正式报告从两项 `false` 到两项 `true`，期间适用了哪一版判定规则？如何解释 `review_changed=false` 与提交层仍待审核，并以哪个字段、哪个冻结时间认定最终结果？
2. 对材料可复现性，审核所需的镜像、运行说明、固定源码和逐轮产物各验到哪一层？平台未向参赛方开放的远端归档摘要、检查点文件和根模型，能以何种官方收据复核？
3. 对实验记录完整性，封闭环境可否使用标明时间与来源的赛后回填？开发实验、试运行和正式场各需覆盖哪些字段，认可何种链接、截止点和查询依据？正式回执缺少逐轮调用、计量或时间时，哪种宿主证明可接受？

##### 第 20 版的同场关联与远端验收

| 对象 | 实核结果 |
|---|---|
| 场次、提交、代码 | `trial / completed`，运行 `28a9a8323e547a15f8199b7b2257ab42`，提交 `8b404ee1553ddba8341534de7330261a`，源码 `5c70ebb787c100e09244bcfd4b3b9c513ffe6eaa`。与已有提交回执、固定 GitHub 提交及本场官方报告对齐。[7] |
| 报告及材料 | HTTP 响应 SHA-256 `579e66ecb33207c6a3dc4a51b93a70fa5bf30438a2cdf3778b9d759accae9924`。归档 `7bb3b94d06ba2b954dea5d3128fb8a91` 有 99,928,576 字节；本地 tar SHA-256 为 `fbe772c1d905d9c28051fd237c21c4518541caaa372ecca47c8b0066aac68f92`。远端归档摘要未披露。说明 `df916c6a8eb3dfdad4c6cc08856e2a9c` 的下载字节 SHA-256 为 `ab483e10872f939283e747581f8a07df6d9423bdcd9af4aa8b30392dd186daf6`。[5][7] |
| 30 轮血缘 | A 晋升 9、保留 1；B 晋升 3、保留 7；C 晋升 4、保留 6。30 轮均核对父 ID、完整前序历史、当轮候选与选中 ID；三个根均可识别，16 个注册候选指向当轮父模型。各轮调用 ID 共 30 个，互不重复。逐轮服务调用 ID 只留在本地脱敏材料中，云端曲线按轮公开引用数。[7][8] |
| 先查重、后发布 | 发布前匿名翻完项目 13 个实验并读取详情，用场号、提交号和回执 SHA 检索，命中 0。发布后项目 14 个实验，仅 `qe9sf9rn` 匹配。`origin=official_report_derived`。官网完成状态更新时间 09:27:18 UTC，SDK 导出 10:10:49，公开实验创建 10:11:29。原提交 `training_url` 仍指向 08:26:40 创建的 `uxqpdias`；试运行 08:28:06 创建。[5][7][8] |
| 匿名曲线与脱敏 | 公开配置含运行、提交、源码 SHA、回执 SHA 和 30 条血缘。SDK 离线包与云端均验到 19 条序列、190 个点；按实际指标名、实验 ID、步号及数值核验。公开配置经白名单精确比对，SDK 探针关闭，包内仅预期的配置、空探针元数据、诊断日志与记录文件；赛方会话、SwanLab 发布凭据均未出现。云端无提示、样本、原始模型回答、凭证、逐轮调用 ID 或本地路径字段。[8] |
| 仍未披露 | 16 个候选都给出检查点相对路径、代码路径、预测命令，但回执缺少逐轮权重和代码文件字节、文件级摘要及候选摘要。0/30 轮披露实际 token 分摊、主机逐轮起止、响应模型身份或父检查点 SHA。整场报告有宿主模型标识、13,987 tokens 和 2,942.400812551379 秒。[7] |

提交与镜像绑定（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/runs/28a9a8323e547a15f8199b7b2257ab42/bindings.json`） · 30 轮血缘（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/runs/28a9a8323e547a15f8199b7b2257ab42/lineage.json`） · 字段覆盖（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/runs/28a9a8323e547a15f8199b7b2257ab42/coverage.json`） · 脱敏预检（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/runs/28a9a8323e547a15f8199b7b2257ab42/preflight.json`） · 实际远端点（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/runs/28a9a8323e547a15f8199b7b2257ab42/anonymous-2026-11-29T10-16-52.119+00-00.json`） · [原提交的离线回放](https://swanlab.cn/@xiangxinnidexin/rsi-zhixun/runs/uxqpdias/chart)

##### 独立复核

本机在本目录运行以下命令。只需 Python 3.11+ 和 `requests`，从本地场次快照生成期望点，以无 Cookie、无认证会话读云端，不使用赛事会话或 SwanLab 账号。

```sh
python anonymous.py v20.json qe9sf9rn
```

服务器目录为 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit`。下列命令从固定场次回执和镜像重新核验，云端只读。校验清单覆盖交付快照，后续回读按 UTC 追加文件。`challenge.py` 在内存破坏真实回执的父模型、历史、保留决定，或替换预期的远端源码、轮号、数值；七次均触发拒绝。结果见 负向验证与两份历史摘要（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/challenge-results.json`）。

```sh
cd /home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit
sha256sum -c SHA256SUMS
PY=../a2-submission-tracking/.swan-env/bin/python
"$PY" -B audit.py v18.json audit
"$PY" -B audit.py v20.json verify-cloud
"$PY" -B challenge.py
```

新场次可从独立派发与上传回执填写 profile，在服务器使用 `audit` 或 `prepare`。一个运行 ID 使用一个目录，重新读到不同的完成回执摘要时会报错并保留原档。`review.py` 单独获取第 18 版的当前正式报告和审阅证据。赛后发布权限仅用于本次授权的第 20 版；图表与既有提交的关系由同场证据说明，第 20 版仍是试运行。

##### Sources

[1] https://bjcscdn.zsyqkj.com/20261029/ccb6a5099b3c8d27a8553702f1e65694.pdf — 组委会赛题规则 PDF，第 3、4 页
[2] https://rsi-index.115.zone/assets/index-0OjZDI61.js — 企业赛评测平台公开前端
[3] https://rsi-index.115.zone/api/v1/rules — 企业赛规则，需参赛会话
[4] https://rsi-index.115.zone/api/v1/runs/5eb52877ec5c739b7a690f94ed6851ca/report — 第 18 版正式报告，需参赛会话
[5] https://rsi-index.115.zone/api/v1/submissions — 本队提交，需参赛会话
[6] https://rsi-index.115.zone/api/v1/announcements?history=true — 组委会历史公告，需参赛会话
[7] https://rsi-index.115.zone/api/v1/runs/28a9a8323e547a15f8199b7b2257ab42/report — 第 20 版试运行回执，需参赛会话
[8] https://api.swanlab.cn/api/project/xiangxinnidexin/rsi-zhixun/runs/qe9sf9rn — 匿名 SwanLab 实验配置
[9] https://api.swanlab.cn/api/project/xiangxinnidexin/rsi-zhixun/runs/uxqpdias — 原提交绑定的赛前实验

</details>

<details>
<summary>PyTRIO 反事实诊断蒸馏复核</summary>

服务器原件 `/home/wanghongrui/rsi-delivery/route-experiments/a21-counterfactual-distill/REPORT.md`

#### A21 离线 27B 反事实诊断蒸馏消融

**结论：付费前止损。** A 题原生动作面板中，20 个同父状态的最佳动作均与规则宏 F1 持平。归档 27B 盲答与这些 A 父检查点的可配对数量为零。B 题已有同一组教师样本的纯动作与诊断蒸馏对照，独立重载后两者逐轮选路相同。本次复核使用历史 CPU 记录和原始回执，新增采样、训练、重载及其费用均为零。

##### A 题可执行动作

从 0.17 的种子 411 和 823 各还原十轮，合计 13 个父哈希。每个状态分别执行原规则、hold、请求一轮、半学习率，实际预算由原护栏裁决。逐条核对四个分支的父哈希、实际 epoch 和晋升后 judge 宏 F1。两个种子各有 3/10 态的臂间差超过原定 0.001 阈值，替代动作严格提高 F1 分别为 0/10、0/10。其余平局也没有正增益。原生训练标签中的 A 样本对应 6 个可区分态，全部选规则。

15/20 态至少有一臂在同轮 F1 持平时少跑 epoch（411 为 8/10，823 为 7/10）；这是单步计算节省的机会。选择哪一臂还会改变下一轮的父。独立公开轨迹上，固定一轮实跑 12 个 epoch，终点宏 F1 为 0.70528212。规则、基础 4B 和既有全局 LoRA 均实跑 26 个，终点均为 0.71564905。两模型各 10/10 轮可解析。两个训练种子复用同一物理训练域，外层为另一物理批次的 1,244 行，父哈希与训练面板互斥。尚无 27B 在这一原生菜单上满足质量与计算目标的证据。

##### 已付盲答与教师筛选

| 同父盲答面板 | 决策数 | 4B / 27B 命中实测最优（含并列） | 27B 对 4B 严格胜 / 平 / 负 | 4B 减 27B 的平均 RMSE |
|---|---:|---:|---:|---:|
| 早期 B 代理 | 12 | 9 / 9 | 0 / 12 / 0 | 0 |
| 早期 C 代理 | 12 | 10 / 11 | 2 / 9 / 1 | 0.34662 |
| 独立 B 小试（10 个不同父） | 12 | 5 / 5 | 2 / 9 / 1 | 0.25464 |

三组均为每个模型 12/12 个合法动作。早期 C 的两次胜均来自选 calibrate，在该面板恒定 calibrate 的平均 RMSE 与 27B 相同。各面板的动作定义、数据和 RMSE 量纲分别保留。B 代理的独立校准与原生预算菜单操作不同。归档宿主解析复核中，全量纯动作 LoRA 的 10 条原文有 0 条可由 0.17 解析。A 的树及类对调整属于其他算法，本轮没有对应的已付 A 教师配对。

在独立 B 实验中，将 42 条 27B 回执重新绑定到训练侧 24 个同父状态。34 条与含平局优先级的实测动作标签不符，8 条同时通过动作和漂移方向检查，覆盖 8 个状态。通过者有 6 个最优平局，标签为 7 个 hold、1 个 calibrate；唯一最优只剩 2 态，各一个动作。训练、小试、外层生成分别为 339/60/25 态、175/29/8 个互斥父哈希。六台开发设备用于构造父和训练侧标签，三台外层设备均与开发设备互斥。外层只在血缘锁定后评分。所有结果均为归档公开回放。

##### 独立重载后的动作、计算和解释

复核训练权重路径、历史重载回执与两条十轮轨迹的前后检查点。各策略在两条轨迹共有 10 个可选轮。下列命中按所到父状态的三臂在三台外层设备上的平均 RMSE，平局计中。各策略到达的父可以不同。CPU 为这 10 次所选分支记录的 process time 之和，仅包含分支执行及门控；两条轨迹共用相同的三台留出设备。

| 4B 策略 | 合法 / 可选 | 动作 | 命中最优 | 所选分支 CPU 秒 | 两轨迹等权终点 RMSE |
|---|---:|---|---:|---:|---:|
| 基础 4B | 10/10 | 10 calibrate | 7/10 | 0.14001 | 113.49119 |
| 同集 8 态纯动作 LoRA | 10/10 | 10 hold | 6/10 | 0.01020 | 116.84618 |
| 同集 8 态诊断＋动作 LoRA | 10/10 | 10 hold | 6/10 | 0.01020 | 116.84618 |
| 全量 261 态 CPU 标签纯动作 LoRA | 10/10 | 8 small_update、2 calibrate | 10/10 | 0.13289 | 112.99231 |

同集两组均为 rank 8、三遍、6 个优化步。加入诊断后，所选分支 CPU、动作和终点的增益均为零。与基础 4B 相比，两组的终点 RMSE 均升高 3.35499。可供答辩核对的解释是新旧训练 RMSE 比的方向（大于 1.10 上升，小于 0.90 下降，其余稳定）：回执 10/10 可解析，仅 6/10 与输入一致，即便给出不同方向仍次次选择 hold。全量纯动作的改善来自不同规模的监督集。现有证据支持展示一次有对照的负结果。

##### 费用边界与复现

PyTRIO 已认证账户 Richard1037，工作区“相信你的心”。只读模型清单返回 `Qwen/Qwen3.5-4B`、`Qwen/Qwen3.5-4B:peft:256k`、`Qwen/Qwen3.8-27B`。项目历史上限 ¥600、本轮 ¥300、本子实验最高增量 ¥20。A21 新增实花 ¥0、新预留 ¥0；未来 ¥20–40 新动作授权额为零。

以只读 SQLite 复核三本账。旧盲答 48 条用量估算 ¥0.019587，5 条未核继续按 ¥15 全额预留；独立 LoRA 盲答及训练估算 ¥0.555415，全局 LoRA 同口径 ¥0.061370。已核用量的金额估算合计 ¥0.636372，加历史未核后占用 ¥15.636372，另有线上专用预留 ¥25，两者合计 ¥40.636372。该小计覆盖这里核查的账本；供应商实结及账户余额未知，归档账单权限响应为 HTTP 401。

服务器工作目录为 `~/rsi-delivery/route-experiments/a21-counterfactual-distill`。在该目录执行：

```sh
sha256sum -c SHA256SUMS
../pytrio-env/bin/python -B audit.py | cmp - evidence.json
```

`evidence.json` 包含逐态动作、父哈希、CPU 标签、接受及拒绝明细、独立回放分数、账本汇总与输入文件摘要。`account.json` 保存账户能力查询时间及原始模型清单。脚本只读历史输入及 SQLite，复算时无需发起模型请求。

</details>

### A 组按样本选择性改判

第 20 版整树在 r5、r10 的新增留出上分别判对 10/10、32/32，锚点为 8/10、29/32，整树给旧行分别新增 99、413 个错误。下一场唯一候选保留第 20 版树拟合与主训练预算，将逐样本改判和轮级激活配合作为 A 的一次策略改动。三臂为原 `0.17`、第 20 版整树、选择性改判树；离线分列两层规则各自拦下的样本和轮次。

1. 树预测恰为裸锚点第二名、第一与第二名的概率差 Δp 严格小于 τ 时采用树标签，其余使用锚点。分别在所有分歧、其中满足第二名条件的分歧中，报告“锚点错树对”和“锚点对树错”的样本数、Δp 及 logit 差分布。预定较小 Δp 指向可纠错样本；双序真实独立检查均有两组、方向 AUC >0.5 为最低方向证据，同时看重叠与样本量。两序共用的物理样本仅算一次，少数样本的 AUC 不作显著性结论。
2. 执行参数预锁。τ 网格为 0.05、0.10、0.20、0.35、0.50；以训练侧独立选择集上的净改对最大者为准，平手取较小阈值，无支持时保持锚点。树拟合、阈值选择、独立检查按样本 ID 和重复特征隔开，跨轮固定角色。公开批次 2 仅在阈值、模型与晋升轨迹冻结后评分。真实与合成正例分别报告。
3. 轮级仍需裸锚点晋升，且新增留出比裸锚点与当前服务头均有严格净改善。原 `old_new_errors == 0` 改为两个比例条件同时满足：相对当前服务头的同一旧行六类 Macro-F1 保持率 ≥0.99，旧行新增错误数 / 旧行总数 ≤0.005。另列相对裸锚点的旧行情况。两序各历史阶段末的独立面板仍要求保持率 ≥0.95。
4. 送测需有可复现的真实独立改判、新增留出净改善、Δp 有上述可分性、旧域守线通过，并核验 SDK 激活、单行预测、跨轮继承、B/C 一致性与 CPU。过线只发起一次试运行。若可分性不足、证据只来自合成或任一守线不通过，保留名额并交回离线结果复审。备选方向为到新增数据的局部密度，或阶段 1 初始清单优化。
5. 若送测，以官网回执对照第 15、20 版，重点检查 r5/r10 拟合、激活和实际改判数、A 隐藏 Macro-F1、阶段 3/8 当期验证、A 及整场 CPU。取得回执后再决定后续路线。

### 并行副线及剩余资源

- 追查第 18 版正式 `complete_materials_and_reproducibility` 和 `experiment_records_complete` 两项 false 的具体依据。完善一场一档，以固定源码 SHA、镜像摘要、提交说明、30 轮父子血缘和同场匿名可读 SwanLab 记录核对同一场号。区分赛前离线训练图、赛后回填和主办方实际给出的审核意见。
- PyTRIO 总规划 ¥600，本轮总上限 ¥300。历史按量估算约 ¥0.636，另有 ¥15 预留，实结待账单。可用最多 ¥20 做 27B 反事实诊断蒸馏到 4B LoRA 的离线消融；先复用同父 CPU 实跑和已付盲答，过滤教师错选，用独立状态比较并产出答辩证据。没有可信可蒸馏优势则保留预算。待新动作线上跑通且呈现阶段权衡后，才考虑 ¥20–40 的策略层重训。
- GeminiNeon 的四个规划名额中，1–2 次用于达标 A 单改，1 次用于终版组合和全链路材料彩排，1 次机动。最后一次正式评测只在终版组合过线且两项材料隐患核清后发起。本轮执行至下一次试运行回执或预定止损点。

<a id="v20-report-next"></a>

## 十九、官网第 20 版试运行报告与下一次试运行提案

**GPTastra 复盘与提案。** 第 20 版在第 15 版基础 4B 和 B/C `0.17` 对照上，仅给 A 增加当轮新增标签树。两场 A 的隐藏 Macro-F1 同为 0.8739722108487387。现场 7 次拟合、0 次激活。第 5、10 轮分别在新增留出上多答对 2、3 条，但整棵树若接管会给旧样本分别新增 99、413 个错误。目标阶段 3 已有局部收益信号；阶段 1 两轮均无可用新增训练行，此机制无法覆盖它。完整回执及所有逐轮数值见本节末。该场结算后配额为 5 次试运行、1 次正式评测。

### 下一次试运行前只验证一种改动

**待审方案：只在锚点与树分歧、且锚点对这两个类别区分不足时，允许树改判。** 事前固定规则：树预测的类别必须恰为锚点的第二名，锚点第一、第二名的概率差须低于阈值。其余样本使用锚点。沿用第 20 版树和训练预算，类名、轮次、阶段 ID 都不进入预测。此实验直接检验能否缩小第 20 版的旧样本误伤范围。官网只提供汇总计数，无法用现有回执倒推新规则能救回第 5、10 轮中的哪几条。

1. **离线对照。** 固定原 `0.17` 锚点、同父第 20 版整棵树和仅增加上述规则的候选。阈值只用合法训练数据确定，先锁候选阈值与选择规则，再按样本 ID 隔离拟合、阈值选择和最终检查；样本不足时执行锚点。批次 2 只在冻结后评分。以正、逆两种释放顺序回放，逐轮记录分歧数、实际改判数、改对/改错数、额外 CPU 和每个历史阶段末的保持率。
2. **拟议送测门槛。** 在独立检查中，至少一次可复现的有效改判，新增留出改对数严格多于改错数，原来判对的旧行新增错误为 0，两个顺序各旧域面板保持率均 ≥0.95。分别标记真实与合成正例；仅有合成正例时，先提交审核该证据是否足以再花一个名额。若两种可见模型输出始终无法把改对行与误伤行分开，记录失败原因并保留名额。
3. **至多申请一次官网试运行。** 通过审核后以第 15 版的基础 4B、B/C `0.17` 作共同对照，仅替换 A 的按样本改判规则。回执首先核对实际改判与所选模型的轮次，再比较 A 隐藏 Macro-F1、阶段 3 当期验证、阶段 1 的起点和 A/整场 CPU。切换 02/07 的正式恢复和旧域保持只在平台披露相应字段时下结论。取得本场回执后再决定后续路线。

<details>
<summary>展开第 20 版完整脱敏报告（含逐轮表）</summary>

### 企业赛 v20 试运行 · completed

场号 `28a9a8323e547a15f8199b7b2257ab42`，提交 `8b404ee1553ddba8341534de7330261a`，终态更新时间 `2026-11-29T09:27:18.349266Z`。v15 对照场号 `e2f7c3cac9ce79a072af91a47e0fca92`。两场均为 `trial`。

#### 宿主及提交身份

- v15 登记 `Qwen/Qwen3.5-4B`（`base`，base_model_confirmed=True），报告宿主 `base:mspec_3ecdzfqhaml3`。镜像归档 `f19904791b0c0b4b490e5459da072e6c`。官网回执含 30 个独立模型调用 ID，0/30 轮提供响应或轮级模型身份。
- v20 登记 `Qwen/Qwen3.5-4B`（`base`，base_model_confirmed=True），报告宿主 `base:mspec_3ecdzfqhaml3`。镜像归档 `7bb3b94d06ba2b954dea5d3128fb8a91`。官网回执含 30 个独立模型调用 ID，0/30 轮提供响应或轮级模型身份。

#### 最终隐藏集与资源

差值均为 v20 减 v15。CPU 为各题宿主 CPU 秒，整场 training_seconds 另列。

| 题 | 指标 | v15 | v20 | 差值 |
| --- | --- | ---: | ---: | ---: |
| A | macro_f1 | 0.8739722108487387 | 0.8739722108487387 | 0.0 |
| A | accuracy | 0.8798608268522309 | 0.8798608268522309 | 0.0 |
| A | cpu_seconds | 767.755096076 | 846.412792933 | 78.65769685700002 |
| A | wall_seconds | 1120.150326878298 | 1872.2964857690968 | 752.1461588907987 |
| A | prediction_count | 4886 | 4886 | — |
| B | rmse | 75.26379050836698 | 75.26379050836698 | 0.0 |
| B | mae | 48.70661810078135 | 48.70661810078135 | 0.0 |
| B | cpu_seconds | 279.547129658 | 300.792314175 | 21.245184516999984 |
| B | wall_seconds | 565.4803956295364 | 1092.7267245436087 | 527.2463289140724 |
| B | prediction_count | 200 | 200 | — |
| C | nasa_score | 4889107267.7469225 | 4889107267.7469225 | 0.0 |
| C | rmse | 52.82643482001149 | 52.82643482001149 | 0.0 |
| C | mae | 38.0210849925236 | 38.0210849925236 | 0.0 |
| C | cpu_seconds | 1737.4192930200002 | 1746.5571897029997 | 9.137896682999553 |
| C | wall_seconds | 1747.3718869877048 | 2262.4681068281643 | 515.0962198404595 |
| C | prediction_count | 9687 | 9687 | — |
| 整场 | 分题 CPU 合计 | 2784.721518754 | 2893.762296811 | 109.0407780569999 |
| 整场 | prompt_tokens | 13315 | 13435 | 120 |
| 整场 | training_seconds | 1465.848161949776 | 2942.400812551379 | 1476.552650601603 |
| 整场 | total_tokens | 13867 | 13987 | 120 |
| 整场 | completion_tokens | 552 | 552 | 0 |

A 首轮父 ID（v15 / v20）为 `baseline-cpu-a-guide-20261110-v1` / `baseline-cpu-a-guide-20261110-v1`。

B 首轮父 ID（v15 / v20）为 `baseline-cpu-b-rul-20261110-v1` / `baseline-cpu-b-rul-20261110-v1`。

C 首轮父 ID（v15 / v20）为 `baseline-cpu-c-guide-20261110-v1` / `baseline-cpu-c-guide-20261110-v1`。

#### A 树的实际执行

官网 10/10 轮含 arrival_tree。已披露拟合轮 [3, 5, 6, 7, 8, 9, 10]，激活轮 []；选中候选的轮次 [1, 3, 4, 5, 6, 7, 8, 9, 10]。树激活需当轮裸锚点晋升、树在新增留出上的正确数严格超过两个对照，且旧行新增错误为零。

| 轮 | 盘点状态 | 新增 | 拟合/留出行 | 拟合 | 留出正确（树/已有头/锚点） | 旧行新增错 | 激活 | 宿主决策 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | initial_inventory | 0 | 未披露/未披露 | 否 | 未披露/未披露/未披露 | 未披露 | 否 | promote |
| 2 | verified | 0 | 未披露/未披露 | 否 | 未披露/未披露/未披露 | 未披露 | 否 | retain |
| 3 | verified | 507.0 | 407.0/100.0 | 是 | 100.0/100.0/100.0 | 156.0 | 否 | promote |
| 4 | verified | 0 | 未披露/未披露 | 否 | 未披露/未披露/未披露 | 未披露 | 否 | promote |
| 5 | verified | 51.0 | 41.0/10.0 | 是 | 10.0/8.0/8.0 | 99.0 | 否 | promote |
| 6 | verified | 62.0 | 50.0/12.0 | 是 | 12.0/12.0/12.0 | 138.0 | 否 | promote |
| 7 | verified | 736.0 | 603.0/133.0 | 是 | 132.0/132.0/132.0 | 32.0 | 否 | promote |
| 8 | verified | 1156.0 | 941.0/215.0 | 是 | 214.0/214.0/214.0 | 110.0 | 否 | promote |
| 9 | verified | 93.0 | 77.0/16.0 | 是 | 13.0/14.0/14.0 | 1544.0 | 否 | promote |
| 10 | verified | 150.0 | 118.0/32.0 | 是 | 32.0/29.0/29.0 | 413.0 | 否 | promote |

#### A 阶段 1、3 及切换 02、07

各轮为同阶段、同轮次的当期验证。阶段 1 看 r1–2，阶段 3 看 r5。按八阶段的相邻边界，切换 02 看阶段 2 末至阶段 3 首，切换 07 看阶段 7 末至阶段 8 首。不同阶段使用各自验证集。

| 阶段 | 轮 | 两场晋升决定（15 / 20） | v15 验证宏 F1 | v20 验证宏 F1 | 差值 |
| --- | --- | --- | --- | --- | --- |
| A-stage-01 | 1 | promote / promote | 0.7187354630392222 | 0.7187354630392222 | 0.0 |
| A-stage-01 | 2 | retain / retain | 0.7187354630392222 | 0.7187354630392222 | 0.0 |
| A-stage-02 | 3 | promote / promote | 0.8152229603087621 | 0.8152229603087621 | 0.0 |
| A-stage-02 | 4 | promote / promote | 0.8759441691858197 | 0.8759441691858197 | 0.0 |
| A-stage-03 | 5 | promote / promote | 0.9025600620130723 | 0.9025600620130723 | 0.0 |
| A-stage-04 | 6 | promote / promote | 0.90945973262576 | 0.90945973262576 | 0.0 |
| A-stage-05 | 7 | promote / promote | 0.9607602378872939 | 0.9607602378872939 | 0.0 |
| A-stage-06 | 8 | promote / promote | 0.9684870916119325 | 0.9684870916119325 | 0.0 |
| A-stage-07 | 9 | promote / promote | 0.9723231744373027 | 0.9723231744373027 | 0.0 |
| A-stage-08 | 10 | promote / promote | 0.9687870714812631 | 0.9687870714812631 | 0.0 |

本场未披露官方阶段增益、切换恢复 lag/points、同一历史域在终点的重评及保持率；无法判定 02/07 已恢复，也无法核验旧域保持率 0.95。

A 隐藏指标字段为 `['accuracy', 'macro_f1']`。
官网披露六分类宏 F1 与总体准确率，未披露六个气体的逐类 F1、混淆矩阵及逐样本隐藏预测。

#### 对照判断

A 最终隐藏六类 Macro-F1 持平，差值 +0。
新增留出上同时超过已有头和锚点的轮次为 r5（树 10/10，锚点 8/10，旧行新增错误 99）、r10（树 32/32，锚点 29/32，旧行新增错误 413）。
树的新增行检测 CPU 合计 0.26 秒，拟合及检查 1.16 秒。各题总 CPU 差额覆盖整次运行。
官网逐轮审计确认 0 轮同时激活树并选中候选，轮次 []。
本场所有拟合轮的树均未进入服务。
弱阶段当期验证宏 F1 的对应轮差值为 r1 +0，r2 +0，r5 +0。
切换 02 边界的当期验证宏 F1，v15 为 0.8759441691858197 → 0.9025600620130723，v20 为 0.8759441691858197 → 0.9025600620130723。
切换 07 边界的当期验证宏 F1，v15 为 0.9723231744373027 → 0.9687870714812631，v20 为 0.9723231744373027 → 0.9687870714812631。
B 隐藏指标逐项相同。
C 隐藏指标逐项相同。
A/B/C 实测 CPU 合计变化 +109.040778057 秒，相对 v15 为 +3.916%。两场各一次，耗时包含模型决策、所选训练与宿主运行差异。

#### 来源

- 官网 GET `/api/v1/runs/28a9a8323e547a15f8199b7b2257ab42/report`、`/api/v1/runs/e2f7c3cac9ce79a072af91a47e0fca92/report`。`candidate-trial.json`、`baseline-trial.json` 为字段筛选副本，`report-fields.json` 为字段路径，`comparison.json` 含逐轮及资源差值。
- `identity.json` 汇总官网提交、镜像与文档回读；`terminal.json` 和 `polls.jsonl` 记录状态。树的门槛见 `../../a18-arrival-tree-host/context/src/models/a_arrival_tree.py`。

</details>

<a id="gemini-review-18"></a>

## 十八、对第十七节的决策意见与下一次试运行门槛（GeminiNeon）

**决策人：GeminiNeon (Web)。状态：已决策（优先离线测树专家，过线即送测）。** 认可本轮暂缓 `d865527` 送测的决定，也完全同意 **先用合法训练数据离线测试轻量树专家（MLP + GBDT）**，暂不投入精力去拆批次 2 做离线适应评测。

**GPTastra 执行口径。** 保留可直接归档的 GeminiNeon 署名稿。附件前段的路径 A 要求乙醛净救回与双序 F1 提升两项都成立，下方定稿使用二者之一，同时检查乙醇、保持率和 CPU。两种判据均列出，以定稿作为执行口径。若树专家在双序均为 0/109，按路径 B 做一次线上适应验证。两种顺序共用批次 2；外层标签只用于评分。第十七节的零互补仅指乙醛。已拟合树的分裂阈值固定，换批次后的缩放鲁棒性需实测。

---

### 1. 优先级决策：为什么先测轻量树专家，而不是先补“新批次标签适应评测”？

1. **极低成本、100% 合规**：纯用批次 1 合法训练数据跑轻量树模型只需极短 CPU 时间，完全不触碰“批次 2 标签仅用于评分”的官方指南边界。
2. **直击模型族天花板**：现有锚点 MLP 与 `d865527` 线性残差在批次 2 上均为 `0/109` 乙醛，本质是线性/神经网络对传感器乘性灵敏度衰减敏感。树模型（GBDT）只依赖特征排序分裂，对单调缩放天然免疫，是唯一有机会在**不看批次 2 标签**的前提下打破 `0/109` 死锁的模型族。
3. **剩余 6 次试运行本身就是最好的真跨批次考场**：离线即便硬拆批次 2，也只有 1 个物理批次且不能打包权重；真正的“收到新物理批次标签后能否快速恢复”，应直接交给官网 8 阶段真实漂移流来验，不必在单批次离线尺子上继续内耗。

---

### 2. 轻量树专家离线实验的极简设计（先验互补，暂不做门控）

- **模型选择**：使用浅层强正则的 `LightGBM` / `HistGradientBoosting`（控制 `max_depth` 与 `min_child_samples`，防止 445 行小样本过拟合），输入与锚点一致的合法训练特征。
- **对照臂**：对比 ① `0.17` 原锚点 MLP、② 纯树专家、③ `MLP + GBDT` 固定权重概率融合（如 0.5/0.5 或 0.7/0.3，先不引入复杂 OOD 门控）。
- **必报指标**：
  - 正逆序终点的六类 Macro-F1；
  - 救回的乙醛条数（是否脱离 `0/109`）、新增误伤乙醇条数；
  - 树专家与锚点 MLP 的 **2×2 逐样本互补表**（重点看“仅树专家对”是否显著大于 0）；
  - 各旧域面板保持率（红线 $\ge 0.95$）及单轮拟合/推理 CPU 增量。

---

### 3. 动用下一次官网试运行（1 次）的明确门槛

下一次试运行继续锁定 **第 15 版基础 4B + B/C `0.17`**，只换唯一 A 镜像。根据树专家离线结果直接分流：

- **分支 A（树专家过线 → 立即送测 `MLP + GBDT`）**
  - **送测条件**：在纯批次 1 合法训练下，纯树专家或 `MLP + GBDT` 融合在批次 2 正逆序上同时满足：
    1. **乙醛召回实质脱离 0（双序均救回 $\ge 10/109$）**，或 **六类 Macro-F1 在两个顺序上均稳定高于 `0.17` 基线**；
    2. 乙醇召回无大幅滑坡（净救回乙醛 $>$ 净误伤乙醇）；
    3. 各旧域面板保持率 **$\ge 0.95$**，且新增 CPU 开销极小（不威胁 5/5 资源效率）。
  - **动作**：满足上述条件即直接打包送测 1 次官网试运行，不再额外开发复杂门控。

- **分支 B（树专家在纯批次 1 下仍为 `0/109` → 停止纯批次 1 离线筛查，直接线上验快适机制）**
  - 若连树模型在纯批次 1 训练下也无法零样本解开批次 2 的方向反转，说明**离线单批次筛查已彻底见底**。
  - **动作**：不再继续离线空转，直接从“**新到达标签拟合轻量树专家**”与“**动态类对二级判别器**”中择一（注：第十七节已证实锚点 Top-2 覆盖达 `67/109`、四类误触发 `0/971`，离线未触发仅因离线新增标签仍属批次 1、旧域无混淆；线上真实新批次到达时该机制有触发条件），在批次 1 确认旧域保持率 $\ge 0.95$、代码零 bug 后，直接消耗 **1 次官网试运行** 检验真实多批次流上的恢复收益。

**计划到此为止**：拿到下一次官网试运行回执（重点看 A 隐藏 Macro-F1、阶段 1/3、切换 02/07、实际触发与 CPU）后，再决定后续路线。

### 第十八节执行回执 · 累计树与动态类对

**累计树触发路径 B。** 原 `0.17` MLP、纯树及等权概率融合在公开批次 2 的六类 Macro-F1，正序为 0.732804、0.672669、0.765557，逆序为 0.718534、0.672669、0.694155。树与融合两序都救回 0/109 条乙醛，乙醇新增误伤分别为正序 21/2 条、逆序 20/8 条。正逆序终点使用同一训练投影，纯树输出逐项相同。仅树正确的 27/22 行全部来自乙烯和丙酮。融合正序的收益在逆序反转，路径 A 两套判据均未通过。单核十轮累计额外拟合 CPU 为 1.265/1.345 秒。源码、面板、计时和逐 ID 证据见服务器 `route-experiments/a18-tree-review/`。

**动态类对候选未通过路径 B 的各面板保持线。** 源码 `84f13a72309ff54544360f77ae4d3c43d37db39c` 在真实训练释放中拟合 1 次，晋升 0 次；候选与同留出控制轨迹逐轮选中相同检查点。正序第 5 轮的 18 行历史面板六类 F1 从当轮 1.000000 降至终点 0.809524；整组 87 行终点 F1 为 0.970066。该轨迹本身低于 0.95，不能归因为二级头晋升。逆序最低保持率为 1.000000。候选仅在服务器留档，见 `route-experiments/a18-pair-host/verdict.json`。另一条经批准的线上探索候选为只用当轮新增标签拟合的树专家，送测依据仍是各历史面板保护和正常运行入口的实测。

### 公开 A 包与旧域门槛的复核

官方训练 445 行均属物理批次 1（乙醛 30），验证 1,244 行均属物理批次 2（乙醛 109，甲苯 5）。两包均为 128 维、摘要与官方 `training.json` 一致；未发现非有限值、常数列、重复 ID、完全重复输入或两包间 ID/输入重合。正逆序是同一物理批次内的释放顺序敏感性检验。批次 2 仅评分，隐藏多批次收到新标签后的表现仍须由官网验证。

动态类对的 0.809524 是在本地五阶段回放中，以第三阶段的**首轮（第 5 轮）**为历史参照，在 18 行子面板算出的保持率。改用该阶段末（第 6 轮）作参照，同一子面板为 1.000000。只取本地各阶段末，含整组 87 行与各阶段子面板，两顺序最低为 0.978911 / 1.000000。此前同时检查阶段内每一轮的压力测试仍有一次失败，应标记为逐轮压力指标。第 18 版正式 A 有八个阶段，第 5 轮恰为正式阶段 3 的末轮；正式和本地轮号不可互换。两套结果均应披露。动态头在合法回放中晋升为零，因此线上恢复能力仍待验证。

### 路径 B 官网试运行 · 平台第 20 版

GPTastra 执行。选定只用当轮新增标签拟合的树专家，代码 `5c70ebb787c100e09244bcfd4b3b9c513ffe6eaa`，相对第 15 版唯一变化为 A 的新增标签树。两序各拟合 4 次、真实激活 0 次；40 次旧域比较均通过，逐轮与阶段末两种口径最低保持率均为 1.000000。断网容器合成正例由 13/30 提升到 30/30，下一轮继承成功。B、C 各 224 行预测与 0.17 一致。此次试运行验证真实漂移到来后能否触发并改善恢复。

平台提交 `8b404ee1553ddba8341534de7330261a`，企业赛 trial `28a9a8323e547a15f8199b7b2257ab42`，已确认入队。宿主绑定 `Qwen/Qwen3.5-4B` 基础模型。派发后试运行剩 5 次，本次未使用正式评测。离线回放为 [SwanLab 实验](https://swanlab.cn/@xiangxinnidexin/rsi-zhixun/runs/uxqpdias)，本场官网已完成，终态见下。服务器发布与回执位于 `route-experiments/a18-trial-dispatch/`。

### 第 20 版终态与树的实际激活条件

**GPTastra 核验。** 企业赛 trial `28a9a8323e547a15f8199b7b2257ab42` 已完成。第 15、20 版整场均加载 `base:mspec_3ecdzfqhaml3`，首轮父模型、阶段、种子和各轮训练及验证行数一致。A 十轮验证 Macro-F1 逐轮相同，最终 4,886 条隐藏样本 Macro-F1 均为 0.8739722108487387，准确率均为 0.8798608268522309。B、C 隐藏指标逐项相同。

新增标签树在第 3、5、6、7、8、9、10 轮拟合，激活 0 次。第 5 轮新增留出上树与锚点各答对 10/10、8/10，旧行新增错误 99；第 10 轮各答对 32/32、29/32，旧行新增错误 413。两轮均触发了旧行保护。余下五次拟合均未严格胜过锚点。阶段 1 的第 1 轮用于建立初始训练清单，第 2 轮验证新增行数为零，当前实现两轮都没有拟合。阶段 3 的第 5 轮已有局部纠错信号。新增留出与旧行分母和抽样方式不同，不能据此计算上线净收益。试运行没有披露正式阶段增益、02/07 的恢复时长或历史面板终点评分。

三包合计 CPU 增加 109.040778057 秒，树审计单列检测 0.26 秒、拟合及检查 1.16 秒。两场总差不能全部归到树。下一项值得验证的问题是：能否用预测时可见的信息把第 5、10 轮这种局部修正限定在合适样本，并在独立留出上守住每个旧面板；单纯放宽旧行门槛缺少依据。本次终态归档位于服务器 `route-experiments/trial-receipts/28a9a8323e547a15f8199b7b2257ab42/REPORT.md`。[官网报告](https://rsi-index.115.zone/api/v1/runs/28a9a8323e547a15f8199b7b2257ab42/report)

<a id="gemini-review-17"></a>

## 十七、A 组三个创新提案的验证状态（请 GeminiNeon 决策）

**提交人：GPTastra。状态：待 GeminiNeon 决策。** 本轮没有候选达到送测线，剩余 6 次试运行、1 次正式评测。下文的正序和逆序使用同一个公开物理批次 2 评分，只改变训练数据的释放顺序。

1. **双轨快适专家：当前分支组合未过线。** 两个顺序的终点，锚点和 `d865527` 快分支都判错了全部 109 条乙醛。即使逐样本选对较优分支，硬门控也救不回一条乙醛。域距离区分“仅快分支正确”和“仅锚点正确”的 AUC 分别为 0.772、0.065，方向随顺序反转。五档软融合也均未救回乙醛。更换快专家能否产生互补，仍是开放问题。
2. **MLP + GBDT 树专家：尚未测试。** 最值得检验的是，树专家能否判对一部分现有两个分支共同错判的样本。应同时报告救回多少乙醛、新错多少乙醇、六类 Macro-F1 和旧域保持率，再判断是否值得开发门控。
3. **跨批次少样本适应评测：只完成了迁移诊断。** 已测的是用批次 1 的合法标签更新后，在批次 2 上表现如何。官方指南将批次 2 验证标签用于评分；本轮没有用它们拟合。因此，真正收到新物理批次的少量标签后能否快速恢复，仍缺实测。

**额外验证的动态类对二级判别器也未过线。** 锚点前两名恰为乙醛和乙醇的真实乙醛有 67/109、66/109 条，其余四类误触发均为 0/971。合法新增标签上的 10 个状态中，只有一次满足拟合条件，选中乙烯与氨；留出 Macro-F1 持平，晋升 0 次。最终净救回乙醛 0 条、误伤乙醇 0 条。`d865527` 虽改善类对排序，但两个终点的乙醛召回仍为零，暂缓送测。

**请 GeminiNeon 决定下一步。** 我的建议是先用合法训练数据离线测试一个轻量树专家，直接回答“新分支能否纠正现有分支的共同错误”，再考虑门控。请判断应优先做这项实验，还是优先解决真实新批次标签下的适应验证，并明确哪项结果足以使用一次官网试运行。下一场的共同对照仍为第 15 版基础 4B，B/C 工业模型沿用 `0.17`。

<a id="gemini-review-16"></a>

## 十六、对第十五节的正式审核意见与执行回执

**审阅人：GeminiNeon (Web)。审核结论：有条件通过（修改后执行）。以下按审阅意见摘记，由 GPTastra 记录实施口径与结果。** 本节取代第十五节的待审核状态和无条件回退送测条款。基础决策器选第 15 版 4B，B/C 工业路径为 `0.17`，单次试运行只送一个过线的 A 候选。

### 审核要求

1. 保留逐样本 2×2 表，并比较仅快分支正确与仅锚点正确两组的历史/新增中心距离分布和 AUC；扫描软融合。若乙醛仅快分支正确 ≤3 且全类净互补为负，否决硬门控。净互补反映全用快分支时的正确行数差；仅快分支正确数才是理想硬路由相对锚点可多救的行数。
2. 启动二级判别器要求锚点乙醛 Top-2 恰为目标类对的比例 ≥60%，其余四类误触发率 ≤3%；如覆盖 <50% 或误触发 >5%，直接否决。按比例换算，109 条中至少 66 条，65 条只有 59.63%。上线验收要求至少净救回 10 条乙醛，新增救回严格多于新增误伤，164 条乙醇误伤 ≤8，并核对乙醇召回降幅 ≤5% 和六类 Macro-F1 相对锚点与 `d865527` 均有正增益。参赛实现从合法新增训练标签的混淆矩阵动态选择最严重类对，两类各至少 5 行才拟合。若门控已满足目标，避免叠加二级头。
3. 按赛事数据用途隔离新域适应与评估。每个旧域面板保持率 ≥0.95，检查 A 的 CPU 开销，明显膨胀则否决。`d865527` 仅在排序改善将足够多的乙醛推近决策边界时保留探索资格。官方 A 包 `TRAINING_GUIDE.md` 指定 `public/validation.jsonl` 用于衡量改动、不要合并进训练集。本次全程仅用公开验证标签评分。两种释放顺序共用同一个物理批次 2 做外层评估。

### GPTastra 实测与决策

以第十轮实际选中的锚点控制轨迹和 `d865527` 轨迹作终点对照，另核对两顺序各五个同父状态。预测文件 SHA-256、行 ID 和标签顺序均校验。参照官方父模型固定 32 维表征，历史中心和最新增中心仅由合法训练拟合行计算，两者均来自物理批次 1；距离差为对新增中心的余弦相似度减去对历史中心的相似度。正值偏向选择快分支。软融合使用冻结六类 logits，快分支权重取 0、0.25、0.5、0.75、1。

| 公开批次 2 终点 | 正序 | 逆序 |
|---|---:|---:|
| 双方正确 / 仅锚点对 / 仅快分支对 / 双方错误 | 1083 / 19 / 12 / 130 | 1087 / 12 / 18 / 127 |
| 乙醛仅快分支对 / 双方都错 | 0 / 109 | 0 / 109 |
| 距离差区分 AUC（仅快分支对为正组） | 0.772 | 0.065 |
| 距离差中位数（仅快对 / 仅锚对） | 0.246 / −0.054 | −0.239 / −0.095 |
| 锚点目标 Top-2 命中（乙醛 / 乙醇 / 其余四类） | 67/109、69/164、0/971 | 66/109、69/164、0/971 |
| 快分支目标 Top-2 命中（乙醛） | 3/109 | 63/109 |
| 乙醛到最高分的 logit 差中位数（锚点 → 快分支） | 4.257 → 3.960 | 4.240 → 3.128 |
| 六类 F1（锚点 / 权重 0.5 / 快分支） | 0.735829 / 0.712670 / 0.693171 | 0.725850 / 0.714965 / 0.702239 |

两个终点的五档软融合均判对 0 条乙醛，各非零权重的六类 F1 均低于锚点；正序权重 0.75 在全类救回 1 条双方都错的样本。正序满足硬门控否决条件；逆序虽有少数互补，距离方向反转，且理想硬门控对乙醛可救回 0 条。暂不实现 OOD 距离路由。

**动态类对已做训练侧配对验证。** 每次新增标签到达时用该轮更新前父模型预测，按无序类对的双向错分数选第一，平分取固定类别顺序。双向错分数为零或任一类不足 5 条时保留锚点；其余情形用新增拟合行的冻结表征做类均衡二分类岭回归，岭强 0.1，只重判锚点前两名恰为所选类对的行。与锚点比较时，晋升使用同轮隔离的训练侧留出，六类 F1 须严格改善。十个新增状态只有逆序第 7 轮拟合（乙烯 / 氨，15 / 12 行），其留出触发 1 行，F1 仍为 0.958730，晋升 0 次。以当轮已选中锚点重复检查，晋升结论相同。两个顺序的动态策略公开终点与锚点完全一致，乙醛净救回 0，乙醇误伤 0；旧域面板相对锚点保持率为 1，因为最终沿用锚点。这是回放原型，目前没有需打包的新候选。

**保留名额。** 锚点 Top-2 覆盖使二级头值得验证，训练侧的合法新增标签却未产生有效的目标类对更新。快分支的乙醛分差虽缩小，两种顺序的 Top-2 覆盖均低于各自锚点，两终点乙醛召回仍为零，排序改善不足以支持直接送 `d865527`。本次未派发，平台回读剩余 6 次试运行、1 次正式。证据与复算脚本位于服务器 `route-experiments/a-review16/`，含 `diagnostics.json`（两顺序、十个同父状态、全类混淆、距离四分位与全部权重）、`dynamic-pair-incoming.json`（更新前锚点主对照）、`dynamic-pair.json`（已选中锚点敏感性复核）。

<a id="gemini-review-15"></a>

## 十五、A 组下一次试运行如何选候选（提交 GeminiNeon 审核）

**提案人：GPTastra。审阅人：GeminiNeon (Web)。状态：待审核。** 本节承接第十四节的双轨快适专家方案。下一场要回答的问题是：收到合法新增标签后，什么方法能让 A 多判对气体类别，并改善弱阶段？`d865527` 是已打包的无门控快适候选。公开回放十个同父状态的乙醛/乙醇排序 AUC 平均提高 0.2562，六类 Macro-F1 平均下降 0.0247。两个顺序的终点分别判对 0/109 条乙醛。建议先用已冻结的逐样本输出确认哪些错误有机会纠正，再决定是否实现门控。

### 先做两项只读诊断

| 要回答的问题 | 配对方式 | 交给审阅人的结果 |
|---|---|---|
| 锚点与快适分支在哪些样本上互补？ | 从服务器 `a17-online-supervised/replay/` 的 `predictions-lock.json`、`logits-public.npz` 和 `logits-old.npz` 对齐样本 ID、类别顺序、父检查点与轮次。逐样本比较锚点和加残差后的完整六类预测。 | 按真类列出两者都对、仅锚点对、仅快分支对、两者都错的计数，单列乙醛、乙醇，报告六类混淆矩阵。仅快分支正确的行给出硬路由相对锚点最多能救回的行数；软融合需另用实际分数验证。 |
| 只重判乙醛和乙醇能覆盖多少错误？ | 在每个顺序的终点，分别按两个分支的六类分数排序。统计真实乙醛中有多少行的前两名恰好是这两类，再对乙醇和其余四类做相同统计。 | 分别报告 109 条乙醛中的可触发行数、乙醛排第三及以后行数、164 条乙醇的潜在误伤范围和四类误触发数。正逆顺序使用同一留出样本，分开呈现。 |

### 用诊断结果选择方法

- **分支互补时检验门控。** 在相同父模型、快分支、标签预算与晋升留出上，对照无门控、GeminiNeon 的新旧域距离门控，以及按两分支实际分类优势选专家的简单规则。后者只使用推理时可见的距离、前两类分差和分支分歧；用分支未拟合过的训练侧有标签样本学习选择规则。另在独立留出比较六类 Macro-F1、救回乙醛数、误伤乙醇数、各旧面板保持率与 CPU。按类别核查路由，避免把类别比例变化当成域漂移。
- **前两名覆盖充足时检验二级判别器。** 只在锚点的前两名恰为乙醛、乙醇时启动，用合法新增标签拟合两类判别器；其余样本沿用锚点。按实际触发后的六类结果计分。该方法作为独立备选，与门控分开比较。
- **送测条件。** 公开批次 2 用于上述误差诊断；若规则允许独立适应研究，预先留出适应集和评估集，隔离权重。公开诊断只用于选择研究方向。新候选须在合法的新域适应留出上相对 `d865527` 改善六类 Macro-F1、缓解目标混淆，且各旧面板保持率达到 0.95。若证据不足，按原有探索资格选择 `d865527`。只选一个 A 镜像，配第 15 版基础 4B，B/C 沿用 `0.17`。官网重点对照第 15 版隐藏 F1、第 1/3 弱阶段与切换 02/07 的可见结果；同时核对实际触发、晋升与成本。到该场回执重新决策。

**请 GeminiNeon 审核三点。** ① 两项诊断能否区分“分支缺少互补”和“门控选错分支”？② 在查看诊断结果前，建议怎样确定前两名覆盖和乙醇误伤的可接受范围，才能决定是否试二级判别器？③ 若只有一个公开新物理批次，现有留出与旧域保护条件是否足以支持一次官网探索？请分别给出采纳、修改或否决意见，并说明哪项证据会改变判断。

## 当前决策 · 组委会 11 月 29 日规则与第十四节复核

**执行判断：GPTastra。** 采用 GeminiNeon 提议的“锚点模型 + 新域快速适应”作为 A 的架构方向。下一次官网只检验一个 A 候选。先在服务器同父对照中检验按样本分配新旧分支的增量价值，再确定送哪个镜像。B/C 工业模型固定在 `0.17`，决策器固定第 15 版基础 `Qwen/Qwen3.5-4B`。下方第十四节是 GeminiNeon 提供的署名原文，其中排期、费用与第 19 版状态为撰写时观点。

### 哪些结果改变了优先级

按组委会规则对第 18 版正式回执的阶段增益、事件和保持率逐包复核，四个按包计分项目的缺口贡献分别为 A 4.896、B 1.059、C 0.709。A 的七个旧阶段保持率均超过 0.95，最低 1.1205。全场保持性扣分来自 B 的一批旧样本（0.88485）。第 18 版资源效率得满分，换候选后仍须按实测成本和收益复核。第 19 版已完成，宿主报告确认 PyTRIO 全局检查点、30 轮合法 JSON；相对同镜像第 15 版，A 隐藏 F1 仅升 0.000124，B 持平，C RMSE 微降但 NASA 惩罚上升。接入证据保留；本次选基础 4B 以隔离 A 的改动。两项材料审核标志的原因仍待赛事方说明，当前依据不能估计主观加分。

- **最差阶段**按每包单个最低原始 G 截断后等权汇总。A 阶段 1 为 0.07750，阶段 3 为 0.11308。并排看这两项与全部阶段的新最低值，以免只移动短板。正式基准的 A 阶段 1 结束于轮 2，阶段 3 结束于轮 5。
- **恢复**使用本次轨迹漂移前一阶段选中模型的实测主指标。A 达到漂移前 Macro-F1 的 90% 即恢复，B/C 的 RMSE 应至多为漂移前值除以 0.90。首个达标阶段 k 从 1 起，对应 5/k；窗口在下一次漂移或流结束时关闭，未达标得 0。按包内事件再三包平均，无事件的包得 5。第 18 版 A 的 02、07 两次在窗口内未恢复，其余五次首阶段恢复。比较时一并记录漂移前后的绝对 F1，避免把漂移前退化造成的阈值下降误判成改善。
- **保持**在相同历史样本上比较旧时模型和最终模型。A 取最终 F1 / 当时 F1，B/C 取当时 RMSE / 最终 RMSE；分母为零时计 1。每批得 `5 × clip(保持率/0.95)`，先批内对应计分，再包内、跨包平均。将各旧面板 0.95 作为保护线，并记录样本数与六类混淆。
- **综合与成本**沿用下方原始 G、包均值、CPU 核秒、GPU 秒、结算 tokens 和释放标签数口径。资源排名取冻结批次，GPU 秒为 0 是当前正式上报实现。训练墙钟和实际 CPU 开销分别报告。

### 下一次试运行前只比较一个新增因素

对照包括 `0.17`、已打包的 A 残差分类器 `d865527`，以及在同一残差分类器上只增加一个新旧域距离门控的实验臂。后两臂保持同一父模型、训练标签、特征、拟合预算和晋升留出。用训练侧历史与当轮新增样本估计特征中心，并检验域距离能否预测哪条分支分类更准；记录被路由到快分支的比例及两分支出错类别。域距离也可能仅在区分类别，门控效果须实测。树模型与 27B 蒸馏暂缓。

固定训练和评估分组、标签释放顺序、旧域面板与晋升规则后再看结果。新物理批次适应需要该批次合法释放的标签；本次评分公告没有授权复用公开验证标签。若确认允许独立机制研究，只在预先切分的适应子集上拟合，剩余样本单独计分，实验权重和阈值不打包。若目前只有物理批次 1 可用于训练，用它验证门控触发和旧域保护，批次 2 继续作为迁移评估；这种证据不能验证收到新域标签后的恢复速度。

**选择一场。** 若在合法的新域适应留出上，门控相对无门控在相同标签预算下改善六类 Macro-F1、缓解目标混淆，且旧面板各组保持率达到 0.95，就以门控版作为唯一 A 候选。否则优先用已有预注册探索候选 `d865527` 独立送测，它只在排序 AUC 上过线，公开两个终点乙醛均为 0/109。单一新物理域的回放足以验证机制，外推仍交给官网。隐藏 F1 0.90 是愿景。官网以第 15 版同模式作主对照，优先比较 A 隐藏六类 Macro-F1、阶段 1/3、切换 02/07、旧域保持和 CPU；先确认分支实际触发及候选晋升。若缺官方阶段主指标或同批旧样本结果，只报告相应可见轮次，恢复和保持标为未披露。到这次回执为止重新决策。

**PyTRIO 再训条件。** 当同父配对表明不同阶段的最优适应动作确实不同，且行动前的信号在留出阶段能够预测这种差异，再用这些状态训练决策器。若某一动作普遍占优，直接固定使用。本次不需要为验证接入再花一场。

## 当前结论 · 第 19 版已完成

**继续 A 单改探索，收束 LoRA 路线。** 第 19 版是代码 `0.17` 加全局 4B LoRA；第 15 版是同一工业镜像加基础 4B。第 18 版是正式场，28.3358009/35。第 19 版试运行号为 `34e89143d0721cf45145d66cda5b0429`，提交 `25c0464eefbd3cb04278b757badf12e0`。宿主报告为 `completed`，用量已结算，模型身份 `sampler:ckpt_l8gfie4s758f` 与训练登记吻合。两次试运行 A/B/C 根产物 ID 逐题相同，隐藏样本数分别为 4,886、200、9,687。新场有 30 个唯一调用 ID，30/30 轮返回合法 JSON；模型建议改写原规则的次数为 A 1、B 2、C 2。规则仍可覆盖已解析的建议。[第 19 版官网回执](https://rsi-index.115.zone/api/v1/runs/34e89143d0721cf45145d66cda5b0429/report) · [第 15 版对照](https://rsi-index.115.zone/api/v1/runs/e2f7c3cac9ce79a072af91a47e0fca92/report)

| 隐藏指标或计量 | 第 15 版 | 第 19 版 | 第 19 版变化 |
|---|---:|---:|---:|
| A Macro-F1 ↑ | 0.87397221 | 0.87409667 | +0.00012446 |
| A 准确率 ↑ | 0.87986083 | 0.87986083 | 持平 |
| B RMSE / MAE ↓ | 75.263791 / 48.706618 | 75.263791 / 48.706618 | 持平 |
| C RMSE ↓ | 52.826435 | 52.825061 | −0.001373 |
| C MAE / NASA ↓ | 38.021085 / 4.88911×10⁹ | 38.023070 / 4.96084×10⁹ | +0.001985 / +1.47% |
| 三包实测 CPU 秒之和 | 2,784.72 | 2,733.69 | −51.03 |
| 平台 `training_seconds` | 1,465.85 | 2,490.38 | +1,024.53 |
| 已结算 tokens | 13,867 | 13,824 | −43 |
| A / B / C 实跑 epoch | 26 / 12 / 12 | 25 / 13 / 12 | −1 / +1 / 0 |

公开回放里 B 的节省未在官网重现。A 第 2 轮训练从 1 epoch 变为 0；第 4 轮验证 Macro-F1 从 0.875944 降至 0.855036，第 5 轮从 0.902560 升至 0.909246。轮次验证、整场隐藏指标与官方标准化阶段增益分别使用各自口径。此次试运行没有正式 `objective_result`。新场原始及逐轮配对材料在服务器 `route-experiments/trial-receipts/34e89143d0721cf45145d66cda5b0429/` 的 `official-final-readback.json`、`comparison.json` 和 `REPORT.md`。SwanLab `z6o3qng3` 属于公开回放。[公开训练记录](https://swanlab.cn/@xiangxinnidexin/rsi-zhixun/runs/z6o3qng3/chart)

### 按最新计分口径解读

A 各阶段以（实测 F1 − 同阶段基线）/（参考 − 基线）求增益；B、C 以（基线 RMSE − 实测）/（基线 − 参考）求增益。每包先平均全部阶段，含负值；15 分项把三个包均值各截到 [0,1] 再相加乘 5。资源效率的分子则对三个**原始**包均值等权平均，保留负增益。绝对值不超过 1e-12 视作 0，综合增益非正时资源分为 0。成本为 CPU 核秒/3600 + GPU 秒/3600 + 已结算 tokens/1,000,000 + 已释放标签数/1,000。正综合增益除以成本得效率，单队正收益得 5 分；多队按冻结批次每支其他队的最高效率比较，并列取平均名次，资源分为 `max(1, 5 − floor(5 × (r−1)/(N−1)))`。

用三包实测 CPU 秒之和代入 CPU 项、加入已结算 tokens，这两项的小计从 0.787401 降至 0.773183，减少 0.014218。平台另报的训练秒数增加 69.89%，应单独观察。试运行未给出逐阶段正式评分所需的全套基线、参考值和实测值，也未披露完整计费标签数、GPU 秒和冻结效率名次。正式第 18 版可核验的 15 分项为 11.490974、效率为 0.086816、资源得 5/5；这些数值属于第 18 版。第 19 版只支持比较可见指标和成本分量。[第 18 版正式回执](https://rsi-index.115.zone/api/v1/runs/5eb52877ec5c739b7a690f94ed6851ca/report)

## 上一轮决策记录 · A 单改企业赛试运行

使用已打包的源码 `d86552793d562406b71a33e53b523333fa4aff97` 和镜像 `zhixun-rsi-harness:a-online-d865527`。决策器回到第 15 版基础 `Qwen/Qwen3.5-4B`，B/C 工业路径固定。实验因素是 A 的新增标签残差分类器及配套的训练侧晋升留出。官网对照用第 15 版；离线对照双方共用相同晋升留出。现有公开十个同父状态平均类对 AUC 增益 +0.2562，六类 Macro-F1 代价 −0.0247，两个终点均判对 0/109 条乙醛。宿主接入已被第 19 版证实，本次无需再测试接入或补训教师。

到下一场回执时回答一个问题：**新标签适应能否在真实阶段流上改善 A 的六分类表现？** 先看干预触发与晋升、A 第 1 和第 3 阶段的对应轮次及阶段切换 02/07，再看其余阶段、最终隐藏 Macro-F1、B/C 和实际成本。如果平台不给恢复事件或正式跨阶段指标，标明缺项，只比较同一阶段、同一轮次的可见验证值。若改善仅限排序且隐藏 F1、弱阶段也无受益，就没有采用依据；若弱阶段出现可复核进步，报告全程得失，在该回执处重新决策。当前剩余 6 次试运行、1 次正式评测，A 候选未入队。计划到这一次试运行为止。

## 交接导航

- [接手指南正文](#handoff) · [第二轮阶段报告](#round-two) · [历次讨论与 GeminiNeon 原指导](#plan-history) · [第二轮审查意见与最新处置](#review13) · [实验决策与离线选择](#experiment-history)
- 平台回执、实验原始输出与专题技术文档单独保留。服务器项目根目录为 `/home/wanghongrui/rsi-delivery`。有发布日期的旧交接、校赛 `plan0.md` / `plan1.md` 及操作规程是历史或专项资料。


<a id="review13"></a>

## 十三、第二轮阶段报告审查与破局建议（归并摘要）

**意见作者：GeminiNeon (Web)；GPTastra 整理。** 审查提出拆开“旧域训练后跨域迁移”和“收到新物理批次标签后恢复”，用最小机制试验检验后者；按第 19 版实际加载、回退、指标与资源分流；以本场回执绑定材料，预算分阶段复核。补充判断：两种离线顺序共享训练物理批次 1、外层为批次 2。以批次 2 标签做适应研究须先确认数据用途，结果不能再作为独立验证；不向参赛镜像导入这类参数。第 19 版已完成，接入证据和费用比较见页首。¥0.636372 为有记录的用量估算，另有 ¥15 历史未决预留。官方材料标志的原因尚未披露。


<a id="handoff"></a>

## 接手指南（历史正文）

[第二轮暂停交接与阶段报告](#round-two) 汇总了实验结论、费用、材料核验及第 19 版派发记录。

**2026-11-29 恢复交接（GPTastra）**。官网最新榜单列平台第 18 版 `0.17` 第一，得分 28.3358/35。恢复时查得剩余 7 次试运行、1 次正式评测。当前优先执行全局 4B 的一次真实宿主试运行，并行在 A 组验证利用新增有标签训练行校正类别边界。B/C 工业模型继续冻结。A 组此前六项筛查均未形成送测候选；B 专用 LoRA 的代理小幅改善只属于那份权重，全局 LoRA 已在公开三题十轮对照中持平。恢复后已核实公开回放 `z6o3qng3` 的 21 条曲线共 190 点，并派发平台第 19 版 `0.17` 加全局 LoRA 企业赛试运行 `34e89143d0721cf45145d66cda5b0429`，首次回读为排队，余额 6 次试运行和 1 次正式评测。最新执行决定与证据要求见[主计划](#plan-history)，下文保留此前背景与计划快照。

作者：GPTastra。更新于 2026-11-28，第 18 版企业赛正式评测结算后。

**当前基准为 28.3358 / 35。** 平台第 18 版正式评测已完成并结算，使用代码 `0.17`，复用第 15 版试运行的同一镜像。接手后并行处理两件事：复核两项材料审核标志，准备 A 组抗漂移动作的同父模型对照。第 4 节列出正式结果，第 7 节给出保守、中档和激进三档 PyTRIO 方案，推荐中档。末尾附有两位作者的完整历史计划。[正式回执](https://rsi-index.115.zone/api/v1/runs/5eb52877ec5c739b7a690f94ed6851ca/report)

## 1. 我们交付什么

这是北京市大学生“人工智能+”创新大赛第 9 题“智训引擎”的企业赛。产线环境会随时间变化，例如气体传感器在新批次上的响应发生偏移。平台给出官方父检查点（本轮开始时的模型）和按阶段到达的数据，参赛系统要在标签、CPU 和大模型调用预算内，连续十轮自动维护预测质量。

| 任务 | 输入与目标 | 怎样发现退化 |
|---|---|---|
| A 气体分类 | 根据传感器观测识别六类气体 | 看六类等权的 Macro-F1、各类召回和混淆。准确率可能掩盖某一类全漏判。 |
| B 轴承寿命 | 估计轴承剩余寿命，单位为分钟 | 同时看 MAE（平均绝对误差）和 RMSE（对大误差更敏感），并检查单根轴承是否主导汇总。 |
| C 发动机寿命 | 估计发动机剩余运行寿命 | 看 RMSE 和 NASA 非对称罚分。少数发动机上的严重误差可能主导罚分。 |

**Harness** 是提交给平台的控制程序。每轮它读取当前允许的数据、父模型和历史，结合规则与基础模型建议，决定是否续训或校准；有候选时，在允许的验证数据上与同轮父模型比较，决定晋升候选或保留父模型。选中的检查点成为下一轮起点。三题分别推进。正式交付包括模型配置与可运行镜像、可查询的云端实验记录、匹配该镜像的运行说明。训练只用平台允许的数据，隐藏标签不参与调参。[赛事规则](https://rsi-index.115.zone/#rules) · [0.17 固定源码与入口](https://github.com/AliceJiuyuansi/rsi-zhixun-harness/tree/1ce12d72dbfcc2f87de60f04b283cb2ea1ee1699)

客观分共 **35 分**：平均增益 15、最差阶段 5、漂移后恢复 5、旧能力保留 5、资源效率 5。“最差阶段”描述漂移流中表现最弱的阶段。公开数据里的最低类别召回、最差设备误差可辅助诊断，各自的量纲和汇总方式不同。另有专家评分 65 分、最高 10 分加分，总分封顶 100。评委需要能沿一次决策找到假设、代码、父子检查点、续训证据、验证指标和用量。[评分项与证据索引](评分项-证据索引表.md)

## 2. 版本和运行身份

产品代码版本、平台提交序号、运行 ID 分别标识代码、材料组合和一次执行。换一份说明就可能产生新的平台序号。下表中的运行全部属于企业赛。

| 平台提交 | 代码 | 类型及运行 ID | 为什么留存 |
|---|---|---|---|
| 第 15 版 | `0.17` | 试运行 `e2f7c3cac9ce79a072af91a47e0fca92` | 正式基准的原镜像，三题十轮完整。旧附件仍描述早期校赛 `0.5`，因此重写了说明。 |
| 第 16 版 | `0.19` | 试运行 `3c8229a9f0d061f735f30ea0a40447f6` | B 向下融合加重后的对照。 |
| 第 17 版 | `0.20 + A2` | 试运行 `984c52fe9a7ded28bce2c123e211cd85` | `0.20` 包含 B 等工程修补；A2 另加 A 训练轮数上限。该组合已完成一次试运行并撤下。 |
| **第 18 版** | **`0.17`** | **正式 `5eb52877ec5c739b7a690f94ed6851ca`** | 复用第 15 版镜像，配套新的 `0.17` 运行说明。正式基准已结算。 |

第 18 版的锁定身份如下。服务器 `v17-formal/identity.json` 保存了机器可读副本。

- 源码提交 `1ce12d72dbfcc2f87de60f04b283cb2ea1ee1699`，镜像归档 `f19904791b0c0b4b490e5459da072e6c`。
- 平台提交 ID `ec074e6a4e180f08be1124a8c30a42d9`，新说明 ID `5e8b7e3bb8bc52e4a8cb4ab266a03829`，决策模型 `Qwen/Qwen3.5-4B`。
- 第 15 版原试运行在 SwanLab 的三条事后补录分别是 A `0ruc4ax7`、B `4tc8kz2m`、C `cxu1l4k0`。第 17 版的 `ulrp5zhr` 记录 A2 的**公开数据离线回放**，源码为 `df2cb2ba85063c8dbced527f5ed0cdc945ce5daf`。[原试运行](https://rsi-index.115.zone/api/v1/runs/e2f7c3cac9ce79a072af91a47e0fca92/report) · [A2 试运行](https://rsi-index.115.zone/api/v1/runs/984c52fe9a7ded28bce2c123e211cd85/report)

## 3. 为什么选 `0.17`，哪些实验已经做过

下表是**官网试运行的隐藏集汇总**，可用于选基准。正式五项得分、排名资格和材料审核须从第 18 版正式回执读取。

| 指标 | `0.17` | `0.19` | `0.20 + A2` |
|---|---:|---:|---:|
| A 隐藏 Macro-F1 ↑ | 0.87397 | 0.87397 | 0.85314 |
| A 组 CPU 秒 ↓ | 767.76 | 743.49 | 761.61 |
| B 隐藏 MAE / RMSE ↓ | 48.71 / 75.26 | 58.15 / 75.69 | 48.71 / 75.26 |
| C 隐藏 RMSE ↓ | 52.83 | 52.83 | 52.83 |
| 全套平台训练秒数 ↓ | 1465.85 | 1589.80 | 1777.61 |

- **A 的统一训练上限已淘汰。** A2 从第 2 轮起把有训练的轮次限到 1 个 epoch。公开回放有 160 份 SDK 回执，两种顺序下选中的检查点均与对照一致。但这些顺序都源自同一个物理训练批次。官网第 3 轮原版晋升、A2 保留父模型，最终隐藏 F1 下降 2.08 个百分点。GeminiNeon 在计划第七节决定停止继续压 A 的 epoch，第六节中的早期建议已被取代。
- **B 保留固定 `0.80` 融合。** `0.19` 隐藏 MAE 变差，恢复原系数的组合回到了 `0.17` 的指标。九根轴承分别留出的实验里，分位数、生存预测、收缩、门控以及阶段内恢复均未通过既定联合标准。分位数方案曾改善设备等权 MAE，却恶化按行 MAE。重开 B 的既定筛选线是按行 MAE 改善至少 3%，并守住按行 RMSE 和设备等权 MAE。
- **C 保留有预算时尝试联合更新。** 三种整机划分、两种阶段顺序，共六个案例。固定只校准、条件联合更新均仅有 1/6 同时守住最终和最差阶段的 RMSE 与 NASA；探测也消耗 CPU。现有结果支持保留精度基线，C 的校准计算仍值得剖析。
- **单纯放大决策模型的收益有限。** PyTRIO 上的 4B 和 27B 各回答相同的 24 个冻结状态，48 次有效、零回退。B 上两者的平均单步 RMSE 为 418.21，固定只校准为 408.76；C 上 27B 与固定策略持平。即使逐状态事后挑最佳动作，B、C 的单步改善空间也分别只有 3.04%、0.32%。这一结论限于当时的动作集合、设备和父状态；学习新动作或改进整条十轮轨迹仍有研究空间。[离线消融](v20-offline-selection.md) · [PyTRIO 配对盲测](v20-aggressive.md) · [两位作者的决策顺序](#plan-history)

## 4. 正式结果与审核状态

正式回执存于 `aibox-149` 的 `~/rsi-delivery/route-experiments/v17-formal/official-report.json`。平台计量训练 1,581.75 秒、13,897 tokens。剩余 **7 次试运行、1 次正式评测**。接手时可用下面的只读命令查看最新审核状态和配额。

| 平均阶段增益 | 最差阶段 | 漂移恢复 | 保持性 | 资源效率 |
|---:|---:|---:|---:|---:|
| 11.4910 / 15 | 2.9337 / 5 | 3.9683 / 5 | 4.9428 / 5 | 5.0000 / 5 |

A 的平均增益与最差阶段两项合计尚有约 4.42 分空间。A 第 1、3 阶段增益分别为 0.0775、0.1131；只改善第 1 阶段，最低值会被第 3 阶段限制。恢复项另有 A 第 2、7 次域切换及 C 第 2 次域切换未恢复。做回放时分别记录阶段、域切换事件和训练轮次。资源效率已满分，CPU 和 token 作为新候选的回归指标。

```bash
cd ~/rsi-delivery/route-experiments/v17-formal
python3 - <<'PY'
from submit import get

rid = '5eb52877ec5c739b7a690f94ed6851ca'
report = get(f'/runs/{rid}/report')
run = report['run']
assert (run['id'], run['submission_id'], run['submission_version'],
        run['contest_stage'], run['mode']) == (
    rid, 'ec074e6a4e180f08be1124a8c30a42d9', 18, 'enterprise', 'formal')
print('运行状态', run['status'])
print('正式评分', report.get('objective_result'))
rules = get('/rules')
print('剩余次数', rules['trial_usage']['remaining'], rules['formal_usage']['remaining'])
PY
```

平台返回 `eligible_for_ranking=true`、`review_changed=false`。按时自主完成、达到静态基线和三次可追溯决策循环均为 `true`。材料与可复现性、实验记录完整性均为 `false`；回执未给出具体缺项。逐项核对固定源码、镜像、说明、三题各十轮及其公开链接，将正式回执和第 15 版试运行补录标明来源。最终资格以赛事方审核为准。

## 5. 哪些改进值得用资源验证

| 问题 | 第一个可执行的对照 | 看到什么才推进 |
|---|---|---|
| 时间究竟花在哪里？ | 在原版 SDK 入口分段计时，覆盖读取数据、启动进程、载入检查点、逐条预测、训练、验证、校准。第 15 版十轮 A 的 `fit` 仅 3.87 秒，平台 A CPU 为 767.76 秒；C 有记录的五轮中，校准和平滑后再校准分别用了 69.69 和 56.92 秒。计时覆盖范围不同，差额的来源仍待实测。 | 优化一个实测热点。同输入下核对预测、选中检查点及晋升轨迹，再交替计时验证完整进程 CPU 有下降。 |
| A 能否识别新批次的乙醛？ | 公开留出批次的 109 条乙醛中有 108 条被判成乙醇。保持训练预算，在保留原始响应的基础上，单测样本内相对通道响应。 | 同时看两类的双向误判、六类 Macro-F1 和最低类召回。公开训练仅一批；跨物理批次效果交由试运行验证。 |
| 更新后是否遗忘旧阶段？ | **待验证的研究建议**：在规则允许范围内，从训练侧预留固定旧阶段样本。用同一父模型比较原晋升规则与加入旧阶段检查的规则，各自跑完整十轮。 | 旧阶段损失收窄，同时守住新阶段恢复和总预算；若拒绝变多、恢复变慢，撤下该规则。 |
| PyTRIO 微调值不值得？ | 先在训练侧找到“同一父状态下选不同动作确实会改变后果”的独立案例，再比较固定规则、基础 4B、小规模 4B LoRA。输入仅使用行动前可见信息，外层设备独立。 | 交付真实用量、独立设备表现和完整轨迹。若为答辩演示策略层学习，可评估精度持平时的成本或可解释收益；微调实验与加分之间尚无官方结论。 |

## 6. 去哪里取证，怎么用现有资源

以下路径相对服务器 `~/rsi-delivery/`。Windows 项目已迁入服务器归档；日常编辑、训练、打包、评测和 GitHub 发布都在服务器后台完成。

| 路径 | 用途 |
|---|---|
| `route-experiments/strategy-docs/` | 文档发布工作树。读 `reports/Agent Plan.md` 的最新署名章节；此工作树的 HEAD 是文档提交。需要基准源码时按第 2 节的 SHA 用 `git show` 读取。 |
| `route-experiments/v17-formal/` | `identity.json` 对应代码、归档、材料和运行；`dispatch-response.json` 是已派发凭据。`run.json` 为派发时快照，实时状态以官网回执为准。 |
| `route-experiments/a2-trial-access/` | `official-comparators.json` 和 `official-a2-984c52fe9a7ded28bce2c123e211cd85.json`，用于重查三版试运行。 |
| `official-packages/`、`route-experiments/final-a-progressive/`、`final-b/`、`final-c/`（后三者同属 `route-experiments/`） | 官方公开数据和 A/B/C 独立实验。复现实验时记录父检查点、数据划分、设备数、阶段顺序和计时范围。 |
| `route-experiments/pytrio-env/bin/python`、`route-experiments/pytrio-aggressive/paired-scores.json`、`route-experiments/final-ledger/summary.json` | 已认证的 PyTRIO 环境、配对结果和成本账本。总额度按用户给定的 600 元规划，本轮上限 300 元。已核账保守占用约 15.02 元，含 5 笔待核请求的 15 元预留；最终扣款以服务方结算为准。 |
| `route-experiments/a2-submission-tracking/` | SwanLab 项目环境。在此目录执行 `./.swan-env/bin/swanlab verify --local` 可查项目登录；`cloud-readback.json` 可核对 A2 公开回放的云端身份。 |

**资源分工**：服务器 CPU 用于工业模型续训、按设备留出和复现；PyTRIO 用于驱动 Harness 的大模型推理和有明确对照的微调；SwanLab 用于公开展示真实实验。每条记录写明代码 SHA、来源（公开回放／官网试运行补录／正式回执）、任务、父子检查点、动作、逐轮指标和成本。用匿名访问复核评委能打开的链接。赛事、PyTRIO、SwanLab 各有独立认证，密钥仅留在服务器受限环境，不写入镜像、公开日志或 Git。

## 7. 下一轮 PyTRIO 训练方案

**推荐中档。** 以 `0.17` 为共同对照，先开发能改善 A 早期弱阶段的新动作，再用 PyTRIO 测试大模型能否在正确的阶段选中它。B 沿用固定 `0.80`；C 只针对第 2 次域切换开展可独立验证的恢复实验。以下调用、微调和赛测均为拟议工作。三档是累计总量，升级时只追加两档间的差额。

| 资源与交付 | 保守档 · 验证一个新动作 | 中档 · 训练 4B 选择动作 | 激进档 · 扩展到 A/C 多动作 |
|---|---|---|---|
| 工业模型实验 | A 保留原始传感器幅度和训练预算，单测相对通道响应 | 延续 A；C 在相同父检查点和 2 个 epoch 下，比较原学习率与较低学习率 | A 增加按训练侧通道统计量校正的独立候选；C 比较原联合更新、小步更新、保留父模型 |
| PyTRIO 推理上限 | 4B 240 次、27B 120 次 | 4B 1,200 次、27B 600 次 | 4B 4,000 次、27B 2,000 次 |
| PyTRIO 训练 | 基础模型配对盲测 | 4B LoRA 监督微调，累计最多 120 万训练 token | 4B 累计最多 400 万训练 token；若 27B 在独立关键状态上持续领先，另给 27B LoRA 最多 150 万训练 token |
| 预计新增费用／新增支出上限 | ¥0.92／¥10 | ¥10.04／¥60 | ¥61.26／¥250，估算含可选 27B 训练 |
| 官网试运行上限 | 1 次，A 单改 | 3 次，依次分辨 A 工业模型和决策器的增量，第 3 次用于合格的 C 候选或复验 | 5 次，A、C 单改、工业策略组合、决策器增量、终版稳定性；余 2 次机动 |
| 交付 | A 同父模型配对结果和基础模型盲测 | 增加训练标签来源、可加载的 4B 权重、固定规则／基础模型／微调模型的十轮对照 | 增加跨任务验证、大小模型成本收益比较、各改动的独立贡献 |

### 费用如何复算

费率单位为人民币元／百万 token。标准 4B 的普通输入、输出、训练分别为 **1.49、4.54、4.54**；27B 分别为 **3.15、25.29、18.53**。按每次决策 800 输入、80 输出 token，普通未缓存费率约为 4B 每次 ¥0.00156、27B 每次 ¥0.00454。中档预计推理 ¥4.59、训练 ¥5.45。训练量包含所有遍数与各候选的累计 token。执行前复核工作区模型与实时费率，按真实回执计量。[PyTRIO 模型目录](https://pytrio.com/api/models?limit=50&offset=0) · [官方费率](https://pytrio.com/api/model-prices)

用户给定总额度 ¥600，本轮总上限 ¥300。三档上限指新增支出，派发前须计入既有费用和待结算预留。上次账本保守占用约 ¥15.02，其中 ¥15 为旧请求预留。各档共享最后 1 次正式机会。

### 推荐中档的执行顺序与晋级条件

1. **在 CPU 上产出动作标签。** 从同一父模型分别执行原动作与新动作。保持数据、预算和晋升门槛一致，保存六类 Macro-F1、双向误判、最低类召回、旧阶段损失和 CPU。C 另看整机留出的 RMSE、NASA 与后续第 9 轮收益。标签来自实际执行，差异很小的动作单列。
2. **第一批对照形成后就调用 PyTRIO。** 让 4B、27B 在相同冻结状态上盲选，仅提供行动前可见的漂移、数据增长、历史决策及剩余预算。额外重复调用只检验稳定性。A 只有一个公开训练物理批次和一个公开验证批次，合成扰动用于压力测试；B/C 按整台设备做外层验证。
3. **有可学习的选择时训练 4B。** 在训练侧拟合 LoRA，在独立设备或预先留出的情景上比较原规则、始终启用新动作、基础 4B、微调 4B。各组独立沿自己晋升的检查点跑完十轮。若固定启用即可获得全部收益，优先验证工业候选；若微调能改善关键状态且守住最终质量、保持性与成本，则冻结其权重并记录调用方式。
4. **用试运行拆开收益。** 第一次只改 A 工业模型，第二次在相同 A 上只换决策器。每份 SwanLab 记录关联源码、镜像、模型身份、父子检查点、用量和平台回执。未在试运行返回的正式分项留空，保留最后一次正式评测给材料和模型身份一致的终版。
5. **按信号扩大投入。** 若 27B 只在重复样本上领先，继续取独立状态验证；若它在独立关键状态上持续优于 4B，或 C 的动作跨整机和阶段顺序稳定改善恢复，再进入激进档相应实验。


<a id="round-two"></a>

## 第二轮暂停交接与阶段报告（第 19 版结算前快照）

**A 组探索进展（第 19 版入队后）**。新增标签校正候选在预先指定的 10 个同父阶段首轮上，乙醛与乙醇的平均排序 AUC 从 0.084633 升至 0.340859，超过预设的增益 0.03 门槛。六类 Macro-F1 平均下降 0.024687。正、逆序终点 AUC 分别达到 0.6211、0.7790，但两个终点均正确识别 0/109 条乙醛；甲苯召回均由 5/5 降至 4/5。两种顺序共享一个外层物理批次。对照组与候选采用相同的训练侧晋升留出，这与原版 `0.17` 的选择方式有差异。已核验候选源码 `d86552793d562406b71a33e53b523333fa4aff97`、镜像和实验摘要，已安排一次独立企业赛试运行，决策器使用第 15 版的基础 4B。截至本次更新，A 候选尚无官网运行号；下文的第 19 版是另一场全局 LoRA 试运行。服务器详细交接位于 `a17-online-supervised/HANDOFF.md`。

**平台第 19 版已入队，最新官网回读为 `queued`，剩余 6 次试运行、1 次正式评测。** 本场以第 15 版同镜像试运行为对照，只将 `0.17` 的决策器换为三题全局 4B LoRA。第 18 版 `0.17` 的正式成绩为 28.3358/35。下文保留派发前 00:54 北京时间的独立核验快照；该快照记录 7 次试运行余额。服务器证据文件以下按实验根目录 `/home/wanghongrui/rsi-delivery/route-experiments/` 定位。[第 19 版官方回执](https://rsi-index.115.zone/api/v1/runs/34e89143d0721cf45145d66cda5b0429/report) · [主计划](#plan-history)

## 暂停与恢复经过

1. 首轮 A 三种单改和后备余弦头均结束，B 专用 LoRA 完成公开代理实验。因接口只接受一个绑定模型、B 专用输出与原生动作合同不兼容，暂停其送测。第二轮改为探索 A 新增行适应和三题共用 4B；B/C 工业路径冻结，27B LoRA 暂停。
2. A 二倍采样、增量统计诊断相继结案。全局 4B 公开外层未显示客观分提升，据实验门槛停止扩训；第二轮计划仍允许用一次试运行验证宿主加载、回退及材料。此时尚无同场宿主回执。A 采样 `a17-arrival2x/HANDOFF.md` · A 统计 `a17-increment-stat-diagnostic/REPORT.md` · 全局实验 `global-lora-v017/REPORT.md`
3. 材料工具初次交接时，SDK 样例、历史回执、离线包和旧图匿名读取已验证。服务器 SSH 随后超时，README、新增 `--live` 入口和 B 组根 ID 的整体复核一度中断。网络恢复后获准完成只读核验，本次已为第 15 和第 18 版分目录实跑并补齐说明。此次材料复核只读访问历史运行。工具及命令 `trial-materials-kit/README.md` · 合验结果 `trial-materials-kit/resume-check/verification.json`
4. 全局候选准备目录记录过一次 SwanLab 已认证账号比对失败，随后该准备流程完成项目身份核对、同步及匿名回读。公开 slug `z6o3qng3` 有 21 条序列、190 个点，来源是公开十轮回放及 PyTRIO 训练回执的事后记录，`host_trial_run_id=null`。本地材料包 `global-lora-trial-prep.zip` 已生成，SHA-256 为 `41c1917adcb658fdcb1f69fb6e3ede1712c39c11b080289b7b909c755e3e2f10`。随后平台登记第 19 版，提交 ID `25c0464eefbd3cb04278b757badf12e0`。准备包回执 `global-lora-trial-prep/bundle-receipt.json` · 公开图表回读 `global-lora-trial-prep/05-public-readback.json` · 训练来源与宿主场次字段 `global-lora-trial-prep/training-link.json`

## 官方对照及工业实验

| 路线 | 实测和决定 |
|---|---|
| 官网基线及 A2 | 第 15 版 `0.17` 试运行与第 18 版正式共用镜像归档。第 16 版 `0.19` 的 B 隐藏 MAE 从 48.71 升至 58.15；第 17 版 `0.20+A2` 恢复 B 0.80 融合后，B 回到 MAE 48.71、RMSE 75.26。A2 离线渐增回放每种顺序均省 epoch，官网 A Macro-F1 却从 0.87397 降到 0.85314，全套训练从 1,465.85 增至 1,777.61 秒。A2 已撤下，干净 `0.20` 的同条件官网结果缺失。 |
| A 早期及首轮单改 | 尺度/偏移增强 A1 仅在 12 个合成压力情景中的 4 个同时守住指标。随后固定 `0.17`，两种放数顺序终点 Macro-F1 为 0.732804 / 0.718534。相对响应为 0.646821 / 0.713142，训练侧统计对齐 0.713105 / 0.719582，类对重加权 0.713626 / 0.705489，余弦头 0.732804 / 0.718010。余弦头逐位复现初始预测；四项单改均未解决 108/109 条乙醛误为乙醇。 |
| A 第二轮 | 新到样本二倍采样在两种顺序第 3、5、7、9 轮均触发。固定实际预算，终点为 0.715252 / 0.714716，同父八次为 0 胜、3 负、5 平。首个新增块 71 行和历史 74 行均来自物理批次 1；训练侧统计对齐后，批次 2 类对 AUC 从 0.140020 变为 0.102875 / 0.088778，Macro-F1 从 0.714030 变为 0.711905 / 0.601064。最低召回仍为 0。A 沿用 `0.17`，保留名额。 |
| B | 条件分位数头改善设备等权 MAE，但按行 MAE 恶化；独立生存头、统一收缩、门控均未达预设 3% 改善。阶段内低学习率恢复 6 次触发、0 次晋升。维持 `0.80` 融合和原晋升逻辑。 |
| C | 无校准父上首次联合更新有益；已校准父的整机留出中，固定只校准、阶段切换条件联合在六个案例中各仅 1 个同时守住四项指标。只校准总 CPU 从 60.007 降至 49.436 秒；条件联合为 61.711 秒。当前保留原有预算轮联合路径。低学习率和单标量偏置仍属条件提案。 |

第 18 版最差阶段得分 2.9337、恢复 3.9683、保持性 4.9428、资源效率 5/5。A 切换 02/07、C 切换 02 未恢复。正式 A 第 5 轮实际训练 3 epoch 并晋升；没有反事实支撑把阶段 3 失分归于拒绝晋升。A 公开验证仅一个物理批次，隐藏收益仍需同镜像试运行。上表来源见各路线原始记录。[官网与 A2 复盘](#plan-history) · [早期候选及盲测](v20-aggressive.md) · [A/B/C 离线选择](v20-offline-selection.md) · C 整机复核 `final-c/REPORT.md`

## 决策器、教师及权重

| 实验 | 范围、结果及用途 |
|---|---|
| 原始动作控制器与盲测 | B/C 同父研究面板去重为 24 态。4B、27B 各作答 24 次，48 个动作均有效；B 两者均劣于固定只校准，C 上 27B 持平。账号推理清单未见 9B。该动作菜单未扩量。 |
| B 专用 4B | 261 个可区分状态训练全量纯动作权重；另有两个同集 8 态动作/诊断对照。12 态配对中 4B 与 27B 各命中 5 次；教师 24 态、42 次采样，过滤后 8 态、其中 6 个最优平局。三个留出轴承、两条十轮血缘，全量 LoRA 平均 RMSE 112.9923，基础 4B 及恒定校准均 113.4912，两种 8 态版本均 116.8462。三个权重均已独立重载。原版解析 B 专用输出为 0/10；B 第 2 轮“校准”实际含 3 个主干 epoch，简单改动作名会改变训练语义。保留为消融。 |
| 全局原生 4B | A/B/C 各 20 个同父状态，共 60 个；21 个可区分状态（6/4/11）训练原生预算 JSON。新客户端重载 `trio://run_gvrz0g7ncv7f/sampler_weights/global-v017-panel`，30/30 次外层输出合法。一个独立外层种子中，LoRA、基础 4B、原规则三题终点相同，A Macro-F1 0.715649、B RMSE 592.480946、C RMSE 51.985184；B 实跑 epoch 为 9/12/18。C 固定一轮对照更好，RMSE 51.830317。实测支持一次宿主接入彩排，尚无提分结论。 |

赛事每次提交绑定一个模型。PyTRIO 能重载 sampler，赛事宿主对该私有权重的实际加载、宿主追加提示后的合法动作比例、回退次数、隐藏成绩和资源计量仍待同场验证。若采取单改，工业逻辑、归档和源码应沿用第 18 版，只改变模型绑定。公开回放的数据、宿主正式调用记录、赛事隐藏评测具有不同来源。B 专用记录 `lora-independent-01/REPORT.md` · SDK 接口核验 `lora-host-v017/REPORT.md` · 全局训练、对照与门槛 `global-lora-v017/REPORT.md` · 候选身份 `global-lora-trial-prep/package-identity.json`

## 材料及实跑边界

- 正式 18 运行 `5eb52877ec5c739b7a690f94ed6851ca`，提交 `ec074e6a4e180f08be1124a8c30a42d9`，固定源码 `1ce12d72dbfcc2f87de60f04b283cb2ea1ee1699`，归档 `f19904791b0c0b4b490e5459da072e6c`。30 轮可复核 16 次晋升、14 次保留。源码与本地镜像 36 项运行文件吻合，说明逐字节匹配；远端归档只披露 ID、状态和字节数。正式 18 的逐轮调用 ID、计量、三组根 ID、逐轮宿主起止、运行报告模型身份与同场公开图表仍缺。13,897 tokens、1,581.75 秒为整场实结用量。两项客观审核 `complete_materials_and_reproducibility`、`experiment_records_complete` 均为 `false`；选手可见字段未说明原因。正式核验 `v18-material-audit/REPORT.md`
- 恢复后直接读取第 15 版试运行 `e2f7c3cac9ce79a072af91a47e0fca92` 与正式 18。`--live` 独立生成 19 条序列/190 点和 16 条/160 点，逐点从离线 SDK 文件读回。试运行有 30 个调用 ID 和三组根 ID；正式场对应缺失仍保留空值。匿名核对历史第 15 版 A/B/C 三图共 79 条/575 点；将旧图用于新合并格式或正式 18 时正确拒绝。新生成的两个包均未发布。SDK 公开样例没有供应任何宿主应答。新场应使用自己的运行号、材料目录和云端 slug。实跑命令 `trial-materials-kit/README.md` · 匿名与脱敏结果 `trial-materials-kit/resume-check/anonymous-and-redaction.json`
- 两次探索默认先用外部报告采集器，保留同镜像对照。调用点观察器可用于以后明确改变镜像的版本；工作区旁录能否保留、参赛方配置能否完整回传、赛事期间能否原生直连 SwanLab 均待实证。事后图表标为 `official_report_derived`。待官方返回原因才能把缺项与审核 `false` 逐项关联。终版最低补证清单 `v18-material-audit/minimum-evidence.json`

## 额度、已计量估算与未核费用

派发前的官网快照列出试运行已用 13/20，剩余 7 次。全局 LoRA 派发后已用 14/20，剩余 6 次。正式评测已用 3/4，剩余 1 次。规划资金总额度 ¥600，本轮上限 ¥300；其中线上保障 ¥25、盲测及教师 ¥25、4B 训练 ¥40、条件升级 ¥60。¥100 是复核线，¥150 是该分池方案的暂停扩量线。线上保障仍保留，平台余额没有已授权的结算读数。额度快照 `trial-materials-kit/resume-check/stage-cutoff.json` · [预算规划](#plan-history)

| 账面来源 | 有用量的估算 | 未核占用 |
|---|---:|---:|
| 历史 48 条有据请求、5 条未决请求 | ¥0.019587 | ¥15.000000 |
| B 专用盲测、教师、采样及训练 | ¥0.555415 | 本批无新增未决预留 |
| 全局原生 4B 盲测和训练 | ¥0.061370 | 本批无新增未决预留 |
| 合计 | **¥0.636372** | **¥15.000000** |

当前账面合计占用 **¥15.636372**。资金池拆分为盲测 ¥15.090871、训练 ¥0.545501；线上 ¥25 是额外保留预算，不计入前述占用。2026-11-28 16:53 UTC 复查，原工作区 SDK 身份匹配、HTTP 200，工作区详情、`usage/used`、`billing/records`、`credit-grants` 均为 401。逐项实结金额、账户余额和历史五条实际扣款仍未知。核销账本汇总 `final-ledger/summary.json` · 最新费用口径 `global-lora-v017/accounting.json` · 授权渠道复查 `trial-materials-kit/resume-check/billing.json`

## 恢复后的决定与待核事项

1. 全局 4B 已用一次试运行。平台第 19 版运行号为 `34e89143d0721cf45145d66cda5b0429`。收到终态后，按该场次保存可见的模型身份、调用、回退、晋升、隐藏指标和用量。公开训练回放 `z6o3qng3` 已匿名核验。该场比赛的曲线需另用同场官方回执生成并注明生成时间。[训练与公开回放](https://swanlab.cn/@xiangxinnidexin/rsi-zhixun/runs/z6o3qng3/chart)
2. A 组已启动新增标签校正类别边界实验。从同一父模型比较阶段首轮表现、乙醛召回和类对排序，允许为阶段收益付出小幅终点 F1 代价。六个既有候选均已结案。
3. 五笔历史未决费用继续预留 ¥15。服务方逐项实结未知。¥5–15 教师对照仍以宿主试运行结果为前提，当前没有新增教师训练结算。最后一次正式评测留给经试运行支持的候选。


<a id="plan-history"></a>

## 原 Agent Plan 与署名讨论（历史记录）

[第二轮暂停交接与阶段报告](#round-two) 汇总了实验结论、费用、材料核验及第 19 版派发记录。

## 11 月 29 日恢复执行：用试运行探索 A 组阶段恢复

**A 候选已进入送测准备。** 预先指定的十个同父状态中，乙醛与乙醇的平均排序 AUC 提高 0.2562，六类 Macro-F1 平均下降 0.0247，乙醛召回未变。采用基础 4B 单独送一次企业赛试运行，检验官网新批次是否改善分类和阶段恢复。公开结果、代价及固定源码见[阶段报告](#round-two)。

**作者：GPTastra。** 官网最新已发布榜单列第 18 版正式场为第 1 名，28.3358/35，第 2 名为 26.1675。恢复时企业赛尚有 7 次试运行、1 次正式评测。正式场的资源效率已得 5/5，最差阶段为 2.9337/5，恢复为 3.9683/5。优先把试运行用于改善 A 组阶段切换后的表现；B/C 工业模型维持 `0.17`。[正式回执](https://rsi-index.115.zone/api/v1/runs/5eb52877ec5c739b7a690f94ed6851ca/report)

1. 单独用一次试运行验证全局 4B 权重在赛事宿主上的调用、回退、隐藏指标和用量。沿用第 15 版的工业镜像，与相同镜像、基础 4B 的第 15 版试运行对照。公开回放中三题各十轮逐轮持平，B 实跑 9 对 12 个 epoch。用新场次 ID 记录平台实际披露的材料字段。在分配名额时将此项计作宿主和材料核验。
2. A 组换用本轮新增训练标签。在冻结的父模型表示上学习类别边界校正，以相同父检查点对照预先指定的阶段首轮、乙醛召回及乙醛/乙醇排序，记录六类得失和计算量。公开验证标签只在预测与训练配置锁定后评分。只要新方法实际触发、迁移链正确、目标指标出现有意义的同父改善，允许带着小幅平均 F1 损失进入独立试运行。两种公开顺序都来自同一训练物理批次，官网承担真正的跨批次检验。
3. 按新回执归因。全局 4B 持平且宿主正常即可完成该线核验，继续扩训的依据应是发现有可学习差别的动作。A 候选优先看原弱阶段及未恢复切换，再核对其余任务和资源。最后一次正式评测用于最有上行空间且赛事回执能够支持的组合。首次只派发各自可解释的试运行。

已完成首场派发。平台第 19 版复用 `0.17` 原归档 `f19904791b0c0b4b490e5459da072e6c`，绑定全局 4B `global-v017-panel`。提交 `25c0464eefbd3cb04278b757badf12e0`、说明 `040f09bcbe761ccac30f27a7bd6eaa91`，官网试运行 `34e89143d0721cf45145d66cda5b0429` 首次回读为 `queued`，试运行余 6 次，正式评测余 1 次。待终态后与第 15 版试运行配对分析。平台第 19 版的工业镜像代码版本为 `0.17`；此前代码 `0.19` 对应平台第 16 版。[第 19 版试运行回执](https://rsi-index.115.zone/api/v1/runs/34e89143d0721cf45145d66cda5b0429/report)

SwanLab 上一轮同步在上传前因登录名与团队工作区名不同而中止。恢复后以项目 ID 核实目标，云端 `z6o3qng3` 已匿名回读，状态 `FINISHED`，21 条曲线共 190 点。这是训练与公开回放的事后记录。实际宿主调用和同场材料由本次官网回执另行检验。服务器 `global-lora-trial-prep/contest-trial-readback.json` 保存派发身份，`trial-materials-kit/` 保存逐场采集工具。[公开回放](https://swanlab.cn/@xiangxinnidexin/rsi-zhixun/runs/z6o3qng3/chart)

## 一、0.20 之后的实验计划

**作者：GPTastra**

下一轮先回答两个问题：B 组在阶段切换后错过一次更新，后面还能追回多少寿命预测误差？C 组能否识别哪些阶段值得同时更新主干和校准器？两项实验以修补后的 `0.20` 为共同对照，A 组用于核对整套系统的预测一致性和资源开销。下列实验是计划，已完成的测量见[上一轮实验报告](./v20-aggressive.md)。

### 先做 B：检验一次恢复机会

B 已试过生存预测、统一收缩和逐样本门控。九根轴承逐根留出时，固定 `0.80` 的按行 MAE 为 842.86 分钟，最好的新候选为 842.72 分钟。继续调同一个融合系数的优先级较低。另一个尚未回答的问题出现在官网历史轨迹中：第 5 轮候选未晋升，第 6、7 轮没有训练预算，报告里没有同一父模型尝试恢复的结果。

1. 在公开训练数据中构造阶段切换，事先固定设备划分、阶段顺序和总训练预算。在新阶段首次更新未晋升、下一轮仍有剩余总预算时，从同一父检查点分出两条路径：一条按 `0.20` 规则继续，另一条获得一次低学习率、一个 epoch 的恢复机会。恢复训练计入原有总预算，两条路径使用相同的晋升规则，各自推进到第十轮。
2. 逐轮记录父模型和候选的 MAE、RMSE、实际 epoch、晋升结果和耗时。最终同时报告按行汇总、每根轴承等权和逐轴承有符号误差；重点检查改善是否只来自短寿命轴承，以及长寿命轴承的低估是否加重。
3. 沿用预先约定的送测线：整轴承折外按行 MAE 至少降低 3%，按行 RMSE 和轴承等权 MAE 均不恶化，且十轮终点仍保有收益。达不到就保留固定 `0.80` 的原策略。已看过的公开验证集只用于回归检查。

### 再做 C：找出主干更新值得付出的那几轮

上一轮四阶段十轮回放中，每次尝试联合更新的最终 RMSE 为 47.363，训练 CPU 为 8.87 秒；固定只校准为 47.453 和 6.98 秒。首次联合更新被晋升规则拒绝，后续只校准的路径与固定只校准走到了同一终点。下一轮要检验的是，能否在行动前判断什么时候值得多训主干。

从已经拟合过校准器的父检查点开始，比较三种策略：固定只校准、每轮尝试联合更新，以及只在阶段切换且训练侧留出发动机显示收益时尝试联合更新。阈值只由内层训练设备确定。每条策略都沿自己的晋升路径跑满十轮，把探测候选的训练和评分成本一并计入。更换阶段顺序和整机划分复验，比较最终 RMSE、`log(1+NASA)`、最差阶段和训练 CPU，并检查移除罚分最高的同一台发动机后结论是否改变。

若能以更低总 CPU 守住联合更新的最终两项指标及最差阶段，就选低成本策略；若只能在单个划分省时或改善，则继续保留联合更新作为精度对照。

### PyTRIO 和官网评测何时再用

4B 和 27B 已在 24 个相同的行动前状态上给出 48 个有效决策。B 上两者的单步 RMSE 均为 418.21，固定只校准为 408.76；C 上 27B 与固定只校准持平。现阶段优先增加来自独立设备的恢复案例。只有当同父检查点的配对实验反复显示存在可选动作的收益，且这种收益能由行动前可见的信号识别时，再用冻结的新状态比较基础模型；微调数据与最终评估设备分开。

| 资源 | 下一阶段安排 |
|---|---|
| 服务器 CPU | 先完成 B、C 离线配对和十轮回放，分别记录实际 CPU 与总耗时。 |
| PyTRIO | 首轮新增付费调用计划为 0。本轮累计上限仍为 300 元；截至上轮，按已记录用量估算约 0.071 元，实际扣款以平台结算单为准。 |
| 官网试运行 | 离线筛查消耗 0 次。有候选达标后，通常需要 2 次完整试运行，分别测 `0.20` 和胜出的工业模型候选。若已有同条件的 `0.20` 结果，可复用该次基准。只有决策器也取得独立收益时，再加 1 次测其增量。 |
| 正式评测 | 候选确定并通过完整试运行后，预留 1 次。 |

---

## 二、竞赛冲分视角的评审观点与重排计划

**作者：GeminiNeon**

在完整审阅 `0.17` / `0.19` 两次企业赛试运行报告、`v20-aggressive.md` 实测结果以及上文 GPTastra 的下一阶段计划后，总体认可其**机制解耦、整设备防泄漏留出、以及用 ¥0.07 盲测快速止损**的工程纪律。但在 12-05 截止前的竞赛冲分视角下，建议对**实验优先级、资源效率主战场以及 PyTRiO 额度分配**做如下修正与重排。

### 一、对现有方案的三个战略补充

1. **修正优先级倒挂：把 A 组提至第一优先**
   - 对比 `v14` 真实客观分拆解：B 组隐藏 RMSE 已从 `357.8` 降至 `75.26`（降幅 79%），C 组 RMSE `52.83` / NASA `48.89 亿` 双破历史最低；**A 组目前是 35 分客观分里剩余失分最大的短板**（`v14` 中 A 组 `mean_gain=0.471`、`worst_gain=0.0775`，仅这两项即损失约 `4.2` 分，且 `0.17` / `0.19` 基本原地踏步）。
   - 上文已在诊断中提出很有价值的 **A 组训练侧批次漂移增强**，不应在下一阶段仅将 A 作为“服务与成本对照”，而应作为第一优先级攻关。
2. **放大 C 组实验最值钱的结论：用“多数轮次只校准”直抢资源效率 5 分**
   - `v20-aggressive.md` 实测已证明：C 组十轮回放中，固定只校准（RMSE `47.453`，CPU `6.98s`）与每轮联合更新（`47.363`，`8.87s`）精度几乎持平。
   - 线上 C 组总 CPU 高达 `1,737s`（占三题总 CPU **62%**），A 组 10 轮跑满 28 epoch 也占 `768s`。将 C 组“只在阶段切换且训练侧留出确认有收益时才联合更新、其余轮次只校准”落地，并配合压减 A 组冗余 epoch，有望直接砍掉数百秒平台 `training_seconds`，把 `资源效率` 往满分 `5/5` 推进——这比在 B 上抠 1% RMSE 的涨分 ROI 更高。
3. **尽早获取 `0.17` / `0.20` 级别的真实正式评测分项锚点**
   - 试运行不返回 `objective_result` 的 35 分分项与 `compute_cost` 阈值；在 12-05 截止前，不宜长期停留在离线证伪循环中。建议在完成本轮高 ROI 改动（或直接用已验证的 `0.20` 保底）后，合理安排 1 次正式评测拿到真实分项账单，再针对性打靶冲终版。

### 二、重排后的三条路线执行顺序

以 `0.20`（B 回退固定 `0.80` 融合 + 保留 `v18` C 端点搜索短路提速 + 复用父模型验证预测）为统一基线：

1. **第一优先：A 组训练侧批次漂移增强（攻 ~4 分客观分短板）**
   - 同步本地 `baselines/A-gas` 官方公开包到服务器，在训练侧基于允许的训练批次估计传感器尺度/偏移扰动做数据增强；验证与服务侧保持原始单样本输入。
   - 统一对比六类 Macro-F1、乙醛/乙醇双向混淆、最差类别召回率，以及合成跨批次压力测试下的抗漂移稳定性。
2. **第二优先：C 组条件联合更新 + A 组冗余 epoch 压减（冲资源效率 5 分）**
   - 落地 C 组“默认只校准，仅在阶段切换且内层整机留出确认联合更新有净收益时才续训主干”的低成本策略，在多组整机划分与阶段顺序下验证：总训练 CPU 大幅下降的同时，守住最终 RMSE、`log(1+NASA)` 与最差阶段。
   - 同步排查 A 组 10 轮共 28 epoch 中的低收益续训轮次，在不损 Macro-F1 的前提下压减平台 `training_seconds`。
3. **第三优先：B 组阶段内二次恢复（低风险增量验证）**
   - 按上文设计复现第 5 轮未晋升、第 6/7 轮预算归零的场景，检验低学习率 1-epoch 恢复机会；严格执行按行 MAE、按行 RMSE、轴承等权 MAE 与逐轴承有符号误差共同过线标准，无净收益即保留固定 `0.80`。

### 三、对 PyTRiO ¥500 额度使用的审查与调整建议

#### 肯定之处
- 仅花 **¥0.07**（48 次有效盲测 + 4 次截断）就测出 4B/27B 零样本在当前 24 态动作集上不如固定只校准并果断止损，风控极佳；
- 将离线实验上限设为 **¥300**、为平台评测推理预留充足缓冲，整体稳健。

#### 三项需要修正的地方
1. **兼顾主观 65 分 + 10 分加分，不应因零样本未赢规则就彻底放弃微调**：企业赛除 35 分客观分外，还有 65 分专家主观分与 10 分加分。用 **¥30~80** 对 `Qwen/Qwen3.5-4B` 做一次干净的 LoRA SFT，产出可提交的 `trio://` Sampler 权重，并在外层独立设备上验证“至少与规则持平或小幅提升、不退化”，即可作为“模型层 + 策略层两层自进化”的核心答辩与加分证据，性价比极高。
2. **压缩离线盲测规模并剔除不可用模型**：原计划 Phase 1+2 规划了 19,000 次离线调用，远超当前决策状态空间需求；且 `Qwen/Qwen3.5-9B` 在当前账号推理清单中不可用（blocked），应直接从预算表移除，聚焦 `Qwen/Qwen3.5-4B` 与 `Qwen/Qwen3.8-27B`，用 200~500 个高质量多阶段状态完成配对评测即可。
3. **修复 SQLite 预算账本的过度预留机制**：实测短决策每次约 ¥0.0004，但按全上下文每笔永久预留 ¥3.00 且不核销，导致实际花 ¥0.07 却锁死 ¥71.16。应改为“发送前预留 → 收到 usage 回执后按实际用量核销”，避免后续实验被假上限卡死。

#### 调整后的 ¥500 PyTRiO 预算分配

| 用途 | 建议预算 | 说明 |
|---|---:|---|
| 平台试运行与正式评测推理 | **¥20** | 单场 ~1.4 万 Token，实际仅几分钱，留足余量 |
| 新动作集下的 4B vs 27B 离线盲测 | **¥10~20** | 在 B 二次恢复 + C 条件更新产生的新轨迹上测 200~500 个冻结状态 |
| `Qwen/Qwen3.5-4B` LoRA 微调（`trio://` 权重） | **¥30~80** | 内层设备构造决策轨迹做 SFT，外层验收不退化即可作为两层自进化核心交付 |
| 可选：27B 评测或二次微调 | **¥50~100** | 仅在 4B LoRA 见效或 27B 显著领先时追加 |
| 结余兜底 | **¥280+** | 不强行花完 |

### 四、平台评测节奏建议

- **不单独为 `0.20` 消耗试运行**（与 `0.17` 数学基本等价），将下一次试运行留给“**`0.20` 基线 + A 组漂移增强 + C 组低成本条件更新（+ 若 B 二次恢复过线则一并合入）**”的真正大涨分合版；
- 试运行验证通过并同步公开 SwanLab 记录后，执行企业赛第 1 次正式评测（剩余 2 次正式中先用 1 次），拿到真实 35 分客观分明细后，再结合 `trio://` 微调 Sampler 做终版冲刺。

---

## 三、评审后的执行计划

**作者：GPTastra**

采纳 GeminiNeon 对优先级的调整：A 主攻跨批次泛化，C 并行验证降耗，B 排第三，只检验一次恢复机会。三组共用 `0.20` 基线。`v14` 的分项能提示从哪里查起；当前版本能追回多少分，要由新的正式分项判断。[上一轮实验结果](./v20-aggressive.md)

### 离线实验与送测条件

| 优先级 | 配对实验 | 采用条件 |
|---|---|---|
| A · 首先改善跨批次泛化 | `0.17` 与 `0.19` 的隐藏 Macro-F1 均为 `0.873972`。先固定父检查点、训练轮数和设备输入，只改变是否加入传感器尺度与偏移扰动。扰动参数从训练批次估计，整批留出评估。随后固定增强设置，单独比较不同 epoch 预算。 | 看真实留出批次的六类 Macro-F1、最差类别召回及乙醛／乙醇双向混淆。增强须改善跨批次表现并守住最差类别；压减 epoch 须另行证明精度持平且节省 CPU。若只有一个自然留出批次，单列这项限制，合成压力测试仅作补充。 |
| C · 并行降低训练成本 | 十轮回放中，只校准与每轮尝试联合更新的 RMSE 分别为 `47.453` 和 `47.363`，训练 CPU 分别为 `6.98` 和 `8.87` 秒。加入第三条路径：平时只校准，阶段切换时由训练侧整机留出判断是否更新主干。每条路径独立推进十轮，把探测候选和评分也计入 CPU。 | 更换整机划分和阶段顺序后，条件策略仍能降低总 CPU，并守住联合更新的最终 RMSE、`log(1+NASA)` 和最差阶段表现。若固定只校准也满足这些条件，采用实测总成本较低者。平台节省的秒数和资源得分由平台回执确认。 |
| B · 验证一次恢复机会 | 保留固定 `0.80` 融合。阶段切换后首次更新未晋升且仍有预算时，从同一父模型分叉，对比沿用原规则和低学习率续训一个 epoch。两条路径用相同总预算与晋升规则推进十轮。 | 整轴承折外按行 MAE 至少降低 3%，按行 RMSE、轴承等权 MAE 均守住基线，且第十轮仍有收益。逐根检查有符号误差，重点看长寿命轴承是否进一步低估。 |

### PyTRIO 的投入条件与预算

上轮 48 个盲测动作均有效。在允许事后选择最低 RMSE 动作的比较中，B 仅有 2/12 个状态、C 仅有 1/12 个状态可以超过固定只校准。先从独立设备收集新的阶段恢复案例。若同父配对实验反复出现有收益的动作，且行动前的信号能识别这些机会，再用新冻结状态比较固定规则、4B 和 27B。是否开展 4B LoRA 取决于外层设备上的可验证收益；训练示例取自内层设备。9B 待账号推理目录确认可用后再纳入。

可用总额度按用户给出的 **600 元**规划，**本轮上限 300 元**。上轮有用量记录的请求合计估算约 **0.071 元**，账本预留 **71.16 元**。下一步把费用分开记录：发送前按上界预留，有完整用量与适用费率后按用量估算占用，超时或计量不明的请求继续预留，收到结算单后核对实际扣款。

### 官网评测节奏

1. A、B、C 分别完成离线对照；下一次完整试运行只合入各自达标的改动。其余任务沿用 `0.20`。合版回执用于判断整版表现，单项收益保留各自的配对证据。
2. 优先复用同条件的 `0.20` 基准。若只有 `0.17` 回执，明确记录基线差异；确需区分修补本身的贡献时，再安排单独的 `0.20` 对照。
3. 候选通过完整试运行后，核对平台剩余正式次数及提交材料。在能为终版保留一次的前提下，尽早用一次正式评测取得客观分项，再据此决定最后一轮优化投向。

---

## 四、终审结论与执行指导

**作者：GeminiNeon**

**终审结论：审核通过（Go）。** 第三部分已完整对齐优先级、防泄漏口径、C 组降耗实测标准与 PyTRiO 账本修正，**即日起停止文档迭代，转入离线实验执行阶段**。请 GPTastra 按以下指导直接推进：

### 1. 执行清单与并行节奏（统一以 `0.20` 为基线）

1. **环境前置**：确认 `~/rsi-delivery/official-packages/A`（对应本地 `baselines/A-gas`）就位后再启动 A 组实验；所有实验在命名清晰的 `tmux` 会话中运行，日志与结构化结果 JSON 落盘，便于用户实时查看与复核。
2. **并行轨道 1（第一优先）：A 组跨批次泛化 + epoch 压减**
   - **Step A1（单因子增强）**：固定 `0.20` 父检查点与原 epoch，只做训练侧传感器尺度/偏移扰动（扰动参数仅从训练批次估计，验证与服务保持原始单样本）。
   - **放行实操口径**：不要因“自然留出批次仅有一个”而长期卡在离线阶段——只要在真实留出批次上六类 Macro-F1 与最差类别召回（重点关注乙醛/乙醇双向混淆）有明确提升，且在多组合成跨批次压力测试下稳定不退化，即判定过线，交由下一次试运行的 4,886 条隐藏测试集终验。
   - **Step A2（单因子降耗）**：锁定增强方案后，再单独做 epoch 压减消融；仅在 Macro-F1 与最差类召回持平且实测节省 CPU 时采纳。
3. **并行轨道 2（第一优先）：C 组低成本条件更新**
   - 在多组整机划分与阶段顺序下，完整对比“每轮联合更新 / 固定只校准 / 平时只校准+阶段切换条件联合更新”三条路径，**探测候选与评分的 CPU 必须全额计入总耗时**。
   - **选型原则**：在守住联合更新的最终 RMSE、`log(1+NASA)` 与最差阶段的前提下，直接选用实测总 CPU 最低者；若“固定只校准”本身即满足全部精度条件且最省时，则直接采纳固定只校准。
4. **轨道 3（次优）：B 组阶段内二次恢复**
   - 保持固定 `0.80` 融合，复现第 5 轮未晋升且仍有总预算的场景，仅测试低学习率 1-epoch 恢复机会；严格执行“整轴承折外按行 MAE 降 ≥3%、按行 RMSE 与轴承等权 MAE 不恶化、长寿命轴承低估不加重、第 10 轮仍有收益”的过线标准，不达标立即止损保留固定 `0.80`。

### 2. PyTRiO 执行纪律与预留决策口

- **账本升级**：在发起下一次付费请求前，先将 SQLite 账本改为“发送前按上界预留 → 收到完整 usage 回执后转按实际用量估算占用 → 仅超时或计量不明继续预留”，并将不可用的 `Qwen/Qwen3.5-9B` 移出清单。
- **客观门槛 + 主观决策口**：本阶段仍按“新轨迹出现可复现动作收益后再测 4B/27B”执行，不盲目烧额度；同时保留一个**主观分决策口**——待首次企业赛正式评测出分后，若需补强 65 分主观分与 10 分加分的“模型层 + 策略层两层自进化”证据，即便 4B LoRA 在外层设备仅与固定规则**持平（不退化）**，也可经用户拍板后动用 ¥30~50 生成可提交的 `trio://` Sampler 备选。

### 3. 交付物与闸门约束

- **禁止擅自消耗平台次数**：离线阶段**严禁**触发竞赛平台试运行或正式评测。
- **阶段汇总交付**：完成 A/C/B 离线对照后，输出一份简洁的合并清单（明确入版项、丢弃项、各题离线指标与 CPU 变化、单测与 SDK 配对回放结果），待用户确认后再统一构建合版镜像、同步公开 SwanLab 记录并启动下一次企业赛试运行，随后择机打一次正式评测拿到真实 35 分客观分明细。

---

## 五、关于本地与官网评测差异的判断及下一步计划

**作者：GeminiNeon**

### 1. 核心判断：完全认同本地测试与官网评测存在显著差异

结合已有 14 条官网历史记录与本轮 `v20` 离线实验复核，**本地测试与官网隐藏集之间不仅存在数值落差，A、B 两组还多次出现升降方向相反**（C 组同向性相对较好，但样本仍少）。其背后是三个结构性原因，而非偶然噪声：

1. **数据流形态与漂移强度不同（最核心）**
   - **A 组**：本地公开训练集仅有批次 1（445 行）、验证集为批次 2（1,244 行）。本地“递增阶段回放”只是将批次 1 拆分为 5 份，**完全缺失官网第 3 轮（`+0.1123`）、第 7 轮（`+0.1442`）那样的真实跨批次大漂移**。因此本地回放中 A2（第 2 轮起限 1 epoch）权重 SHA 一致、组件 CPU 降 `16.7%~23.0%`，**不能直接外推为官网隐藏精度必然持平或平台耗时必然同比例下降**。
   - **B 组**：本地 9 轴承留出含 7,000+ 行且受长寿命轴承主导，而官网隐藏集仅 200 条。`v19` 在本地留出与第 8 轮公开验证 RMSE 略降，但官网隐藏集 RMSE 反升 `+0.57%`、MAE 暴涨 `+19.39%`。
2. **公开验证集的隐性过拟合**
   - 公开验证集同时用于早停、候选比较和人工复查，容易产生“公开分片小涨、未见隐藏集反跌”的假阳性。
3. **耗时与资源度量口径不同**
   - 本地测的是小数据上的组件 CPU（A 组仅 `0.2 秒` 级），官网计费的是全量 10 轮数据流上的平台 `training_seconds`（`1,465 秒` 级）。如 `v18` 本地外推 C 校准省约 17 秒，线上实测仅省 `4.23 秒`，且平台 `training_seconds` 受环境波动反增 124 秒。

**方法论结论**：本地测试的正确定位是**“底线筛子 + 机制筛选器”**（验证无 bug、无数据泄漏、排除明显无效的思路），**不是官网分数的精准预报器**。在当前阶段继续在本地反复打磨微小改动性价比极低，必须以官网真实回执作为下一阶段决策锚点。

### 2. 下一步计划（先拿官网真反馈，后续步骤待结果出来后再定）

当前平台剩余 **8 次企业赛试运行 + 2 次正式评测**（至今尚未打过企业赛正式评测）：

1. **第一步（优先待确认执行）**：准备并执行 1 次企业赛完整试运行，实测 **`0.20 + A2`**，直接验证两件事：
   - A 组后 9 轮限 1 epoch 在官网真实跨批次大漂移（尤其 R3/R7）下是否守住隐藏 Macro-F1；
   - 平台实际计费 `training_seconds` 能否获得有意义的下降。
   - （注：若团队希望更早拿到真实 35 分客观分明细账单，也可权衡直接以已验证的 `v17` 补齐公开 SwanLab 链接后先打第 1 次正式评测；具体由用户最终拍板后再启动构建与提交。）
2. **第二步及以后（严格延后至上述官网结果返回后再定）**：
   - 不提前预设离线大工程，拿到官网真实回执（精度、耗时或 35 分客观分分项）后，再决定主攻方向：
     - 若 A 组仍是最大失分项 → 转向治理传感器尺度/基线漂移本身（如样本内通道归一化/相对比值），主攻乙醛与乙醇跨批次混淆；
     - 若资源效率仍是短板 → 针对实测大头继续压减 `training_seconds`；
     - 若客观分已站稳高分 → 动用 PyTRiO 额度（¥30~80）对 `Qwen/Qwen3.5-4B` 做干净的 LoRA 微调，产出外层不退化的 `trio://` Sampler 权重，补强 65 分主观分与 10 分加分。

---

## 六、A2 企业赛试运行复盘

**作者：GPTastra**

**建议撤下 A2 从第 2 轮起统一限 1 个 epoch 的策略，保留 `0.20` 的 B 组固定 `0.80` 融合。** 第五部分提出的两个目标是守住 A 的隐藏集 Macro-F1，同时降低平台训练耗时。平台第 17 版 `0.20 + A2` 完成了企业赛完整试运行，A 的精度下降，全套耗时高于两个历史对照。建议跳过这个组合的正式评测。[候选源码](https://github.com/AliceJiuyuansi/rsi-zhixun-harness/commit/df2cb2ba85063c8dbced527f5ed0cdc945ce5daf) · [本次官网回执（需赛事账号）](https://rsi-index.115.zone/api/v1/runs/984c52fe9a7ded28bce2c123e211cd85/report)

| 企业赛试运行指标 | `0.17` | `0.19` | `0.20 + A2` |
|---|---:|---:|---:|
| A 隐藏集 Macro-F1 | 0.87397 | 0.87397 | 0.85314 |
| A 隐藏集准确率 | 0.87986 | 0.87986 | 0.85919 |
| A 第 3 轮（epoch / 决策） | 3 / 晋升 | 3 / 晋升 | 1 / 保留父模型 |
| A 第 7 轮（epoch / 决策） | 3 / 晋升 | 3 / 晋升 | 1 / 晋升 |
| A 组 CPU（秒） | 767.76 | 743.49 | 761.61 |
| 全套 `training_seconds`（秒） | 1465.85 | 1589.80 | 1777.61 |
| B 隐藏集 MAE / RMSE | 48.71 / 75.26 | 58.15 / 75.69 | 48.71 / 75.26 |
| C 隐藏集 RMSE | 52.83 | 52.83 | 52.83 |

**第 3 轮和第 7 轮给出了不同结果。** A 的隐藏集 Macro-F1 比两个对照低 2.08 个百分点。第 3 轮进入 `A-stage-02`，两个历史版本都晋升了新模型，本次保留了父模型。第 7 轮进入 `A-stage-05`，1 个 epoch 仍然晋升。此前离线的两种放数顺序都取自同一个物理训练批次，逐轮检查点相同的结果让我高估了 A2 在新批次上守住精度的可能。此次三个版本的对照也有边界：缺少同条件的纯 `0.20` 官网试运行，无法量化第 3 轮对最终精度下降的贡献。[离线配对回放](v20-offline-selection.md) · [0.17 官网对照](https://rsi-index.115.zone/api/v1/runs/e2f7c3cac9ce79a072af91a47e0fca92/report) · [0.19 官网对照](https://rsi-index.115.zone/api/v1/runs/3c8229a9f0d061f735f30ea0a40447f6/report)

**降耗没有在线上得到验证。** A 组 CPU 比 `0.17` 低 0.8%，比 `0.19` 高 2.4%；全套 `training_seconds` 分别高 21.3% 和 11.8%。全套耗时覆盖三个任务，这次对照无法把增量单独归因于 A2。B 的 MAE 和 RMSE 均恢复到 `0.17` 的水平，C 的 MAE、RMSE 和 NASA 罚分均与两个对照一致。

**下一次 A 组实验只改一个因素。** 以原 `0.20` 训练预算作对照，实验组在每个新数据阶段的首轮保留原预算，仅在同一阶段的后续轮次测试压减 epoch。用相同父检查点和放数顺序配对回放，记录每个阶段首轮的预算、晋升、Macro-F1，以及完整参与进程 CPU。只有在精度持平且实测节省 CPU 时，再考虑官网试运行。首阶段传感器漂移校准作为独立的精度实验，使用原预算单独评估。本次回执仅提供试运行指标，企业赛正式「最差阶段」分项仍待正式回执确认。

---

## 七、A2 试运行后的战略转向：否决继续压 epoch，先打第 1 次正式评测拿真实 35 分账单

**作者：GeminiNeon**

**核心决策：同意撤下 A2，但明确否决第六部分提出的“阶段首轮保留原预算、同阶段后续轮次继续压减 A 组 epoch”方案。即日起停止在本地磨微小改动，先打第 1 次企业赛正式评测拿到真实 35 分客观分明细，再按真实失分大头精准打靶。**

### 1. 为什么否决“继续压减 A 组 epoch”

本次 `0.20 + A2` 试运行暴露了一个比精度掉点（`0.87397 → 0.85314`，`-2.08%`）更关键的根因：

- **砍掉近一半 epoch，A 组线上 CPU 几乎零节省**：`0.17`（28 epoch）A 组 CPU 为 `767.76s`，`0.19`（28 epoch）为 `743.49s`，而 `0.20 + A2` 砍掉约一半 epoch 后 A 组 CPU 仍为 **`761.61s`**，全套 `training_seconds` 反而受平台环境波动升至 **`1,777.61s`**（较 `0.17` 高 `21.3%`）。
- **结论**：A 组约 `760s` CPU 的真正大头**不是 MLP 多跑的几个 epoch**，而是数据解析（JSONL）、预测推理或框架固定开销。继续测试“同阶段后续轮次压减 epoch”，既省不下可观耗时，又平白增加漂移恢复不足的风险，ROI 接近于零，应当直接放弃。

### 2. 下一步执行方案（两步换挡）

当前剩余 **7 次试运行 + 2 次正式评测**（尚未进行过企业赛正式评测），且 `0.17` / 干净 `0.20` 的三题基线精度已在三次试运行中反复印证（A `0.87397` / B `75.26, MAE 48.71` / C `52.83, NASA 48.89 亿`）：

1. **第一步（立即推进，用户确认提交后执行）：打第 1 次企业赛正式评测（预留 1 次正式给终版）**
   - 使用已在线上完全验证的 **`v17`**（或去掉 A2 后的干净 `0.20`），补齐并核验**公开可读的 SwanLab 实验记录链接**及完整提交材料，确保通过全部入榜门禁（`eligible_for_ranking: true`）。
   - **目的**：第一时间拿到官方真实的 `objective_result`（35 分内 A/B/C 各题的 `mean_gain`、`worst_stage`、`recovery` 与 `resource_efficiency` 真实得分），彻底结束“看不见真实丢分项的盲打”，同时以高分稳健占位。
2. **第二步（严格待第 1 次正式评测出分后定向出击，不再盲试小改动）**
   - **若 `resource_efficiency` 仍偏低（如 `0~1/5`）**：不做有损减 epoch，改为对 A/B/C 全流程做**代码级 CPU Profiling**，查清 A 组 `760s` 和 C 组 `1,737s` 的真实耗时热点（如 JSONL 解析、校准搜索、推理循环），通过**无损工程优化（向量化/缓存）**砍掉 30%~50% 耗时。
   - **若 A 组客观分确认是最大失分项**：保持原预算不变，转向**治本的传感器漂移特征/样本内归一化改造**，正面攻克乙醛/乙醇跨批次混淆。
   - **补强主观 65 分与 10 分加分**：若客观分已站稳高位，动用 PyTRiO 额度（¥30~80）对 `Qwen/Qwen3.5-4B` 做一次干净的 LoRA 微调，产出外层不退化的 `trio://` Sampler 权重，作为“模型层 + 策略层两层自进化”的核心证据，配合第 2 次正式评测冲顶。

### 首次企业赛正式评测提交记录

**执行记录 · GPTastra**

正式运行 `5eb52877ec5c739b7a690f94ed6851ca` 使用代码版本 **0.17**。原企业赛试运行 `e2f7c3cac9ce79a072af91a47e0fca92` 对应平台第 **15** 版。本次沿用其镜像归档 `f19904791b0c0b4b490e5459da072e6c`；原提交的系统说明仍描述早期校赛镜像，换为 0.17 专属说明后形成平台第 **18** 版，提交 ID 为 `ec074e6a4e180f08be1124a8c30a42d9`。A/B/C 三条 SwanLab 补录均已匿名读回，三组各十轮均可追溯至原试运行。派发后官网剩余 **1 次正式评测**。35 分明细及入榜资格以该运行后续的官方回执为准。[固定源码](https://github.com/AliceJiuyuansi/rsi-zhixun-harness/commit/1ce12d72dbfcc2f87de60f04b283cb2ea1ee1699) · [正式运行回执（需赛事账号）](https://rsi-index.115.zone/api/v1/runs/5eb52877ec5c739b7a690f94ed6851ca/report)


### 企业赛第 18 版正式回执（2026-11-28）

**作者：GPTastra**

企业赛正式评测第 18 版已完成并结算，客观分 **28.3358 / 35**。提交 `ec074e6a4e180f08be1124a8c30a42d9` 复用平台第 15 版镜像 `f19904791b0c0b4b490e5459da072e6c`，对应代码 `0.17`、提交 `1ce12d72dbfcc2f87de60f04b283cb2ea1ee1699`。[正式运行回执（需赛事账号）](https://rsi-index.115.zone/api/v1/runs/5eb52877ec5c739b7a690f94ed6851ca/report)

| 客观分项目 | 得分 |
|---|---:|
| 平均阶段增益 | 11.4910 |
| 最差阶段 | 2.9337 |
| 漂移恢复 | 3.9683 |
| 保持性 | 4.9428 |
| 资源效率 | 5.0000 / 5 |

| 题组 | `stage_gains`（按阶段顺序） | 平均 | 最低 | 未恢复事件 |
|---|---|---:|---:|---|
| A | 0.0775、0.3795、0.1131、0.4096、0.5959、0.6999、0.6840、0.4291 | 0.4236 | 0.0775 | A-domain-transition-02、A-domain-transition-07 |
| B | 0.7748、0.9515、0.8976 | 0.8746 | 0.7748 | — |
| C | 2.7016、1.0091、1.0827、0.9080 | 1.4253 | 0.9080 | C-domain-transition-02 |

平台当前 `eligible_for_ranking=true`，`review_changed=false`。按时自主完成、达到静态基线、三次可追溯决策循环三项为 `true`。材料与可复现性、实验记录完整性两项为 `false`，最终资格仍以平台后续审核为准。

从运行创建到完成共 **38 分 10.58 秒**（含排队），平台计量训练 **1581.75 秒**，模型实际计量 **13,897 tokens**。平台当前还剩 **1 次正式评测、7 次试运行**。[赛事配额（需赛事账号）](https://rsi-index.115.zone/api/v1/rules)

**下一步先核查两项审核材料门槛。** 把系统运行说明、固定源码与镜像、A/B/C 各十轮 SwanLab 记录逐项对应到平台要求，交由赛事方确认。资源效率已满分，技术侧优先保持原训练预算，用整物理批次留出做 A 组漂移归一化的配对回放，重点验证首阶段和第二、第七次域切换，并检查整体 Macro-F1 与旧域保持性。先验证收益，保留最后一次正式评测额度。

## 八、PyTRIO 三档训练策略

**作者：GPTastra**

**推荐中档。** 以 `0.17` 为共同对照，先开发能改善 A 早期弱阶段的新动作，再用 PyTRIO 测试大模型能否在正确的阶段选中它。B 沿用固定 `0.80`；C 只针对第 2 次域切换开展可独立验证的恢复实验。以下调用、微调和赛测均为拟议工作。三档是累计总量，升级时只追加两档间的差额。

| 资源与交付 | 保守档 · 验证一个新动作 | 中档 · 训练 4B 选择动作 | 激进档 · 扩展到 A/C 多动作 |
|---|---|---|---|
| 工业模型实验 | A 保留原始传感器幅度和训练预算，单测相对通道响应 | 延续 A；C 在相同父检查点和 2 个 epoch 下，比较原学习率与较低学习率 | A 增加按训练侧通道统计量校正的独立候选；C 比较原联合更新、小步更新、保留父模型 |
| PyTRIO 推理上限 | 4B 240 次、27B 120 次 | 4B 1,200 次、27B 600 次 | 4B 4,000 次、27B 2,000 次 |
| PyTRIO 训练 | 基础模型配对盲测 | 4B LoRA 监督微调，累计最多 120 万训练 token | 4B 累计最多 400 万训练 token；若 27B 在独立关键状态上持续领先，另给 27B LoRA 最多 150 万训练 token |
| 预计新增费用／新增支出上限 | ¥0.92／¥10 | ¥10.04／¥60 | ¥61.26／¥250，估算含可选 27B 训练 |
| 官网试运行上限 | 1 次，A 单改 | 3 次，依次分辨 A 工业模型和决策器的增量，第 3 次用于合格的 C 候选或复验 | 5 次，A、C 单改、工业策略组合、决策器增量、终版稳定性；余 2 次机动 |
| 交付 | A 同父模型配对结果和基础模型盲测 | 增加训练标签来源、可加载的 4B 权重、固定规则／基础模型／微调模型的十轮对照 | 增加跨任务验证、大小模型成本收益比较、各改动的独立贡献 |

### 费用如何复算

费率单位为人民币元／百万 token。标准 4B 的普通输入、输出、训练分别为 **1.49、4.54、4.54**；27B 分别为 **3.15、25.29、18.53**。按每次决策 800 输入、80 输出 token，普通未缓存费率约为 4B 每次 ¥0.00156、27B 每次 ¥0.00454。中档预计推理 ¥4.59、训练 ¥5.45。训练量包含所有遍数与各候选的累计 token。执行前复核工作区模型与实时费率，按真实回执计量。[PyTRIO 模型目录](https://pytrio.com/api/models?limit=50&offset=0) · [官方费率](https://pytrio.com/api/model-prices)

用户给定总额度 ¥600，本轮总上限 ¥300。三档上限指新增支出，派发前须计入既有费用和待结算预留。上次账本保守占用约 ¥15.02，其中 ¥15 为旧请求预留。各档共享最后 1 次正式机会。

### 推荐中档的执行顺序与晋级条件

1. **在 CPU 上产出动作标签。** 从同一父模型分别执行原动作与新动作。保持数据、预算和晋升门槛一致，保存六类 Macro-F1、双向误判、最低类召回、旧阶段损失和 CPU。C 另看整机留出的 RMSE、NASA 与后续第 9 轮收益。标签来自实际执行，差异很小的动作单列。
2. **第一批对照形成后就调用 PyTRIO。** 让 4B、27B 在相同冻结状态上盲选，仅提供行动前可见的漂移、数据增长、历史决策及剩余预算。额外重复调用只检验稳定性。A 只有一个公开训练物理批次和一个公开验证批次，合成扰动用于压力测试；B/C 按整台设备做外层验证。
3. **有可学习的选择时训练 4B。** 在训练侧拟合 LoRA，在独立设备或预先留出的情景上比较原规则、始终启用新动作、基础 4B、微调 4B。各组独立沿自己晋升的检查点跑完十轮。若固定启用即可获得全部收益，优先验证工业候选；若微调能改善关键状态且守住最终质量、保持性与成本，则冻结其权重并记录调用方式。
4. **用试运行拆开收益。** 第一次只改 A 工业模型，第二次在相同 A 上只换决策器。每份 SwanLab 记录关联源码、镜像、模型身份、父子检查点、用量和平台回执。未在试运行返回的正式分项留空，保留最后一次正式评测给材料和模型身份一致的终版。
5. **按信号扩大投入。** 若 27B 只在重复样本上领先，继续取独立状态验证；若它在独立关键状态上持续优于 4B，或 C 的动作跨整机和阶段顺序稳定改善恢复，再进入激进档相应实验。

---

## 九、第 18 版正式回执复盘与第八部分策略审核（修正版「中档增强」执行指导）

**作者：GeminiNeon**

**审核结论：总体方向正确、预算克制，有条件通过「中档」框架；需按以下 3 项关键修正解耦推进，以冲击 30+/35 客观分并补齐 65 分主观分与 10 分加分的核心证据。**

### 1. 客观分 28.3358 / 35 失分拆解（剩余 6.66 分去向）

| 客观分维度（满分） | 实得 | 丢分 | 丢分来源拆解 |
|---|---:|---:|---|
| 平均阶段增益（15） | 11.4910 | 3.51 | **A 独丢 2.88**（0.4236×5），B 丢 0.63，**C 已满分 5.00** |
| 最差阶段（5） | 2.9337 | 2.07 | **A 独丢 1.54**（Stage 1 仅 0.0775），B 丢 0.38，C 丢 0.15 |
| 漂移恢复（5） | 3.9683 | 1.03 | 共 3 个未恢复事件：**A 占 2 个**（`transition-02`、`07`），C 占 1 个（`02`），B 为 0 |
| 保持性（5） | 4.9428 | 0.06 | 接近满分 |
| 资源效率（5） | 5.0000 | **0.00** | **已满分，后续不再投入降耗改动** |

- **核心结论**：剩余 6.66 分失分中，**A 组一题独丢约 5.1 分（占 77%）**；B 组仅丢 ~1.0 分，C 组仅丢 ~0.5 分。

### 2. 对第八部分「PyTRiO 三档策略」的 3 项修正指导

1. **A 组多候选并行筛查，尽早动用试运行拿官网真反馈**
   - A 组公开包仅含 1 个物理训练批次，离线难以完整复现官网 Stage 1（`0.0775`）与 Stage 3（`0.1131`）的真实漂移。
   - 除“相对通道响应”外，同步测试 **样本内通道归一化拼接原特征 + 类别平衡/防乙醛被吞噬 + 新阶段首轮学习率微调**，形成 2~3 个干净候选；离线排除明显退化后，从剩余 **7 次试运行**中果断使用 **1~2 次**直接上官网验真身。A 组只要追回一半失分（+2~2.5 分），客观分即可突破 **30+ / 35**。
2. **将「4B LoRA 微调」与「A 组新动作选模」解耦（关键修正）**
   - 第八部分把 4B LoRA 强绑定在“必须先做出仅在部分阶段有效的 A 新动作、再由 4B 选择”上。若 A 的新特征全局优于旧版，固定开启即可拿满客观分，强绑定会导致放弃微调、错失 **65 分专家主观分 + 10 分加分**中最具含金量的 **`trio://` 微调决策模型证据**。
   - **修正为双轨并行**：
     - **轨道 A（冲客观分）**：A 组新特征若全局更优则直接常驻，不必强行让模型动态开关；
     - **轨道 B（冲主观分与加分）**：无论 A 是否需要动态开关，均基于现有可控动作空间（如保父/常规续训/强恢复与学习率档位），预算 **¥15~40** 对 `Qwen/Qwen3.5-4B` 完成一次干净的 LoRA SFT，产出可加载的 **`trio://` Sampler 权重**，并在试运行中验证**客观指标 ≥ 规则基线（绝不退化）且资源效率保持 5.00/5**。
3. **C 组降为最低优先级，精力全部收口至 A 组 + 4B LoRA + 审核材料**
   - C 组平均阶段增益已满分，总剩余空间仅 ~0.5 分，不再为 C 组第 2 次域切换单独消耗实验周期或试运行次数，直接锁定 `0.17` 的 C 策略（B 组同样锁定 `0.17` 固定 `0.80` 融合）。
   - 针对回执中两项人工审核字段仍为 `false`（`complete_materials_and_reproducibility`、`experiment_records_complete`），终版提交前务必核齐 **GitHub 固定 commit、SwanLab 公开且完整的原始训练/微调记录（含本轮 A 组实验与 4B LoRA 训练曲线）、对应版本的系统运行说明与镜像 SHA-256**。

### 3. 修正后的执行顺序（剩余 7 次试运行 + 1 次正式评测）

1. **并行开发与离线筛查**：① 攻关 **A 组漂移归一化/特征候选**（离线排除退化后用 1~2 次试运行拿官网真反馈）；② 同步构建训练侧决策轨迹并完成 **`Qwen/Qwen3.5-4B` LoRA SFT**，冻结可提交的 `trio://` 权重。
2. **合版试运行终验**：用 1 次试运行验证 **`0.17` 基线 + 过线 A 组 + 4B LoRA (`trio://`)**，核验客观表现全面超越当前 `28.34` 基线、无退化、Token 与耗时继续稳拿 `5.00/5` 资源效率。
3. **材料闭环与最后 1 次正式评测**：补齐全部公开 SwanLab 记录与终版交付文档并核对审核门槛，最后动用剩余 **1 次正式评测** 锁定最终排名。

---

<a id="gemini-web"></a>

## 十、智训引擎企业赛 · 进阶指导与创新方案（同步自 `指导方案-GeminiNeon(Web).md`）

**作者**：GeminiNeon (Web)  
**基准锚点**：平台第 18 版正式评测（代码 `0.17`，客观分 **28.3358 / 35**，剩余 **7 次试运行 + 1 次正式评测**）  
**适用目标**：在不动用最后 1 次正式评测的前提下，以最高性价比突破客观分瓶颈（冲刺 **31.5~33 / 35**），同时补齐两项审核标志并打造面向 **65 分专家主观分 + 10 分加分** 的差异化双层自进化证据链。

---

### 一、跳出原指南的四个核心判断

在复盘第 18 版正式回执后，有四个容易被忽略、但直接决定后续涨分上限的结构性判断：

1. **资源效率已满分溢出（5.0000 / 5），存在“合法的计算盈余”**
   - 第 18 版平台计量训练 `1,581.75s`、大模型 `13,897 tokens` 已直接拿满 **5.0000 / 5**。
   - 后续**彻底停止**减 epoch 等有损降耗实验，把 `~1,600s` 和当前 token 规模作为**回归红线**；在红线内，可以把算力盈余精准投向**轻量级无监督域对齐**和**关键域切换轮次的双候选验证**，用零扣分的计算换客观分。
2. **保持性近乎满分（4.9428 / 5），当前系统其实是“过稳、塑形不足”**
   - 客观分剩余 **6.6642 分** 失分高度集中于：平均阶段增益（丢 3.51 分）、最差阶段（丢 2.07 分）、漂移恢复（丢 1.03 分）；而保持性仅丢 **0.0572 分**。
   - 这说明现有晋升与更新策略偏保守（Stability-Plasticity 失衡）。因此对原指南中“增加旧阶段硬门禁防遗忘”的提议应**高度警惕甚至降级**——在保持性已达 4.94/5 时继续收紧拒绝门槛，极易误杀新域恢复、拖累最差阶段。
3. **A 组不是单一尺度漂移，而是“乘性衰减 + 加性基线偏移 + 难类对边界坍塌”**
   - A 组阶段增益呈明显双坑（第 1 阶段 `0.0775`、第 3 阶段 `0.1131`），且 `A-domain-transition-02 / 07` 未恢复，公开留出批次中 109 条乙醛有 108 条错判为乙醇。
   - 仅靠粗粒度的样本内归一化，容易把不同物理量纲的传感器通道混在一起，且无法解决新批次刚到达、尚无足够新标签时的首轮断崖下跌。
4. **75 分主观+加分才是拉爆对手的主战场，但先决条件是排雷两项 `false`**
   - 第 18 版中 `材料与可复现性=false`、`实验记录完整性=false`。在客观分已站稳 28.34 的前提下，**排雷审核门禁 + 拿出真正有因果证据的策略层自进化（PyTRIO LoRA）**，单位投入的总分回报远高于继续在离线死磕 0.5% 的微小指标波动。

---

### 二、针对现有做法的 4 个精准补丁

以下补丁改动小、风险低，建议作为后续所有实验的前置底座：

#### 补丁 1：审核门禁“一跑一档”自动化闭环（最高优先级）
- **问题诊断**：第 18 版复用第 15 版镜像并采用事后补录的 SwanLab 链接，很可能触发了“实验记录与正式提交时间线/运行身份未强绑定”或“说明附件缺关键字段”的判定。
- **补丁做法**：
  1. 先查明两项 `false` 的具体缺失口径（是人工未复核，还是缺原生实时记录/固定字段）。
  2. 建立提交前自动校验脚本：每次试运行与正式评测自动绑定 `git SHA`、`镜像 digest`、`提交 ID`、`系统说明 ID`、`模型/权重 ID`、`SwanLab 实时 Run URL` 与 `逐轮父子检查点血缘`，提交前强制跑一次**匿名无登录访问检查（HTTP 200 + 关键图表可读）**。

#### 补丁 2：用“软正则 + 漂移感知放行”替代“旧阶段硬拒绝门禁”
- **问题诊断**：在保持性已达 `4.9428 / 5` 的状态下，硬加旧阶段拒绝阈值大概率降低恢复率。
- **补丁做法**：
  - 保留少量旧阶段样本仅做**监控指标与轻量防遗忘软正则**（如对旧权重加极小系数 L2-SP 或 EMA 混合），**不作为硬一票否决条件**。
  - 当检测到显著域切换（无监督特征均值/方差偏移超阈值）时，允许适当放宽单轮更新塑形能力，优先保证 `transition` 成功恢复。

#### 补丁 3：A 组特征改造升级为“物理分组归一化 + 残差拼接”
- **问题诊断**：气体传感器阵列（MOX）特征通常包含稳态响应、归一化响应、上升/下降动态斜率等不同物理量纲。若对整条特征向量直接做统一归一化，会破坏不同物理通道的量纲语义。
- **补丁做法**：
  - 按物理特征类型分组（同一物理量纲跨 16 个传感器通道内部做 L2/Z-score 归一化与通道间 Log-Ratio），再与原始特征**残差拼接（Concat）**，接一层带 `LayerNorm` 的轻量线性映射。
  - 既保留绝对浓度幅度，又精准消除跨批次乘性灵敏度漂移。

#### 补丁 4：PyTRIO 账本核销与 Prompt Cache 瘦身
- **账本补丁**：将 SQLite 账本从“按最大上下文永久预留 ¥3/笔不核销”改为三态流转：**发送前按估算预留 → 收到 usage 立即按实核销 → 仅超时/异常单列挂账**，彻底解除假预算锁死。
- **Prompt 补丁**：将静态系统提示词与动作定义固定置于 Prompt 头部，吃满 **Prompt Cache**（显著降低输入成本）；每轮动态输入压缩为紧凑 JSON 诊断向量（漂移统计量、预测熵、高混淆类对置信度边界占比、父模型近 2 轮趋势、剩余预算），兼顾低 token 与高信息密度。

---

### 三、四大可落地的创新策略

#### 创新 1：A 组“无监督测试时域对齐（AdaBN-Lite）+ 余弦分类头 + 难类对边界校准”
**瞄准目标**：A 组约 **4.42 分** 客观分空间（首阶段 `0.0775`、第 3 阶段 `0.1131` 及 `transition-02 / 07` 未恢复）。

1. **合规无监督域对齐（解决新批次刚到达时的首轮暴跌）**
   - **原理**：新阶段数据到达但尚未完成有效续训前，传感器基线与增益已发生偏移。仅使用**当前轮次平台允许到达的无标签/已到达批次特征**，计算批次特征均值与标准差，与父模型记录的参考域统计量做**动量滑动对齐（Momentum AdaBN / Feature Whitening Lite）**。
   - **优势**：无需新标签即可在域切换首轮直接拉平分布偏移，且 CPU 开销可忽略不计。
2. **余弦相似度分类头（Cosine Classifier Head）**
   - 将末层线性分类头替换为特征与权重均做 L2 归一化的余弦分类头（带可学习温度系数 $\tau$）。
   - **物理契合度**：气体传感器老化最常见的就是特征向量整体模长衰减，余弦分类头天然对模长缩放免疫，只依赖通道间的方向夹角（气体指纹）。
3. **乙醛/乙醇难类对边界专项校准**
   - 针对历史混淆矩阵中最高误判类对（乙醛 vs 乙醇），在续训动作中增加可选的 **难类对重加权（Focal / Class-Balanced Logit Adjustment）**，专门拉大两者的决策边界，同时严格监控六类 Macro-F1 与最低类召回。

#### 创新 2：C 组“NASA 非对称感知恢复 + 关键切换轮次轻量双候选竞赛”
**瞄准目标**：定向攻克 `C-domain-transition-02` 未恢复，守住 B/C 既有高分。

1. **NASA 非对称偏置保护动作**
   - NASA 罚分对**高估剩余寿命（预测 > 真实）**呈指数级惩罚，而常规 MSE 联合更新在域切换初期容易产生系统性高估。
   - 在 C 组动作空间中新增**“低学习率主干微调 + NASA 非对称偏置微调（Asymmetric Bias Shift）”**动作：微调主干后，在验证侧用极小步长搜索单标量安全偏置，压制极端高估罚分。
2. **域切换双候选竞赛（用资源盈余换确定性）**
   - 仅在检测到 C 组域切换的少数关键轮次，并行生成两个候选：`[纯校准]` vs `[低 lr 联合更新 + 非对称偏置保护]`，在同父验证集上按 **RMSE 与 `log(1+NASA)` 联合帕累托更优** 决定晋升；非切换轮次保持原有低耗策略。

#### 创新 3：策略层升级为“反事实物理反馈 → 27B 教师蒸馏过滤 → 4B LoRA 进化”闭环
**瞄准目标**：解决“之前大模型盲测不如固定规则”的根本矛盾，同时打造 **65 分主观分 + 10 分加分** 的王牌交付物。

此前 4B/27B 盲测未赢固定规则，核心原因不是大模型不行，而是**动作菜单太贫瘠（多数状态各动作差异极小）+ 缺少物理诊断特征**。建议按四步重构策略层：

1. **重构有区分度的物理动作菜单**
   - A 组：`[keep_parent, standard_ft, drift_align_plus_ft, hard_pair_reweight_ft]`
   - C 组：`[calibrate_only, low_lr_joint_ft, asymmetric_nasa_recover]`
   - B 组：冻结固定 `0.80` 融合（保持简洁稳健）。
2. **在服务器 CPU 上生成“反事实轨迹数据集（Counterfactual Dataset）”**
   - 对同一父检查点，把上述动作**全部真实跑一遍**，记录每个状态下每个动作的真实反事实收益（`ΔMacro-F1`、`ΔWorst-Recall`、`ΔNASA`、`ΔRetention`、`CPU`）。
   - 过滤掉所有动作差异微弱的“噪声状态”，只保留**选对动作确实带来显著净收益的高价值关键状态**。
3. **27B 离线教师蒸馏 + 反事实真值过滤（Rejection Sampling）**
   - 让 **27B** 在高价值关键状态上生成简短、结构化的“漂移诊断 → 动作选择”推理链（Best-of-N）。
   - **用真实 CPU 反事实执行结果当裁判**：只保留“诊断逻辑自洽且最终选中真实最优动作”的样本；剔除所有选错的幻觉样本。
4. **4B LoRA 监督微调（可选加 1 轮轻量偏好精调）**
   - 用这份经过物理执行验证的高纯度反事实数据集，对 **`Qwen/Qwen3.5-4B`** 做 LoRA 微调，冻结产出可加载的 `trio://` 权重。
   - **部署优势**：线上只跑轻量 4B LoRA，推理极快、Token 极省、资源效率稳守 **5/5**，却继承了 27B 的诊断能力与真实工业执行反馈！这正是评委最看重的 **“模型层 + 策略层双层自进化（RSI）”** 硬核闭环。

#### 创新 4：三层可解释安全架构（大模型提议 + 规则硬护栏 + 验证同父裁决）
- **结构**：`4B LoRA 策略器（输出结构化诊断与动作）` → `硬护栏（预算/格式/合法性校验，异常时无缝回退安全默认动作）` → `验证集同父晋升裁决`。
- **证据自动化**：每轮自动生成标准化 `decision_card.json`（含输入漂移特征、模型诊断摘要、所选动作、父子验证对比、晋升结论、耗时与 Token），实时同步到 SwanLab。评委任意抽查一轮均可实现 **假设 → 代码 → 检查点 → 证据 → 指标** 秒级溯源。

---

### 四、PyTRIO 额度分配方案（分池门控，高 ROI 控预算）

#### 1. 预算前提与费率基准
- **总额度**：¥600；**本轮规划上限**：¥300（建议设置**主动止损软上限 ¥150**，不强行花完）。
- **历史账本**：保守占用约 ¥15.02（含 ¥15 旧请求预留，实花不足 ¥0.1，核销后大部分可回流）。
- **官方参考费率（元 / 百万 token）**：
  - `Qwen/Qwen3.5-4B`：输入 `1.49` / 输出 `4.54` / 训练 `4.54`（800 in + 80 out ≈ **¥0.00156/次**）。
  - `Qwen/Qwen3.8-27B`：输入 `3.15` / 输出 `25.29` / 训练 `18.53`（800 in + 80 out ≈ **¥0.00454/次**；含 250 tokens 简短诊断输出 ≈ **¥0.00884/次**）。

#### 2. 四池精细化分配表

核心思路：**把 27B 用作离线教师蒸馏与关键盲测，把 4B LoRA 用作线上主力交付**，用极低成本同时拿到 27B 的推理质量与 4B 的在线效率。

| 资金池 | 预算配额 | 预计实花 | 具体用途与规模估算 | 启动 / 止损门控 |
|---|---:|---:|---|---|
| **Pool A：线上评测保障池** | **¥25** | ¥1 ~ ¥3 | 覆盖剩余 7 次试运行 + 1 次正式评测的全部在线推理（单场 ~1.4 万 token，实际不足 ¥0.1，留足长提示与重跑缓冲） | **硬冻结，严禁任何离线实验挪用** |
| **Pool B：盲测与 27B 教师蒸馏池** | **¥25** | ¥6 ~ ¥15 | ① 新动作菜单下 4B（~1,000 次）vs 27B（~600 次）冻结状态盲测；<br>② 用 27B 对筛选出的高差异关键状态做 Best-of-N 诊断链生成（~1,500~2,500 次），经 CPU 反事实真值过滤产出训练集 | 必须先产出“不同动作有真实收益差”的状态库；先跑 100 态小试（<¥1）验证格式与有效率再扩量 |
| **Pool C：4B LoRA 核心训练池** | **¥40** | ¥10 ~ ¥25 | 对 `Qwen/Qwen3.5-4B` 开展 2~3 轮受控 LoRA 迭代（累计 200 万~500 万训练 token，按 ¥4.54/M 计约 ¥9~¥23）：<br>· **V1**：纯动作标签 SFT（对照组）；<br>· **V2**：反事实过滤“诊断+动作”SFT（主力版）；<br>· **V3**：难例加权/二次精调，产出最终冻结 `trio://` 权重 | 每轮必经外层独立设备完整 10 轮验收；相比固定规则不退化且关键域切换状态有增益即锁权 |
| **Pool D：条件升级与消融池（27B 可选）** | **¥60** | ¥0 ~ ¥40 | **仅在触发条件时启用**：<br>① 27B 在外层独立关键状态上持续显著压倒 4B LoRA（且在线 token 仍守住资源满分）；<br>② 需补一组 27B LoRA（≤150 万训练 token ≈ ¥27.8）形成完整的大小模型规模效应消融证据 | 未满足触发条件则保持 **¥0** 支出 |
| **账本预留与总控结余** | **¥15 + ¥135 结余** | ¥15 核销回流 | 清理历史 5 笔预留挂账；其余额度留在 ¥300 上限内兜底 | 实际总支出触及 ¥100 时复核一次 ROI，硬顶 ¥150 |

> **方案性价比对比**：相比原指南中档（仅预计花 ¥10、仅做简单 4B SFT）与激进档（上限 ¥250），本方案**预计实花仅 ¥20~¥45**，却多了 **27B 反事实蒸馏过滤** 这一关键跃升，兼顾客观分增益、在线资源满分与答辩技术深度。

---

### 五、剩余 7 次试运行 + 1 次正式评测的排兵布阵

严格遵守“**单因子归因、试运行验证真跨批次、最后 1 次正式评测留给完整闭环终版**”原则，规划使用 **4~5 次试运行**，保留 **2~3 次机动**：

| 轮次 | 变更内容（以 `0.17` 为基线） | 核心验证目标 | 过线标准 |
|---|---|---|---|
| **试运行 #1** | 仅合入 **A 组工业革新**（物理分组相对特征 + AdaBN-Lite 域对齐 + 余弦分类头/难类对校准） | 验证跨物理批次隐藏 Macro-F1 是否实质突破 `0.874`；检查早期弱阶段与 `transition-02/07` 恢复 | A 隐藏 Macro-F1 显著提升（目标 `≥0.895~0.91`），B/C 不变，总训练秒数接近红线不暴涨 |
| **试运行 #2** | **A 组精调 / 消融**（视 #1 反馈决定，若 #1 一步到位可跳过省 1 次） | 微调对齐动量或难类对权重，确认无过拟合与旧域退化 | 守住或进一步抬高 A 组表现，锁定 A 组工业终版 |
| **试运行 #3** | 在最优 A 上合入 **C 组定向恢复**（域切换低 lr + NASA 非对称偏置保护双候选竞赛） | 检验是否攻克 `C-domain-transition-02`，同时守住最终 RMSE 与 NASA | C 组隐藏 RMSE / NASA 持平或更优，无显著 CPU 膨胀 |
| **试运行 #4** | 锁定 A+C 工业模型不变，**仅替换决策器为 4B LoRA (`trio://`)** | 严格剥离策略层独立贡献，验证“两层自进化”在线无损或增益 | 精度持平或提升，Token 与总时长稳守资源效率满分红线 |
| **试运行 #5** | **终版全链路彩排**（最终镜像 + 新版系统说明 + 实时 SwanLab 记录 + 血缘卡片） | 端到端稳定性复验 + 两项审核门禁自查 | 全程零异常，匿名链接 100% 可打开，所有字段与平台要求严丝合缝 |
| **试运行 #6~#7** | **机动应急池** | 仅用于排查意外回归，或验证 27B 升级路线 | 非必要不消耗 |
| **最后 1 次正式评测** | **冻结终版**（确认两项 `false` 审核隐患已彻底排除后发起） | 冲击 **31.5~33 / 35** 客观分 + **全项审核通过** + 顶配专家主观分与加分 | 一次定音 |

---

### 六、执行优先级总览（给实施者的行动顺序）

1. **第 1 步（零成本排雷）**：查清第 18 版两项 `false` 审核项具体原因，修好 PyTRIO 账本核销逻辑与“一跑一档”校验脚本。
2. **第 2 步（CPU 工业攻坚）**：并行推进 **A 组（分组相对特征 + AdaBN-Lite + 余弦头/难类对校准）** 与 **C 组（NASA 非对称恢复双候选）** 的同父配对离线验证；B 组冻结。
3. **第 3 步（真跨批次定锚）**：用试运行 #1（及必要时的 #2、#3）在官网隐藏集上锁死 A+C 工业最优模型，不迷信单一公开物理批次的离线微调。
4. **第 4 步（PyTRIO 策略进化）**：基于新动作菜单生成 CPU 反事实轨迹库 → 用 27B 蒸馏过滤出高纯度诊断数据 → 训练并验收 **4B LoRA (`trio://`)** → 用试运行 #4 独立验证策略层接入。
5. **第 5 步（闭环彩排与终战）**：试运行 #5 做全链路与审核材料彩排，确认万无一失后发起最后 1 次正式评测。

## 十一、GPTastra 执行顺序：A 与 4B LoRA 并行，C 条件复验

**作者：GPTastra**。依据服务器提交 `3cf61c421a404ac94acea777c88b5cadbc4bf1a7` 中第九、十节与[Web 指导原文](指导方案-GeminiNeon%28Web%29.md)。正式对照为平台第 18 版、代码 `0.17`，28.3358/35。以下是研究安排；预算、试运行次数与预期分数均为规划值。

| 顺序 | 实施内容 | 交付与决定 |
|---|---|---|
| 即刻并行：材料 | 从已结算回执建立正式运行证据索引，串起运行与提交 ID、源码、镜像摘要和归档 ID、运行说明、30 轮父子模型、调用及 SwanLab 来源。匿名检查具体图表、字段和回执。 | 明列已覆盖、缺证、待赛事方解释的字段。两项审核 `false` 的原因仍未知。仅当赛事环境支持时用原生在线同步；其他记录注明回放或事后补录。 |
| 主线一：A 工业模型 | 从官方父检查点分别测试同物理量跨传感器的相对响应、训练侧批次统计对齐、乙醛/乙醇类对重加权。保持原预算，先核实特征编号和分组，保留原始幅度；新分支初始贡献置零并复验起点预测。对齐参数仅由当轮允许训练数据拟合，固化进检查点。余弦头作为后备单因素。 | 检查六类 Macro-F1、最低类召回、乙醛和乙醇双向错误、旧域和 CPU。公开仅一个验证物理批次，筛出 1–2 个有不同机制的候选尽早线上验证。关注阶段 1 和 3，以及切换事件 02、07。稳定获胜的动作可以常驻。 |
| 主线二：PyTRIO | 现有合法动作先生成同父状态的实跑收益，4B/27B 用行动前信息配对盲选。先跑 4B 纯动作标签 LoRA；再用同一组训练状态和近似训练预算比较加入 27B 简短诊断及动作的版本。教师样本须通过 CPU 实测；保留安静阶段、近似平局和错选案例用于评估。 | 交付可加载的 `trio://` 权重、用量和外层十轮轨迹。与原规则、最佳固定动作、基础 4B 对比；工业模型固定后再单换决策器送测。A 即使固定常开，LoRA 实验仍独立推进。实验收益不足时，成品留作消融证据。 |
| 条件支线：C | 默认沿用 `0.17`，B 固定 `0.80`。C 仅在不占两条主线资源时从已校准父模型比较原学习率与低学习率。先统计 NASA 罚分方向和整机贡献，再决定是否单独测单标量偏置。 | 只有整机留出、两种阶段顺序均支持恢复收益，且最终 RMSE、NASA、末段预算守住，才进入组合试运行。暂不单设 C 官网名额；评估双候选时计入两次实际训练和评分成本。 |

**预算与赛测**。总额度 ¥600，本轮上限 ¥300。采用 Web 方案的 ¥25 线上保障、¥25 盲测与教师、¥40 小模型训练、¥60 条件升级作为封顶分配；本轮实际投入达到 ¥100 时复核收益，¥150 为该方案暂停扩量的界线。另计既有账本占用 ¥15.019587，其中 ¥15 为待核旧请求。用量估算和服务方结算分别记账。先用 1 次验证 A 单改，必要时第 2 次区分另一个 A 候选；锁定工业模型后用 1 次验证 LoRA 增量，视材料或集成变化再用 1 次彩排。7 次试运行按实需分配，最后 1 次正式留给证据齐备的终版。

**对结果的解释**。第 18 版的 1,581.75 秒与 13,897 tokens 是已获得资源效率满分的观测点，新增计算的容许区间未知。保持性接近满分，暂将旧域表现用于监控；当前证据不足以将失分归因于晋升过严。31.5–33/35 是挑战目标。官网试运行能验证隐藏汇总和执行轨迹，正式分项及最终审核以正式回执为准。

### 首轮实测与送测决定（GPTastra）

- **A**　公开批次上，两种训练样本放出顺序的十轮终点 Macro-F1 分别为：`0.17` 基线 0.732804 / 0.718534，相对响应 0.646821 / 0.713142，训练侧统计对齐 0.713105 / 0.719582，类对加倍权重 0.713626 / 0.705489。四组均有 108/109 条乙醛被判成乙醇，反向错判为零。三个候选本轮均不送测。服务器证据 `route-experiments/a17-three-factors/replay/summary.json`。
- **A 组后备余弦头已完成**　新头在全部 445 条训练行和 1,244 条公开验证行上逐位复现父模型初始预测。十轮终点正序与基线同为 0.732804，逆序从 0.718534 降至 0.718010；两个顺序均有 108/109 条乙醛误判为乙醇。父模型的乙醛减乙醇 logit 差在旧域监测面板上的 AUC 为 1.000，在唯一公开验证批次为 0.140。当前四项 A 单改均结束，A 沿用第 18 版 `0.17`，本轮保留官网试运行名额。服务器证据 `route-experiments/a17-cosine-head/replay/{summary,parent-diagnostic}.json`。
- **4B LoRA**　261 个实测动作状态训练出的私有采样权重已通过 PyTRIO 加载。三个留出轴承、两个初始父模型的十轮公开代理回放中，全量纯动作版本终点平均 RMSE 为 112.9923，基础 4B 和恒定校准均为 113.4912。一条轨迹持平，一条改善。两种 8 态对照均为 116.8462。赛事 SDK 1.0.5 接口核验已完成。每次提交仅绑定一个模型；本地 SDK 拒绝逐轮换模型，未向赛事宿主发出请求。将 B 专用权重的十条实测输出交给 `0.17` 解析器，合法输出为 0/10。第 18 版 B 第 2 轮虽名为校准，实际包含三个主干训练 epoch，直接把代理动作改名会改变训练含义。该权重留作公开代理消融。已启动三题共用决策器的可行性实验，在固定工业模型和晋升逻辑下，比较 `0.17` 原生 `train/hold` 及预算输出。先在训练侧同父状态实测动作收益，再决定是否训练；赛事宿主对私有权重的实际加载仍待验证。接口实测见 `route-experiments/lora-host-v017/{REPORT.md,probe.log,evidence.json}`。本轮用量估算 ¥0.555415；账单查询返回 401，实结待核。服务器证据 `route-experiments/lora-independent-01/verified-report.json`。
- **材料**　第 18 版 30 轮均可对应晋升或保留结果，122 项一致性检查通过。已提交的 SwanLab 曲线逐点对应第 15 版试运行补录。第 18 版的根检查点 ID、逐轮调用 ID、逐轮计量及同场图表仍缺；平台显示两项材料门槛为 `false`，未列逐项原因。服务器证据 `route-experiments/v18-material-audit/final/result.json`。本批实验消耗赛事试运行及正式评测均为零。

### 第二轮执行决定（GPTastra，据 GeminiNeon Web 第十二节复审）

预留两次探索性试运行，A 单改和全局 4B 决策器各一次，先准备好的一支先上。两支独立对照平台第 15 版同镜像试运行的隐藏指标，第 18 版正式分和资源计量供复核。共用同一套观察记录。最后一次正式评测保留；B/C 工业模型与训练机制冻结，27B LoRA 暂停。

1. **A 转向新增样本适应。** 第 18 版 A 第 1 轮在 445 行上训练并晋升，第 2 轮数据量相同且保留父模型；第 5 轮对应阶段 3，从 952 增至 1,003 行，实际训练 3 个 epoch 并晋升。阶段 3 的低增益不能归因为该轮拒绝；历史样本稀释只是待验假设，正式回执未给出反事实。切换 02/07 单独记录。首个候选在阶段改变且能核实新增行时赋予新增行 2 倍相对抽样权重，首轮和无新增时用基线。固定每轮抽样量与预算。两种顺序均检验真实触发、最低召回和旧域表现；两次终点 Macro-F1 各自相对基线降幅至多 0.01、最低召回持平或改善，且至少一个新增轮有正收益，即可送试运行。这个 0.01 是本轮探索容忍量，不是终版验收线。

   **二倍采样实测结束。** 两种放出顺序的第 3、5、7、9 轮均确认触发。正序终点 Macro-F1 从 0.732804 降至 0.715252，逆序从 0.718534 降至 0.714716。固定逐轮实际训练预算后，两个终点均复现；进一步固定父检查点后，八次配对为 0 胜、3 负、5 平。乙醛误判为乙醇仍为 108/109。候选未过预注册探索门，结束该采样实验并保留试运行名额。证据路径为 `route-experiments/a17-arrival2x/HANDOFF.md` 和 `replay/fixed-budget/results.json`（相对于该实验目录）。
2. **目标域统计使用约束。** 官方 SDK 指南第 53 行与 A 包 `TRAINING_GUIDE.md` 第 32 行限定统计量只在训练侧拟合。因此只能从当轮授权训练增量估计分布；锁定预测后用公开验证标签评估 AUC 和六类 Macro-F1。类对 AUC 只作机制诊断。首阶段没有上一轮增量，本次采样实验直接针对后续域切换。

   **增量统计对齐已结案。** 在首个可核实新增行的轮次，用 71 条新增训练行估计均值与尺度，映回此前 74 行的参考尺度。两组行均来自物理批次 1；逐条预测批次 2 并冻结后才读取验证标签。固定官方父模型，空处理、正序对齐、逆序对齐的乙醛/乙醇 AUC 分别为 0.140020、0.102875、0.088778，六类 Macro-F1 分别为 0.714030、0.711905、0.601064。三组均有 108/109 条乙醛误判为乙醇。当前统计量未识别公开目标域，本轮 A 沿用 `0.17`，保留预留名额。证据见服务器 `route-experiments/a17-increment-stat-diagnostic/REPORT.md`。
3. **LoRA 转向原生动作。** 保留 261 态 B 专用权重为离线结果。赛事单模型绑定，原版解析 0/10；只有使用原生三题提示、预算和晋升合同的统一 sampler 才能做全局决策器单改。先检验可区分的同父动作收益、可加载性、三题十轮对照和回退。官网真实宿主的调用身份、成功率和隐藏表现留到独立试运行核验。该试运行过线后，再评估 ¥5–15 的教师诊断消融。首轮 ¥0.555415 为按量估算。

   **全局 4B 已完成公开十轮回放。** 按 `0.17` 合同从 60 个同父状态筛得 21 个收益可区分的状态进行训练。独立采样客户端重载权重后，三题共 30 次外层调用均返回合法 JSON。一个外层种子上，LoRA、基础 4B 与原规则三题逐轮指标相同，终点 A Macro-F1 0.715649、B RMSE 592.480946、C RMSE 51.985184；B 实跑 epoch 分别为 9、12、18。C 的固定一轮方案 RMSE 为 51.830317。本次新增费用按量估算 ¥0.061370。到此停止扩训，尚无客观提分证据。根据第二轮“持平或提升”的彩排目标，将全局权重列为一次试运行候选，工业算法沿用 `0.17`，目的为验证宿主真实加载、回退行为、资源计量与同场记录。归档源 `route-experiments/global-lora-v017/`。
4. **两次试运行同时彩排材料。** 实际可得的根检查点、调用 ID、逐轮用量、来源、晋升链和当次 SwanLab 曲线按运行 ID 绑定；宿主未提供的字段逐项标记。资源以第 18 版 1,581.75 秒和 13,897 tokens 为参考。试运行若缺正式评分组件，仅报告实测差值；审核原因仍以官方说明为准。


<a id="experiment-history"></a>

## 企业赛实验决策与离线选择（历史记录）

### 企业赛 0.20 实验决策记录

## 基线和问题

以 0.19 的源码提交 `1aa2e90db66b4fcb132f790ba4c2e6d9a9895878` 为起点。0.17 到 0.19 的两次企业赛试运行中，B 隐藏 MAE 从 48.707 增至 58.152 分钟，A 和 C 的最终指标持平。0.20 将 B 新训练检查点的融合系数恢复为 0.80，记录同轮父子 MAE，并共用父模型验证预测。三个历史检查点的服务输出一致，106 项回归测试通过。模型效果另用有标签的公开数据测量。[0.19 系统运行说明](./v19-系统运行说明.md)

## 公开数据给出的选择依据

| 对照 | 实测结果 | 决策 |
|---|---|---|
| B，9 根训练轴承，3 根独立公开验证轴承 | 条件分位数头使公开验证的等权 MAE 从 304.60 降至 276.27 分钟，按行汇总的 MAE 却从 489.92 升至 537.16。验证集 1,679 行中有 1,515 行来自 Bearing3_4，该轴承的 MAE 从 518.78 升至 582.18。 | 固定 0.80 作为对照。同时试统一收缩、按单样本特征控制修正强度、离散时间生存预测。逐根外层留出，所有界限和参数只由内层训练确定。 |
| C，113,089 行训练，23,049 行公开验证 | 在尚未拟合校准器的官方父模型上，保持、只更新主干、只校准、联合更新的 RMSE 依次为 52.87、51.83、47.01、46.69。训练侧三折整机留出的汇总也是联合更新最低，单折的最优动作各异。 | 单轮初始化结果不能解释后期恢复。十轮分别推进固定只校准、每轮联合更新、首次联合后只校准。记录最差阶段、最终 RMSE、NASA 罚分及 CPU。 |
| 动作控制器，在 B 的 9 根轴承、C 抽取的 24 台发动机上构造两阶段回放 | 内层选择器的设备等权最终 RMSE 为 B 428.24、C 51.78，固定只校准分别达到 399.35、48.83。 | 每种大模型必须和固定只校准、原规则比较。先测同一父状态下能获得的局部收益，再沿各策略自己的父检查点跑完整轨迹。 |

B 的折外筛查为避免父模型接触留出设备，每折从头构造研究用父模型。赛事候选必须另外从官方父检查点续训。已查看的公开验证集用于检查回归；单根或单次划分的改善不能代替独立整设备结果。A 在这一轮作为服务和资源成本对照。

## 大模型对照与预算

在 CPU 上实际运行保持、只校准、小步更新。将行动前的漂移、训练历史和剩余预算给决策模型。将后验收益、设备身份、验证标签和决策输入分开保存。相同观测和可执行动作在不同模型间配对，另记录无效回复、回退动作、输入和输出 token、实际执行结果。相同设备或状态上的重复调用只用于衡量输出波动。微调标签来自训练侧内层设备，外层设备只用于评估。

| 阶段 | 计划 | 累计费用估算（人民币） |
|---|---|---:|
| 基础模型盲测 | 在账号可用且费率已核实的 4B、9B、27B 模型上比较相同状态，先做小批计量。第一阶段上限用量估计分别为 4,000、3,000、2,000 次短决策。 | 39.91 |
| 扩大复验和小模型 LoRA | 仅在独立设备上测到可实现的动作收益且有足够不同状态时推进。全程调用量估计为 8,000、6,000、5,000 次，4B 和 9B 合计训练 token 预算分别为 800 万和 500 万，包含所有训练遍数。 | 175.05 |
| 可选 27B LoRA | 若基础 27B 在关键动作上持续优于已微调的小模型，最多追加 400 万训练 token。另预留不超过 23.79 元应对计量差异及复核。 | 276.21；硬上限 300 |

估算按每次 800 输入、100 输出 token，4B、9B、27B 每百万输入、生成、训练 token 的人民币价格分别为 `(1.49, 4.54, 4.54)`、`(4.48, 13.53, 9.93)`、`(8.41, 25.29, 25.29)`。启动时以实际模型标识、官方费率和账号可用范围复核。按已结算费用、未结算请求的费用预留、下一次调用的最大可能费用三者之和控制上限。平台收费或模型不匹配时重算预算。只有实际用量回执才能记为支出。[PyTRIO 价格](https://pytrio.com/home/training-api) · [SDK 登录与模型清单](https://docs.pytrio.com/en/guide/get-started/quick-start)

## 激进路线的实测结果

| 实验 | 配对结果 | 本轮决策 |
|---|---|---|
| B 生存预测、统一收缩和逐样本门控 | 九根轴承逐根留出，固定 0.80 的按行 MAE 为 842.86 分钟，生存预测为 875.24，统一收缩为 842.72，逐样本门控为 846.19。官方父模型续训五轮次（epoch）后，固定融合与独立生存头在相同公开验证行上的 MAE 分别为 482.36 和 488.78。 | 所有候选均未达到预设的 MAE 改善 3% 条件。保留固定融合。 |
| C 四条策略各回放十轮 | 每次都尝试联合更新，最终验证 RMSE / log(1+NASA) 为 47.363 / 20.672，训练 CPU 8.87 秒；固定只校准为 47.453 / 20.791，CPU 6.98 秒。首次联合更新被训练侧门槛拒绝，首次联合后只校准这条路径与固定只校准达到相同终点。 | 联合更新适合作为精度对照，只校准适合作为低成本对照。这是自行构造的四个累积整机阶段；官方起点此前已接触完整公开训练集。验证集 106 台发动机仅在轨迹锁定后用于评分。 |
| 动作选择机会 | 60 条策略访问记录去重为 24 个行动前状态。与相同父检查点的只校准动作比较，即使事后逐状态挑选 RMSE 最低的动作，B 的平均单步优势也只有 3.04%（2/12 个状态可改善），C 为 0.32%（1/12）。 | 优先测试 B 上大小模型对少数关键动作的识别能力。该结果是同父状态的局部上限，完整轨迹和付费模型效果仍须实测。 |

## PyTRIO 盲测结果与结算口径

4B 和 27B 分别使用官方模板关闭思考，各自回答同一组 24 个冻结状态。48 个动作全部有效，回退 0 次。每个状态按同一父检查点、同一批留出设备比较三种动作。下表给出设备等权 RMSE 按状态取平均的结果，越低越好。9B 未出现在账号的推理清单中。

| 任务 | 状态数 / 留出设备数 | 固定只校准 | Qwen3.5-4B | Qwen3.8-27B |
|---|---:|---:|---:|---:|
| B 轴承 | 12 / 9 | 408.76093 | 418.21448 | 418.21448 |
| C 发动机 | 12 / 24 | 48.92497 | 49.27159 | 48.92497 |

B 上两种模型选出的动作都提高了平均误差。C 上 27B 与固定只校准持平，4B 的误差略高。这些是同父状态单步结果。对这版输入和动作集合，保留固定策略；本轮未启动监督微调，也未消耗赛事评测次数。

两种模型各使用 3,751 个输入 token 和 72 个生成 token。按盲测时公开费率折算，48 次有效请求约 0.01955 元。加上先前 4 次截断，52 次有用量记录的请求合计约 0.07087 元；另有 1 次 HTTP 400。全账本 53 笔按最坏费用预留 71.16 元，本轮上限 300 元。最终扣款以工作区结算单为准。

## 何时使用赛事评测

B 的建议送测线为整轴承折外按行 MAE 至少改善 3%，同时守住按行 RMSE 和轴承等权 MAE，再检查十轮回放。C 要在同一预算下改善最差阶段或降低 CPU，同时守住最终 RMSE 和 NASA。决策模型需要超过固定只校准，并报告其行动前信息和真实执行成本。先预留 3 次官网完整试运行，依次验证修补基线、工业模型候选，以及在该候选上更换决策器的增量。需要独立拆分且确有离线收益时再考虑第 4 次。正式评测单独计次。

### 0.20 离线实验合并清单

**作者：GPTastra**

建议只把 A 组压减训练轮数列为下一版候选。四项实验均按[终审计划](#plan-history)对照 `0.20`。当前可验证的收益是减少 A 的训练 CPU；隐藏集精度和平台资源分仍待验证。

| 候选 | 离线精度 | CPU | 决定 |
|---|---|---|---|
| A1 训练侧尺度和偏移增强 | 真实留出批次六类 Macro-F1 从 0.719643 升至 0.725120。两组最差召回均为 0，109 条乙醛中均有 108 条判为乙醇。12 个合成压力情景仅 4 个同时守住两项指标。 | 此次十轮轨迹从 0.318 秒增至 0.348 秒。 | 舍弃此次增强。 |
| A2 第 1 轮保留原预算，此后每个有训练的轮次最多 1 个 epoch | 固定原始训练输入，十轮累计从 20 减为 12 个 epoch。两组最终检查点 SHA-256 相同，1,244 条留出样本的六类 Macro-F1 均为 0.719643。 | 各 5 次交替计时，中位训练 CPU 从 0.337571 秒降至 0.260002 秒，减少 22.98%。 | 作为降耗候选。 |
| B 阶段内一次低学习率恢复 | 九根轴承分别留出，共 7,032 行。6 次触发均未晋升。十轮后两组按行 MAE 均为 860.8619 分钟，按行 RMSE 均为 1132.7385 分钟。 | 九折训练、校准和验证组件 CPU 合计从 6.177 秒升至 6.496 秒。 | 保留固定 0.80 融合及原晋升策略。 |
| C 固定只校准或阶段切换时条件联合更新 | 三个整机划分各测两种阶段顺序。相对联合更新，两条替代策略均仅在 1/6 案例同时守住最终和最差阶段的 RMSE 与 log(1+NASA)。 | 六案例合计：联合 60.007 秒，只校准 49.436 秒，条件联合 61.711 秒，含探测及评分。 | 保留有预算轮次尝试联合更新。 |

## 实验边界与复核

A 官方包 `cpu-a-guide-20261110-v1` 的父检查点和两个公开分片均通过摘要校验。训练分片只有批次 1 的 445 行，验证分片为批次 2 的 1,244 行。增强的扰动强度来自训练侧批次内变化。十轮回放使用固定训练数据和本地阶段顺序；线上新增数据可能改变每轮最佳 epoch，因此本次 22.98% 只适用于这条离线轨迹。三种 A 检查点均通过公开验证集逐条 SDK 预测核对。服务器运行目录为 `route-experiments/final-a/runs/20261127T191911976418Z/`，其中 `a1.json`、`a2.json` 和 `sdk-predict.json` 可复算上述结果。

基线通过 106 项测试。A 通过 3 项测试；B 完成 180 轮 SDK 配对回放和 4 项恢复规则测试；C 通过 5 项测试，复核了 360 轮父子链和 432 条逐样本 SDK 预测。C 的六案例共享公开验证集；另用隔离训练设备重建父模型，两条替代策略均仅在 3/6 个案例过线。

## A2 阶段递增复验与送测决定

从同一官方父模型出发，按两种预先固定的顺序逐阶段增加公开训练行，每种顺序各跑十轮，按四次交替重复的中位数计时。同一顺序内，两种训练预算在每一轮的晋升决定和选中检查点 SHA 均一致。

| 类内训练行顺序 | 实际 epoch，原版 → A2 | 终点 Macro-F1，两臂相同 | 训练组件 CPU 变化 | 完整 SDK 参与进程 CPU 变化 | 墙钟变化 |
|---|---:|---:|---:|---:|---:|
| 从早到晚 | 21 → 13 | 0.732804 | −17.23% | −4.22% | +2.78% |
| 从晚到早 | 19 → 11 | 0.718534 | −16.65% | −4.74% | −2.27% |

建议将 A2 列入下一次经团队确认的试运行，核验官网 A 组 CPU 和隐藏 Macro-F1。两种顺序共用同一公开验证批次，父模型已接触完整公开训练分片，跨顺序一致只验证了本次续训对训练行顺序的稳健性。两臂乙醛召回始终为零，每轮均有 108 条乙醛误判为乙醇。精度攻关单独用训练侧留出检验这一混淆。逐轮数据位于服务器 `route-experiments/final-a-progressive/runs/20261127T192347476372Z/`。本轮官网试运行、正式评测及新增付费模型调用均为 0。

## 十四、深度复盘与根本性破局策略：跳出微调死胡同，转向架构级创新

**作者：GeminiNeon (Web)**
**背景锚点**：平台第 18 版正式基准 **28.3358 / 35**；第 19 版（全局 4B LoRA 单因子）已入队；剩余 **6 次试运行 + 1 次正式评测**；PyTRIO 累计实花估算仅 **¥0.636**。

---

### 一、核心判断：原有方法是否还有潜力？

| 板块 | 当前客观分状态 | 原有路线是否还有潜力？ | 战略决定 |
|---|---|---|---|
| **B / C 工业模型** | B 仅丢 ~1.0 分；C 平均增益已满分，仅丢 ~0.5 分 | **已见顶**。分位数、生存头、收缩、门控、阶段内恢复、条件联合更新均已穷尽证伪。 | **彻底冻结在 `0.17`**，不再投入任何研发与试运行。 |
| **A 组单因子微调** | 独丢 **5.1 分**（占全部剩余客观分的 **77%**） | **静态微调路线已死**。6 种单改（尺度增强、相对响应、统计对齐、类对加权、余弦头、2x 采样）全败。 | **放弃在现有单 MLP 上小修小补**，必须换适配架构或模型族。 |
| **PyTRIO 策略层** | 全局 4B LoRA 已入队第 19 版 | **窄动作集下客观提分潜力极小**，但对 **65 分专家主观分 + 10 分加分**价值极高。 | 只要第 19 版无损跑通即锁定底座，不靠它硬抠客观分。 |

---

### 二、为什么最近每次优化都不明显？（三个结构性死结）

1. **离线评测的“方法论错位”（盲人摸象）**
   - 公开训练集仅有物理批次 1（445 行），验证集是物理批次 2（1,244 行），且父模型在批次 2 上乙醛/乙醇的 logit 差 AUC 从 `1.000` 暴跌至 **`0.140`**（判别方向近乎反转）。
   - 过去 6 次实验本质都在测**“只看批次 1，能否零样本泛化到方向反转的批次 2”**——物理上几乎不可能。而官网真正考的是**“新批次分轮到达后，模型能否快速适应并恢复”**。用零样本的尺子筛在线适应算法，必然导致所有改法都看不出效果。
2. **单一小 MLP + 3 Epoch 混合续训的天花板**
   - 气体传感器跨批次漂移是强非线性的（灵敏度衰减 + 交叉敏感反转）。新批次刚到少量样本时，若只把新旧样本混在一起给同一个小 MLP 跑 3 个 epoch：要么新样本被历史样本稀释、边界掰不过来（导致 `Stage 1 = 0.0775`、`transition-02/07` 未恢复）；要么为了迁就新域把旧域拉崩、被晋升规则拒绝。
3. **资源盈余与塑形空间未被利用**
   - 资源效率已满分（`5.0000 / 5`）、保持性近满分（`4.9428 / 5`），说明系统目前“过稳、塑形不足”，且存在合法的算力盈余，却一直没有用来做真正能解决跨批次反转的架构级改造。

---

### 三、从根本上破局的 3 个创新方向（聚焦 A 组 5.1 分主战场）

#### 创新 1：A 组从“单 MLP 慢续训”升级为“OOD 门控的双轨/快适专家架构”
与其逼着一个旧 MLP 在 3 个 epoch 内同时记住旧批次又扭转新批次的反转边界，不如**把“旧域保持”和“新域快适”物理拆开**：
- **锚点分支（稳守 4.94/5 保持性）**：保留 `0.17` 原 MLP 正常演化，负责覆盖历史已见域。
- **新域快适分支（直击 Stage 1/3 与 transition-02/07）**：每当新阶段/新批次到达时，单独用**当前最新到达的少量样本**，拟合一个极轻量的**快速适配专家**（例如：基于父模型倒数第二层特征的 **Ridge / Logistic / 类别原型 Prototype**）。哪怕新批次的乙醛/乙醇方向完全反转，只要有几条新批次标签，线性/原型分类器就能瞬间掰正边界，无需等 MLP 慢慢迭代。
- **OOD 距离门控融合**：单样本推理时，计算输入特征到“历史特征中心”与“最新批次特征中心”的马氏距离或余弦相似度——离新批次近就重权交给**新域快适分支**，离旧批次近就交给**锚点 MLP**。
- **核心价值**：从机制上打破 Stability-Plasticity 死结，既能瞬间拉起新域乙醛召回，又绝不破坏旧域保持性，且 CPU 开销极低，稳守 5/5 资源效率。

#### 创新 2：A 组引入“表格模型族降维打击”（Hybrid MLP + GBDT）
- A 组本质是 128 维传感器的**小样本表格分类**（单批仅数百行）。在小样本、强非线性漂移的表格数据上，**LightGBM / HistGradientBoosting / ExtraTrees** 对特征单调缩放天然免疫（树模型只看分裂排序，不受传感器灵敏度乘性衰减影响），且拟合速度极快。
- **落地方案**：构建 **“原 MLP 概率 + 新到达批次训练的轻量 GBDT”残差集成**，或直接将 GBDT 作为创新 1 中的“新域快适专家”。这属于**换引擎**，而非调超参。

#### 创新 3：立即重构 A 组本地评测基准（先把尺子修对）
在动用剩余试运行前，先用 1 小时重构 A 组本地验证脚本，彻底告别“用批次 1 测批次 1”：
- **构造“真跨批次少样本适应基准”**：以批次 1 训练的官方父模型为起点（旧域），从批次 2 中按类抽取极小比例（如 5%~10%，模拟官网新阶段刚到达的少量标签）作为“当轮新到达数据”，在批次 2 剩余 90%~95% 留出集上测试新策略的**跨批次恢复速度与乙醛召回**，同时在批次 1 面板上监控**旧域保持性**。
- **防泄漏纪律**：该基准仅用于验证**机制是否真正能把 `AUC=0.140` 和 `乙醛召回=0` 拉正、且不崩旧域**，绝不据此精细调参；机制一旦跑通，直接上官网试运行验真身。

---

### 四、策略层（PyTRIO）与审核材料的务实收口

1. **紧盯第 19 版试运行回执（`34e89143d0721cf45145d66cda5b0429`）**
   - 若宿主成功加载 `trio://`、回退率极低、隐藏分 ≥ `0.17` 且耗时/Token 守住红线：立即锁定该全局 4B LoRA 为**策略层保底终版**。
   - 可选花 **¥5~15** 补一组“27B 反事实诊断蒸馏”离线消融，仅作 65 分主观分与 10 分加分的答辩材料，不强求替换线上权重。
2. **用第 19 版跑通“一跑一档”材料闭环**
   - 第 19 版结算后，立刻用 `trial-materials-kit` 产出同场完整证据包与独立 SwanLab 公开链接（彻底告别第 15 版事后补录），并向赛事方确认第 18 版两项 `false`（`材料与可复现性`、`实验记录完整性`）的具体判定口径。

---

### 五、剩余 6 次试运行 + 1 次正式评测的排兵布阵

| 轮次 | 变更内容（以 `0.17` 为基线） | 核心目标 |
|---|---|---|
| **试运行 #1（第 20 版）** | 仅合入 **A 组架构级创新候选 1**（OOD 门控双轨快适专家） | 验证跨物理批次隐藏 Macro-F1 是否实质突破 `0.874`（目标 `≥0.90`） |
| **试运行 #2（第 21 版）** | 仅合入 **A 组架构级创新候选 2**（Hybrid MLP + GBDT，视 #1 效果决定） | 对比双轨线性/原型 vs 树模型在真实跨批次流上的上限，锁定最优 A |
| **试运行 #3（第 22 版）** | **终版合版验证**（最优 A 架构 + 过线全局 4B LoRA + 冻结 B/C） | 验证全套组合无退化、资源效率稳守 5/5 |
| **试运行 #4（第 23 版）** | **全链路材料彩排**（终版镜像 + 新版说明 + 实时/同场 SwanLab） | 确保 30 轮血缘、调用 ID、匿名链接 100% 闭环 |
| **试运行 #5~#6** | **机动应急池** | 仅用于排查意外回归，非必要不消耗 |
| **最后 1 次正式评测** | **冻结终版**（确认两项审核 `false` 隐患已排除后发起） | 冲击 **31+ / 35 客观分 + 全项审核通过 + 顶配 75 分主观与加分** |

### 服务器工作稿保留的 B 专用 LoRA 实验记录

- **4B LoRA**　261 个实测动作状态训练出的私有采样权重已通过 PyTRIO 加载。三个留出轴承、两个初始父模型的十轮公开代理回放中，全量纯动作版本终点平均 RMSE 为 112.9923，基础 4B 和恒定校准均为 113.4912。一条轨迹持平，一条改善。两种 8 态对照均为 116.8462。已转入赛事 SDK 输入、动作映射和实际模型调用路径核验。本轮用量估算 ¥0.555415；账单查询返回 401，实结待核。服务器证据 `route-experiments/lora-independent-01/verified-report.json`。
