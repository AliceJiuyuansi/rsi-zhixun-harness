# 智训引擎现场赛 · v4 信号接口

当前发布 [lora_ver52](records/lora_ver52.md)。C 首次更新用来源设备轨迹反推寿命，微调后的 LoRA 选择预测策略。A、B 策略沿用 T01。[训练记录](records/lv52-atlas-r16-e3-s5253.md) · [复现实验](training/trio_v52.md)

## 现场赛目录速查

| 想找的内容 | 从仓库根目录进入 | 用途 |
|---|---|---|
| 参赛入口 | [finals/src/contest_submission.py](src/contest_submission.py) | 训练、验收和预测 |
| 当前算法 | [finals/src](src/) | 信号解码、任务策略和模型更新 |
| 实验流程 | [finals/training](training/README.md) | 训练、设备留出、回放、消融与复核命令 |
| 实验结论 | [finals/records](records/) | `lora_verN.md` 记录代码版本，`lv*.md` 记录微调任务。多个版本可沿用同一权重 |
| 历史实现 | [finals/variants](variants/) | 重建旧包时使用的版本专用文件 |
| 构建与校验 | [packages.json](packages.json)、[package.py](package.py)、[SHA256SUMS](SHA256SUMS) | 版本到源码的映射、打包命令和发布校验值。生成的 ZIP 在 `finals/dist/` |
| 版本进度 | [docs/status.md](../docs/status.md) | 各阶段的设计选择与验证结论 |

现场赛开发从 `finals/` 进入。仓库根目录另有选拔赛源码和交付资料。查旧版时先按[版本名](#选择版本)定位报告，再按报告中的微调编号核对训练记录。数据、SDK、模型、原始日志、权重路径和认证信息保存在仓库之外。

## 历史发布与实验

[lora_ver37](records/lora_ver37.md)。A、B 筛选代表样本，C 使用全部公开训练航次，按单次输入选择寿命估计。配套[重新训练的 LoRA](records/lv37-abc-signal-r16-e2-s3731.md)和[复现步骤](training/trio_v37.md)。

[lora_ver36](records/lora_ver36.md)。C 使用单航次寿命估计和首次观测间隔预测。A/B 减少波形解码开销，重复轮保留真实决策并单独记录 CPU 与请求时间。参见[小规模微调记录](records/lv36-abc-flight-r16-e2-s3617.md)和[复现步骤](training/trio_v36.md)。

[lora_ver32](records/lora_ver32.md) 引入条件寿命、动态延续、按需计算与蒸馏。该版旧回放的批量教师复核漏检了逐条预测的数值误拒，比较更新效果时请优先阅读 [ver33 对照](records/lora_ver33.md)。

[lora_ver31](records/lora_ver31.md) 重构 B 的退化速率、历史工况记忆和跨阶段验收。

[lora_ver30](records/lora_ver30.md) 引入 B 的分批计算和 C 的单次飞行动态辨识。[lora_ver29](records/lora_ver29.md) 引入 C 的多维健康状态与短期独立预测。

[lora_ver28](records/lora_ver28.md)。仅修改 C。根据磨损可信度、热异常和预测寿命调整冷启动预测，首次采用设备更新时退出。继续使用 [ver25 的持久化 Sampler](records/lv25-abc-types-r16-e5-s2525.md)。见[复现步骤](training/README.md#lora_ver28)。

[lora_ver27](records/lora_ver27.md)。仅改 C，在陌生工况下校正冷启动预测，保留未修正的对照预测用于长期模型验收。继续使用 [ver25 的持久化 Sampler](records/lv25-abc-types-r16-e5-s2525.md)。见[构建与复现实验](training/README.md)。

[lora_ver26](records/lora_ver26.md)。仅改 C，加入冻结的官方起点专家、低磨损校正与高磨损局部更新。继续使用 [ver25 的持久化 Sampler](records/lv25-abc-types-r16-e5-s2525.md)。见[构建与复现实验](training/README.md)。

[lora_ver25](records/lora_ver25.md)。A 在验证满分时只需补验追加样本，B 保留原算法，C 先做气路分型，再校准对应的设备退化状态。使用[本版微调记录](records/lv25-abc-types-r16-e5-s2525.md)对应的持久化 Sampler。见[构建与复现实验](training/README.md)。

[lora_ver24](records/lora_ver24.md)。C 从传感器估计磨损，随训练数据释放更新设备寿命分布。A、B 的算法和动作接口保持原样。请选择本版本报告指定的新 LoRA，参见[训练及复核步骤](training/README.md)。

[lora_ver23](records/lora_ver23.md)。仅改变 C 的冷启动和新增数据校准。沿用 [ver20 的持久化选择器](records/lv20-abc-life-r16-e3-s1220.md)。[回放与验证](training/README.md)包含 A、B 的逐项一致性检查。

[lora_ver22](records/lora_ver22.md)。配套[原有持久化权重](records/lv20-abc-life-r16-e3-s1220.md)。见[冻结预测、配对更新和真实采样复现步骤](training/README.md)。

[lora_ver21](records/lora_ver21.md)。复用[ver20 的持久化选择器](records/lv20-abc-life-r16-e3-s1220.md)，不需要新权重。见[复现步骤](training/README.md)。

[lora_ver20](records/lora_ver20.md)。请配套[寿命与退化策略选择器](records/lv20-abc-life-r16-e3-s1220.md)的持久化权重。见[复现步骤](training/README.md)。

[lora_ver19](records/lora_ver19.md)。请配套[时序分型选择器](records/lv19-abc-gate-r16-e3-s1219.md)和对应的持久化权重。见[复现步骤](training/README.md)。

[lora_ver18](records/lora_ver18.md)。请配套[设备曲线选择器](records/lv18-abc-cohort-r16-e2-s1218.md)和对应的持久化权重。详见[复现步骤](training/README.md)。

[lora_ver17](records/lora_ver17.md)。使用[短输出微调模型](records/lv17-abc-guard-r16-e2-s1017.md)。权重应与提示、训练记录成套使用。见[复现步骤](training/README.md)。

[lora_ver16](records/lora_ver16.md)。C 改进高寿命区预测和分批校正，A 复用输入特征。建议使用[本次风险加权微调权重](records/lv16-abc-risk-r16-e2-s917.md)并绑定对应训练记录。详见[复现步骤](training/README.md)。

[lora_ver14](records/lora_ver14.md)。Qwen 在 C 更新时可选择局部偏移、寿命上界、保留历史或按跨度前推，B、C 在同一批数据上重试时可见上个候选的分组误差变化。参见[训练与复现步骤](training/README.md)。提交 ZIP 后还需单独绑定 Sampler 和与之对应的训练记录。

[lora_ver13](records/lora_ver13.md) 针对 C 的头两段。首段估计设备间偏差，后续用新增训练样本计算实际父模型的残差。参见[分组实验复现](training/README.md)和[所用 lv4 训练记录](records/lv4-abc-cmix-r16-e3-s417-01.md)。

[lora_ver12](records/lora_ver12.md) 针对 C 的起点变化和连续高估，保留 B 批次预测。五种起点合并改善，完整起点回退。见[测试及复现说明](training/README.md)。

[lora_ver11](records/lora_ver11.md) 改进 B 的批次寿命预测，限制 C 在一致高估时弱校正不足的影响。推荐 [lv4 权重及对应训练记录](records/lv4-abc-cmix-r16-e3-s417-01.md)。本轮无新增权重。

[lora_ver10](records/lora_ver10.md) 针对 C 的前两段，加入健康阶段寿命估计和按新增训练样本寿命跨度计算的前瞻校正。见[回放与 PyTRiO 训练步骤](training/README.md)。实际提交需单独选择与训练记录相符的持久化权重。

[lora_ver9](records/lora_ver9.md) 在 lab60_bgas 基础上分离初始估计、跨轮校正与验收。A 采用相对频谱，B 保留训练集内部前向偏差，C 检查气路偏离并更新局部寿命上界。模型在方法名白名单中选择，历史动作编号仅用于内部对照。离线改善伴随部分阶段回退和额外计算开销。

组合实验 `lab60_bgas` 和 `lab60_brisk` 分别把 `lab60_f50` 的 B 初始校正与 `lab60_gas`、`lab60_risk` 的 C 气路估计配对。见[组合实验记录](records/lab60_combo.md)。运行 `python finals/test_combo.py` 对照独立模型，运行 `python finals/test_field_gas.py` 检查气路异常回退。

早期单因素实验以 `lora_ver8` 为基准，分别构建 `lab60_risk`、`lab60_gas`、`lab60_f50`。各包的源文件以 [packages.json](packages.json) 同名条目为准。运行 `python finals/package.py all` 后在 `finals/dist` 执行 `sha256sum --check ../SHA256SUMS`。三项实验共用 [lv4 微调记录](records/lv4-abc-cmix-r16-e3-s417-01.md)。具体改动和验证限制见[单因素实验记录](records/lab60_field.md)。

[lora_ver8 实验记录](records/lora_ver8.md) · 早期高估保护、分组回放和末期修正。

[lora_ver7 实验记录](records/lora_ver7.md) · C 的工况修正与受限校正。使用[已登记的持久化权重](records/lv4-abc-cmix-r16-e3-s417-01.md)。

[lora_ver6 实验记录](records/lora_ver6.md) · B、C 的同父模型候选比较、五段回放、决策与资源测量。记录为发布时的离线结果。

[lora_ver5 两轮对照与限制](records/lora_ver5.md) · 该版复用下方持久化权重。训练动作代码以各版本的菜单为准，不能跨版本解释。

[lora_ver4 LoRA 训练记录与配对结果](records/lv4-abc-cmix-r16-e3-s417-01.md) · 95 条监督样本，36 次更新。16 个留出状态中动作命中由 5 次增至 10 次。内部单轮验收结果显示 C 改善、B 持平、A 回退，不代表正式成绩。提交时须单独绑定实际的持久化 Sampler。

## 选择版本

| 构建参数 | 用途 |
|---|---|
| `lora_ver52` | C 新设备轨迹估计、前向验收和 LoRA 策略选择 |
| `lora_ver51` | 比较两种观测时序假设，拒绝四项误差都没有改善的修正 |
| `lora_ver50` | 在 T01 原验收上限内融合设备自身的磨损速率与机群读数 |
| `T01` | ver47 配合气路差分与置信度补偿，保留原始包内版本标识 |
| `lora_ver49` | C 引入气路轨迹与观测间隔的联合估计，独立审核临时预测，保留 A、B 和 ver40 LoRA |
| `lora_ver48` | C 首次更新按设备选用相对磨损或双通道修正，保留同一强度的合格预测，沿用 ver40 LoRA |
| `lora_ver47` | A 冲击模式与非整数周期复核、C 首批磨损与观测间隔联合估计，沿用 ver40 LoRA |
| `lora_ver46` | A 谐波复核、C 短期寿命与磨损估计，沿用 ver40 LoRA |
| `lora_ver45` | A 共振频带复核、C 首次更新的方向与寿命约束，沿用 ver40 LoRA |
| `lora_ver44` | A 冲击周期、C 寿命外推和首次更新分离，沿用 ver40 LoRA |
| `lora_ver43` | A 限幅包络与 C 动态磨损、单传感器校正和局部更新，沿用 ver40 LoRA |
| `lora_ver42` | C 冷启动与首次更新解耦，A 双原型分类，沿用 ver40 LoRA |
| `lora_ver41` | C 冷启动与同设备条件预测，A 频谱稳健训练，沿用 ver40 LoRA |
| `lora_ver40` | C 寿命估计、独立短期验收、A/B 计算复用和新 LoRA |
| `lora_ver39` | C 弱磨损寿命、首次离散间隔更新、投影复用与三组 LoRA |
| `lora_ver38` | R7 的 A/B、C 冷启动与首次退化速率、分组风险监督 |
| `lora_ver37` | A、B 代表样本，C 全量逐航次预测与新 LoRA |
| `lora_ver36` | C 绝对寿命与首次观测间隔估计，重复轮与振动特征加速 |
| `lora_ver35` | C 工况残差、短期寿命积分、分状态监督与 B 无损加速 |
| `lora_ver34` | C 设备匹配、三种时序估计、临时读数与实际父模型复核，共享 LoRA 重新训练 |
| `lora_ver33` | C 跨传感器冷启动与逐条验收校正，沿用 ver32 选择器 |
| `lora_ver32` | C 条件寿命、临时动态延续、末端校准与学生模型，B 等值加速，重新训练 LoRA |
| `lora_ver31` | B 联合估计寿命下降速度和频谱相似度，逐批验收，重新训练选择器 |
| `lora_ver30` | B 分批读取振动数据，C 引入工况校准和滞后响应模型，三次独立微调选择器 |
| `lora_ver29` | C 引入飞行方向响应、短期寿命预测和四种初始动作，重新训练选择器 |
| `lora_ver28` | C 加强冷启动高估修正，单独复核首次采用的设备更新，沿用 ver25 选择器 |
| `lora_ver27` | C 冷启动双向校正、长期时钟双重审核和新增训练误差记录，沿用 ver25 选择器 |
| `lora_ver26` | C 冻结官方起点、低磨损校正与高磨损局部验收，沿用 ver25 选择器 |
| `lora_ver25` | A 增量验证，C 工况分型、独立退化状态和前向验收，新训练动作选择器 |
| `lora_ver24` | C 气路响应、群体寿命反演、在线估计设备退化速率，重新训练动作选择器 |
| `lora_ver23` | C 寿命归一化与短期校准，长期模型分开验收 |
| `lora_ver22` | C 冷启动以单调曲线和气路回归共同选择快慢专家，增加参考停滞保护。B 约束重试输出。沿用 ver20 选择器 |
| `lora_ver21` | C 逐设备单调曲线与残差门控，冷启动动作约束、非法回复单支验收。复用 ver20 选择器 |
| `lora_ver20` | C 寿命尺度与退化速率专家，分离临时和长期读出，双重验收。B 优化频带归约和模型加载 |
| `lora_ver19` | C 时序分型与快慢退化专家，LoRA 增加局部下调选项，压缩提示并批量投影 |
| `lora_ver18` | C 多设备寿命估计及短期前推，LoRA 可选冷启动和首次窗口策略，B 优化单条预测 |
| `lora_ver17` | C 单独限制初始寿命外推，保留后续分批更新，LoRA 选择单个方法名，A 减少重复解析 |
| `lora_ver16` | C 高寿命区温度校准、分批寿命预测与离散强度验收，A 特征复用，缩短模型提示 |
| `lora_ver15` | 主动保留、前推压力测试、低剩余寿命局部校正和增量回执核对 |
| `lora_ver14` | 四组 ABC LoRA 重训、C 四种增量配置、B 和 C 重试反馈 |
| `lora_ver13` | C 逐机交叉拟合、实际父模型残差与冷启动渐退 |
| `lora_ver12` | C 多估计分歧校正、定向增量和重试训练摘要 |
| `lora_ver11` | B 局部寿命预测、C 高估与混合偏差保护 |
| `lora_ver10` | C 健康阶段先验、训练批次寿命跨度与有条件的前瞻校正 |
| `lora_ver9` | 相对频谱、持续前向校正、气路分布保护、局部上界与分任务验收 |
| `lab60_bgas`、`lab60_brisk`、`lab60_f50`、`lab60_gas`、`lab60_risk`、`lab60_guarded` | 队内历史对照，按原标签校验值复现 |
| `lora_ver8` | C 增加起点网络保护和有条件的局部下调。压缩仅保留动作的输入 |
| `lora_ver7` | A、B 沿用 v6。C 在训练范围内估计两路温度的寿命响应，按温差方向融合续训网络，限制局部修正 |
| `lora_ver6` | 延续 A。B 处理强振动，C 结合两路温度与起点模型，按新增训练样本校正，缓存两列投影 |
| `lora_ver5` | A 频带和平方信号谱分类，B 对数频带回归，C 飞行工况修正与核回归。最差组验收与跨轮缓存 |
| `lora_ver4` | 保留 A、B 的决策逻辑。为 C 新增 P8 普通采样、L1 小步更新和 D1 偏差修正，并跨阶段记住动作成败 |
| `lora_ver3_2` | 历史对照。A 保留 Ball/Outer 候选，B、C 延续原策略。数据解码失败显式报错，记录已完成的训练步数 |
| `qwen-harness-v2-signal-v4` | 原始 Qwen Harness 对照，只替换输入解码器 |
| `starter-test-signal-v4` | 现场赛起始示例 |
| `lora_ver1-signal-v4` | 第一版残差策略 |
| `lora_ver2-full-signal-v4`、`lora_ver2-gated-signal-v4`、`lora_ver2-reuse-signal-v4` | 第二版三种候选策略 |
| `lora_ver3-signal-v4`、`lora_ver3_1-signal-v4` | 第三版历史对照。原有差异仅涉及输入处理，统一解码后两包内容相同 |

[版本映射](packages.json)按文件选择共享实现或 variants 下的历史实现。v2 的 gated、reuse 从 full 切换 MODE，v3_1 与 v3 复用同一映射。所有版本使用 v4 协议。历史版本通过 variants 固定解码实现。保留历史版本的候选和错误处理逻辑，排查新问题优先使用主版本。

## lora_ver7 的 C 决策

A0、A7 在首轮选择核参数和神经网络的最高权重。对同一个候选，先用训练数据计算工况响应，在初始神经网络上续训两遍，预测时组合两部分输出。后续仅在收到新训练样本时估计局部校正，A0 和 A7 对应 0.45 和 0.9 的强度。单次有效校正最多 5 个循环。延续 v6 的验收和宿主复核。两次求解和实际梯度更新步数合并记入首轮日志。

## lora_ver6 的决策和验收

A 的信号、训练、候选和预测沿用上一版。B 的 A0、A2 决定岭惩罚与冲击修正幅度，C 的 A0、A7 决定核宽度和起点模型权重。更新时同一编号改为控制局部校正强度。每轮调用一次模型，最多拟合一组参数。无新增训练数据且已有对应模型时仅提供 A8。失败后排除已试配置。

更新只拟合新增训练样本的中位残差。用新增和历史验证误差、总体 RMSE、最差寿命组以及主机回执决定是否换模型。新增切片比历史更差且误差下降超过 15% 时，允许总 RMSE 上升至多 2%，主机必须返回一致的测量。其余更新要求总误差严格改善。详细边界见 [drift.py](src/drift.py) 和 [入口](src/contest_submission.py)。

## lora_ver5 的决策和验收

首轮由大模型决定岭惩罚或核宽度，数据变化后重新给出可执行菜单。同一数据上排除父件已经执行过的参数，允许 A8 保留。动作越界时回退到菜单首项并记录原因。每轮必须真实调用模型，最多执行一组配置。模型是否实际选中以回执为准。已达 F1 上限的父件不再重复拟合。

A 同时检查类别召回，B、C 按公开验证寿命由低到高分为五组。候选须改善总指标，且最差类别召回下降不超过 2 个百分点或最高组 RMSE 上升不超过 2%。主机回执仍可否决。分组仅用于验收，不参与参数拟合。预测不读取状态缓存。

## lora_ver4 的 C 候选和记忆

每轮最多训练一个候选。P8 使用原始样本、8 遍、学习率 0.003、批量 64，取最终权重。L1 使用原始样本、3 遍、学习率 0.00075。D1 使用 3 遍和学习率 0.001，根据当前验证偏差方向，在训练集选取同方向误差较大的样本，最多追加 20%。同一父件候选失败后轮换方法。跨阶段摘要只保留最近三次动作、相对其各自父件的增益、采纳状态和偏差方向。严格增益验收仍只在本轮验证集上进行。旧模型或越界动作按本轮菜单回退，记录回退原因，不计为有效模型选项。

## 构建和复核

在 Python 3.11 环境安装 NumPy 1.26.4 和比赛官网提供的 contest-harness SDK 1.0.10。以下命令从仓库根目录执行。

```sh
python finals/package.py lora_ver52
python finals/package.py T01
python finals/test_local_v50.py
python finals/package.py lora_ver49
python finals/test_progress_v48.py
python finals/test_reconcile_v48.py
python finals/package.py lora_ver47
python finals/test_burst_v47.py
python finals/test_interval_v47.py
python finals/package.py lora_ver46
python finals/test_harmonics_v46.py
python finals/test_cadence_v46.py
python finals/package.py lora_ver45
python finals/test_carrier_v45.py
python finals/test_trend_v45.py
python finals/package.py lora_ver44
python finals/test_races_v44.py
python finals/test_reserve_v44.py
python finals/test_thermal_v44.py
python finals/test_transient_v43.py
python finals/test_sensor_v43.py
python finals/test_local_v43.py
python finals/test_orders_v43.py
python finals/package.py lora_ver42
python finals/test_launch_v42.py
python finals/test_fingerprint_v42.py
python finals/test_modes_v42.py
python finals/package.py lora_ver41
python finals/test_consensus_v41.py
python finals/test_condition_v41.py
python finals/test_spectral_v41.py
python finals/package.py lora_ver40
python finals/test_steady_v40.py
python finals/test_overlay_v40.py
python finals/package.py lora_ver39
python finals/test_censor_v39.py
python finals/test_update_v39.py
python finals/package.py lora_ver38
python finals/test_v38.py
python finals/test_rate_v38.py
python finals/test_response_v38.py
python finals/package.py lora_ver37
python finals/test_a_sample_v37.py
python finals/test_b_sample_v37.py
python finals/test_cold_v37.py
python finals/test_renew_v37.py
python finals/package.py lora_ver36
python finals/test_v36.py
python finals/test_speed_v36.py
python finals/test_renew_v36.py
python finals/test_cold_v36.py
python finals/test_v34.py
python finals/test_engine_v34.py
python finals/test_renew_v34.py
python finals/test_v33.py
python finals/test_v32.py
python finals/test_distill_v32.py
python finals/test_b_speed_v32.py
python finals/test_v31.py
python finals/test_b_cpu_v31.py
python finals/test_v30.py
python finals/test_v30_b.py
python finals/test_v29.py
python finals/test_v27.py
python finals/test_v26.py
python finals/test_v25.py
python finals/test_v25_a.py
python finals/test_v24.py
python finals/test_v19.py
python finals/test_v18.py
python finals/test_v17.py
python finals/test_v16.py
python finals/test_v15.py
python finals/test_v14.py
python finals/test_v13.py
python finals/test_v12.py
python finals/test_v11.py
python finals/test_v10.py
python finals/test_v9.py
python finals/test_v8.py
python finals/test_v6.py /path/to/v4
python finals/test_v4.py
python finals/test_v5.py /path/to/v4 /path/to/checkpoints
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
