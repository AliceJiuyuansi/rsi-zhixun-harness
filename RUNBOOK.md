# v24 P1b 企业试运行

本提交与下列赛前 SwanLab 离线回放绑定。后续正式评测若选用同一冻结源码和镜像，可直接复用本说明书与这份赛前记录。模型来源为 base，无 sampler 权重。

本镜像沿用第22版的基础 Qwen/Qwen3.5-4B 控制器。A 在首次可信漂移时使用 3 倍学习率，漂移轮最多请求 20 个 epoch，累计请求上限 160，早停 patience=2。B、C 使用 0.17 发布逻辑。按平台标准 SDK 入口执行 describe、train 和 predict。离线证据使用公开样本回放，所列 CPU 增量来自 P1 宿主规模配对实验。

提交附件仅更换归档封装。原离线实验 tar SHA-256 `b3d0ffb2a1e53a42679b0fe1845019a4bf9006eba2884aeb883e054b9af2756b`，本次导入 tar SHA-256 `9dec2ef53d272693e4c340a39919abc8df5099a8785e6f8e1508b06d3d9dd168`。两者的模型源码、启动配置、运行时文件系统各层、镜像标签均相同，冻结 config 摘要 `sha256:6bcd553df19e924edff735069c8a4173a45e9fd9f0980c5cd0120bf4bfb4da68`。

基础模型 `Qwen/Qwen3.5-4B`。

固定源码 https://github.com/AliceJiuyuansi/rsi-zhixun-harness/commit/13264743f85ecdee644f18257d5e7b23e6fcf257

镜像 tar SHA-256 `9dec2ef53d272693e4c340a39919abc8df5099a8785e6f8e1508b06d3d9dd168`。

本候选公开数据离线实验 https://swanlab.cn/@xiangxinnidexin/rsi-zhixun/runs/wiifgniq

- bc `a49b718893d035eaf502a5e565b8cfdbd7d60c0cc074f47855015844372b95c5`
- edge_exhausted `5594a49ab4fea7492c0e9105284794a00cc3b03f6b368394d1e7dc19cde3efba`
- edge_remaining `d15a95d930330bf3494c2ab9018477d3b9702a7e6993c3579f4a26c6b984f06e`
- evidence_checksum_list `f6ae89b2e9ee18443136710d849d5e8b665106a17d764f98814dacde9568f7d4`
- gate `422fe323ba8ba8b72720679bc978bb4eb059f76e9fd659af8f50a3c32e105f5c`
- host_rounds `3d03d2ae5e427066e890dc556257fe9b776f77db99b1749ad525827d16bd3a80`
- image_predictions `eb384bb6558537f4c9c7f8eadf1a5caf270358af3e648db7becfa206ebdab93d`
- p1_cost `5d8795bc94ba015e67743b4f4741282b0924f2da70e99a17273fe17323c88a04`
- reloaded_training `e2f9e9df816c48e739e557f2db77ce4aa62dc0c28eeac3e26b88b7bb118e5da3`
- report `0eb1541e8a30844dd18a510112237ff16f87bd8e01e97e19a15343ce65fd6c21`
- retention `0addb4ea7727893e77f5f406d2dab09016f21d60130013ce69e69e4036dac3f9`
- source_freeze `d96a6443b23da8021e09d8800b48f0f8be84fd1fb108d6915e24b7f836ee0955`
- source_positive `08218ab3bd43d076191a46a7f3e83eabed5c00c9bd2ed26ba6180d41083aecab`
- synthetic_predictions `72af154dcfc7e9449af8cc69b3e87d74362697ce6fb11f3023cf3a1d99e0d0bc`
