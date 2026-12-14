# Shared Motion Representation for Cross-Morphology Human Hand Retargeting

[English](README.md) · **简体中文**

**[项目网站](https://cheng9911.github.io/universal-hand-mapping-paper/) · [24 秒映射视频](https://cheng9911.github.io/universal-hand-mapping-paper/assets/five-mano-six-hand-retargeting.mp4) · [交互演示](https://cheng9911.github.io/universal-hand-mapping-paper/#explorer) · [复现实验指南](research/REPRODUCTION.md)**

选择动作和 MANO 手型，同步对比四款训练手和两款未见手。

[![选择动作和 MANO 手型，同步对比四款训练手和两款未见手。](assets/motion-comparison.png)](https://cheng9911.github.io/universal-hand-mapping-paper/#explorer)

跨被试 MPJPE 为 **0.470 mm**。LinkerHand 端到端 RMSE 从 **16.444 mm** 降至 **5.428 mm**。XHand 和 Wuji 仅评估 IK 前的关节坐标。

[基线对比](https://cheng9911.github.io/universal-hand-mapping-paper/#results) · [四手 IK](https://cheng9911.github.io/universal-hand-mapping-paper/#results-ik) · [未见手泛化](https://cheng9911.github.io/universal-hand-mapping-paper/#results-unseen) · [消融实验](https://cheng9911.github.io/universal-hand-mapping-paper/#results-ablations)

<details>
<summary><strong>五分钟运行预训练模型</strong></summary>

以下命令使用 Python 3.10，在 CPU 上运行。示例自带权重，以及一帧按几何规则构造的源姿态和一个对齐的 Inspire Custom 静止骨架。它用于验证输入输出接口；论文误差需在对应测试集上计算。

```bash
git clone https://github.com/cheng9911/universal-hand-mapping-paper.git
cd universal-hand-mapping-paper
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r research/requirements.txt
python research/predict.py --decoder length \
  --input research/examples/illustrative_pose.npz --output prediction.npz
python -c "import numpy as np; p=np.load('prediction.npz')['prediction_m']; print(p.shape, np.isfinite(p).all())"
```

预期得到 `(16, 3) True`。命令要求输出路径尚不存在。使用自己的 NPZ 时，提供以米为单位的 `source_m` 和 `target_rest_m`，均以腕为原点，左右手约定和坐标轴已对齐。点序为腕、食指、中指、小指、无名指、拇指，每指按近端到远端排列三个关节原点。输入支持单帧或 `(N,16,3)` 批次。外部解码器在整个批次共享一副目标静止骨架。输出 `prediction_m` 为目标关节原点坐标。

| `--decoder` | 对应模型 | 检查点 |
|---|---|---|
| `human` | 跨人体主实验、原始 LinkerHand 对照使用的方向与骨长 MLP | seed 7、17、27，12,000 次更新 |
| `length` | 四款训练覆盖手使用的骨长条件模型 | seed 7、17、27，30,000 次更新 |
| `geometry` | 四手训练中的完整静止骨向量 MLP 对照 | seed 7、17、27，30,000 次更新 |
| `external` | 已知对齐目标骨架的冻结几何解码器 | seed 7，洁净源坐标 |

默认种子为 7，可通过 `--seed 17` 或 `--seed 27` 选择相应检查点。四手的 30,000 步 MLP 和外部手实验中的 5,000 步 MLP 对照来自不同训练设置。

</details>

<a name="paper-results"></a>
<details>
<summary><strong>论文结果及对应代码</strong></summary>

将同一段人手运动映射到不同尺寸的人手和异构机器人手。第一阶段提取 15 根骨骼的单位方向，根据目标手的静止几何解码 16 个关节原点。第二阶段通过带关节限位和驱动耦合约束的逆运动学（IK）求解机器人指令。

网页可以切换 5 种动作、3 档 MANO 手型和 6 款目标手。视频左侧为 MANO 输入，中间为训练覆盖的 LinkerHand L20、Inspire、Ability 和 SCHUNK SVH，右侧为训练留出的 XHand 和 Wuji。后两款手的动画在冻结前端之后额外使用可视化 IK。外部手的定量实验在前端关节坐标处评分。

| 问题 | 测试条件 | 论文报告值 | 实现或结果 |
|---|---|---|---|
| 未见操作者之间的运动迁移 | 5 位留出被试，4,053 帧映射到各自以外的 4 位目标被试，16,212 对 | MPJPE **0.470 ± 0.004 mm** | [逐方法、逐种子结果](research/experiments/unseen_morphology_baselines_20261028/results/deterministic_20261029/main_metrics.csv) |
| 原始 LinkerHand 端到端对照 | 相同测试帧，原始检查点 | Vector B **16.444 mm**，本文 **5.428 mm**，逐坐标 RMSE 降低 **67.0%** | [机器人对照结果](research/experiments/unseen_morphology_baselines_20261028/results/deterministic_20261029/robot_metrics.csv) |
| 统一训练的四手模型与 IK | LinkerHand、Inspire、Ability、SVH，3 个种子 | 端到端 RMSE 依次为 **5.422、6.077、4.916、8.356 mm**；各手平均 **2.17–3.77 ms/帧** | [逐手误差、收敛计数与延迟](research/experiments/multi_robot_ik_revalidation_20261030/results/summary.csv) |
| 新机器人形态的前端泛化 | XHand、Wuji，冻结模型，4,053 帧，洁净 MANO 输入 | 逐坐标 RMSE **0.456、0.220 mm** | [重算脚本](research/examples/score_external.py) · [含观测域对照的结果](research/experiments/frozen_external_frontend_20261210/results.json) |

MPJPE 对每个关节计算三维欧氏距离后取平均。逐坐标 RMSE 则对点和 xyz 分量一起取均方根。参考坐标通过相同关节运动驱动目标骨架的前向运动学获得。四手计时包含特征计算、解码、坐标变换和 IK，采集、感知、通信与电机执行在计时范围之外。硬件演示为 LinkerHand L20 和 Inspire 的定性姿态对照。

</details>

<details>
<summary><strong>复现了哪些外部工作 · Semantics2Hands, dex-retargeting</strong></summary>

| 论文或项目 | 本仓库实际运行的内容 | 本项目做的适配 |
|---|---|---|
| **Semantics2Hands: Transferring Hand Motion Semantics between Avatars**，Ye、Jia、Xing，ACM MM 2023 | 固定作者提交 `3b13d35`，使用官方网络、原生损失和 MixHand 双域训练，在本论文划分上重新训练三个种子 | 从统一的 21 点观测拟合旋转并构造 TBS 特征。MANO 域只用训练被试，Mixamo 域使用发布包中的训练角色。附训练配置、兼容补丁和源码一致性记录。[论文](https://doi.org/10.1145/3581783.3612703) · [作者代码](https://github.com/abcyzj/Semantics2Hands/tree/3b13d3591eb216ca7fd632b7d5a81a1354c8ac77) · [数据适配](research/experiments/unseen_morphology_baselines_20261028/s2h_native_data.py) |
| **AnyTeleop**，Qin 等，RSS 2023；**dex-retargeting** 工具库 | 固定 `3f56141`，调用官方 `VectorOptimizer` 与 `SeqRetargeting`，评估腕到五个指尖的向量目标。复现范围为重定向优化器 | 提供实验所需的 FK 与雅可比接口。A 使用全局缩放 1.0，B 用静止几何估计单一缩放系数。两者是同一实现的两个配置。[论文](https://doi.org/10.15607/RSS.2023.XIX.015) · [作者代码](https://github.com/dexsuite/dex-retargeting/tree/3f56141bc8bd2760d5e452e382937269554ebb21) · [Vector 适配代码](research/experiments/unseen_morphology_baselines_20261028/dex_adapter.py) |
| **DexPilot**，Handa 等，ICRA 2020 | 在论文相关工作中引用；正式比较没有 DexPilot 的实验行 | 仓库内同名配置用于工具库接口探索。引用原论文时请使用原作者信息。[论文](https://doi.org/10.1109/ICRA40945.2020.9197124) · [作者仓库](https://github.com/ankurhanda/dexpilot) |

重用这些比较结果时，请同时引用对应原论文，并说明这里使用了统一的输入、数据划分和目标骨架。[冻结配置与匹配清单](research/experiments/unseen_morphology_baselines_20261028/reproduction/) · [上游源码核验](research/experiments/unseen_morphology_baselines_20261028/results/deterministic_20261029/provenance/upstream_integrity.json)

</details>

<details>
<summary><strong>数据、模型和代码致谢</strong></summary>

- **InterHand2.6M** 提供被试、动作及手部标注，**MANO** 提供人体手部模型，**SMPL-X** 实现用于核查蒙皮。原始标注和 MANO 模型文件按各自条款从作者处获取。[InterHand2.6M](https://github.com/facebookresearch/InterHand2.6M) · [数据集论文](https://doi.org/10.1007/978-3-030-58565-5_33) · [MANO 项目与论文](https://mano.is.tue.mpg.de/) · [SMPL-X](https://github.com/vchoutas/smplx)
- **PyTorch3D** 的旋转变换用于 Semantics2Hands 对照。实时观测代码使用 **MediaPipe**，网页渲染使用 **Three.js**，对照视频使用 **Blender**。[PyTorch3D 固定版本](https://github.com/facebookresearch/pytorch3d/tree/297020a4b1d7492190cb4a909cafbd2c81a12cb5) · [MediaPipe](https://github.com/google-ai-edge/mediapipe) · [Three.js 与许可](vendor/THREE-LICENSE.txt) · [Blender](https://www.blender.org/)
- Inspire、Ability、SCHUNK SVH 的几何来自 **dex-urdf** 汇集的手模型。该库列有逐型号来源与许可，并给出了 *Bunny-VisionPro* 的首选引用。[dex-urdf](https://github.com/dexsuite/dex-urdf) · [Bunny-VisionPro](https://arxiv.org/abs/2407.03162) · [PSYONIC](https://github.com/psyonicinc/ability-hand-api) · [SCHUNK](https://github.com/SCHUNK-GmbH-Co-KG/schunk_svh_ros_driver)
- LinkerHand L20 的实验使用对应左手描述。外部形态实验通过 **DexScrew** 资产取得 XHand 描述，通过 **TopoRetarget** 资产取得 Wuji 描述。这两个项目提供了模型来源，论文表格中的运动预测由本仓库的冻结解码器生成。[LinkerHand L20](https://linkerbot.cn/details/LinkerHandL20/) · [DexScrew](https://github.com/x-robotics-lab/dexscrew) · [TopoRetarget](https://github.com/wuji-technology/toporetarget) · [Wuji 官方模型](https://github.com/wuji-technology/wuji-description)
- Semantics2Hands 与 dex-retargeting 的作者许可声明随适配代码提供。第三方数据、辅助角色、机械手外观及软件各自适用其原始许可。[第三方声明](research/third_party_notices/)

</details>

<details>
<summary><strong>代码导航</strong></summary>

| 目录 | 内容 |
|---|---|
| [人体配对与训练](research/experiments/shared_motion_expansion/) | 被试划分、单位方向表示、共享运动 FK 教师、训练和评估 |
| [四手机器人条件训练](research/experiments/multi_robot_condition_training_20261030/) | 骨长和静止骨向量解码器的匹配训练 |
| [约束 IK](research/experiments/multi_robot_ik_revalidation_20261030/) | 同一 IK 下的预测目标与参考目标重放、关节限位及耦合检查 |
| [外部手型前端](research/experiments/zero_shot_frontend_20261210/) | 目标几何条件预测、洁净及噪声增强权重 |
| [对照实验](research/experiments/unseen_morphology_baselines_20261028/) | 观测拟合、Vector 与 S2H 适配、训练配置、确定性重放 |
| [在线控制](research/live_control/) | 相机观测、滤波、坐标映射、IK 及硬件接口 |
| [视频生成](research/work/paper_site_simulation_20261211/) | MANO 序列、机器人映射、Blender 场景与合成脚本 |

网页静态入口为 [index.html](index.html)，交互播放器在 [explorer.js](explorer.js)。查看视频与使用交互演示均可直接打开项目网站；本地模型推理和完整实验所需的依赖分别列在复现指南中。

</details>
