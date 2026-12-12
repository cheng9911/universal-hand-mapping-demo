# 实验复现指南

以下命令均从克隆后的 `research/` 目录运行。只查看结果表可以直接打开仓库中的 CSV 和 JSON。运行预训练解码器只需根 README 的 Python 环境。重新训练和整链 IK 重放还需要本节列出的数据及机器人模型。

## 1. 固定输入和数据划分

| 输入 | 获取及放置位置 |
|---|---|
| InterHand2.6M | 从作者发布页取得 **5 fps annotations**。解压后应能读取 `data/public/interhand/annotations/annotations/subject.txt`，以及同级 `machine_annot/`、`human_annot/`。归档 SHA-256 记录在[数据清单](artifacts/interhand_real_data_manifest.json)。[官方发布页](https://github.com/facebookresearch/InterHand2.6M/releases/tag/v1.0) |
| MANO | 从作者处按许可取得文件，放在 `mano_v1_2/models/MANO_LEFT.pkl` 和 `MANO_RIGHT.pkl`。人体主实验使用左手，S2H 准备步骤还会读取右手模型。[MANO](https://mano.is.tue.mpg.de/) |
| MixHand 辅助角色 | 从 Semantics2Hands 的发布包提取 Aj、BigVegas、Kaya 和 SportyGranny 的 NPY，放在 `work/unseen_morphology_baselines_20261028/official_mixhand/`。归档校验值、训练及验证角色有[单独清单](experiments/unseen_morphology_baselines_20261028/reproduction/downloads/provenance.json)。[作者项目](https://abcyzj.github.io/S2H/) |
| 机器人模型 | LinkerHand 左手和引用网格放入 `left/`，入口为 `left/linkerhand_l20_left.urdf`。将 `DEX_URDF_HANDS` 指向 dex-urdf 的 `robots/hands/`。XHand、Wuji 和 Shadow 的 URDF 可通过外部手实验脚本的位置参数提供。六款模型与原始来源列在[根 README](../README.md)。 |

主体级划分为训练 21 人 / 12,025 帧，验证为主体 9 / 1,796 帧，严格未见测试为主体 10、11、24、25、26 / 4,053 帧。每个测试帧映射到其余四个未见主体，得到 16,212 个有序配对。另有 488 个已见主体跨序列帧用于独立诊断。原始帧标识、源/目标主体和配对 ID 可在[主实验配对表](experiments/unseen_morphology_baselines_20261028/reproduction/main_pairs.csv)中核对。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python scripts/prepare_public_datasets.py \
  --interhand-root data/public/interhand/annotations --synthetic-path '' \
  --out artifacts/interhand_unified_human_to_custom_mano.npz
python experiments/shared_motion_expansion/prepare.py
python experiments/shared_motion_expansion/freeze.py
```

第一步重建历史 8,247 帧索引，扩展实验用它核对样本身份。第二步按被试与序列去重、统一左手和坐标单位，生成 `work/expansion/data.npz`。冻结步骤会检查训练与留出主体的隔离。已有正式运行应保留原目录，在新的检出目录开展重训练。

## 2. 重算外部手型的前端结果

只要完成上面的数据准备，即可用公开的洁净权重和已冻结、对齐的目标几何遍历所有测试帧。

```bash
OPENBLAS_NUM_THREADS=1 python examples/score_external.py work/expansion/data.npz
```

| 目标 | 输入帧数 | 预期逐坐标 RMSE |
|---|---:|---:|
| XHand | 4,053 | 0.456 mm |
| Wuji | 4,053 | 0.220 mm |

函数 `ZeroShotDecoder.geometry` 只读源关节原点和目标静止几何。评分脚本另用源人体的父关节旋转生成该目标的 FK 参考。原始 URDF 点位、对齐后的静止坐标和检查点哈希见[冻结记录](experiments/frozen_external_frontend_20261210/freeze.json)。洁净源、观测源、噪声增强与人体标注校正的结果分栏保存在[结果文件](experiments/frozen_external_frontend_20261210/results.json)。扩大到完整观测域重放时，应在独立实验副本中运行 [study.py](experiments/frozen_external_frontend_20261210/study.py)，按实际资产位置重新冻结文件路径；原记录保留历史机器上的绝对路径和哈希。

## 3. 跨主体基线与 Semantics2Hands 重训练

```bash
conda env create -f environment-baselines.yml
conda activate uhm-baselines
python scripts/setup_baseline_sources.py
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
EXP=experiments/unseen_morphology_baselines_20261028
python "$EXP/prepare_protocol.py"
python "$EXP/verify_model.py"
python "$EXP/prepare_observations.py" generate
python "$EXP/prepare_observations.py" fit
python "$EXP/target_models.py"
python "$EXP/prepare_s2h.py"
python "$EXP/s2h_adapter.py"
python "$EXP/prepare_mixamo.py" --roles Aj,BigVegas,Kaya --output mixamo_train_left_windows.npy
python "$EXP/prepare_mixamo.py" --roles SportyGranny --output mixamo_val_left_windows.npy
python "$EXP/custom_model.py"
python "$EXP/s2h_custom.py"
python "$EXP/retrain_ours.py"
python "$EXP/s2h_training_control.py"
for seed in 7 17 27; do
  S2H_TORCH_THREADS=4 OMP_NUM_THREADS=4 python "$EXP/s2h_native_data.py" fit \
    --config "work/unseen_morphology_baselines_20261028/s2h_configs/seed${seed}.yaml"
done
```

安装脚本在已激活的 `uhm-baselines` 环境中获取固定提交，注册源码路径，并为 S2H 应用[兼容补丁](experiments/unseen_morphology_baselines_20261028/reproduction/s2h_compatibility.patch)。训练配置生成器会按当前检出目录写入资产位置。归档的[三份原始 YAML](experiments/unseen_morphology_baselines_20261028/reproduction/s2h_configs/)供核对超参数。

- **共同观测**为腕规范化的 16 个关节原点加 5 个表面指尖。Vector 使用腕到指尖的向量；S2H 的 21 点拟合器估计输入旋转。论文的前端计时包含这个输入适配步骤。
- **Vector** 使用官方优化器的默认平滑与序列初始化，在切换真实序列或目标时重新置状态。保留 Huber 向量目标及该版本的梯度行为。缩放 B 根据静止几何自动计算，不读取测试参考。[官方优化器适配](experiments/unseen_morphology_baselines_20261028/dex_adapter.py)
- **S2H** 采用官方 ASRN/TBSNet 架构、原生损失、8 帧窗口、100 轮、batch 64、Adam 学习率 1e-4、梯度裁剪 0.5。MANO 域按本文主体划分，Mixamo 域训练使用前三个角色，验证使用 SportyGranny。公开的原论文预训练权重没有用于本对照。自动静止轴初始化、CPU 环境和数据划分是与作者原实验的重要差异。[原始网络与适配核验](experiments/unseen_morphology_baselines_20261028/results/deterministic_20261029/provenance/upstream_integrity.json)
- **本项目的跨人模型**用 12,000 次更新、batch 128。可用 `predict.py --decoder human` 加载这组权重。主表报告三个种子的均值和样本标准差。
- **重放与计时**的驱动分别为 [deterministic_execution.py](experiments/unseen_morphology_baselines_20261028/deterministic_execution.py) 和 [repeat_robot_latency.py](experiments/unseen_morphology_baselines_20261028/repeat_robot_latency.py)。它们依赖准备阶段、原始训练输出和前置比较产生的冻结文件。旧运行的输入记录或哈希不匹配时，会终止。计时需在目标机器重新测量。

准备好配对、目标模型和三组训练结果后，可单独运行主实验。下列命令生成主配对的各方法输出，并用共同参考计算指标。

```bash
python "$EXP/run_human_comparison.py" --collection main
for seed in 7 17 27; do
  python "$EXP/run_s2h_comparison.py" --seed "$seed" --collection main
done
python "$EXP/analyze_human.py" --collection main
```

## 4. 四手训练、留一手实验与 IK

在已准备好上述数据、基线产物和机器人文件的环境中，按以下顺序运行。历史样本索引、权重与新结果位于各自的 `work/` 子目录。

```bash
mkdir -p work/cross_robot_custom_20261030
python experiments/cross_robot_custom_20261030/audit.py
python experiments/cross_robot_custom_20261030/prepare.py --hands svh
python experiments/cross_robot_custom_20261030/prepare.py --hands inspire ability --virtual-markers-authorized
python experiments/multi_robot_condition_pilot_20261030/run.py
python experiments/multi_robot_condition_training_20261030/train_compare.py
```

Inspire 和 Ability 的刚性标记依照训练人体的指节比例补齐。5,000 步的单种子 pilot 比较包含与留出某个目标的训练折，验证选模也排除留出手。30,000 步、batch 256 的三种子模型统一覆盖四手。实验代码中 `old_custom` 表示 LinkerHand 对应的 Custom。可通过 [holdout 审查](experiments/holdout_audit_20261210/metrics.json)与[四手训练表](experiments/multi_robot_condition_training_20261030/results/summary.csv)分别核验。

完整 IK 链另依赖原三手计算和确定性基线运行的逐帧结果。先运行 [cross_robot_custom 的 run.py](experiments/cross_robot_custom_20261030/run.py) 生成三手历史输出，再用 [四手重放驱动](experiments/multi_robot_ik_revalidation_20261030/run.py) 和同目录 `verify_report.py` 重算与核验。可用 `LINKER_PYTHON` 指定匹配 LinkerHand 历史环境的 Python 路径。论文原始 LinkerHand 重放使用 NumPy 1.26.4 / SciPy 1.15.3，其他手历史运行使用 NumPy 1.21.5 / SciPy 1.8.0。求解器比较保留限位、mimic 耦合、迭代上限和未收敛帧。解码目标到同一参考的端到端误差、IK 跟踪误差以及参考目标通过同一 IK 的残差分别记录。

## 5. 公开包的内容与运行边界

仓库提供研究代码、我们训练的前端权重、配对标识、原始对照的配置与兼容补丁、汇总指标和网页运行资源。完整训练依赖授权获取的 MANO、InterHand 与 MixHand 文件，机械手驱动需要对应型号的 SDK 和设备。原始序列、第三方基线训练权重及历史机器的大型逐帧工作目录由读者在本地准备。部分历史审计或诊断脚本记录了绝对路径、环境版本和运行顺序，复用时须对应到本机资产。文中的定量结果来自论文实验，网页演示的重采样动画仅供逐帧比较手势。
