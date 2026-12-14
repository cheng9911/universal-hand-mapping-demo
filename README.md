# Shared Motion Representation for Cross-Morphology Human Hand Retargeting

**English** · [简体中文](README.zh-CN.md)

**[Project website](https://cheng9911.github.io/universal-hand-mapping-paper/) · [24-second comparison](https://cheng9911.github.io/universal-hand-mapping-paper/assets/five-mano-six-hand-retargeting.mp4) · [Interactive demo](https://cheng9911.github.io/universal-hand-mapping-paper/#explorer) · [Reproduction guide in Chinese](research/REPRODUCTION.md)**

Choose a motion and a MANO hand size to compare four training targets with two unseen hands.

[![Choose a motion and a MANO hand size to compare four training targets with two unseen hands.](assets/motion-comparison.png)](https://cheng9911.github.io/universal-hand-mapping-paper/#explorer)

Cross-subject MPJPE was **0.470 mm**. LinkerHand end-to-end RMSE fell from **16.444 to 5.428 mm**. For XHand and Wuji, we evaluate joint coordinates before IK.

[Benchmarks](https://cheng9911.github.io/universal-hand-mapping-paper/#results) · [Four-hand IK](https://cheng9911.github.io/universal-hand-mapping-paper/#results-ik) · [Unseen hands](https://cheng9911.github.io/universal-hand-mapping-paper/#results-unseen) · [Ablations](https://cheng9911.github.io/universal-hand-mapping-paper/#results-ablations)

<details>
<summary><strong>Run a pretrained decoder</strong></summary>

The example runs on a CPU with Python 3.10. It includes pretrained weights, a synthetic source pose, and an aligned Inspire *Custom* rest skeleton. Use it to check the inference interface. The paper’s error metrics require the corresponding test data.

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

The expected output is `(16, 3) True`. Choose a new output filename each time you run the command.

For your own NPZ files, supply `source_m` and `target_rest_m` in metres. Place the wrist at the origin and align the coordinate axes and handedness. The joint order is **wrist, index, middle, little, ring, thumb**, with three joint origins per finger from proximal to distal. The source can be a single pose of shape `(16, 3)` or a batch of shape `(N, 16, 3)`. The external decoder uses one target rest skeleton for the entire batch. The output array `prediction_m` contains the predicted target joint origins in metres.

| `--decoder` | Model and experiment | Available checkpoints |
|---|---|---|
| `human` | Direction and bone-length MLP for the cross-subject experiment and the original LinkerHand comparison | Seeds 7, 17, 27 at 12,000 updates |
| `length` | Bone-length-conditioned MLP for the four hands included in training | Seeds 7, 17, 27 at 30,000 updates |
| `geometry` | Full rest-vector MLP baseline in the four-hand experiment | Seeds 7, 17, 27 at 30,000 updates |
| `external` | Frozen geometry-conditioned decoder for an aligned target rest skeleton | Seed 7, clean source coordinates |

The default seed is 7. Use `--seed 17` or `--seed 27` where available. The four-hand experiment used a 30,000-update MLP. The external-hand experiment used a separately trained 5,000-update MLP as its baseline.

</details>

<a name="paper-results"></a>
<details>
<summary><strong>Paper results</strong></summary>

This project transfers the same human hand motion across hand sizes and robot designs. The first stage encodes motion as 15 unit bone directions and uses the target hand’s rest geometry to predict 16 joint origins. The second stage solves for actuator commands using inverse kinematics (IK) with joint limits and coupling constraints.

The interactive demo lets you choose among five motions, three MANO hand sizes, and six robot hands. In the video, each row shows a MANO input on the left, four hands included in training (LinkerHand L20, Inspire, Ability, and SCHUNK SVH) in the middle, and two unseen hands (XHand and Wuji) on the right. The animations for XHand and Wuji add a visualization IK step after the frozen decoder. The paper evaluates these two hands at the decoder output, before IK.

| Experiment | Evaluation protocol | Reported result | Code and data |
|---|---|---|---|
| Cross-subject transfer | Each of 4,053 frames from five held-out subjects was mapped to the other four subjects, yielding 16,212 pairs | **0.470 ± 0.004 mm** MPJPE | [Results by method and seed](research/experiments/unseen_morphology_baselines_20261028/results/deterministic_20261029/main_metrics.csv) |
| Matched LinkerHand comparison | Same test frames, original checkpoints | End-to-end coordinate RMSE fell from **16.444 mm** (Vector B) to **5.428 mm** (ours), a **67.0%** reduction | [Robot comparison](research/experiments/unseen_morphology_baselines_20261028/results/deterministic_20261029/robot_metrics.csv) |
| Shared four-hand model with IK | LinkerHand, Inspire, Ability, and SVH, three seeds | End-to-end RMSE of **5.422, 6.077, 4.916, and 8.356 mm**, respectively. Mean runtime ranged from **2.17 to 3.77 ms/frame** across hands | [Errors, convergence counts, and latency](research/experiments/multi_robot_ik_revalidation_20261030/results/summary.csv) |
| Front-end transfer to unseen hands | Frozen decoder, 4,053 frames, clean MANO inputs | Coordinate RMSE of **0.456 mm** for XHand and **0.220 mm** for Wuji | [Scoring script](research/examples/score_external.py) · [Results including observation-based comparisons](research/experiments/frozen_external_frontend_20261210/results.json) |

Mean per-joint position error (MPJPE) averages the 3D Euclidean distance at each joint. Coordinate RMSE takes the root mean square over joints and individual xyz components. We generate reference positions by applying the same articulation to the target skeleton through forward kinematics (FK).

The four-hand timing covers feature extraction, decoding, coordinate transformation, and IK. It excludes capture, perception, communication, and motor execution. The hardware demonstrations show qualitative pose matching on LinkerHand L20 and Inspire.

</details>

<details>
<summary><strong>Reproduced methods and adaptations · Semantics2Hands, dex-retargeting</strong></summary>

| Paper or project | What we ran | How we adapted it |
|---|---|---|
| **Semantics2Hands: Transferring Hand Motion Semantics between Avatars**, Ye, Jia, and Xing, ACM MM 2023 | We used the authors’ network, losses, and dual-domain MixHand training at commit `3b13d35`. We retrained the model with three seeds on our subject split. | We fitted rotations to the shared 21-point observations and constructed TBS features. The MANO domain used only training subjects, and the Mixamo domain used training characters from the authors’ release. We include configurations, a compatibility patch, and source integrity records. [Paper](https://doi.org/10.1145/3581783.3612703) · [Upstream code](https://github.com/abcyzj/Semantics2Hands/tree/3b13d3591eb216ca7fd632b7d5a81a1354c8ac77) · [Data adapter](research/experiments/unseen_morphology_baselines_20261028/s2h_native_data.py) |
| **AnyTeleop**, Qin et al., RSS 2023, and **dex-retargeting** | The comparison covers the retargeting optimizer. We used the official `VectorOptimizer` and `SeqRetargeting` at commit `3f56141` with five wrist-to-fingertip vectors. | We supplied the FK and Jacobian interfaces. Configuration A uses a global scale of 1.0. Configuration B estimates one global scale from rest geometry. Both use the same optimizer. [Paper](https://doi.org/10.15607/RSS.2023.XIX.015) · [Upstream code](https://github.com/dexsuite/dex-retargeting/tree/3f56141bc8bd2760d5e452e382937269554ebb21) · [Vector adapter](research/experiments/unseen_morphology_baselines_20261028/dex_adapter.py) |
| **DexPilot**, Handa et al., ICRA 2020 | We cite DexPilot as related work. It was outside the formal benchmark. | The similarly named configuration in this repository was used to explore the library interface. [Paper](https://doi.org/10.1109/ICRA40945.2020.9197124) · [Authors’ repository](https://github.com/ankurhanda/dexpilot) |

When reusing these comparisons, please cite the original papers and describe the shared inputs, subject split, and target skeletons used here. [Frozen configurations and pair lists](research/experiments/unseen_morphology_baselines_20261028/reproduction/) · [Upstream source checks](research/experiments/unseen_morphology_baselines_20261028/results/deterministic_20261029/provenance/upstream_integrity.json)

</details>

<details>
<summary><strong>Data, models, and acknowledgments</strong></summary>

- **InterHand2.6M** provides the subjects, motions, and hand annotations. We use **MANO** for human hand geometry and the **SMPL-X** implementation to verify skinning. Obtain the original annotations and MANO files from the authors under their respective terms. [InterHand2.6M](https://github.com/facebookresearch/InterHand2.6M) · [Dataset paper](https://doi.org/10.1007/978-3-030-58565-5_33) · [MANO project and paper](https://mano.is.tue.mpg.de/) · [SMPL-X](https://github.com/vchoutas/smplx)
- The Semantics2Hands comparison uses rotation transforms from **PyTorch3D**. We use **MediaPipe** for live observations, **Three.js** for the interactive viewer, and **Blender** for the comparison video. [Pinned PyTorch3D revision](https://github.com/facebookresearch/pytorch3d/tree/297020a4b1d7492190cb4a909cafbd2c81a12cb5) · [MediaPipe](https://github.com/google-ai-edge/mediapipe) · [Three.js license](vendor/THREE-LICENSE.txt) · [Blender](https://www.blender.org/)
- The Inspire, Ability, and SCHUNK SVH models come from **dex-urdf**, which lists the original sources and licenses for each hand and requests citation of *Bunny-VisionPro*. [dex-urdf](https://github.com/dexsuite/dex-urdf) · [Bunny-VisionPro](https://arxiv.org/abs/2407.03162) · [PSYONIC](https://github.com/psyonicinc/ability-hand-api) · [SCHUNK](https://github.com/SCHUNK-GmbH-Co-KG/schunk_svh_ros_driver)
- The LinkerHand L20 experiment uses the left-hand description. The external-hand experiments use XHand geometry from **DexScrew** and Wuji geometry from **TopoRetarget**. Our frozen decoder produced the motion predictions reported for these hands. [LinkerHand L20](https://linkerbot.cn/details/LinkerHandL20/) · [DexScrew](https://github.com/x-robotics-lab/dexscrew) · [TopoRetarget](https://github.com/wuji-technology/toporetarget) · [Official Wuji models](https://github.com/wuji-technology/wuji-description)
- The adapters include the authors’ license notices for Semantics2Hands and dex-retargeting. Third-party datasets, auxiliary characters, robot visuals, and software retain their original licenses. [Third-party notices](research/third_party_notices/)

</details>

<details>
<summary><strong>Repository guide</strong></summary>

| Directory | Contents |
|---|---|
| [Human motion training](research/experiments/shared_motion_expansion/) | Subject splits, unit bone directions, shared-articulation FK supervision, training, and evaluation |
| [Four-hand training](research/experiments/multi_robot_condition_training_20261030/) | Matched training for bone-length and rest-vector decoders |
| [Constrained IK](research/experiments/multi_robot_ik_revalidation_20261030/) | Predicted and reference targets evaluated with the same solver, joint-limit checks, and coupling checks |
| [Unseen-hand decoder](research/experiments/zero_shot_frontend_20261210/) | Geometry-conditioned predictions, clean and noise-augmented checkpoints |
| [Baseline experiments](research/experiments/unseen_morphology_baselines_20261028/) | Observation fitting, Vector and S2H adapters, training configurations, and deterministic replay |
| [Live control](research/live_control/) | Camera observations, filtering, coordinate mapping, IK, and hardware interfaces |
| [Video generation](research/work/paper_site_simulation_20261211/) | MANO sequences, robot retargeting, Blender scenes, and video composition |

The project site starts at [index.html](index.html). The interactive player lives in [explorer.js](explorer.js). The site runs directly in a browser. See the reproduction guide for the dependencies needed to run local inference and full experiments.

</details>
