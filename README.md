<p align="center"><img src="assets/logo.png" width="420" alt="PhysBrain"></p>

# PhysBrain-1.5-VLA-3B

[PhysBrain 1.5](https://github.com/DeepCybo-PhysAI/PhysBrain-1.5) is an embodied foundation model built on Qwen3-VL. It interprets physical scenes, generates actions toward a goal, and predicts how the scene may change.

**PhysBrain-1.5-VLA-3B** builds upon **PhysBrain-1.5-2B** and extends its capabilities to vision-language-action modeling for bimanual manipulation. The model uses the task instruction, camera images, and robot state to predict joint positions for both arms and the opening of each gripper.

This release includes two PhysBrain-1.5-VLA-3B checkpoints fine-tuned on RoboDojo data. This repository provides code for inference, evaluation on the [RoboDojo benchmark](https://robodojo-benchmark.com/), and fine-tuning.

## RoboDojo Benchmark Results

Each checkpoint was evaluated on all 42 RoboDojo-Sim tasks across three seeds, for a total of 6,300 episodes per checkpoint.

| Checkpoint | Avg. Score ↑ | Avg. SR ↑ | Score (w/o Open) ↑ | SR (w/o Open) ↑ |
| --- | ---: | ---: | ---: | ---: |
| [`model.pt`](https://huggingface.co/DeepCybo/PhysBrain-1.5-VLA-3B-RoboDojo/blob/main/model.pt) | 50.47 | 45.78% | 56.00 | 50.26% |
| [`model-1214.pt`](https://huggingface.co/DeepCybo/PhysBrain-1.5-VLA-3B-RoboDojo/blob/main/model-1214.pt) | **53.21** | **48.17%** | **59.36** | **53.24%** |

The RoboDojo team evaluated `model.pt`. We evaluated `model-1214.pt` on our own infrastructure following the [RoboDojo evaluation protocol](https://robodojo-benchmark.com/leaderboard/protocol?lang=en).

## Installation

Clone the repository and create a Python 3.10 environment for the policy. The installation below includes the dependencies for inference and fine-tuning.

```bash
git clone https://github.com/DeepCybo-PhysAI/PhysBrain-1.5-VLA-3B.git
cd PhysBrain-1.5-VLA-3B

conda create -n physbrain-vla python=3.10 -y
conda activate physbrain-vla
python -m pip install -e '.[training]'
```

**The default checkpoint for inference, RoboDojo evaluation, and fine-tuning is `model-1214.pt`.** Set `MODEL` to the [Hugging Face repository ID](https://huggingface.co/DeepCybo/PhysBrain-1.5-VLA-3B-RoboDojo) or to the directory containing your local checkpoint bundle.

```bash
export MODEL=DeepCybo/PhysBrain-1.5-VLA-3B-RoboDojo
physbrain-vla download --model "$MODEL"
```

The command downloads the weights, configuration, normalization statistics, and processor files. To view an evaluation episode, download its task and seed archive from the [rollout videos](https://huggingface.co/DeepCybo/PhysBrain-1.5-VLA-3B-RoboDojo/tree/main/videos). Each `videos/<task>/seed_<n>.tar` contains head and wrist camera recordings.

### Run the leaderboard checkpoint

[![RoboDojo Sim success rate for model.pt, 45.78% on 42 tasks](https://img.shields.io/badge/RoboDojo%20Sim%20%C2%B7%20model.pt-45.78%25%20SR-176454)](https://physicalysis.com/rankings/manipulation/policies?by=robodojo-sim&maker=deepcybo#chart "View the results on Physicalysis")

RoboDojo measured 45.78% success with `model.pt`. The [loader](physbrain_vla/model.py) prefers `model-1214.pt` when both files are present. To test the leaderboard weights, download them into a fresh directory.

```bash
export MODEL="$(mktemp -d)"
hf download DeepCybo/PhysBrain-1.5-VLA-3B-RoboDojo \
  --revision a6e84df7236453beb3480939cd0481919fb4739b \
  --local-dir "$MODEL" --include model.pt --include '*.json' --include 'processor/*'
```

Use this `$MODEL` in the [evaluation example](#inference-and-robodojo-evaluation) in the same shell. That example runs one task and seed. The published rate covers 42 tasks and three seeds.

## Fine-tuning

The VLM and DiT components can be initialized independently through the [training configuration](training/config.yaml). By default, both components use the released [`model-1214.pt`](https://huggingface.co/DeepCybo/PhysBrain-1.5-VLA-3B-RoboDojo/blob/main/model-1214.pt) checkpoint, which is automatically downloaded from Hugging Face. Users can optionally provide custom pretrained weights for either component.

Set `model.vlm_init` or `model.dit_init` to a local PyTorch checkpoint path, or use `--vlm-init` and `--dit-init`. Each accepts a full VLA state dict or the corresponding module's state dict. The VLM includes the vision encoder. The DiT option covers the entire action head, including the state and action encoders and action decoder. Leave either setting at `null` to use the default weights for that component.

Download the [official RoboDojo HDF5 episodes](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/main/data/RoboDojo) and set `DATA_ROOT` to the directory containing the task folders. The reader loads the JPEG frames, instruction, states, and actions directly from each episode.

```bash
export DATA_ROOT=/path/to/data/RoboDojo

accelerate launch --config_file training/accelerate.yaml -m training.train \
  --config training/config.yaml \
  --data-root "$DATA_ROOT" \
  --output-dir outputs/robodojo
```

The HDF5 reader indexes `<task>/arx_x5/data/episode_*.hdf5` in the published 35-task list, ordered by task and then filename. With a partial download, `episode_indices` refer to the available files. Check the startup log for the episode count (3,500 for the full split).

The supplied configuration compensates for a one-frame image lag in legacy recordings. It uses initial head frame 1 and current frames `t+1` with state and action at `t`, and omits the last row of each episode. For pre-aligned recordings, add `--no-legacy-robodojo-image-alignment`. To use LeRobot v2.1, pass `--data-format lerobot` and point `--data-root` at the directory containing `meta/`, `data/`, and `videos/`.

The supplied [Accelerate configuration](training/accelerate.yaml) uses eight GPUs on one machine. Set `num_processes` to the number of GPUs available. Use the [training configuration](training/config.yaml) to set the batch size, learning rate, and checkpoint frequency.

## Inference and RoboDojo evaluation

To verify that the checkpoint loads on your GPU and produces actions, run a single prediction on synthetic observations.

```bash
physbrain-vla smoke --model "$MODEL"
```

To evaluate the policy in simulation, set up the official RoboDojo simulator and its XPolicyLab checkout. Run the following command from the policy environment. Set `--robodojo-root` to the simulator checkout and `--eval-env` to its Conda environment name.

```bash
physbrain-vla eval-robodojo \
  --model "$MODEL" \
  --robodojo-root /path/to/RoboDojo \
  --policy-env physbrain-vla \
  --eval-env RoboDojo \
  --task stack_blocks \
  --seed 0
```

This example installs the [policy adapter](evaluation/RoboDojo) into the specified checkout and launches the official evaluator for `stack_blocks` on seed 0 with the task's native evaluation count. See the [full RoboDojo evaluation guide](evaluation/RoboDojo/README.md) for simulator setup and result files.


## Citation

If you use **PhysBrain 1.5** or **PhysBrain-1.5-VLA-3B** in your research, please cite our technical report.

```bibtex
@misc{physbrain-1.5-vla-3B-robodojo,
  title  = {{PhysBrain-1.5-VLA-3B-RoboDojo}},
  author = {Lian, Shijie and Yu, Bin and Chang, Zheng and Qu, Dingqian and Yang, Chaoyang and Du, Yichao and Hu, Kai and Huang, Cong and Zhang, Zhirui and Wang, Jingdong and Chen, Kai},
  year   = {2026},
  url    = {https://huggingface.co/DeepCybo/PhysBrain-1.5-VLA-3B-RoboDojo}
}
```

```bibtex
@misc{physbrain1.5,
  title         = {PhysBrain 1.5: From Vision-Language Models to Physical Foundation Models},
  author        = {DeepCybo Team and Yu Bin and Haipeng Cao and Zheng Chang and
                   Kai Chen and Youning Chen and Kailin Deng and Yichao Du and
                   Xiaotong Fu and Haoyang Ge and Yunlong Guo and Chenliu Hao and
                   Jiyan He and Xuguo He and Yakun Hou and Kai Hu and Cong Huang and
                   Tuopusen Huang and Yu Huang and Hong Li and Peize Li and
                   Shijie Lian and Xiaopeng Lin and Yun Lin and Haibao Liu and
                   Haochen Liu and Qiuzhi Liu and Shengcai Liu and Zhiqiang Liu and
                   Tao Luo and Peng Ren and Shuo Ren and Chaoyi Ruan and
                   Zhaolong Shen and Yukun Shi and Qiyuan Su and Yuxuan Tian and
                   Yining Wang and Changti Wu and Hao Wu and Xueyin Xu and
                   Ruoqi Yang and Zhaoyang Yang and Hang Yuan and Zhaoyang Zeng and
                   Hanwen Zhang and Ruimeng Zhang and Yao Zhang and Yibo Zhang and
                   Yuxiang Zhang and Zhirui Zhang and Ziyi Zhang and Zubin Zheng and
                   Zishen Zhuang},
  year          = {2026},
  eprint        = {2609.14973},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2609.14973}
}
```
