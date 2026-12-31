<div align="center">

# 🌿 MoSS

### Modular Sensory Stream for Integrating Physical Feedback in Vision-Language-Action Models

**CoRL 2026**

[**Jimin Lee**](https://jiminlx.github.io/) &nbsp;·&nbsp;
[Huiwon Jang](https://huiwon-jang.github.io/) &nbsp;·&nbsp;
[Myungkyu Koo](https://myungkyukoo.github.io/) &nbsp;·&nbsp;
Jungwoo Park &nbsp;·&nbsp;
[Jinwoo Shin](https://alinlab.kaist.ac.kr/shin.html)

[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2604.23272-FF1744?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2604.23272)
[![Project Page](https://img.shields.io/badge/Project-Page-00E676?style=for-the-badge&logo=githubpages&logoColor=white)](https://jiminlx.github.io/MoSS/)
[![CoRL 2026](https://img.shields.io/badge/CoRL-2026-7C4DFF?style=for-the-badge)](https://www.corl.org/)
[![Base Model](https://img.shields.io/badge/GR00T-N1.5-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://github.com/NVIDIA/Isaac-GR00T)

<img src="assets/overview.png" width="95%" alt="MoSS overview">

</div>

> **MoSS** adds force, torque and tactile feedback to a pretrained VLA through modular sensory streams.
> This repository is the implementation on [NVIDIA Isaac GR00T N1.5](https://github.com/NVIDIA/Isaac-GR00T),
> with training scripts for **RLBench** (simulated force) and **DROID / Franka** real-robot data (tactile, joint torque).

## 🧠 What is MoSS?

Vision-language-action models act from images and language, but contact-rich manipulation also needs
physical signals such as force, torque and tactile. MoSS adds these signals to a pretrained VLA
without disturbing what it already knows:

- **Modular sensory streams.** Each physical modality gets its own stream that mirrors the action expert.
  A stream reads the recent history of its signal and predicts its future over the action horizon.
- **Joint attention.** In the self-attention layers of the DiT, queries, keys and values of the action
  stream and all sensory streams are concatenated, so the streams exchange information in both directions.
- **Two-stage training.** Stage 1 trains only the new streams with the physical-signal loss while the
  pretrained action expert stays frozen. Stage 2 unfreezes the action expert and trains everything with
  `L = L_action + λ_phy · L_phy`.

The new streams start with near-zero inputs and zero-initialized output layers, so training starts
close to the behaviour of the pretrained action expert.

<div align="center">
<img src="assets/method.png" width="80%" alt="MoSS architecture">
</div>

## ✨ This implementation

Everything goes through one entry point, `scripts/gr00t_finetune_MoSS.py`.

| Flag | Choices (default) | Meaning |
|---|---|---|
| `--prediction-mode` | `base`, `tactile`, `torque`, `tactile_torque`, `rlforce`, … (`base`) | Which sensory streams to add. `base` is plain GR00T N1.5 fine-tuning. |
| `--stage1-step` | int (`20000`) | Stage-1 steps (streams only). In `base` mode this is the total number of steps. |
| `--stage2-step` | int (`40000`) | Stage-2 steps (joint training). |
| `--skip-stage1` | flag (off) | Single-stage training: skip stage 1 and run stage 2 only. |
| `--stage2-resume` | flag (off) | Resume stage 2 from the latest checkpoint in `<output-dir>/stage2_joint`. |
| `--modality-cond-len` | int (`16`) | Number of history steps of the physical signal given as condition. |
| `--modality-fut-len` | int (`16`) | Number of future steps to predict. Must equal the action horizon. |
| `--tactile-loss-weight`, `--torque-loss-weight`, `--rlforce-loss-weight` | float (`0.1`) | `λ_phy` for each modality. |
| `--warmup-steps` | int (`3000`) | Linear warmup steps of each stage's cosine schedule. |
| `--embodiment-tag` | `oxe_droid` | GR00T embodiment tag. |

**Defaults follow the paper.** AdamW with β = (0.95, 0.999), learning rate 1e-4, weight decay 1e-5,
cosine decay, 3,000 warmup steps, batch size 32, `λ_phy` = 0.1, 20k + 40k steps.

**Two-stage vs. single-stage.**

```bash
# Two-stage (paper): 20k stage 1 + 40k stage 2, in one run
python scripts/gr00t_finetune_MoSS.py ... --prediction-mode rlforce \
    --stage1-step 20000 --stage2-step 40000

# Single-stage: 60k joint training, no stage 1
python scripts/gr00t_finetune_MoSS.py ... --prediction-mode rlforce \
    --skip-stage1 --stage2-step 60000

# Stage 2 as a separate run, starting from a stage-1 checkpoint
python scripts/gr00t_finetune_MoSS.py ... --prediction-mode rlforce \
    --base-model-path <output-dir>/stage1_alignment --skip-stage1 --stage2-step 40000
```

**Outputs.** Stage-1 weights are written to `<output-dir>/stage1_alignment`, the final model to
`<output-dir>/stage2_joint`. In `base` mode the model is written to `<output-dir>` directly.

## ⚙️ Setup

```bash
conda create -n gr00t python=3.10 -y
conda activate gr00t
pip install --upgrade setuptools
pip install -e .[base]
pip install --no-build-isolation flash-attn==2.7.1.post4
```

The base model is [`nvidia/GR00T-N1.5-3B`](https://huggingface.co/nvidia/GR00T-N1.5-3B) and is downloaded
automatically. Datasets use the GR00T-flavoured LeRobot format
(see `getting_started/LeRobot_compatible_data_schema.md`). The training scripts read all paths from
environment variables; nothing is hard-coded.

## 🧭 Example benchmarks

| Benchmark | Physical signal | `--prediction-mode` | Scripts |
|---|---|---|---|
| RLBench | 6-D simulated force | `rlforce` | `scripts/train/rlbench/` |
| DROID (Franka) | 30-D tactile, 7-D joint torque | `tactile`, `torque`, `tactile_torque` | `scripts/train/droid/` |

Each benchmark has three scripts with the same total budget of 60k steps:

| Script | Method | Steps |
|---|---|---|
| `<benchmark>_base.sh` | GR00T N1.5 fine-tuning, no physical signal | 60k |
| `<benchmark>_moss_2stage.sh` | MoSS, two-stage | 20k + 40k |
| `<benchmark>_moss_single_stage.sh` | MoSS, single-stage | 60k |

## 🤖 RLBench

### Training

Run from the repository root.

```bash
export DATASET_PATH=/path/to/rlbench_lerobot_dataset

bash scripts/train/rlbench/rlbench_base.sh               # GR00T N1.5 baseline
bash scripts/train/rlbench/rlbench_moss_2stage.sh        # MoSS, 20k + 40k
bash scripts/train/rlbench/rlbench_moss_single_stage.sh  # MoSS, single-stage 60k
```

Optional environment variables: `OUTPUT_DIR` (default `checkpoints/rlbench/<name>`) and
`EMBODIMENT_TAG` (default `oxe_droid`). The scripts also work with `sbatch`.

### Evaluation

<!-- TODO: RLBench rollout / evaluation code and instructions (policy server + simulator client). -->

## 🦾 DROID (Franka)

### Training

```bash
export DATASET_PATH=/path/to/droid_lerobot_dataset

bash scripts/train/droid/droid_base.sh                                     # GR00T N1.5 baseline

# MODALITY is one of: tactile | torque | tactile_torque
MODALITY=tactile bash scripts/train/droid/droid_moss_2stage.sh             # MoSS, 20k + 40k
MODALITY=tactile bash scripts/train/droid/droid_moss_single_stage.sh       # MoSS, single-stage 60k
```

History length is 16 for `tactile` and `torque`, and 1 for `tactile_torque`.

## 📁 Repository layout

```
gr00t/
  model/
    gr00t_n1_MoSS.py                         # model wrapper, checkpoint loading
    initialize_MoSS.py                       # zero-initialization of the new streams
    weight_mapping.py                        # maps the pretrained action expert into the action stream
    action_head/
      flow_matching_action_head_MoSS.py      # flow-matching head, stage freezing, losses
      cross_attention_dit_MoSS.py            # DiT with joint attention across streams
  experiment/
    data_config.py                           # data configs (RLBench, DROID, ...)
scripts/
  gr00t_finetune_MoSS.py                     # training entry point
  train/rlbench/                             # RLBench training scripts
  train/droid/                               # DROID training scripts
```

## 📝 Notes

- Batch size is per GPU. The scripts use 1 GPU × 32 to match the paper; with `--num-gpus 2` the effective
  batch size is 64.
- `λ_phy` only applies in stage 2. Stage 1 uses the physical-signal loss alone.

## 🙏 Acknowledgements

This code is built on [NVIDIA Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T) (N1.5).
We thank the authors of [RLBench](https://github.com/stepjam/RLBench) and
[DROID](https://droid-dataset.github.io/).

## 📄 License

This repository builds on [Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T) and is released under the
[Apache License 2.0](LICENSE).

## 📚 Citation

```bibtex
@inproceedings{lee2026moss,
  title     = {Modular Sensory Stream for Integrating Physical Feedback in Vision-Language-Action Models},
  author    = {Lee, Jimin and Jang, Huiwon and Koo, Myungkyu and Park, Jungwoo and Shin, Jinwoo},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2026}
}
```
