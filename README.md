<p align="center">
  <img src="assets/logo.png" alt="MI-World" width="88" />
</p>

<h1 align="center">MI-World: Multi-Inhabitant World Models with 3D Evolution</h1>

<p align="center">
  <a href="https://xixibuxixi23.github.io/MI-World/">
    <img src="https://img.shields.io/badge/Project_Page-Demo_Gallery-0f766e?style=flat-square" alt="Project Page" />
  </a>
  <a href="https://huggingface.co/xixibuxixi/MI-World">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97_Weights-Hugging_Face-f59e0b?style=flat-square" alt="Hugging Face Weights" />
  </a>
  <img src="https://img.shields.io/badge/Paper-Coming_Soon-475569?style=flat-square" alt="Paper Coming Soon" />
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache_2.0-3b82f6?style=flat-square" alt="Apache 2.0 License" />
  </a>
</p>

<p align="center">
  <img src="assets/teaser.png" alt="MI-World Overview" width="100%" />
</p>

**MI-World** is a multi-inhabitant interactive world model grounded in a persistent, editable 3D voxel state:

- **Global World Writer** — two-view VGGT observer + 3D latent rectified flow completer that initializes and expands the shared `48³` voxel map while hard-locking committed coordinates.
- **Local World Writer** — structured 3D joint-action dynamics model advancing poses, camera rays, health, inventory, block edits, and combat events.
- **World Generator & NPC Policy** — causal 4-step DMD multi-view video renderer with an optional frozen-backbone NPC policy predicting autonomous actions from internal renderer features.

## Installation & Weights

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .

# Download and SHA-256 verify pretrained weights (8 files, 11.42 GiB)
# (`huggingface-hub >= 1.0` uses `hf`; older versions use `huggingface-cli`)
hf download xixibuxixi/MI-World --local-dir ./MI-World-weights
export MIWORLD_ROOT=$(pwd)/MI-World-weights

python -m miworld verify
python -m miworld smoke --local-only
```

For full CPU weight-loading smoke checks (`python -m miworld smoke`) and CUDA video rollouts, also install [VGGT](https://github.com/facebookresearch/vggt) and the rendering backends:

```bash
python -m pip install --no-deps /path/to/vggt
python -m pip install --no-build-isolation \
  "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@c5daf6f6c244d251f252102d09e9b7bcef791a38" \
  "nvdiffrast @ git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae"
```

<details>
<summary>Pretrained weight manifest (<code>weights.json</code> — 8 standalone <code>weights_only=True</code> assets, 11.42 GiB)</summary>

| Key | Path | Description |
| --- | --- | --- |
| `vocab` | `checkpoints/assets/block_vocabulary.json` | 402-class VoxeLibre block vocabulary |
| `global_observer` | `checkpoints/global_writer/observer.pt` | Global Writer Stage 1 two-view VGGT observer |
| `global_vae3d` | `checkpoints/global_writer/vae3d.pt` | Global Writer Stage 2 3D Voxel VAE (`48³ <-> 12³×32`) |
| `global_latent_flow` | `checkpoints/global_writer/latent_flow.pt` | Global Writer Stage 2 3D Rectified Latent Flow (EMA) |
| `local_writer` | `checkpoints/local_writer/local_writer.pt` | Local Writer dynamics & event-transition model |
| `world_generator` | `checkpoints/world_generator/world_generator.pt` | Causal 4-step DMD student renderer (EMA) |
| `wan_vae` | `checkpoints/world_generator/wan_vae.pth` | Wan2.1 3D video VAE |
| `npc_policy` | `checkpoints/world_generator/npc_policy.pt` | Multi-horizon NPC policy |

</details>

## Inference

Closed-loop rollouts initialize canonical 3D geometry and camera poses directly from starting RGB views (no ground-truth poses, voxels, or pre-start history):

```bash
# 1. From starting RGB images + optional actions [T, N, 23]
python scripts/run_world_rollout.py --images view0.png view1.png --output outputs/from-views \
  --blocks 8 --actions actions.npy

# 2. On a recorded episode (reads only t=start RGB views + action controls)
python scripts/run_world_rollout.py /path/to/episode outputs/world-example \
  --episode-index 0 --start 40 --blocks 8

# 3. Mixed Player + Autonomous NPC rollout (add --decode-npc-rgb to also decode NPC views)
python scripts/run_world_rollout.py /path/to/episode outputs/mixed-npc \
  --episode-index 0 --start 0 --blocks 8 --npc-slot 1 --npc-profile villager_peaceful
```

> **NPC decoding defaults:** Autonomous NPC slots default to `--place-threshold 0.35` (pass `--place-threshold 0.5` for uncalibrated binary decoding), mask the item-drop channel (`actions[..., 10]`), and constrain `villager_peaceful` logits against block edits and item switching.

## Training

All stages have dedicated scripts in `train_scripts/` and runnable recipes in [`configs/recipes.json`](configs/recipes.json) (print any `torchrun` command with `python -m miworld.recipe <stage>`):

| Stage | Script | Initialization |
| --- | --- | --- |
| `global_observer` | `train_scripts/train_global_observer.py` | Upstream [VGGT](https://github.com/facebookresearch/vggt) (`--vggt-checkpoint`) |
| `global_skeletons` | `train_scripts/build_global_skeletons.py` | Frozen `observer.pt` |
| `global_vae3d` | `train_scripts/train_global_vae3d.py` | From scratch |
| `global_latent_flow` | `train_scripts/train_global_latent_flow.py` | From scratch (frozen `vae3d.pt`) |
| `local_writer` | `train_scripts/train_local_writer.py` | From scratch |
| `generator_bidir` | `train_scripts/train_generator_bidir.py` | From scratch |
| `generator_causal` | `train_scripts/train_generator_causal.py` | `runs/generator_bidir/best.pt` (or from scratch) |
| `generator_dmd` | `train_scripts/train_generator_dmd.py` | Distills `runs/generator_causal/best.pt` vs `runs/generator_bidir/best.pt` |
| `npc_policy` | `train_scripts/train_npc_policy.py` | From scratch (frozen `world_generator.pt`) |

## Dataset Generation

Raw trajectories are not bundled. See [`gym_envs/README.md`](gym_envs/README.md) and [`dataset_toolkits/README.md`](dataset_toolkits/README.md) to generate trajectories locally with Luanti / VoxeLibre and Craftium:

```bash
python -m pip install -e ".[env]"
export CRAFTIUM_BACKEND_ROOT=/path/to/craftium_backend

python -m dataset_toolkits.generate_raw_data list-episode-types
python -m dataset_toolkits.generate_raw_data generate-scenario-plan \
  --per-compatible-activity 10 --split train --seed 20260907 --output plans/train_plan.jsonl
```

## Layout

```text
MI-World/
├── configs/           # Inference defaults (v1.json), training recipes (recipes.json), VGGT manifest
├── dataset_toolkits/  # Trajectory collection, local cache & policy index builders, data schema
├── gym_envs/          # Luanti / VoxeLibre / Craftium mods
├── miworld/           # Core models, pipelines, closed-loop rollout, and training library
├── scripts/           # Closed-loop rollout entrypoint (run_world_rollout.py)
└── train_scripts/     # End-to-end training scripts for every stage
```

## Acknowledgments

Built upon [PERSIST](https://github.com/francelico/PERSIST), [VGGT](https://github.com/facebookresearch/vggt), [Wan2.1](https://github.com/Wan-Video/Wan2.1), [Self-Forcing](https://github.com/guandeh17/Self-Forcing), and [Craftium](https://github.com/mikelma/craftium).

## Citation

```bibtex
@article{cong2026miworld,
  title   = {MI-World: Multi-Inhabitant World Models with 3D Evolution},
  author  = {Cong, Kaixi and Zhang, Ruicheng and Xu, Zunnan and Zhong, Zhizhou and Wang, Xinyu and Deng, Jiankang and Zhou, Jun and Zhou, Shangchen},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

Released under the [Apache License 2.0](LICENSE). Upstream component notices are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
