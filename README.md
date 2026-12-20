<p align="center">
  <img src="assets/logo.png" alt="MI-World" width="96" />
</p>

<h1 align="center">MI-World: Multi-Inhabitant World Models with 3D Evolution</h1>

<p align="center">
  <strong>Paper</strong> (<a href="https://xixibuxixi23.github.io/MI-World/assets/MI-World.pdf">Preprint PDF</a>) &nbsp;|&nbsp;
  <strong>Project Page</strong> (<a href="https://xixibuxixi23.github.io/MI-World/">Demo Gallery</a>) &nbsp;|&nbsp;
  <strong>Weights</strong> (<a href="https://huggingface.co/xixibuxixi/MI-World">Hugging Face</a> — 8 assets, 11.42 GiB, manifest in <a href="weights.json"><code>weights.json</code></a>)
</p>

<p align="center">
  <img src="assets/teaser.png" alt="MI-World Overview" width="100%" />
</p>

MI-World is a multi-inhabitant interactive world model built around a persistent, editable 3D voxel world state. It comprises three cooperating components:

- **Global World Writer**: a two-view observer and 3D rectified latent flow completer that initialize and expand the shared 48³ voxel map.
- **Local World Writer**: a pure-3D joint-action dynamics model that advances resident poses, camera rays, health, inventory, block edits, and combat events.
- **World Generator**: a causal few-step renderer that synthesizes synchronized multi-view video, together with an optional text-conditioned **NPC Policy** inserted into the frozen generator layers that predicts autonomous actions from internal renderer features and predicted state/action history.

This repository follows a modular layout inspired by [PERSIST](https://github.com/francelico/PERSIST) and provides the complete modeling, training, inference, and **data-generation** source code. Raw recorded datasets are **not** distributed here; use [`gym_envs/`](gym_envs/README.md) and [`dataset_toolkits/`](dataset_toolkits/README.md) to generate trajectories locally. Stripped, hash-verified inference weights (`weights.json`, 8 unique assets, 11.42 GiB total) are distributed separately.

## Repository layout

```text
MI-World/
├── assets/                 # README figures (logo, teaser)
├── configs/                # Inference defaults (v1.json), training recipes (recipes.json), VGGT manifest
├── gym_envs/               # Luanti / VoxeLibre / Craftium mods (mods/miworld_task/, mods/npc_view_gallery/)
├── dataset_toolkits/       # Raw trajectory generation (generate_raw_data.py, collector/), cache & index builders, data.md
├── miworld/                # Core library: data/, models/{global_writer,local_writer,world_generator,npc_policy}/, pipelines/, rollout/, training/, utils/
├── scripts/                # Top-level closed-loop inference entrypoint (run_world_rollout.py)
└── train_scripts/          # Training entrypoints for every stage (Global Writer, Local Writer, World Generator & NPC Policy)
```

## Quick start

Run commands from the repository root. CLI inspection and training-recipe printing work without external datasets or GPUs:

```bash
python -m miworld --help
python -m miworld.recipe local_writer
```

### Download weights and run CPU smoke test

Install inference dependencies, download the pretrained weights from [Hugging Face](https://huggingface.co/xixibuxixi/MI-World), and point `MIWORLD_ROOT` to the downloaded directory (matching [weights.json](weights.json)):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .

# Download weights (`huggingface-hub >= 1.0` uses `hf`; older versions use `huggingface-cli`)
hf download xixibuxixi/MI-World --local-dir ./MI-World-weights
export MIWORLD_ROOT=$(pwd)/MI-World-weights

# Verify all 8 inference weight files byte-for-byte (SHA-256)
python -m miworld verify

# Synthetic Local World Writer smoke test (no VGGT required)
python -m miworld smoke --local-only
```

For full Global Writer + Local Writer + World Generator + NPC Policy strict weight-loading smoke verification on CPU, also install [VGGT](https://github.com/facebookresearch/vggt) (fingerprints in `configs/vggt_source.json`):

```bash
python -m pip install --no-deps /path/to/vggt
python -m miworld smoke
```

## Pretrained weights (`weights.json`)

All 8 required inference assets are standalone `weights_only=True` checkpoints (optimizer/RNG states and local paths stripped, 11.42 GiB total):

| Key | Path | Description |
| --- | --- | --- |
| `vocab` | `checkpoints/assets/block_vocabulary.json` | Unified 402-class VoxeLibre block vocabulary |
| `global_observer` | `checkpoints/global_writer/observer.pt` | Global World Writer Stage 1 two-view VGGT depth/pose/semantic observer |
| `global_vae3d` | `checkpoints/global_writer/vae3d.pt` | Global World Writer Stage 2 calibrated 3D Voxel VAE (`48^3 <-> 12^3 x 32`) |
| `global_latent_flow` | `checkpoints/global_writer/latent_flow.pt` | Global World Writer Stage 2 Rectified Latent Flow completer (EMA) |
| `local_writer` | `checkpoints/local_writer/local_writer.pt` | Local World Writer dynamics & event-transition model |
| `world_generator` | `checkpoints/world_generator/world_generator.pt` | World Generator causal 4-step DMD student renderer (EMA; also instantiated separately as frozen policy backbone) |
| `wan_vae` | `checkpoints/world_generator/wan_vae.pth` | Wan2.1 video VAE |
| `npc_policy` | `checkpoints/world_generator/npc_policy.pt` | Text-conditioned multi-horizon NPC policy |

## Inference

Install CUDA rendering dependencies for video rollouts:

```bash
python -m pip install --no-build-isolation \
  "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@c5daf6f6c244d251f252102d09e9b7bcef791a38" \
  "nvdiffrast @ git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae"

# Closed-loop rollout directly from starting RGB images + optional actions/NPCs
# (Zero GT camera poses, voxels, or history: Global World Writer Stage 1+2 reconstructs the
# canonical 48^3 map and predicts initial camera poses strictly from the starting RGB views)
python scripts/run_world_rollout.py --images view0.png view1.png --output outputs/from-views \
  --blocks 8 --actions actions.npy

# Closed-loop rollout on a recorded episode (reads ONLY t=start RGB views + future action controls;
# zero GT poses, voxels, HP, inventory, or pre-start history)
python scripts/run_world_rollout.py /path/to/episode outputs/world-example --episode-index 0 --start 40 --blocks 8

# Cold-start mixed Player + Autonomous NPC closed-loop rollout
# (Global World Writer initializes canonical 3D state and poses strictly from t=start RGB views;
# Block 0 starts stationary for NPC slots; Block 1+ predicts NPC actions from latent renderer features
# without decoding NPC RGB by default; add --decode-npc-rgb to also decode NPC views for visualization)
python scripts/run_world_rollout.py /path/to/episode outputs/mixed-npc --episode-index 0 --start 0 --blocks 8 \
  --npc-slot 1 --npc-profile villager_peaceful
```

> **NPC decoding notes:** Autonomous NPC rollouts use `--place-threshold 0.35` by default (pass `--place-threshold 0.5` for uncalibrated binary decoding), mask the item-drop channel (`actions[..., 10]`) to keep hotbar loadouts consistent, and constrain `villager_peaceful` logits so peaceful villagers only navigate/observe without editing blocks or switching items.

## Training

Every stage has a dedicated training entrypoint under `train_scripts/` and a runnable from-scratch / open-checkpoint recipe in `configs/recipes.json` (inspect with `python -m miworld.recipe <stage>`). Default step budgets in `configs/recipes.json` are set generously for end-to-end training from scratch and should be adjusted to your own dataset size, batch size, and GPU setup:

- `global_observer` initializes from upstream pretrained [VGGT](https://github.com/facebookresearch/vggt) weights (`--vggt-checkpoint`).
- `local_writer`, `global_vae3d`, `global_latent_flow`, `generator_bidir`, and `npc_policy` train directly from scratch with zero private parent checkpoints.
- `generator_causal` warm-starts from your `generator_bidir` output (`runs/generator_bidir/best.pt`, or omit `--parent-ckpt` to train from scratch); `generator_dmd` distills `runs/generator_causal/best.pt` against `runs/generator_bidir/best.pt`.

| Stage | Script | Model |
| --- | --- | --- |
| `global_observer` | `train_scripts/train_global_observer.py` | Global World Writer Stage 1 two-view VGGT observer |
| `global_skeletons` | `train_scripts/build_global_skeletons.py` | Frozen Stage 1 predicted visible skeletons |
| `global_vae3d` | `train_scripts/train_global_vae3d.py` | Global World Writer Stage 2 3D Voxel VAE |
| `global_latent_flow` | `train_scripts/train_global_latent_flow.py` | Global World Writer Stage 2 Rectified Latent Flow completer |
| `local_writer` | `train_scripts/train_local_writer.py` | Local World Writer (`--clean-block-labels` supported for legacy caches) |
| `generator_bidir` / `generator_causal` / `generator_dmd` | `train_scripts/train_generator_{bidir,causal,dmd}.py` | World Generator bidirectional teacher, causal adapter, and 4-step DMD student |
| `npc_policy` | `train_scripts/train_npc_policy.py` | Text-conditioned multi-horizon NPC policy |

## Dataset generation and processing

No raw dataset is bundled. To generate multi-inhabitant trajectories locally with Luanti / VoxeLibre and Craftium, see [`gym_envs/README.md`](gym_envs/README.md) and [`dataset_toolkits/README.md`](dataset_toolkits/README.md):

```bash
python -m pip install -e ".[env]"
export CRAFTIUM_BACKEND_ROOT=/path/to/craftium_backend

# 1. Inspect activities and generate collection / evaluation plans
python -m dataset_toolkits.generate_raw_data list-episode-types
python -m dataset_toolkits.generate_raw_data generate-scenario-plan \
  --per-compatible-activity 10 --split train --seed 20260907 --output plans/train_plan.jsonl

# 2. Build Local World Writer multi-bucket transition caches (lag-1 voxel refresh resolved automatically)
python -m dataset_toolkits.build_local_cache --help

# 3. Pre-encode policy text prompts with T5 v1.1 base (optional, for NPC policy)
python -m pip install -e ".[text]"
python -m dataset_toolkits.encode_text data/text_catalog.json --model /path/to/t5-v1_1-base \
  --output data/text_cache.safetensors
```

## Acknowledgments

We thank the authors of the following open-source projects; this work has benefited from their ideas, code, and pretrained models:

- [PERSIST](https://github.com/francelico/PERSIST)
- [VGGT](https://github.com/facebookresearch/vggt)
- [Wan2.1](https://github.com/Wan-Video/Wan2.1)
- [Self-Forcing](https://github.com/guandeh17/Self-Forcing)
- [Craftium](https://github.com/mikelma/craftium)

## Citation

If you find MI-World useful in your research, please cite:

```bibtex
@article{cong2026miworld,
  title   = {MI-World: Multi-Inhabitant World Models with 3D Evolution},
  author  = {Cong, Kaixi and Zhang, Ruicheng and Xu, Zunnan and Zhong, Zhizhou and Wang, Xinyu and Deng, Jiankang and Zhou, Jun and Zhou, Shangchen},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

Code is released under the [Apache License 2.0](LICENSE). Third-party components and upstream license notices are documented in [THIRD_PARTY.md](THIRD_PARTY.md).
