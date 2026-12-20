# Simulation Environment & Luanti Mods (`gym_envs`)

This directory houses the Luanti / VoxeLibre / Craftium mods used by `dataset_toolkits/generate_raw_data.py` to collect synchronized multi-inhabitant trajectories.

## Contents

- `mods/miworld_task/`: Server-side Lua mod for deterministic multi-character scenario setup, village schematic placement, synchronized voxel/pose/health/inventory capture, and attributed block-edit / combat event logging.
- `mods/npc_view_gallery/`: Multi-view NPC canonical appearance rendering helper mod.

## Setup

1. Build or install Craftium / Luanti with VoxeLibre (see upstream [Craftium](https://github.com/mikelma/craftium) and [PERSIST](https://github.com/francelico/PERSIST) `[env]` installation guides).
2. Point `CRAFTIUM_BACKEND_ROOT` to your Craftium backend directory (containing `craftium-envs/`):
   ```bash
   export CRAFTIUM_BACKEND_ROOT=/path/to/craftium_backend
   ```
3. Install Python environment dependencies:
   ```bash
   python -m pip install -e ".[env]"
   ```
4. **Player skins**: Mojang default player skin PNGs are **not** redistributed in this repository. See `mods/miworld_task/textures/MOJANG_DEFAULT_SKINS.md` for optional setup under the Minecraft Usage Guidelines, or use VoxeLibre's built-in skins.
