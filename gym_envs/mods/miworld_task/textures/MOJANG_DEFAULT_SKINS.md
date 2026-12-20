# Optional Mojang default player skins

Copyrighted Mojang default player skin textures (`miworld_skin_*_{wide,slim}_legacy.png`)
are **not** redistributed in this open-source repository.

## Automatic fallback (default)

When `miworld_skin_*_legacy.png` files are not present in this directory,
`gym_envs/mods/miworld_task/init.lua` automatically falls back to VoxeLibre's
built-in deterministic procedural `mcl_skins` generator (hashed deterministically
from each character's `skin_catalog_ids` entry), and `dataset_toolkits/collector/appearance.py`
+ `dataset_toolkits/collector/data/validator.py` record and validate the resulting
4-view procedural appearances (`skin_fallback = "voxelibre_procedural"`). No extra
skin assets are required to collect valid multi-inhabitant trajectories.

## Optional Mojang skin setup

If you wish to reproduce the exact `human-default-v1-*` character skins from your
own licensed Minecraft Java installation:

1. Extract the 64x64 player skin atlases for the nine default characters
   (`steve`, `alex`, `ari`, `efe`, `kai`, `makena`, `noor`, `sunny`, `zuri`,
   each in `wide` and `slim` variants).
2. Convert each 64x64 atlas to VoxeLibre's 64x32 legacy UV format using
   `dataset_toolkits.collector.appearance.voxelibre_legacy_skin(...)`, which
   flattens outer layers onto the base regions and crops to 64x32.
3. Place the converted PNGs in this directory as
   `miworld_skin_<character>_{wide,slim}_legacy.png`.

Any use or redistribution of Mojang assets must comply with the Minecraft Usage Guidelines:
https://www.minecraft.net/usage-guidelines
