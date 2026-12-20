# Third-party components

MI-World source code is licensed under the Apache License 2.0 ([LICENSE](LICENSE)), except where upstream components retain their original licenses as noted below:

- **VGGT** is an external dependency used by the Global World Writer Stage 1 observer (`miworld/models/global_writer/observer.py`). The package and its license are maintained in the [VGGT repository](https://github.com/facebookresearch/vggt). The exact module fingerprints used during development are listed in `configs/vggt_source.json`. Use and redistribution of derived Global World Writer Stage 1 weights are subject to VGGT's upstream license terms.
- **Renderer backbone** adapts the [PERSIST](https://github.com/francelico/PERSIST) / 2DAction renderer architecture. Upstream provenance and local modifications are recorded in [PROVENANCE.md](miworld/models/world_generator/backbone/PROVENANCE.md) and [PERSIST_LICENSE](miworld/models/world_generator/backbone/PERSIST_LICENSE).
- **Wan2.1 VAE** implementation is in `miworld/models/world_generator/backbone/wan_vae_impl.py` (Alibaba Wan Team). Use of `wan_vae.pth` follows the upstream Wan2.1 license.
- **nvdiffrast** and **utils3d** are external rendering dependencies (pinned in the `README.md` inference setup).
- **Luanti / VoxeLibre / Craftium** are external environment dependencies required only if you run trajectory data generation (`gym_envs/` and `dataset_toolkits/`). Canonical NPC reference sprites in `dataset_toolkits/collector/assets/npc_views/` are derived from open-source VoxeLibre character models.
- **Player skins**: Mojang default skin textures are **not** distributed in this repository. See `gym_envs/mods/miworld_task/textures/MOJANG_DEFAULT_SKINS.md` for details and Minecraft Usage Guidelines.
- **T5** is optional for encoding task text (optional `[text]` extra in `pyproject.toml`). User prompts and text caches remain outside this repository.
