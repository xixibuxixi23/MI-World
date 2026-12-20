# Dataset Generation & Processing Toolkits (`dataset_toolkits`)

All raw trajectory generation, data auditing, resolution downsampling, cache building, and index preparation live under this directory (following the layout of `PERSIST`). Raw recorded datasets are **not** distributed with this repository; use these toolkits with `gym_envs/` to generate and preprocess trajectories locally.

## Tools

| Script / Package | Purpose |
| --- | --- |
| `generate_raw_data.py` | Multi-inhabitant trajectory generator CLI (plans, collection, validation, eval reports) |
| `collector/` | Rule-based multi-character controllers, 3D local voxel A*, 14 activities / 32 task families, paired-root eval suites |
| `build_local_cache.py` | Build multi-bucket (2/4/8/16-block) Local World Writer transition caches (`miworld/data/transition_dataset.py` with lag-1 voxel resolution) |
| `repair_local_cache.py` | Fast overlay/patch utility to recover lag-1 `block_valid=False` edits in pre-existing Local World Writer caches without re-decoding videos |
| `build_policy_index.py` | Build policy training/validation episode indices |
| `generate_policy_text.py` | Generate structured natural-language task annotations for NPC policy conditioning |
| `encode_text.py` | Precompute T5 text embeddings (`text_cache.safetensors`) |
| `downsample_episodes.py` | Downsample recorded episode video streams |
| `data.md` | Trajectory artifact schema contract (`rgb_agent*.mp4`, `data.npz`, `events.jsonl`, `manifest.json`) |

## Quick Examples

```bash
# List supported multi-inhabitant episode / activity types
python -m dataset_toolkits.generate_raw_data list-episode-types

# Generate a balanced training scenario x activity plan
python -m dataset_toolkits.generate_raw_data generate-scenario-plan \
  --per-compatible-activity 10 \
  --split train \
  --seed 20260907 \
  --output plans/scenario_plan.jsonl

# Generate a held-out controlled paired-root evaluation plan
python -m dataset_toolkits.generate_raw_data generate-eval-plan \
  --roots-per-suite 20 \
  --split eval_dev \
  --seed 2026090801 \
  --output plans/eval_plan.jsonl
```

See [data.md](data.md) for the exact per-episode artifact contract (`rgb_agent*.mp4`, `data.npz`, `events.jsonl`, `manifest.json`, `training_metadata.json`, `validation.json`).
