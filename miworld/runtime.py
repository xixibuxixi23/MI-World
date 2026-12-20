"""Model loaders, CPU smoke tests and closed-loop world rollout."""
from __future__ import annotations

from dataclasses import replace
import gc
import json
from typing import TYPE_CHECKING

from .bundle import Bundle

if TYPE_CHECKING:
    import torch


def freeze(model, device):
    return model.to(device).eval().requires_grad_(False)


def load_local_writer(assets: Bundle, device="cpu"):
    from .models.local_writer.model import build_local_writer_from_config
    ck = assets.load("local_writer")
    model = build_local_writer_from_config(ck["config"])
    model.load_state_dict(ck["model"], strict=True)
    cfg = assets.config["local_writer"]
    if (
        model.cfg.history_frames != cfg["history"]
        or model.cfg.timesteps != cfg["horizon"]
        or model.cfg.use_rgb != cfg["use_rgb"]
    ):
        raise ValueError("incompatible Local World Writer state or action contract")
    return freeze(model, device)


def load_global_writer(assets: Bundle, device="cpu"):
    import torch
    from miworld.pipelines.guarded_fill import GuardedVGGTFill
    from .rollout.world import FastWorldMemory
    from miworld.models.global_writer.latent_flow import (
        GlobalLatentFlow,
        GlobalLatentFlowAdapter,
        GlobalLatentFlowArgs,
    )
    from miworld.models.global_writer.vae3d import VoxelVAE3D, VoxelVAE3DArgs

    cfg = dict(assets.config["global_writer"])
    cfg_scale = float(cfg.pop("stage2_cfg", 1.5))
    time_shift = float(cfg.pop("stage2_shift", 2.0))
    dev = torch.device(device)
    vae_ck = assets.load("global_vae3d")
    vae = VoxelVAE3D(VoxelVAE3DArgs(**vae_ck["vae_args"]))
    vae.load_state_dict(vae_ck["model"], strict=True)
    flow_ck = assets.load("global_latent_flow")
    flow = GlobalLatentFlow(GlobalLatentFlowArgs(**flow_ck["flow_args"]))
    flow.load_state_dict(flow_ck["ema_model"] if "ema_model" in flow_ck else flow_ck["model"], strict=True)
    adapter = GlobalLatentFlowAdapter(
        freeze(vae, dev), freeze(flow, dev),
        default_cfg=cfg_scale, default_shift=time_shift,
    )
    fill = GuardedVGGTFill(
        assets.path("global_observer"), None,
        assets.read("vocab")["class_to_raw"], dev,
        memory_cls=FastWorldMemory, enable_guard=True,
        stage2_model=adapter,
        stage2_step=int(flow_ck.get("step", 0)),
        stage2_label=str(assets.path("global_latent_flow")),
        **cfg,
    )
    return fill


def load_world_generator(assets: Bundle, device="cpu"):
    from .models.world_generator.renderer import Renderer, RendererArgs
    from .training.dmd import configure_kv_cache_protocol
    ck = assets.load("world_generator")
    if ck["weights_source"] != "ema":
        raise ValueError("expected the EMA World Generator student")
    cfg = assets.config["world_generator"]
    args = replace(RendererArgs(**ck["student_args"]), gradient_checkpointing=False,
                   cache_frames=cfg["kv_window"], block_frames=2,
                   persist_protocol=False, bidirectional_attention=False)
    configure_kv_cache_protocol(sink_size=cfg["sink"])
    model = Renderer(args)
    model.load_state_dict(ck["student"], strict=True)
    return freeze(model, device)


def load_npc_policy(assets: Bundle, device="cpu"):
    from .models.world_generator import WorldGeneratorPolicy, WorldGeneratorPolicyArgs
    from .models.world_generator.renderer import Renderer, RendererArgs
    if "policy_backbone" in assets.assets:
        backbone = assets.load("policy_backbone")
        renderer = Renderer(RendererArgs(**backbone["config"]["renderer"]))
        renderer.load_state_dict(backbone["model"], strict=True)
    else:
        # Instantiate an independent frozen Renderer from the World Generator checkpoint so
        # policy KV cache resets never interfere with the world renderer.
        gen_ck = assets.load("world_generator")
        overrides = assets.config["npc_policy"].get(
            "backbone_overrides",
            {"block_frames": 1, "context_frames": 33, "persist_protocol": True},
        )
        r_args = replace(RendererArgs(**gen_ck["student_args"]), **overrides)
        renderer = Renderer(r_args)
        renderer.load_state_dict(gen_ck["student"], strict=True)
    ck = assets.load("npc_policy")
    args = WorldGeneratorPolicyArgs(**ck["config"])
    cfg = assets.config["npc_policy"]
    if (args.horizons, args.execution_horizon, args.history_frames, args.builder_action_history) != (
        cfg["predict"], cfg["execute"], cfg["video_history"], cfg["action_history"]
    ):
        raise ValueError("incompatible NPC policy horizons")
    model = WorldGeneratorPolicy(renderer, args)
    model.families.load_state_dict(ck["families"], strict=True)
    return freeze(model, device)


def load_codec(assets: Bundle, device="cpu"):
    from .models.world_generator.codec import WanRendererCodec
    return freeze(WanRendererCodec(str(assets.path("wan_vae"))), device)


def smoke_local_writer(assets):
    import torch
    from .training.local_rollout import next_carry
    with torch.inference_mode():
        model = load_local_writer(assets)
        # One synthetic air-filled crop per resident. No recorded states or labels.
        n, h, t, side = 3, model.cfg.history_frames, model.cfg.timesteps, 13
        zeros = torch.zeros
        long = lambda *size: torch.zeros(*size, dtype=torch.long)
        pose = zeros(n, 5)
        pose[:, 0] = torch.tensor([0., 2., -2.])
        axis = torch.arange(side).float() - side // 2
        offsets = torch.cartesian_prod(axis, axis, axis)
        direction = zeros(n, 3)
        direction[:, 1] = 1.
        hp = torch.full((n,), 20.)
        row = dict(
            initial_pose=pose, initial_hp=hp, held_item=long(n), resident_type=long(n),
            active=torch.ones(n, dtype=torch.bool), camera_relative=zeros(n, 3),
            camera_direction=direction, actions=zeros(t, n, 23), hotbar=long(n, 9),
            selected_slot=long(n), voxels=long(n, side, side, side).fill_(model.cfg.air_class),
            voxel_known=torch.ones(n, side, side, side, dtype=torch.bool),
            voxel_relative_xyz=offsets.repeat(n, 1, 1), event_context_pose=pose.repeat(h, 1, 1),
            event_context_actions=zeros(h, n, 23), event_context_held_item=long(h, n),
            event_context_hp=hp.repeat(h, 1), event_context_camera_relative=zeros(h, n, 3),
            event_context_camera_direction=direction.repeat(h, 1, 1),
            event_context_valid=torch.ones(h, n, dtype=torch.bool),
        )
        row["actions"][:, 0, 0] = 1
        inputs = {k: v.unsqueeze(0) for k, v in row.items()}
        raw = model(inputs)
        decoded = model.decode_interactions(raw)
        boundary = next_carry(raw, inputs, decoded=decoded, detach=True)
        size = tuple(decoded["pose"].shape)
        if size != (1, 8, 3, 5) or not torch.isfinite(decoded["pose"]).all():
            raise ValueError(f"unexpected pose output {size}")
        if not torch.isfinite(boundary["pose"]).all():
            raise ValueError("nonfinite next state")
        return dict(input_type="synthetic", pose_shape=list(size),
                    agent0_final_pose=decoded["pose"][0, -1, 0].float().tolist())


def smoke(assets, *, only_local=False):
    import torch
    torch.set_num_threads(2)
    print(json.dumps(smoke_local_writer(assets)), flush=True)
    if only_local:
        return
    from .rollout.world import verify_fast_world_memory_bit_exact
    verify_fast_world_memory_bit_exact()
    if len(assets.read("vocab")["class_to_raw"]) != 402:
        raise ValueError("unexpected vocabulary")
    print("Memory and vocabulary OK", flush=True)
    for name, factory in [("Global World Writer (Stage 1 + Stage 2)", load_global_writer),
                          ("World Generator EMA", load_world_generator),
                          ("Wan VAE", load_codec),
                          ("NPC Policy + frozen renderer", load_npc_policy)]:
        print(f"Loading {name} ...", flush=True)
        model = factory(assets)
        print(f"{name}: strict load OK", flush=True)
        del model
        gc.collect()


def _load_npc_text_tensors(
    num_npc: int,
    npc_text: str | None,
    text_catalog,
    text_cache,
    device: torch.device,
):
    if not npc_text:
        return None, None, None, None
    if text_catalog is None or text_cache is None:
        raise ValueError("--npc-text requires --text-catalog and --text-cache")
    from pathlib import Path
    import torch
    from safetensors.torch import load_file
    from .data.npc_policy_dataset import canonical_text

    catalog = json.loads(Path(text_catalog).read_text(encoding="utf-8"))
    text_ids = {canonical_text(r["text"]): int(r["text_id"]) for r in catalog["texts"]}
    key = canonical_text(npc_text)
    if key not in text_ids:
        raise KeyError(f"NPC task text not found in {text_catalog}: {key!r}")
    cache = load_file(str(text_cache), device="cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    shared_ids = torch.full((num_npc,), text_ids[key], dtype=torch.long)
    empty_ids = torch.full((num_npc,), text_ids[""], dtype=torch.long)
    shared = cache["encoder_hidden"][shared_ids].to(device=device, dtype=dtype)
    shared_mask = cache["attention_mask"][shared_ids].to(device=device, dtype=torch.bool)
    current = cache["encoder_hidden"][empty_ids].to(device=device, dtype=dtype)
    current_mask = cache["attention_mask"][empty_ids].to(device=device, dtype=torch.bool)
    return shared, shared_mask, current, current_mask


def _load_actions_array(actions_source, n_frames: int, num_agents: int):
    import numpy as np
    from pathlib import Path

    if actions_source is None:
        return None
    if isinstance(actions_source, (str, Path)):
        path = Path(actions_source)
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as data:
                key = "actions" if "actions" in data else "action_continuous"
                if key not in data:
                    raise KeyError(f"Expected 'actions' or 'action_continuous' in {path}, got {list(data.keys())}")
                arr = np.asarray(data[key], dtype=np.float32)
        else:
            arr = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
    else:
        arr = np.asarray(actions_source, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1:] != (num_agents, 23):
        raise ValueError(f"actions must have shape [T, {num_agents}, 23], got {arr.shape}")
    if arr.shape[0] < n_frames:
        raise ValueError(f"actions length ({arr.shape[0]}) is shorter than requested {n_frames} frames")
    return arr[:n_frames].copy()


def _save_rollout_outputs(
    output,
    world: dict,
    assets,
    *,
    source_meta: dict,
    controls: str,
    slots: list[int],
    start: int,
    blocks: int,
    seed: int,
    episode_index: int,
):
    import numpy as np
    from pathlib import Path

    output = Path(output)
    output.mkdir(parents=True)
    decoded_slots = list(world.get("decoded_slots", list(range(len(world["frames"])))))
    np.savez_compressed(
        output / "trajectory.npz",
        pose=world["pose"],
        actions=world["actions"],
        rgb=world["frames"].mul(255).round().clamp(0, 255).byte().numpy(),
        decoded_slots=np.asarray(decoded_slots, dtype=np.int64),
    )
    world["memory"].save(output / "world_final.npz")
    (output / "events.json").write_text(json.dumps(world["events"], default=lambda x: x.tolist()))
    used_weights = {
        k: v["sha256"] for k, v in assets.assets.items()
        if slots or k not in ("npc_policy", "policy", "policy_backbone")
    }
    run = dict(
        timings=world["timings"],
        start=start,
        blocks=blocks,
        seed=seed,
        episode_index=episode_index,
        **source_meta,
        controls=controls,
        npc_slots=world["npc_slots"],
        npc_profiles=world["npc_profiles"],
        npc_block0_idle=bool(slots),
        decode_npc_rgb=bool(world.get("decode_npc_rgb", False)),
        decoded_slots=decoded_slots,
        geometry="global_writer_canonical",
        init_mode=world.get("init_mode", "m1_predicted_canonical"),
        gt_init_pose_used=bool(world.get("gt_init_pose_used", False)),
        init_poses=world.get("init_poses"),
        config=assets.config,
        weights=used_weights,
    )
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n")


def rollout(
    assets,
    episode,
    output,
    start,
    blocks,
    seed,
    episode_index=0,
    *,
    npc_slots=None,
    npc_profiles=None,
    npc_text=None,
    text_catalog=None,
    text_cache=None,
    place_threshold: float = 0.35,
    player_actions=None,
    resident_kinds=None,
    appearance_ids=None,
    initial_hp: float = 20.0,
    selected_slots=None,
    decode_npc_rgb: bool = False,
):
    from pathlib import Path
    import torch
    from .rollout.world import SuperflatSafeBlockVocabulary, run_episode_closed_loop

    episode = Path(episode)
    output = Path(output)
    if start < 0 or blocks < 1:
        raise ValueError("need start >= 0 and at least one eight-step block")
    if not torch.cuda.is_available():
        raise RuntimeError("paired RGB rollout requires CUDA")
    if not (episode / "manifest.json").is_file():
        raise FileNotFoundError(episode / "manifest.json")
    if output.exists():
        raise FileExistsError(output)
    epmeta = json.loads((episode / "manifest.json").read_text())
    n = int(epmeta["num_agents"])
    actions_arr = _load_actions_array(player_actions, blocks * 8, n)

    device = torch.device("cuda")
    cfg = assets.config["world_generator"]
    slots = list(npc_slots) if npc_slots else []
    npc_policy = load_npc_policy(assets, device) if slots else None
    shared_t, shared_m, curr_t, curr_m = (
        _load_npc_text_tensors(len(slots), npc_text, text_catalog, text_cache, device)
        if slots else (None, None, None, None)
    )
    world = run_episode_closed_loop(
        dict(episode_index=episode_index, path=episode.name), episode.parent,
        SuperflatSafeBlockVocabulary.load(assets.path("vocab")),
        lambda: load_global_writer(assets, device), load_local_writer(assets, device),
        load_world_generator(assets, device), load_codec(assets, device), device,
        start=start, n_blocks=blocks, denoise_steps=cfg["denoise_steps"],
        time_shift=cfg["shift"], seed=seed,
        npc_policy=npc_policy,
        npc_slots=slots or None,
        npc_profiles=npc_profiles,
        npc_shared_text=shared_t,
        npc_shared_text_mask=shared_m,
        npc_current_text=curr_t,
        npc_current_text_mask=curr_m,
        place_threshold=place_threshold,
        player_actions=actions_arr,
        resident_kinds=resident_kinds,
        appearance_ids=appearance_ids,
        initial_hp=initial_hp,
        selected_slots=selected_slots,
        decode_npc_rgb=decode_npc_rgb,
    )
    controls = (
        "mixed_player_npc" if slots else ("external" if actions_arr is not None else "recorded")
    )
    _save_rollout_outputs(
        output, world, assets,
        source_meta={"episode": episode.name},
        controls=controls,
        slots=slots,
        start=start,
        blocks=blocks,
        seed=seed,
        episode_index=episode_index,
    )


def rollout_from_views(
    assets,
    images,
    output,
    blocks,
    seed,
    *,
    episode_index: int = 0,
    actions=None,
    resident_kinds=None,
    appearance_ids=None,
    initial_hp: float = 20.0,
    selected_slots=None,
    npc_slots=None,
    npc_profiles=None,
    npc_text=None,
    text_catalog=None,
    text_cache=None,
    place_threshold: float = 0.35,
    decode_npc_rgb: bool = False,
):
    """Run closed-loop rollout directly from starting RGB image files (zero episode dir / zero GT pose)."""
    from pathlib import Path
    import numpy as np
    import torch
    from .data.fill_dataset import _read_cached_image
    from .rollout.world import SuperflatSafeBlockVocabulary, run_closed_loop_from_views

    image_paths = [Path(p) for p in images]
    output = Path(output)
    if len(image_paths) < 2:
        raise ValueError(f"world mode expects at least two starting RGB images, got {len(image_paths)}")
    if blocks < 1:
        raise ValueError("need at least one eight-step block")
    if not torch.cuda.is_available():
        raise RuntimeError("paired RGB rollout requires CUDA")
    for p in image_paths:
        if not p.is_file():
            raise FileNotFoundError(p)
    if output.exists():
        raise FileExistsError(output)

    n = len(image_paths)
    rgb_t0 = torch.from_numpy(np.stack([_read_cached_image(p, (360, 640)) for p in image_paths], axis=0))
    actions_arr = _load_actions_array(actions, blocks * 8, n)

    device = torch.device("cuda")
    cfg = assets.config["world_generator"]
    slots = list(npc_slots) if npc_slots else []
    npc_policy = load_npc_policy(assets, device) if slots else None
    shared_t, shared_m, curr_t, curr_m = (
        _load_npc_text_tensors(len(slots), npc_text, text_catalog, text_cache, device)
        if slots else (None, None, None, None)
    )
    world = run_closed_loop_from_views(
        rgb_t0,
        SuperflatSafeBlockVocabulary.load(assets.path("vocab")),
        lambda: load_global_writer(assets, device), load_local_writer(assets, device),
        load_world_generator(assets, device), load_codec(assets, device), device,
        n_blocks=blocks, denoise_steps=cfg["denoise_steps"],
        time_shift=cfg["shift"], seed=seed,
        episode_seed_offset=episode_index,
        player_actions=actions_arr,
        resident_kinds=resident_kinds,
        appearance_ids=appearance_ids,
        initial_hp=initial_hp,
        selected_slots=selected_slots,
        npc_policy=npc_policy,
        npc_slots=slots or None,
        npc_profiles=npc_profiles,
        npc_shared_text=shared_t,
        npc_shared_text_mask=shared_m,
        npc_current_text=curr_t,
        npc_current_text_mask=curr_m,
        place_threshold=place_threshold,
        decode_npc_rgb=decode_npc_rgb,
    )
    controls = (
        "autonomous_npc" if len(slots) == n
        else ("mixed_player_npc" if slots else ("external" if actions_arr is not None else "stationary"))
    )
    _save_rollout_outputs(
        output, world, assets,
        source_meta={"images": [str(p) for p in image_paths]},
        controls=controls,
        slots=slots,
        start=0,
        blocks=blocks,
        seed=seed,
        episode_index=episode_index,
    )


def add_rollout_arguments(parser) -> None:
    """Register unified episode-dir and image-only closed-loop rollout CLI arguments."""
    import argparse
    from pathlib import Path

    parser.add_argument(
        "paths", nargs="*", type=Path,
        help="Episode directory + output directory (or just output directory when using --images)",
    )
    parser.add_argument(
        "--images", nargs="+", type=Path, default=None,
        help="Starting multi-view RGB image files (N >= 2) for image-only rollout without an episode directory",
    )
    parser.add_argument("--output", dest="output_flag", type=Path, default=None, help="Fresh output directory")
    parser.add_argument("--actions", type=Path, default=None, help="Optional .npy/.npz joint action array [T, N, 23]")
    parser.add_argument("--episode-index", type=int, default=0, help="Deterministic seed offset (default: 0)")
    parser.add_argument("--start", type=int, default=40, help="Starting frame index when reading an episode directory")
    parser.add_argument("--blocks", type=int, default=23)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument(
        "--resident-kind", action="append", default=None,
        choices=("human_like", "npc_villager", "npc_zombie", "npc_skeleton"),
        help="Optional resident kind per slot (repeatable; defaults to human_like)",
    )
    parser.add_argument(
        "--appearance-id", type=int, action="append", default=None,
        help="Optional discrete appearance ID (0..4) per slot",
    )
    parser.add_argument("--initial-hp", type=float, default=20.0, help="Initial resident HP (default: 20.0)")
    parser.add_argument(
        "--selected-slot", type=int, action="append", default=None,
        help="Optional initial hotbar slot index (0..8) per resident",
    )
    parser.add_argument(
        "--npc-slot", type=int, action="append",
        help="Resident slot(s) controlled autonomously by NPC Policy (block 0 idle, block 1+ policy-predicted)",
    )
    parser.add_argument(
        "--npc-profile", action="append",
        help="Optional NPC profile per --npc-slot (auto, villager_peaceful, zombie_melee, skeleton_swordsman, villager_defender, language_builder)",
    )
    parser.add_argument("--npc-text", type=str, default=None, help="Optional task prompt for language_builder NPC")
    parser.add_argument("--text-catalog", type=Path, default=None, help="Text catalog JSON (required only with --npc-text)")
    parser.add_argument("--text-cache", type=Path, default=None, help="Pre-encoded T5 text cache safetensors (required only with --npc-text)")
    parser.add_argument("--place-threshold", type=float, default=0.35)
    parser.add_argument(
        "--decode-npc-rgb",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also decode RGB video frames for autonomous --npc-slot views (default: skip VAE RGB decode for NPCs)",
    )


def dispatch_rollout_cli(args, assets) -> None:
    """Dispatch parsed CLI args to either image-only or episode-directory zero-GT-pose rollout."""
    paths = list(args.paths or [])
    if args.images:
        if args.output_flag is not None:
            if paths:
                raise ValueError(f"Unexpected positional arguments with --images and --output: {paths}")
            output = args.output_flag
        elif len(paths) == 1:
            output = paths[0]
        else:
            raise ValueError("With --images, provide a single output directory (positional or via --output)")
        rollout_from_views(
            assets, args.images, output, args.blocks, args.seed,
            episode_index=args.episode_index,
            actions=args.actions,
            resident_kinds=args.resident_kind,
            appearance_ids=args.appearance_id,
            initial_hp=args.initial_hp,
            selected_slots=args.selected_slot,
            npc_slots=args.npc_slot,
            npc_profiles=args.npc_profile,
            npc_text=args.npc_text,
            text_catalog=args.text_catalog,
            text_cache=args.text_cache,
            place_threshold=args.place_threshold,
            decode_npc_rgb=args.decode_npc_rgb,
        )
    else:
        if args.output_flag is not None and len(paths) == 1:
            episode, output = paths[0], args.output_flag
        elif args.output_flag is None and len(paths) == 2:
            episode, output = paths[0], paths[1]
        else:
            raise ValueError(
                "Provide either `<episode> <output>` (or `<episode> --output <output>`) "
                "or `--images <img0> <img1> ... <output>`"
            )
        rollout(
            assets, episode, output, args.start, args.blocks, args.seed, args.episode_index,
            npc_slots=args.npc_slot,
            npc_profiles=args.npc_profile,
            npc_text=args.npc_text,
            text_catalog=args.text_catalog,
            text_cache=args.text_cache,
            place_threshold=args.place_threshold,
            player_actions=args.actions,
            resident_kinds=args.resident_kind,
            appearance_ids=args.appearance_id,
            initial_hp=args.initial_hp,
            selected_slots=args.selected_slot,
            decode_npc_rgb=args.decode_npc_rgb,
        )
