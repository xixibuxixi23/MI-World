"""DMD v4 Self-Forcing Streaming Rollout & Exact O(N) All-Block 1-Step-Depth Backprop.

Fixes all structural & config defects identified in the dmd_v3 post-mortem vs Gamma-World:
  1. 1-step random-exit Self-Forcing (`exit_idx` in 0..steps-1) instead of 4-step unrolled Euler BPTT:
     eliminates 4x sequential DiT Jacobian multiplication that caused grad_norm spikes (64..228).
  2. Exact O(N) ALL-block gradient accumulation across every block in the clip (100% of dmd_direction
     used, instead of throwing away 95.7% via 1-block replay), keeping constant single-block VRAM.
  3. Supports configurable sampler (`euler` or `stoch_sf` re-noising) and `time_shift` (1.0 / 3.0 / 5.0).
  4. Native pure-FIFO KV24 (`sink_size=0`) + bit-exact sliding-window mask patch for GT causal
     flow-matching anchor regularization (kv_cache=None uses exact KV24 FIFO block-2 mask for causal
     student while leaving bidirectional teacher/fake 100% untouched).
"""
from __future__ import annotations

from einops import rearrange
import torch
from torch.nn import functional as F

from miworld.models.world_generator.backbone import dit_pixel, embeddings as emb_mod, kv_cache as kv_mod
from miworld.training.renderer_trainer import slice_conditions

STABLE_T = 0.1
SIGMA_MIN = 1e-5
STEPS = 4

_ORIG_COMMIT_KV = kv_mod.commit_current_kv


def build_sliding_window_block_mask(
    T: int,
    block_size: int,
    window_frames: int,
    sink_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Build (T, T) boolean mask matching progressive KV-cache attention bit-for-bit."""
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if window_frames > 0 and not (0 <= sink_size < window_frames):
        raise ValueError(f"Expected 0 <= sink_size < window_frames, got sink={sink_size}, window={window_frames}")

    query_index = torch.arange(T, device=device)[:, None]
    key_index = torch.arange(T, device=device)[None, :]
    block_start = torch.where(
        query_index == 0,
        torch.zeros_like(query_index),
        1 + ((query_index - 1) // block_size) * block_size,
    )
    block_end = torch.where(
        query_index == 0,
        torch.ones_like(query_index),
        block_start + block_size,
    ).clamp_max(T)

    if window_frames <= 0:
        return key_index < block_end

    rolling_budget = window_frames - sink_size
    min_key = (block_start - rolling_budget).clamp_min(0)
    in_rolling = (key_index >= min_key) & (key_index < block_end)
    if sink_size > 0:
        in_sink = (key_index < sink_size) & (key_index < block_end)
        return in_rolling | in_sink
    return in_rolling


def install_sliding_window_causal_attention(window_frames: int, sink_size: int = 0) -> None:
    """Patch PixelTemporalAxialAttention.forward for sliding-window causal full-seq forward.

    - Bidirectional models (`self.is_causal == False`, i.e. teacher & fake) run 100% unchanged.
    - KV-cache inference (`kv_cache is not None`) runs 100% unchanged.
    - Causal student full-seq forward (`kv_cache is None`, used for GT flow anchor) uses exact
      KV24 sliding-window block-2 mask matching native FIFO kv_cache.py bit-for-bit.
    """
    if window_frames > 0 and not (0 <= sink_size < window_frames):
        raise ValueError(f"Expected 0 <= sink_size < window_frames, got sink={sink_size}, window={window_frames}")

    def _patched_forward(
        self,
        x: torch.Tensor,
        kv_cache=None,
        global_start_idx=0,
        prefill=False,
        cache_write=True,
        return_kv_candidate=False,
    ):
        B, T, H, W, D = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q = rearrange(q, "B T H W (h d) -> (B H W) h T d", h=self.heads)
        k = rearrange(k, "B T H W (h d) -> (B H W) h T d", h=self.heads)
        v = rearrange(v, "B T H W (h d) -> (B H W) h T d", h=self.heads)

        axial_freqs = self.rotary_emb.axial_freqs[:T]
        if kv_cache is not None or return_kv_candidate:
            axial_freqs = dit_pixel._kv_cache_rope_offset(
                self.rotary_emb, axial_freqs, global_start_idx, self.rotary_emb.spatial_sequence_shape
            )

        if self.qk_rms_norm:
            q = self.q_rms_norm(q)
            k = self.k_rms_norm(k)

        q = emb_mod.apply_rotary_emb(axial_freqs, q)
        k = emb_mod.apply_rotary_emb(axial_freqs, k)
        q, k, v = map(lambda t: t.contiguous(), (q, k, v))
        current_k, current_v = k, v

        if kv_cache is not None:
            if cache_write:
                k, v = dit_pixel._kv_cache_update(kv_cache, k, v, global_start_idx, T)
            else:
                history_k, history_v = kv_mod.valid_history(kv_cache)
                k = torch.cat((history_k, current_k), dim=2)
                v = torch.cat((history_v, current_v), dim=2)

        if self.flash_attn:
            print("Flash Attention is currently disabled.")
        else:
            cached_chunk = self.is_causal and kv_cache is not None and not cache_write and T > 1
            if cached_chunk:
                attention_mask = torch.ones(T, k.shape[2], dtype=torch.bool, device=q.device)
                x = F.scaled_dot_product_attention(
                    query=q, key=k, value=v, attn_mask=attention_mask, is_causal=False
                )
            else:
                use_block_mask = self.is_causal and kv_cache is None and T > 1
                if use_block_mask:
                    attention_mask = build_sliding_window_block_mask(
                        T=T,
                        block_size=self.causal_block_size,
                        window_frames=window_frames,
                        sink_size=sink_size,
                        device=q.device,
                    )
                    x = F.scaled_dot_product_attention(
                        query=q, key=k, value=v, attn_mask=attention_mask, is_causal=False
                    )
                else:
                    x = F.scaled_dot_product_attention(query=q, key=k, value=v, is_causal=False)

        x = rearrange(x, "(B H W) h T d -> B T H W (h d)", B=B, H=H, W=W)
        x = x.to(q.dtype)
        x = self.to_out(x)
        if return_kv_candidate:
            return x, (current_k, current_v)
        return x

    dit_pixel.PixelTemporalAxialAttention.forward = _patched_forward


def configure_kv_cache_protocol(sink_size: int = 0) -> str:
    """Configure KV-cache eviction policy (0 = native pure FIFO; >0 = pin first `sink_size` slots)."""
    if sink_size < 0:
        raise ValueError(f"sink_size must be >= 0, got {sink_size}")
    if sink_size == 0:
        kv_mod.commit_current_kv = _ORIG_COMMIT_KV
        dit_pixel.commit_current_kv = _ORIG_COMMIT_KV
        return "native-fifo"

    @torch.no_grad()
    def _commit_current_kv_sink(
        cache: kv_mod.TemporalKVCache,
        current_k: torch.Tensor,
        current_v: torch.Tensor,
        frame_index: int,
    ) -> None:
        if current_k.shape != current_v.shape or current_k.shape[2] < 1:
            raise ValueError("final-denoise commit expects matching non-empty K/V")
        expected = int(cache["global_end_index"].item())
        if frame_index != expected:
            raise ValueError(f"Expected frame_index={expected}, got {frame_index}")
        length = int(cache["local_end_index"].item())
        capacity = cache["k"].shape[2]
        if sink_size >= capacity:
            raise ValueError(f"sink_size={sink_size} must be < capacity={capacity}")
        block = current_k.shape[2]
        for offset in range(block):
            if length == capacity:
                cache["k"][:, :, sink_size:-1].copy_(cache["k"][:, :, sink_size + 1 :].clone())
                cache["v"][:, :, sink_size:-1].copy_(cache["v"][:, :, sink_size + 1 :].clone())
                length -= 1
            cache["k"][:, :, length : length + 1].copy_(current_k[:, :, offset : offset + 1])
            cache["v"][:, :, length : length + 1].copy_(current_v[:, :, offset : offset + 1])
            length += 1
        cache["local_end_index"].fill_(length)
        cache["global_end_index"].fill_(frame_index + block)

    kv_mod.commit_current_kv = _commit_current_kv_sink
    dit_pixel.commit_current_kv = _commit_current_kv_sink
    return f"attention-sink-{sink_size}"


def slice_pixel_conditions(conditions: dict, active_pixels: int, full_pixels: int = 185) -> dict:
    out = {}
    for k, v in conditions.items():
        if torch.is_tensor(v) and v.ndim >= 2 and v.shape[1] == full_pixels:
            out[k] = v[:, :active_pixels]
        else:
            out[k] = v
    return out


def prepare_conditions(model, conditions: dict) -> dict:
    result = dict(conditions)
    result.pop("condition_mask", None)
    count = 1 + (result["action"].shape[1] - 1) // model.cfg.temporal_downsampling
    prefix = torch.arange(count, device=result["action"].device)[None] == 0
    result["action_prefix_mask"] = prefix.expand(len(result["action"]), -1)
    if model.core.use_condition_mask:
        result["condition_mask"] = result["action_prefix_mask"]
    return result


def make_time_grid(steps: int, time_shift: float, device: torch.device) -> torch.Tensor:
    grid = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
    return time_shift * grid / (1.0 + (time_shift - 1.0) * grid)


def _stable_noisy(clean: torch.Tensor, noise: torch.Tensor, stable_t: float = STABLE_T, sigma_min: float = SIGMA_MIN) -> torch.Tensor:
    if stable_t <= 0.0:
        return clean
    return (1.0 - stable_t) * clean + (sigma_min + (1.0 - sigma_min) * stable_t) * noise


@torch.no_grad()
def _commit_input(model, noisy: torch.Tensor, aligned: dict, start: int, stable_t: float) -> None:
    time_t = torch.full(noisy.shape[:2], float(stable_t), device=noisy.device, dtype=torch.float32)
    _, _, candidates = model(
        noisy,
        time_t,
        slice_conditions(aligned, start, start + noisy.shape[1]),
        temporal_aligned=True,
        global_start_idx=start,
        cache_write=False,
        return_features=True,
        return_kv_candidates=True,
    )
    model.commit_kv_candidates(candidates, start)


@torch.no_grad()
def _commit_clean(model, clean: torch.Tensor, aligned: dict, start: int, stable_t: float = STABLE_T) -> torch.Tensor:
    if stable_t <= 0.0:
        noisy = clean.detach()
    else:
        noise = torch.randn_like(clean).clamp(-20, 20)
        noisy = _stable_noisy(clean, noise, stable_t=stable_t)
    _commit_input(model, noisy, aligned, start, stable_t=stable_t)
    return noisy.detach()


@torch.no_grad()
def rollout_self_forcing(
    model,
    prefix: torch.Tensor,
    conditions: dict,
    *,
    steps: int = STEPS,
    exit_idx: int | None = None,
    sampler: str = "euler",
    time_shift: float = 1.0,
    prefix_t: float = 0.1,
    save_for_backward: bool = False,
):
    """Streaming block-2 KV rollout with configurable Self-Forcing exit step.

    - When `exit_idx is None` or `exit_idx == steps - 1`, performs the exact full `steps`-step rollout.
    - When `exit_idx < steps - 1` (random exit during student training), runs `0..exit_idx-1` and
      exits at `exit_idx` via direct x0 prediction `latent - t_exit * v(latent, t_exit)`.
    - When `save_for_backward=True`, stores per-block `latent_at_exit` and `committed` history
      (~10 MB total) for exact O(N) 1-step-depth all-block gradient accumulation.
    """
    if prefix.shape[1] != 1:
        raise ValueError("only one clean prefix is allowed")
    if model.cfg.block_frames != 2 or model.cfg.cache_frames < 2:
        raise ValueError(f"rollout requires block_frames=2 and cache_frames>=2, got blk={model.cfg.block_frames}, kv={model.cfg.cache_frames}")
    if model.cfg.persist_protocol or model.cfg.bidirectional_attention:
        raise ValueError("rollout requires an append-only causal student")
    if sampler not in {"euler", "stoch_sf"}:
        raise ValueError(f"sampler must be 'euler' or 'stoch_sf', got {sampler!r}")

    if exit_idx is None:
        exit_idx = steps - 1
    if not (0 <= exit_idx < steps):
        raise ValueError(f"exit_idx must be in [0, {steps - 1}], got {exit_idx}")

    grid = make_time_grid(steps, time_shift, prefix.device)
    t_exit = float(grid[exit_idx].item())

    model.eval()
    aligned = model.align_conditions(prepare_conditions(model, conditions))
    count = aligned["action"].shape[1]
    if count < 3 or (count - 1) % 2 != 0 or count > 47:
        raise ValueError(f"expected odd aligned latent count in [3, 47], got {count}")
    valid_starts = tuple(range(1, count, model.cfg.block_frames))

    model.clear_cache()
    model.init_kv_cache(len(prefix), dtype=prefix.dtype)
    model.set_kv_cache_start(0)
    committed = [_commit_clean(model, prefix.detach(), aligned, 0, stable_t=prefix_t)]
    result = [prefix.detach()]
    latents_at_exit = [] if save_for_backward else None

    for block in valid_starts:
        latent = torch.randn(
            len(prefix), model.cfg.block_frames, *prefix.shape[2:],
            device=prefix.device, dtype=prefix.dtype,
        ).clamp(-20, 20)
        encoded = model.encode_conditions(
            slice_conditions(aligned, block, block + model.cfg.block_frames),
            temporal_aligned=True,
        )
        for i in range(exit_idx):
            t_cur = grid[i]
            t_nxt = grid[i + 1]
            v = model.core(
                latent,
                t_cur.expand(latent.shape[:2]),
                encoded,
                global_start_idx=block,
                cache_write=False,
            )
            if sampler == "euler":
                latent = latent + (t_nxt - t_cur) * v
            else:
                x0_step = (latent.float() - float(t_cur.item()) * v.float()).to(latent.dtype)
                eps = torch.randn_like(x0_step).clamp(-20, 20)
                latent = ((1.0 - float(t_nxt.item())) * x0_step.float() + float(t_nxt.item()) * eps.float()).to(latent.dtype)

        if save_for_backward:
            latents_at_exit.append(latent.detach().clone())

        t_tensor = torch.full(latent.shape[:2], t_exit, device=latent.device, dtype=torch.float32)
        v_exit = model.core(
            latent,
            t_tensor,
            encoded,
            global_start_idx=block,
            cache_write=False,
        )
        x0_pred = (latent.float() - t_exit * v_exit.float()).to(latent.dtype)
        if not torch.isfinite(x0_pred).all():
            raise FloatingPointError(f"nonfinite student rollout block {block}")
        result.append(x0_pred.detach())
        committed.append(_commit_clean(model, x0_pred.detach(), aligned, block, stable_t=STABLE_T))

    model.clear_cache()
    clip = torch.cat(result, dim=1)
    if not save_for_backward:
        return clip, None
    trace = {
        "exit_idx": int(exit_idx),
        "t_exit": float(t_exit),
        "prefix_t": float(prefix_t),
        "valid_starts": valid_starts,
        "committed": committed,
        "latents_at_exit": latents_at_exit,
    }
    return clip, trace


def backward_all_blocks_1step(
    model,
    conditions: dict,
    clip: torch.Tensor,
    direction: torch.Tensor,
    trace: dict,
    *,
    dmd_weight: float = 1.0,
) -> tuple[float, float]:
    """Exact O(N) all-block 1-step-depth Self-Forcing DMD backward pass.

    Because inter-block KV commits are detached (torch.no_grad(), identical to Gamma-World),
    the total clip DMD loss decomposes additively across all `num_blocks` blocks:
        d/dtheta [ (1/N) sum_b L_b ] == sum_b d/dtheta [ L_b / N ].
    Advancing the KV cache once linearly across the clip yields exact all-block gradients
    with constant single-block activation memory (~22-28 GiB) and zero O(N^2) cache rebuilds.
    """
    valid_starts = trace["valid_starts"]
    num_blocks = len(valid_starts)
    t_exit = float(trace["t_exit"])
    prefix_t = float(trace["prefix_t"])
    committed = trace["committed"]
    latents_at_exit = trace["latents_at_exit"]

    prep = prepare_conditions(model, conditions)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        model.eval()
        aligned_ng = model.align_conditions(prep)
        model.clear_cache()
        model.init_kv_cache(len(clip), dtype=clip.dtype)
        model.set_kv_cache_start(0)
        _commit_input(model, committed[0], aligned_ng, 0, stable_t=prefix_t)

    total_dmd_loss = 0.0
    max_replay_error = 0.0
    try:
        for idx_b, block in enumerate(valid_starts):
            x_in = latents_at_exit[idx_b]
            t_tensor = torch.full(x_in.shape[:2], t_exit, device=x_in.device, dtype=torch.float32)

            model.train()
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                aligned_g = model.align_conditions(prep)
                encoded_b = model.encode_conditions(
                    slice_conditions(aligned_g, block, block + model.cfg.block_frames),
                    temporal_aligned=True,
                )
                v_pred = model.core(
                    x_in,
                    t_tensor,
                    encoded_b,
                    global_start_idx=block,
                    cache_write=False,
                )
            gen_b = x_in.float() - t_exit * v_pred.float()
            expected_b = clip[:, block : block + model.cfg.block_frames]
            err_b = float((gen_b.detach().to(clip.dtype) - expected_b).abs().max().item())
            if err_b > max_replay_error:
                max_replay_error = err_b
            if err_b > 2e-3:
                raise RuntimeError(f"all-block replay mismatch at block {block}: err={err_b:.6e}")

            dir_b = direction[:, block - 1 : block - 1 + model.cfg.block_frames]
            target_b = (gen_b.detach() - dir_b).detach()
            raw_loss_b = 0.5 * F.mse_loss(gen_b, target_b)
            scaled_loss_b = raw_loss_b * (float(dmd_weight) / float(num_blocks))
            scaled_loss_b.backward()
            total_dmd_loss += float(raw_loss_b.detach().item()) / float(num_blocks)

            del aligned_g, encoded_b, v_pred, gen_b, target_b, raw_loss_b, scaled_loss_b

            if idx_b + 1 < num_blocks:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    model.eval()
                    _commit_input(model, committed[idx_b + 1], aligned_ng, block, stable_t=STABLE_T)
    finally:
        model.clear_cache()

    return total_dmd_loss, max_replay_error


def gt_causal_flow_anchor_loss(
    model,
    clean: torch.Tensor,
    conditions: dict,
    *,
    prefix_t: float = 0.1,
    noise_cond: float = 0.015,
) -> torch.Tensor:
    """Bit-exact KV24 sliding-window block-2 causal flow-matching anchor on real GT video.

    Prevents global exposure / sky DC drift (where pure DMD has near-zero restoring force
    once low-frequency sky brightness drifts) without conflicting with 4-step velocity field.
    """
    model.clear_cache()
    model.train()
    b, t = clean.shape[:2]
    block_frames = model.cfg.block_frames
    if (t - 1) % block_frames != 0:
        raise ValueError(f"Expected (t-1) divisible by {block_frames}, got t={t}")
    num_blocks = (t - 1) // block_frames

    block_t = torch.randn((b, num_blocks), device=clean.device).sigmoid()
    future_t = block_t.repeat_interleave(block_frames, dim=1)
    prefix_col = torch.full((b, 1), float(prefix_t), device=clean.device)
    time_t = torch.cat([prefix_col, future_t], dim=1)

    noise = torch.randn_like(clean).clamp(-20, 20)
    tau = time_t[..., None, None, None]
    noise_scale = SIGMA_MIN + (1.0 - SIGMA_MIN) * tau
    noisy = (1.0 - tau) * clean + noise_scale * noise
    target = (1.0 - SIGMA_MIN) * noise - clean

    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        pred = model(noisy, time_t, prepare_conditions(model, conditions), noise_cond=noise_cond)
    return F.mse_loss(pred[:, 1:].float(), target[:, 1:].float())


def add_score_noise(clip: torch.Tensor, shift: float = 5.0):
    time_t = torch.rand((len(clip), 1), device=clip.device)
    time_t = (shift * time_t / (1.0 + (shift - 1.0) * time_t)).clamp(0.02, 0.98)
    time_t = time_t.expand(clip.shape[:2]).clone()
    time_t[:, 0] = 0.0
    noise = torch.randn_like(clip)
    tau = time_t[..., None, None, None]
    noisy = (1.0 - tau) * clip + tau * noise
    return noisy, time_t, noise - clip


@torch.no_grad()
def dmd_direction(teacher, fake, clip: torch.Tensor, conditions: dict, shift: float = 5.0):
    noisy, time_t, _ = add_score_noise(clip, shift=shift)
    teacher.eval()
    fake.eval()
    teacher_velocity = teacher(noisy, time_t, prepare_conditions(teacher, conditions))
    real_clean = noisy.float() - time_t[..., None, None, None] * teacher_velocity.float()
    del teacher_velocity
    fake_velocity = fake(noisy, time_t, prepare_conditions(fake, conditions))
    fake_clean = noisy.float() - time_t[..., None, None, None] * fake_velocity.float()
    normalizer = (
        clip[:, 1:].float() - real_clean[:, 1:]
    ).abs().mean((1, 2, 3, 4), keepdim=True).clamp_min(1e-4)
    direction = (fake_clean[:, 1:] - real_clean[:, 1:]) / normalizer
    if not torch.isfinite(direction).all():
        raise FloatingPointError("nonfinite DMD direction")
    return direction, {
        "score_time": float(time_t[0, 1]),
        "normalizer": float(normalizer.mean()),
        "direction_abs_mean": float(direction.abs().mean()),
    }
