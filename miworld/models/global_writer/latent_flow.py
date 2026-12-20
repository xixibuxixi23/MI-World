#!/usr/bin/env python3
"""Unified Stage 2 (M1-Complete-LatentFlow): Conditioned 3D Latent Rectified Flow DiT.

A SINGLE unified generative Stage 2 network handling BOTH:
  - t=0 Stage 1 sparse visible-shell completion (occluded + out-of-frustum 48^3 world)
  - Online long-horizon exploration frontier expansion (K_t=0 -> 1, K_t=1 100% locked!)

Drop-in compatible with GuardedVGGTFill:
  - Encodes full-resolution 48^3 exact conditions (voxel_vis, k_lock_surf, k_lock_free,
    k_soft, conf_surf, conf_free) into aligned 12^3 condition features (Flux-Fill style)
  - Denoises 32x12x12x12 continuous 3D latents via 12-layer AdaLN-Zero DiT (1,728 tokens,
    QK-RMSNorm, 3D sinusoidal pos emb, local 3x3x3 Conv3D stem/head residual)
  - Decodes via frozen Phase 1 VoxelVAE3D back to 48^3 discrete 402-class voxels
  - Applies exact hard voxel lock: torch.where(locked, locked_vals, decoded) -> 0.0% Stage 1 loss!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vae3d import ResBlock3D, VoxelVAE3D


@dataclass
class GlobalLatentFlowArgs:
    num_block_classes: int = 402
    air_class: int = 28
    voxel_size: int = 48
    latent_size: int = 12
    latent_channels: int = 32
    cond_embed_dim: int = 32
    cond_channels: int = 128
    dit_dim: int = 768
    dit_depth: int = 12
    dit_heads: int = 12
    mlp_ratio: float = 4.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_dim: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: [B] float in [0, 1]."""
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half
        )
        args = (t.float() * 1000.0)[:, None] * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class DiTBlock3D(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, dim),
        )
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN(c).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + scale1[:, None]) + shift1[:, None]
        B, N, D = h.shape
        q, k, v = self.qkv(h).reshape(B, N, 3, self.num_heads, self.head_dim).unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(B, N, D)
        x = x + gate1[:, None] * self.proj(attn)

        h2 = self.norm2(x) * (1.0 + scale2[:, None]) + shift2[:, None]
        x = x + gate2[:, None] * self.mlp(h2)
        return x


class FullResConditionEncoder3D(nn.Module):
    """Encodes exact 48^3 Stage-1 / WorldMemory conditions down to aligned 12^3 latent grid."""

    def __init__(self, num_classes: int, embed_dim: int = 32, out_channels: int = 128):
        super().__init__()
        self.mask_token = num_classes
        self.tok_emb = nn.Embedding(num_classes + 1, embed_dim)
        # Input channels at 48^3: embed_dim + 5 (k_lock_surf, k_lock_free, k_soft, conf_surf, conf_free)
        c0 = 48
        c1 = 96
        c2 = out_channels
        self.in_conv = nn.Conv3d(embed_dim + 5, c0, kernel_size=3, padding=1)
        self.enc0 = ResBlock3D(c0, c0)
        self.down1 = nn.Conv3d(c0, c1, kernel_size=3, stride=2, padding=1)     # 24^3
        self.enc1 = ResBlock3D(c1, c1)
        self.down2 = nn.Conv3d(c1, c2, kernel_size=3, stride=2, padding=1)     # 12^3
        self.enc2 = nn.Sequential(ResBlock3D(c2, c2), ResBlock3D(c2, c2))
        self.out_norm = nn.GroupNorm(16, c2)

    def forward(
        self,
        voxel_vis: torch.Tensor,
        k_lock_surf: torch.Tensor,
        k_lock_free: torch.Tensor,
        k_soft: torch.Tensor,
        conf_surf: torch.Tensor,
        conf_free: torch.Tensor,
        air_class: int,
    ) -> torch.Tensor:
        ks = k_lock_surf.bool()
        kf = k_lock_free.bool()
        kso = k_soft.bool()
        known_any = ks | kf | kso
        vis_clean = torch.where(kf, torch.full_like(voxel_vis, air_class), voxel_vis)
        tok_in = torch.where(known_any, vis_clean, torch.full_like(voxel_vis, self.mask_token))

        emb = self.tok_emb(tok_in.clamp(0, self.mask_token)).permute(0, 4, 1, 2, 3).contiguous()
        masks = torch.stack(
            [ks.float(), kf.float(), kso.float(), conf_surf.float(), conf_free.float()],
            dim=1,
        )
        x = torch.cat([emb, masks], dim=1)
        h = self.enc0(self.in_conv(x))
        h = self.enc1(self.down1(h))
        h = self.enc2(self.down2(h))
        return F.silu(self.out_norm(h))  # [B, cond_channels, 12, 12, 12]


def _build_3d_sincos_pos_emb(grid: int, dim: int) -> torch.Tensor:
    """Deterministic 3D sinusoidal position embedding for grid^3 tokens."""
    d_x = (dim // 3) & ~1
    d_y = (dim // 3) & ~1
    d_z = (dim - d_x - d_y) & ~1

    def emb_1d(n: int, d: int) -> torch.Tensor:
        pos = torch.arange(n, dtype=torch.float32)[:, None]
        omega = torch.exp(-math.log(10000.0) * torch.arange(d // 2, dtype=torch.float32) / (d // 2))
        ang = pos * omega[None, :]
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)  # [n, d]

    ex = emb_1d(grid, d_x)[:, None, None, :].expand(grid, grid, grid, d_x)
    ey = emb_1d(grid, d_y)[None, :, None, :].expand(grid, grid, grid, d_y)
    ez = emb_1d(grid, d_z)[None, None, :, :].expand(grid, grid, grid, d_z)
    pe = torch.cat([ex, ey, ez], dim=-1).reshape(1, grid ** 3, -1)
    if pe.shape[-1] < dim:
        pe = F.pad(pe, (0, dim - pe.shape[-1]))
    return pe


class GlobalLatentFlow(nn.Module):
    """Unified 3D Latent Rectified Flow DiT for M1 Stage 2."""

    def __init__(self, args: GlobalLatentFlowArgs):
        super().__init__()
        self.args = args
        L = int(args.latent_channels)
        Cc = int(args.cond_channels)
        D = int(args.dit_dim)
        G = int(args.latent_size)

        self.cond_enc = FullResConditionEncoder3D(
            num_classes=args.num_block_classes,
            embed_dim=args.cond_embed_dim,
            out_channels=Cc,
        )
        # Local 3D stem fuses noisy latent z_t + 12^3 cond_feat + known_frac channel!
        self.in_stem = nn.Sequential(
            nn.Conv3d(L + Cc + 1, D, kernel_size=3, padding=1),
            nn.GroupNorm(16, D),
            nn.SiLU(),
            nn.Conv3d(D, D, kernel_size=1),
        )
        self.time_emb = TimestepEmbedder(D)
        self.register_buffer("pos_emb_fixed", _build_3d_sincos_pos_emb(G, D))
        self.pos_emb_learn = nn.Parameter(torch.zeros(1, G ** 3, D))

        self.blocks = nn.ModuleList([
            DiTBlock3D(D, args.dit_heads, args.mlp_ratio)
            for _ in range(args.dit_depth)
        ])

        self.final_norm = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(D, D * 2))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)

        # Local 3x3x3 conv residual output head preserves crisp latent cell adjacency
        self.out_conv = nn.Sequential(
            nn.Conv3d(D, D // 2, kernel_size=3, padding=1),
            nn.GroupNorm(16, D // 2),
            nn.SiLU(),
            nn.Conv3d(D // 2, L, kernel_size=1),
        )
        nn.init.zeros_(self.out_conv[-1].weight)
        nn.init.zeros_(self.out_conv[-1].bias)

    def encode_condition(
        self,
        voxel_vis: torch.Tensor,
        k_lock_surf: torch.Tensor,
        k_lock_free: torch.Tensor,
        k_soft: torch.Tensor,
        conf_surf: torch.Tensor,
        conf_free: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cond_feat = self.cond_enc(
            voxel_vis, k_lock_surf, k_lock_free, k_soft, conf_surf, conf_free,
            air_class=self.args.air_class,
        )
        locked = (k_lock_surf.bool() | k_lock_free.bool()).float()[:, None]
        known_frac = F.avg_pool3d(locked, kernel_size=4, stride=4)  # [B, 1, 12, 12, 12]
        return cond_feat, known_frac

    def forward_with_cond(
        self,
        z_t: torch.Tensor,          # [B, L, 12, 12, 12]
        t: torch.Tensor,            # [B] in [0, 1]
        cond_feat: torch.Tensor,    # [B, Cc, 12, 12, 12]
        known_frac: torch.Tensor,   # [B, 1, 12, 12, 12]
    ) -> torch.Tensor:
        B, _, G, _, _ = z_t.shape
        x3d = self.in_stem(torch.cat([z_t, cond_feat, known_frac], dim=1))  # [B, D, 12, 12, 12]
        tokens = x3d.flatten(2).transpose(1, 2) + self.pos_emb_fixed + self.pos_emb_learn
        c = self.time_emb(t)

        for blk in self.blocks:
            tokens = blk(tokens, c)

        shift, scale = self.final_adaLN(c).chunk(2, dim=-1)
        tokens = self.final_norm(tokens) * (1.0 + scale[:, None]) + shift[:, None]
        h3d = tokens.transpose(1, 2).reshape(B, self.args.dit_dim, G, G, G)
        return self.out_conv(h3d)

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        voxel_vis: torch.Tensor,
        k_lock_surf: torch.Tensor,
        k_lock_free: torch.Tensor,
        k_soft: torch.Tensor,
        conf_surf: torch.Tensor,
        conf_free: torch.Tensor,
    ) -> torch.Tensor:
        cond_feat, known_frac = self.encode_condition(
            voxel_vis, k_lock_surf, k_lock_free, k_soft, conf_surf, conf_free
        )
        return self.forward_with_cond(z_t, t, cond_feat, known_frac)

    @torch.no_grad()
    def sample(
        self,
        vae: VoxelVAE3D,
        voxel_vis: torch.Tensor,
        k_lock_surf: torch.Tensor,
        k_lock_free: torch.Tensor,
        k_soft: torch.Tensor,
        conf_surf: torch.Tensor,
        conf_free: torch.Tensor,
        *,
        steps: int = 24,
        cfg_scale: float = 1.5,
        time_shift: float = 2.0,
        noise_scale: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Rectified Flow ODE sampling (t: 1 -> 0) + VAE decode + 100% hard K_lock preservation."""
        B = voxel_vis.shape[0]
        device = voxel_vis.device
        L = self.args.latent_channels
        G = self.args.latent_size

        cond_feat, known_frac = self.encode_condition(
            voxel_vis, k_lock_surf, k_lock_free, k_soft, conf_surf, conf_free
        )
        use_cfg = abs(float(cfg_scale) - 1.0) > 1e-4
        if use_cfg:
            zeros_bool = torch.zeros_like(k_lock_surf, dtype=torch.bool)
            zeros_flt = torch.zeros_like(conf_surf, dtype=torch.float32)
            uncond_feat, uncond_frac = self.encode_condition(
                voxel_vis, zeros_bool, zeros_bool, zeros_bool, zeros_flt, zeros_flt
            )

        z = torch.randn((B, L, G, G, G), device=device, dtype=torch.float32, generator=generator) * float(noise_scale)

        # Shifted time schedule from t=1.0 -> 0.0 (Flux-style shift puts more steps near mid/high noise)
        lin = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
        if time_shift > 1.0 + 1e-4:
            ts = (time_shift * lin) / (1.0 + (time_shift - 1.0) * lin)
            ts[0] = 1.0
            ts[-1] = 0.0
        else:
            ts = lin

        for i in range(steps):
            t_cur = ts[i]
            t_next = ts[i + 1]
            dt = t_next - t_cur  # negative
            t_batch = t_cur.expand(B)

            if use_cfg:
                z_in = torch.cat([z, z], dim=0)
                t_in = torch.cat([t_batch, t_batch], dim=0)
                c_in = torch.cat([cond_feat, uncond_feat], dim=0)
                f_in = torch.cat([known_frac, uncond_frac], dim=0)
                v_both = self.forward_with_cond(z_in, t_in, c_in, f_in).float()
                v_cond, v_uncond = v_both.chunk(2, dim=0)
                v = v_uncond + float(cfg_scale) * (v_cond - v_uncond)
            else:
                v = self.forward_with_cond(z, t_batch, cond_feat, known_frac).float()

            # Euler update (z_t = (1-t) z_0 + t eps, dz/dt = eps - z_0 = v -> z_{t+dt} = z_t + dt * v)
            z = z + dt * v

        decoded = vae.decode_voxels(z, normalized=True)
        # Eliminate 1-voxel canonicalize_scene rot90 air-padding artifact on outer XY border
        # before applying hard K_lock (prevents air-wall lock-in during multi-step frontier rollout!)
        decoded[:, 0, :, :] = decoded[:, 1, :, :]
        decoded[:, -1, :, :] = decoded[:, -2, :, :]
        decoded[:, :, 0, :] = decoded[:, :, 1, :]
        decoded[:, :, -1, :] = decoded[:, :, -2, :]
        locked = k_lock_surf.bool() | k_lock_free.bool()
        locked_vals = torch.where(
            k_lock_free.bool(),
            torch.full_like(voxel_vis, self.args.air_class),
            voxel_vis,
        )
        return torch.where(locked, locked_vals, decoded)


class GlobalLatentFlowAdapter(nn.Module):
    """Stage 2 Latent Flow adapter matching GuardedVGGTFill's sample(...) interface."""

    def __init__(self, vae: VoxelVAE3D, flow: GlobalLatentFlow, default_cfg: float = 1.5, default_shift: float = 2.0):
        super().__init__()
        self.vae = vae
        self.flow = flow
        self.args = flow.args
        self.default_cfg = float(default_cfg)
        self.default_shift = float(default_shift)

    @torch.no_grad()
    def sample(
        self,
        voxel_vis: torch.Tensor,
        k_lock_surf: torch.Tensor,
        k_lock_free: torch.Tensor,
        k_soft: torch.Tensor,
        conf_surf: torch.Tensor,
        conf_free: torch.Tensor,
        global_style: Optional[torch.Tensor] = None,
        steps: int = 24,
        temperature: float = 1.0,
        unmask_mode: str = "flow",
        cfg_scale: Optional[float] = None,
    ) -> torch.Tensor:
        cfg = self.default_cfg if cfg_scale is None else float(cfg_scale)
        # Keep stochastic diversity (noise_scale=1.0 even when legacy caller passes temperature=0.0!)
        return self.flow.sample(
            self.vae,
            voxel_vis, k_lock_surf, k_lock_free, k_soft, conf_surf, conf_free,
            steps=max(16, int(steps)),
            cfg_scale=cfg,
            time_shift=self.default_shift,
            noise_scale=1.0,
        )
