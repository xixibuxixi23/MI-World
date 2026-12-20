"""Frozen Wan2.1-VAE codec and streaming causal decoder for M3."""
from __future__ import annotations

import torch
from torch import nn

from .backbone.wan_vae_impl import WanVAE_


WAN_LATENT_MEAN = (
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
)
WAN_LATENT_STD = (
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
)


class WanRendererCodec(nn.Module):
    """Frozen Wan2.1 causal 3D VAE with exact 360x640 external I/O."""

    def __init__(self, weights_path, *, input_height=360, input_width=640, z_dim=16):
        super().__init__()
        if input_height % 8 or input_width % 8:
            raise ValueError("Wan-VAE input height and width must be divisible by 8")
        self.input_height = int(input_height)
        self.input_width = int(input_width)
        self.latent_dim = int(z_dim)
        self.temporal_downsampling = 4
        self.spatial_downsampling = 8
        self.content_height = self.input_height // self.spatial_downsampling
        self.content_width = self.input_width // self.spatial_downsampling
        self.model_height = self.content_height
        self.model_width = self.content_width
        self.weights_path = str(weights_path)
        self.vae = WanVAE_(
            dim=96,
            z_dim=self.latent_dim,
            dim_mult=[1, 2, 4, 4],
            num_res_blocks=2,
            attn_scales=[],
            temperal_downsample=[False, True, True],
            dropout=0.0,
        )
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.vae.load_state_dict(state, strict=True)
        self.vae.eval().requires_grad_(False)
        mean = torch.tensor(WAN_LATENT_MEAN, dtype=torch.float32)
        inv_std = 1.0 / torch.tensor(WAN_LATENT_STD, dtype=torch.float32)
        self.register_buffer("wan_mean", mean, persistent=False)
        self.register_buffer("wan_inv_std", inv_std, persistent=False)

    def train(self, mode=True):
        return super().train(False)

    def get_config(self):
        return {
            "type": "wan2.1-vae",
            "weights_path": self.weights_path,
            "latent_normalization": {"mode": "wan-per-channel"},
            "temporal_downsampling": self.temporal_downsampling,
            "spatial_downsampling": self.spatial_downsampling,
            "pixel_size": [self.input_height, self.input_width],
            "content_size": [self.content_height, self.content_width],
            "model_size": [self.model_height, self.model_width],
        }

    def pixel_frames_to_latent_frames(self, frames):
        frames = int(frames)
        if frames < 1 or (frames - 1) % self.temporal_downsampling:
            raise ValueError("Wan-VAE frame count must satisfy (T-1) % 4 == 0")
        return 1 + (frames - 1) // self.temporal_downsampling

    def latent_frames_to_pixel_frames(self, frames):
        frames = int(frames)
        if frames < 1:
            raise ValueError("latent frame count must be positive")
        return 1 + (frames - 1) * self.temporal_downsampling

    def mask_model_latent(self, latent):
        if latent.shape[-2:] != (self.model_height, self.model_width):
            raise ValueError("latent shape does not match Wan M3 model size")
        return latent

    def align_pixel_frames(self, value):
        latent_frames = self.pixel_frames_to_latent_frames(value.shape[1])
        indices = torch.arange(
            0, latent_frames * self.temporal_downsampling,
            self.temporal_downsampling, device=value.device,
        )
        indices[0] = 0
        return value.index_select(1, indices)

    def _validate_latent(self, latent):
        expected = (self.latent_dim, self.model_height, self.model_width)
        if latent.ndim != 5 or latent.shape[2:] != expected:
            raise ValueError("latent shape does not match Wan M3 configuration")
        return latent

    @torch.no_grad()
    def encode(self, rgb, chunk_size=1):
        del chunk_size
        if rgb.ndim != 5 or rgb.shape[2:] != (
            3, self.input_height, self.input_width
        ):
            raise ValueError("RGB shape does not match the Wan-VAE configuration")
        expected_t = self.pixel_frames_to_latent_frames(rgb.shape[1])
        x = (rgb * 2 - 1).permute(0, 2, 1, 3, 4).contiguous()
        dtype = next(self.vae.parameters()).dtype
        zs = [
            self.vae.encode(sample.to(dtype), [self.wan_mean, self.wan_inv_std])
            for sample in x.split(1)
        ]
        z = torch.cat(zs).permute(0, 2, 1, 3, 4).to(rgb.dtype)
        if z.shape[1:] != (
            expected_t, self.latent_dim, self.content_height, self.content_width
        ):
            raise RuntimeError(f"unexpected Wan latent shape {tuple(z.shape)}")
        return z

    def _decode(self, latent, *, retain_grad):
        z = self._validate_latent(latent).permute(0, 2, 1, 3, 4).contiguous()
        dtype = next(self.vae.parameters()).dtype
        context = torch.enable_grad() if retain_grad else torch.no_grad()
        with context:
            xs = [
                self.vae.decode(sample.to(dtype), [self.wan_mean, self.wan_inv_std]).clamp(-1, 1)
                for sample in z.split(1)
            ]
            x = torch.cat(xs).permute(0, 2, 1, 3, 4).to(latent.dtype)
        expected_t = self.latent_frames_to_pixel_frames(latent.shape[1])
        if x.shape[1:] != (expected_t, 3, self.input_height, self.input_width):
            raise RuntimeError(f"unexpected Wan decoded shape {tuple(x.shape)}")
        return ((x + 1) / 2).clamp(0, 1)

    @torch.no_grad()
    def decode(self, latent, chunk_size=1):
        del chunk_size
        return self._decode(latent, retain_grad=False)

    def decode_for_loss(self, latent, chunk_size=1):
        del chunk_size
        return self._decode(latent, retain_grad=True)


class StreamingWanVAEDecoder:
    """Bit-exact incremental causal streaming Wan2.1 VAE decoder (0.0 diff vs full decode)."""

    def __init__(self, codec: WanRendererCodec, batch_size: int):
        self.codec = codec
        self.vae = codec.vae
        self.batch_size = int(batch_size)
        self.vae.clear_cache()
        self.conv_num = int(self.vae._conv_num)
        self.feat_maps: list[list] = [[None] * self.conv_num for _ in range(self.batch_size)]
        self.latents_decoded = 0

    @torch.no_grad()
    def decode_step(self, latent_chunk: torch.Tensor) -> torch.Tensor:
        if latent_chunk.shape[0] != self.batch_size:
            raise ValueError(f"Expected batch_size={self.batch_size}, got {latent_chunk.shape[0]}")
        z = self.codec._validate_latent(latent_chunk).permute(0, 2, 1, 3, 4).contiguous()
        dtype = next(self.vae.parameters()).dtype
        mean = self.codec.wan_mean.to(device=z.device, dtype=dtype).view(1, self.vae.z_dim, 1, 1, 1)
        inv_std = self.codec.wan_inv_std.to(device=z.device, dtype=dtype).view(1, self.vae.z_dim, 1, 1, 1)
        outs = []
        for ii in range(self.batch_size):
            sample = z[ii : ii + 1].to(dtype) / inv_std + mean
            x = self.vae.conv2(sample)
            chunks = []
            fmap = self.feat_maps[ii]
            for t_i in range(x.shape[2]):
                fidx = [0]
                chunks.append(self.vae.decoder(x[:, :, t_i : t_i + 1, :, :], feat_cache=fmap, feat_idx=fidx))
            outs.append(torch.cat(chunks, dim=2).clamp(-1, 1))
        self.latents_decoded += int(latent_chunk.shape[1])
        pix = torch.cat(outs, dim=0).permute(0, 2, 1, 3, 4).to(latent_chunk.dtype)
        return ((pix + 1.0) / 2.0).clamp(0, 1)

    def clear(self) -> None:
        self.feat_maps = [[None] * self.conv_num for _ in range(self.batch_size)]
        self.vae.clear_cache()
        self.latents_decoded = 0
