from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Stage1ModelConfig:
    geometry_channels: int
    surface_channels: int
    profile_channels: int
    scalar_channels: int
    global_context_channels: int = 0
    global_feature_channels: int = 8
    width: int = 32
    depth: int = 4
    modes_z: int = 8
    modes_y: int = 16
    modes_x: int = 16
    predict_w: bool = True
    output_pressure: bool = False
    detail_min_gate: float = 0.15
    detail_hidden_channels: int = 32
    global_fno_depth: int = 3
    local_base_channels: int = 16
    fusion_hidden_channels: int = 32


# Small feed-forward network used for conditioning vectors.
class MLP(nn.Module):
    # Build the neural-network layers for this module.
    def __init__(self, in_features: int, hidden_features: int, out_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.GELU(),
            nn.Linear(hidden_features, out_features),
        )

    # Run the forward pass for this module.
    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


# Encodes vertical forcing profiles for Stage 1 conditioning.
class ProfileEncoder(nn.Module):
    # Build the neural-network layers for this module.
    def __init__(self, in_channels: int, width: int) -> None:
        super().__init__()
        if in_channels <= 0:
            self.encoder = None
            self.out_features = width
        else:
            self.encoder = nn.Sequential(
                nn.Conv1d(in_channels, width, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv1d(width, width, kernel_size=3, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.out_features = width

    # Run the forward pass for this module.
    def forward(self, x: Tensor | None, batch_size: int, device: torch.device) -> Tensor:
        if self.encoder is None:
            return torch.zeros(batch_size, self.out_features, device=device)
        if x is None:
            raise ValueError("profile input is required by this model")
        return self.encoder(x).squeeze(-1)


# Encodes static 2D surface fields for Stage 1 conditioning.
class SurfaceEncoder2D(nn.Module):
    # Build the neural-network layers for this module.
    def __init__(self, in_channels: int, width: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        if in_channels <= 0:
            self.net = None
            self.out_channels = 0
        else:
            self.net = nn.Sequential(
                nn.Conv2d(in_channels, width, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(width, width, kernel_size=3, padding=1),
                nn.GELU(),
            )
            self.out_channels = width

    # Run the forward pass for this module.
    def forward(self, x: Tensor | None, z_size: int) -> Tensor | None:
        if self.net is None:
            return None
        if x is None:
            raise ValueError("surface_2d input is required by this model")
        encoded = self.net(x)
        return encoded.unsqueeze(2).expand(-1, -1, z_size, -1, -1)


class GlobalContextEncoder3D(nn.Module):
    # Build the neural-network layers for this module.
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if in_channels <= 0:
            self.net = None
        else:
            hidden = max(out_channels, 16)
            self.net = nn.Sequential(
                nn.Conv3d(in_channels, hidden, kernel_size=3, padding=1),
                nn.InstanceNorm3d(hidden, affine=True),
                nn.GELU(),
                nn.Conv3d(hidden, out_channels, kernel_size=3, padding=1),
                nn.InstanceNorm3d(out_channels, affine=True),
                nn.GELU(),
            )

    # Run the forward pass for this module.
    def forward(self, global_context: Tensor | None, global_grid: Tensor | None) -> Tensor | None:
        if self.net is None:
            return None
        if global_context is None or global_grid is None:
            raise ValueError("global_context and global_grid are required by this model")
        features = self.net(global_context)
        return F.grid_sample(features, global_grid, mode="bilinear", padding_mode="border", align_corners=True)


# 3D Fourier convolution layer used inside the Stage 1 FNO blocks.
class SpectralConv3d(nn.Module):
    # Build the neural-network layers for this module.
    def __init__(self, channels: int, modes_z: int, modes_y: int, modes_x: int) -> None:
        super().__init__()
        self.channels = channels
        self.modes_z = modes_z
        self.modes_y = modes_y
        self.modes_x = modes_x
        scale = 1.0 / max(1, channels * channels)
        self.weight = nn.Parameter(
            scale
            * torch.randn(
                channels,
                channels,
                modes_z,
                modes_y,
                modes_x,
                dtype=torch.cfloat,
            )
        )

    # Run the forward pass for this module.
    def forward(self, x: Tensor) -> Tensor:
        batch, channels, depth, height, width = x.shape
        x_ft = torch.fft.rfftn(x, dim=(-3, -2, -1))
        out_ft = torch.zeros(
            batch,
            channels,
            depth,
            height,
            width // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )

        mz = min(self.modes_z, depth)
        my = min(self.modes_y, height)
        mx = min(self.modes_x, width // 2 + 1)
        out_ft[:, :, :mz, :my, :mx] = torch.einsum(
            "bixyz,ioxyz->boxyz",
            x_ft[:, :, :mz, :my, :mx],
            self.weight[:, :, :mz, :my, :mx],
        )
        return torch.fft.irfftn(out_ft, s=(depth, height, width), dim=(-3, -2, -1))


# Model component used by the Fno block3d architecture.
class FNOBlock3d(nn.Module):
    # Build the neural-network layers for this module.
    def __init__(self, width: int, modes_z: int, modes_y: int, modes_x: int, cond_width: int) -> None:
        super().__init__()
        self.spectral = SpectralConv3d(width, modes_z, modes_y, modes_x)
        self.pointwise = nn.Conv3d(width, width, kernel_size=1)
        self.norm = nn.InstanceNorm3d(width, affine=True)
        self.film = nn.Linear(cond_width, 2 * width)

    # Run the forward pass for this module.
    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        scale, shift = self.film(cond).chunk(2, dim=1)
        scale = scale[..., None, None, None]
        shift = shift[..., None, None, None]
        y = self.spectral(x) + self.pointwise(x)
        y = self.norm(y)
        y = y * (1.0 + scale) + shift
        return F.gelu(y)


class SpectralConv3dFourCorner(nn.Module):
    """3D spectral convolution that keeps both positive and negative z/y modes.

    The original lightweight prototype only filled the leading Fourier corner.
    That is a weak fit for directional plume and street-canyon structures, so
    this layer keeps four z/y corners while x uses the non-negative rFFT axis.
    """

    # Build the neural-network layers for this module.
    def __init__(self, channels: int, modes_z: int, modes_y: int, modes_x: int) -> None:
        super().__init__()
        self.channels = channels
        self.modes_z = modes_z
        self.modes_y = modes_y
        self.modes_x = modes_x
        scale = 1.0 / max(1, channels * channels)
        self.weight = nn.Parameter(
            scale
            * torch.randn(
                4,
                channels,
                channels,
                modes_z,
                modes_y,
                modes_x,
                dtype=torch.cfloat,
            )
        )

    @staticmethod
    def _compl_mul(x: Tensor, weight: Tensor) -> Tensor:
        return torch.einsum("bixyz,ioxyz->boxyz", x, weight)

    # Run the forward pass for this module.
    def forward(self, x: Tensor) -> Tensor:
        batch, channels, depth, height, width = x.shape
        x_ft = torch.fft.rfftn(x, dim=(-3, -2, -1))
        out_ft = torch.zeros(
            batch,
            channels,
            depth,
            height,
            width // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )

        mz = min(self.modes_z, depth // 2)
        my = min(self.modes_y, height // 2)
        mx = min(self.modes_x, width // 2 + 1)
        if mz == 0 or my == 0 or mx == 0:
            return torch.zeros_like(x)

        out_ft[:, :, :mz, :my, :mx] = self._compl_mul(
            x_ft[:, :, :mz, :my, :mx],
            self.weight[0, :, :, :mz, :my, :mx],
        )
        out_ft[:, :, -mz:, :my, :mx] = self._compl_mul(
            x_ft[:, :, -mz:, :my, :mx],
            self.weight[1, :, :, :mz, :my, :mx],
        )
        out_ft[:, :, :mz, -my:, :mx] = self._compl_mul(
            x_ft[:, :, :mz, -my:, :mx],
            self.weight[2, :, :, :mz, :my, :mx],
        )
        out_ft[:, :, -mz:, -my:, :mx] = self._compl_mul(
            x_ft[:, :, -mz:, -my:, :mx],
            self.weight[3, :, :, :mz, :my, :mx],
        )
        return torch.fft.irfftn(out_ft, s=(depth, height, width), dim=(-3, -2, -1))


class FNOBlock3dFourCorner(nn.Module):
    # Build the neural-network layers for this module.
    def __init__(self, width: int, modes_z: int, modes_y: int, modes_x: int, cond_width: int | None = None) -> None:
        super().__init__()
        self.spectral = SpectralConv3dFourCorner(width, modes_z, modes_y, modes_x)
        self.pointwise = nn.Conv3d(width, width, kernel_size=1)
        self.norm = nn.InstanceNorm3d(width, affine=True)
        self.film = nn.Linear(cond_width, 2 * width) if cond_width is not None and cond_width > 0 else None

    # Run the forward pass for this module.
    def forward(self, x: Tensor, cond: Tensor | None = None) -> Tensor:
        y = self.spectral(x) + self.pointwise(x)
        y = self.norm(y)
        if self.film is not None:
            if cond is None:
                raise ValueError("Condition tensor is required by this FNO block")
            scale, shift = self.film(cond).chunk(2, dim=1)
            y = y * (1.0 + scale[..., None, None, None]) + shift[..., None, None, None]
        return F.gelu(y)


class ResBlock3d(nn.Module):
    # Build the neural-network layers for this module.
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.GELU(),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_channels, affine=True),
        )
        self.skip = nn.Conv3d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    # Run the forward pass for this module.
    def forward(self, x: Tensor) -> Tensor:
        return F.gelu(self.net(x) + self.skip(x))


class LocalResUNet3D(nn.Module):
    """Light local 3D U-Net branch for geometry-controlled high-frequency flow."""

    # Build the neural-network layers for this module.
    def __init__(self, in_channels: int, base_channels: int) -> None:
        super().__init__()
        base = max(8, int(base_channels))
        mid = base * 2
        deep = base * 3
        self.enc0 = ResBlock3d(in_channels, base)
        self.down1 = nn.Sequential(nn.MaxPool3d(kernel_size=(1, 2, 2)), ResBlock3d(base, mid))
        self.down2 = nn.Sequential(nn.MaxPool3d(kernel_size=(1, 2, 2)), ResBlock3d(mid, deep))
        self.up1 = nn.ConvTranspose3d(deep, mid, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.dec1 = ResBlock3d(mid + mid, mid)
        self.up0 = nn.ConvTranspose3d(mid, base, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.dec0 = ResBlock3d(base + base, base)
        self.out_channels = base

    # Run the forward pass for this module.
    def forward(self, x: Tensor) -> Tensor:
        e0 = self.enc0(x)
        e1 = self.down1(e0)
        e2 = self.down2(e1)
        d1 = self.up1(e2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        d0 = self.up0(d1)
        return self.dec0(torch.cat([d0, e0], dim=1))


# Model component used by the Local FNO stage1 architecture.
class LocalFNOStage1(nn.Module):
    """Patch-based Stage 1 surrogate for PALM high-resolution microclimate fields.

    Inputs are intentionally separated by information structure:
    - geometry_3d: true voxel fields such as fluid/building masks and coordinates.
    - surface_2d: surface descriptors encoded in 2D, then lifted to the target height.
    - profile: vertical forcing profiles encoded by a 1D network.
    - scalar: sample-level descriptors encoded by an MLP.
    """

    # Build the neural-network layers for this module.
    def __init__(self, config: Stage1ModelConfig | dict[str, Any]) -> None:
        super().__init__()
        if isinstance(config, dict):
            config = Stage1ModelConfig(**config)
        self.config = config

        self.surface_encoder = SurfaceEncoder2D(config.surface_channels, config.width)
        local_in_channels = config.geometry_channels + self.surface_encoder.out_channels
        if local_in_channels <= 0:
            raise ValueError("Stage 1 needs at least one geometry or surface channel")

        self.input_projection = nn.Conv3d(local_in_channels, config.width, kernel_size=1)
        self.profile_encoder = ProfileEncoder(config.profile_channels, config.width)
        self.scalar_encoder = (
            MLP(config.scalar_channels, config.width, config.width)
            if config.scalar_channels > 0
            else None
        )
        self.condition_projection = nn.Sequential(
            nn.Linear(2 * config.width, config.width),
            nn.GELU(),
            nn.Linear(config.width, config.width),
        )
        self.blocks = nn.ModuleList(
            [
                FNOBlock3d(
                    config.width,
                    config.modes_z,
                    config.modes_y,
                    config.modes_x,
                    cond_width=config.width,
                )
                for _ in range(config.depth)
            ]
        )

        self.uv_head = nn.Conv3d(config.width, 2, kernel_size=1)
        self.w_head = nn.Conv3d(config.width, 1, kernel_size=1) if config.predict_w else None
        self.theta_prime_head = nn.Conv3d(config.width, 1, kernel_size=1)
        self.pressure_head = nn.Conv3d(config.width, 1, kernel_size=1) if config.output_pressure else None

    # Run the forward pass for this module.
    def forward(
        self,
        *,
        geometry_3d: Tensor,
        surface_2d: Tensor | None = None,
        profile: Tensor | None = None,
        scalar: Tensor | None = None,
        theta_reference: Tensor | None = None,
    ) -> dict[str, Tensor]:
        batch, _, z_size, _, _ = geometry_3d.shape
        local_parts = [geometry_3d]
        surface_features = self.surface_encoder(surface_2d, z_size)
        if surface_features is not None:
            local_parts.append(surface_features)
        x = torch.cat(local_parts, dim=1)
        x = self.input_projection(x)

        profile_features = self.profile_encoder(profile, batch, geometry_3d.device)
        if self.scalar_encoder is None:
            scalar_features = torch.zeros(batch, self.config.width, device=geometry_3d.device)
        else:
            if scalar is None:
                raise ValueError("scalar input is required by this model")
            scalar_features = self.scalar_encoder(scalar)
        cond = self.condition_projection(torch.cat([profile_features, scalar_features], dim=1))

        for block in self.blocks:
            x = block(x, cond)

        uv = self.uv_head(x)
        theta_prime = self.theta_prime_head(x)
        if theta_reference is None:
            theta = theta_prime
        else:
            theta = theta_reference + theta_prime

        out: dict[str, Tensor] = {
            "uv": uv,
            "u": uv[:, 0:1],
            "v": uv[:, 1:2],
            "theta_prime": theta_prime,
            "theta": theta,
        }
        if self.w_head is not None:
            out["w"] = self.w_head(x)
        if self.pressure_head is not None:
            out["p"] = self.pressure_head(x)
        return out


class GlobalLocalFNOStage1(nn.Module):
    """Stage 1 direct predictor with full-domain geometry context.

    The local stream keeps the high-resolution 256x256 patch. The global stream
    encodes a low-resolution full-domain tensor and samples the relevant global
    features back onto the local patch using a precomputed grid. The fused
    tensor is then processed by the same FNO-style backbone as the local model.
    """

    # Build the neural-network layers for this module.
    def __init__(self, config: Stage1ModelConfig | dict[str, Any]) -> None:
        super().__init__()
        if isinstance(config, dict):
            config = Stage1ModelConfig(**config)
        if config.global_context_channels <= 0:
            raise ValueError("GlobalLocalFNOStage1 requires global_context_channels > 0")
        self.config = config

        self.surface_encoder = SurfaceEncoder2D(config.surface_channels, config.width)
        self.global_encoder = GlobalContextEncoder3D(config.global_context_channels, config.global_feature_channels)
        local_in_channels = config.geometry_channels + self.surface_encoder.out_channels
        if local_in_channels <= 0:
            raise ValueError("Stage 1 needs at least one geometry or surface channel")

        self.local_projection = nn.Conv3d(local_in_channels, config.width, kernel_size=1)
        self.fusion_projection = nn.Sequential(
            nn.Conv3d(config.width + config.global_feature_channels, config.width, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(config.width, config.width, kernel_size=1),
        )
        self.profile_encoder = ProfileEncoder(config.profile_channels, config.width)
        self.scalar_encoder = (
            MLP(config.scalar_channels, config.width, config.width)
            if config.scalar_channels > 0
            else None
        )
        self.condition_projection = nn.Sequential(
            nn.Linear(2 * config.width, config.width),
            nn.GELU(),
            nn.Linear(config.width, config.width),
        )
        self.blocks = nn.ModuleList(
            [
                FNOBlock3d(
                    config.width,
                    config.modes_z,
                    config.modes_y,
                    config.modes_x,
                    cond_width=config.width,
                )
                for _ in range(config.depth)
            ]
        )

        self.uv_head = nn.Conv3d(config.width, 2, kernel_size=1)
        self.w_head = nn.Conv3d(config.width, 1, kernel_size=1) if config.predict_w else None
        self.theta_prime_head = nn.Conv3d(config.width, 1, kernel_size=1)
        self.pressure_head = nn.Conv3d(config.width, 1, kernel_size=1) if config.output_pressure else None

    # Run the forward pass for this module.
    def forward(
        self,
        *,
        geometry_3d: Tensor,
        surface_2d: Tensor | None = None,
        profile: Tensor | None = None,
        scalar: Tensor | None = None,
        theta_reference: Tensor | None = None,
        global_context: Tensor | None = None,
        global_grid: Tensor | None = None,
    ) -> dict[str, Tensor]:
        batch, _, z_size, _, _ = geometry_3d.shape
        local_parts = [geometry_3d]
        surface_features = self.surface_encoder(surface_2d, z_size)
        if surface_features is not None:
            local_parts.append(surface_features)
        local_features = self.local_projection(torch.cat(local_parts, dim=1))

        aligned_global = self.global_encoder(global_context, global_grid)
        if aligned_global is None:
            raise RuntimeError("Global encoder returned no features")
        x = self.fusion_projection(torch.cat([local_features, aligned_global], dim=1))

        profile_features = self.profile_encoder(profile, batch, geometry_3d.device)
        if self.scalar_encoder is None:
            scalar_features = torch.zeros(batch, self.config.width, device=geometry_3d.device)
        else:
            if scalar is None:
                raise ValueError("scalar input is required by this model")
            scalar_features = self.scalar_encoder(scalar)
        cond = self.condition_projection(torch.cat([profile_features, scalar_features], dim=1))

        for block in self.blocks:
            x = block(x, cond)

        uv = self.uv_head(x)
        theta_prime = self.theta_prime_head(x)
        theta = theta_prime if theta_reference is None else theta_reference + theta_prime
        out: dict[str, Tensor] = {
            "uv": uv,
            "u": uv[:, 0:1],
            "v": uv[:, 1:2],
            "theta_prime": theta_prime,
            "theta": theta,
        }
        if self.w_head is not None:
            out["w"] = self.w_head(x)
        if self.pressure_head is not None:
            out["p"] = self.pressure_head(x)
        return out


class DetailHead3D(nn.Module):
    """Predict a low-frequency field plus a gated detail residual."""

    # Build the neural-network layers for this module.
    def __init__(self, in_channels: int, out_channels: int, hidden_channels: int, min_gate: float) -> None:
        super().__init__()
        hidden_channels = max(8, int(hidden_channels))
        self.min_gate = float(min_gate)
        self.low = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        self.detail = nn.Sequential(
            nn.Conv3d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(hidden_channels, out_channels, kernel_size=3, padding=1),
        )
        self.gate = nn.Sequential(
            nn.Conv3d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(hidden_channels, out_channels, kernel_size=1),
        )

    # Run the forward pass for this module.
    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        low = self.low(x)
        detail_raw = self.detail(x)
        gate_raw = self.gate(x)
        gate = self.min_gate + (1.0 - self.min_gate) * torch.sigmoid(gate_raw)
        detail = gate * detail_raw
        full = low + detail
        return full, low, detail, detail_raw, gate


class GlobalLocalDetailFNOStage1(GlobalLocalFNOStage1):
    """Global-local Stage 1 predictor with explicit low/detail decomposition.

    The backbone is the same as GlobalLocalFNOStage1. The output heads split each
    target family into a smooth low-frequency estimate and a gated detail
    residual. This lets the loss supervise broad flow structure and local texture
    separately while keeping the public output keys unchanged.
    """

    # Build the neural-network layers for this module.
    def __init__(self, config: Stage1ModelConfig | dict[str, Any]) -> None:
        super().__init__(config)
        cfg = self.config
        self.uv_detail_head = DetailHead3D(
            cfg.width,
            2,
            cfg.detail_hidden_channels,
            cfg.detail_min_gate,
        )
        self.theta_prime_detail_head = DetailHead3D(
            cfg.width,
            1,
            cfg.detail_hidden_channels,
            cfg.detail_min_gate,
        )
        self.w_detail_head = (
            DetailHead3D(cfg.width, 1, cfg.detail_hidden_channels, cfg.detail_min_gate)
            if cfg.predict_w
            else None
        )

    def _backbone_features(
        self,
        *,
        geometry_3d: Tensor,
        surface_2d: Tensor | None,
        profile: Tensor | None,
        scalar: Tensor | None,
        global_context: Tensor | None,
        global_grid: Tensor | None,
    ) -> Tensor:
        batch, _, z_size, _, _ = geometry_3d.shape
        local_parts = [geometry_3d]
        surface_features = self.surface_encoder(surface_2d, z_size)
        if surface_features is not None:
            local_parts.append(surface_features)
        local_features = self.local_projection(torch.cat(local_parts, dim=1))

        aligned_global = self.global_encoder(global_context, global_grid)
        if aligned_global is None:
            raise RuntimeError("Global encoder returned no features")
        x = self.fusion_projection(torch.cat([local_features, aligned_global], dim=1))

        profile_features = self.profile_encoder(profile, batch, geometry_3d.device)
        if self.scalar_encoder is None:
            scalar_features = torch.zeros(batch, self.config.width, device=geometry_3d.device)
        else:
            if scalar is None:
                raise ValueError("scalar input is required by this model")
            scalar_features = self.scalar_encoder(scalar)
        cond = self.condition_projection(torch.cat([profile_features, scalar_features], dim=1))

        for block in self.blocks:
            x = block(x, cond)
        return x

    # Run the forward pass for this module.
    def forward(
        self,
        *,
        geometry_3d: Tensor,
        surface_2d: Tensor | None = None,
        profile: Tensor | None = None,
        scalar: Tensor | None = None,
        theta_reference: Tensor | None = None,
        global_context: Tensor | None = None,
        global_grid: Tensor | None = None,
    ) -> dict[str, Tensor]:
        x = self._backbone_features(
            geometry_3d=geometry_3d,
            surface_2d=surface_2d,
            profile=profile,
            scalar=scalar,
            global_context=global_context,
            global_grid=global_grid,
        )

        uv, uv_low, uv_detail, uv_detail_raw, uv_gate = self.uv_detail_head(x)
        theta_prime, theta_low, theta_detail, theta_detail_raw, theta_gate = self.theta_prime_detail_head(x)
        theta = theta_prime if theta_reference is None else theta_reference + theta_prime
        out: dict[str, Tensor] = {
            "uv": uv,
            "u": uv[:, 0:1],
            "v": uv[:, 1:2],
            "theta_prime": theta_prime,
            "theta": theta,
            "uv_low": uv_low,
            "uv_detail": uv_detail,
            "uv_detail_raw": uv_detail_raw,
            "uv_gate": uv_gate,
            "theta_prime_low": theta_low,
            "theta_prime_detail": theta_detail,
            "theta_prime_detail_raw": theta_detail_raw,
            "theta_prime_gate": theta_gate,
        }
        if self.w_detail_head is not None:
            w, w_low, w_detail, w_detail_raw, w_gate = self.w_detail_head(x)
            out.update(
                {
                    "w": w,
                    "w_low": w_low,
                    "w_detail": w_detail,
                    "w_detail_raw": w_detail_raw,
                    "w_gate": w_gate,
                }
            )
        if self.pressure_head is not None:
            out["p"] = self.pressure_head(x)
        return out


class HybridGlobalLocalUNetFNOStage1(nn.Module):
    """Hybrid Stage 1 model: global Fourier context plus local ResUNet detail.

    The global stream processes the low-resolution full-domain tensor with
    corrected Fourier blocks and samples the aligned context for the current
    256x256 tile. The local stream is a light 3D ResUNet over the high-resolution
    patch, which is better suited for geometry-driven street-scale texture than
    a pure spectral backbone. Output heads keep the low/detail decomposition used
    by the existing loss.
    """

    # Build the neural-network layers for this module.
    def __init__(self, config: Stage1ModelConfig | dict[str, Any]) -> None:
        super().__init__()
        if isinstance(config, dict):
            config = Stage1ModelConfig(**config)
        if config.global_context_channels <= 0:
            raise ValueError("HybridGlobalLocalUNetFNOStage1 requires global_context_channels > 0")
        self.config = config

        self.surface_encoder = SurfaceEncoder2D(config.surface_channels, config.local_base_channels)
        local_in_channels = config.geometry_channels + self.surface_encoder.out_channels
        if local_in_channels <= 0:
            raise ValueError("Stage 1 needs at least one geometry or surface channel")
        self.local_encoder = LocalResUNet3D(local_in_channels, config.local_base_channels)

        self.global_projection = nn.Conv3d(config.global_context_channels, config.width, kernel_size=1)
        self.global_blocks = nn.ModuleList(
            [
                FNOBlock3dFourCorner(
                    config.width,
                    config.modes_z,
                    config.modes_y,
                    config.modes_x,
                )
                for _ in range(config.global_fno_depth)
            ]
        )
        self.global_feature_projection = nn.Sequential(
            nn.Conv3d(config.width, config.width, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(config.width, config.global_feature_channels, kernel_size=1),
        )

        self.profile_encoder = ProfileEncoder(config.profile_channels, config.width)
        self.scalar_encoder = (
            MLP(config.scalar_channels, config.width, config.width)
            if config.scalar_channels > 0
            else None
        )
        self.condition_projection = nn.Sequential(
            nn.Linear(2 * config.width, config.fusion_hidden_channels),
            nn.GELU(),
            nn.Linear(config.fusion_hidden_channels, config.fusion_hidden_channels),
        )
        fusion_in = self.local_encoder.out_channels + config.global_feature_channels
        hidden = max(8, int(config.fusion_hidden_channels))
        self.fusion = nn.Sequential(
            nn.Conv3d(fusion_in, hidden, kernel_size=1),
            nn.GELU(),
            ResBlock3d(hidden, hidden),
        )
        self.film = nn.Linear(hidden, 2 * hidden)

        self.uv_detail_head = DetailHead3D(hidden, 2, config.detail_hidden_channels, config.detail_min_gate)
        self.theta_prime_detail_head = DetailHead3D(hidden, 1, config.detail_hidden_channels, config.detail_min_gate)
        self.w_detail_head = (
            DetailHead3D(hidden, 1, config.detail_hidden_channels, config.detail_min_gate)
            if config.predict_w
            else None
        )
        self.pressure_head = nn.Conv3d(hidden, 1, kernel_size=1) if config.output_pressure else None

    def _conditioning(self, profile: Tensor | None, scalar: Tensor | None, batch_size: int, device: torch.device) -> Tensor:
        profile_features = self.profile_encoder(profile, batch_size, device)
        if self.scalar_encoder is None:
            scalar_features = torch.zeros(batch_size, self.config.width, device=device)
        else:
            if scalar is None:
                raise ValueError("scalar input is required by this model")
            scalar_features = self.scalar_encoder(scalar)
        return self.condition_projection(torch.cat([profile_features, scalar_features], dim=1))

    def _global_features(self, global_context: Tensor | None, global_grid: Tensor | None) -> Tensor:
        if global_context is None or global_grid is None:
            raise ValueError("global_context and global_grid are required by this model")
        xg = self.global_projection(global_context)
        for block in self.global_blocks:
            xg = block(xg)
        xg = self.global_feature_projection(xg)
        return F.grid_sample(xg, global_grid, mode="bilinear", padding_mode="border", align_corners=True)

    # Run the forward pass for this module.
    def forward(
        self,
        *,
        geometry_3d: Tensor,
        surface_2d: Tensor | None = None,
        profile: Tensor | None = None,
        scalar: Tensor | None = None,
        theta_reference: Tensor | None = None,
        global_context: Tensor | None = None,
        global_grid: Tensor | None = None,
    ) -> dict[str, Tensor]:
        batch, _, z_size, _, _ = geometry_3d.shape
        local_parts = [geometry_3d]
        surface_features = self.surface_encoder(surface_2d, z_size)
        if surface_features is not None:
            local_parts.append(surface_features)
        local_features = self.local_encoder(torch.cat(local_parts, dim=1))
        aligned_global = self._global_features(global_context, global_grid)

        x = self.fusion(torch.cat([local_features, aligned_global], dim=1))
        cond = self._conditioning(profile, scalar, batch, geometry_3d.device)
        scale, shift = self.film(cond).chunk(2, dim=1)
        x = x * (1.0 + scale[..., None, None, None]) + shift[..., None, None, None]

        uv, uv_low, uv_detail, uv_detail_raw, uv_gate = self.uv_detail_head(x)
        theta_prime, theta_low, theta_detail, theta_detail_raw, theta_gate = self.theta_prime_detail_head(x)
        theta = theta_prime if theta_reference is None else theta_reference + theta_prime
        out: dict[str, Tensor] = {
            "uv": uv,
            "u": uv[:, 0:1],
            "v": uv[:, 1:2],
            "theta_prime": theta_prime,
            "theta": theta,
            "uv_low": uv_low,
            "uv_detail": uv_detail,
            "uv_detail_raw": uv_detail_raw,
            "uv_gate": uv_gate,
            "theta_prime_low": theta_low,
            "theta_prime_detail": theta_detail,
            "theta_prime_detail_raw": theta_detail_raw,
            "theta_prime_gate": theta_gate,
        }
        if self.w_detail_head is not None:
            w, w_low, w_detail, w_detail_raw, w_gate = self.w_detail_head(x)
            out.update(
                {
                    "w": w,
                    "w_low": w_low,
                    "w_detail": w_detail,
                    "w_detail_raw": w_detail_raw,
                    "w_gate": w_gate,
                }
            )
        if self.pressure_head is not None:
            out["p"] = self.pressure_head(x)
        return out
