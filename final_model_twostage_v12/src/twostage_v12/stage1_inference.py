from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from two_stage_surrogate.data.stage1_cache import _make_global_grid, denormalize_target, load_cache_manifest
from two_stage_surrogate.data.stage1_direct_reader import Stage1Arrays, read_stage1_sample
from two_stage_surrogate.models import HybridGlobalLocalUNetFNOStage1, Stage1ModelConfig


# Load the V12 model and the training statistics used by its checkpoint.
def load_stage1_checkpoint(
    checkpoint_path: Path, device: torch.device,
) -> tuple[HybridGlobalLocalUNetFNOStage1, dict[str, torch.Tensor], dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = dict(checkpoint["model_config"])
    if (
        checkpoint.get("model_variant") != "hybrid_global_local_unet_fno"
        or config.get("geometry_channels") != 12
        or config.get("global_context_channels") != 14
        or checkpoint.get("target_mode") != "delta"
    ):
        raise ValueError("Expected a V12 hybrid delta checkpoint with 12 local and 14 global channels.")
    model = HybridGlobalLocalUNetFNOStage1(Stage1ModelConfig(**config)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    manifest = checkpoint.get("cache_manifest")
    if manifest is None:
        manifest = load_cache_manifest(checkpoint["cache_root"])
    if not manifest.get("use_previous_fields") or not manifest.get("previous_global_met_context"):
        raise ValueError("V12 requires a cache with previous local and full-domain meteorology.")
    normalization = manifest["normalization"]
    stats = {
        f"{field}_{kind}": torch.tensor(normalization[f"{field}_{kind}"], device=device)
        for field in ("target_uv", "target_w", "target_theta_prime")
        for kind in ("mean", "std")
    }
    return model, stats, normalization


# Read current forcing and previous meteorology with the V12 cache interface.
def read_stage1_pair(
    record: dict[str, Any], job_files: dict[str, Any], **reader_kwargs: Any,
) -> tuple[Stage1Arrays, Stage1Arrays]:
    if int(record["output_time_index"]) <= 0:
        raise ValueError("V12 requires a previous timestep; time index zero has no prediction input.")
    current = read_stage1_sample(record, job_files, **reader_kwargs)
    previous_record = dict(record)
    previous_record["output_time_index"] = int(record["output_time_index"]) - 1
    previous_record["sample_key"] = f"{record['sample_key']}::prev_t{previous_record['output_time_index']:04d}"
    previous = read_stage1_sample(
        previous_record, job_files, include_global_met_context=True, **reader_kwargs,
    )
    return current, previous


# Reconstruct absolute u, v, theta and w before handing predictions to Stage 2.
def predict_stage1_met(
    *, model: torch.nn.Module, target_stats: dict[str, torch.Tensor],
    stage1_norm: dict[str, Any], sample: Stage1Arrays, previous_sample: Stage1Arrays,
    device: torch.device, w_strategy: str = "predicted",
) -> np.ndarray:
    geometry = np.concatenate([
        sample.geometry_3d, previous_sample.target_uv, previous_sample.target_w,
        previous_sample.target_theta_prime,
    ], axis=0)
    if geometry.shape[0] != 12 or previous_sample.global_context.shape[0] != 14:
        raise ValueError("V12 inference requires 12 local and 14 global input channels.")
    fields = {
        "geometry_3d": geometry, "global_context": previous_sample.global_context,
        "surface_2d": sample.surface_2d, "profile": sample.profile, "scalar": sample.scalar,
    }
    inputs = {}
    for field, value in fields.items():
        mean = np.asarray(stage1_norm[f"{field}_mean"], dtype=np.float32)
        std = np.maximum(np.asarray(stage1_norm[f"{field}_std"], dtype=np.float32), 1.0e-6)
        normalized = ((value.astype(np.float32) - mean) / std).astype(np.float32)
        inputs[field] = torch.from_numpy(normalized[None]).to(device)
    depth, height, width = geometry.shape[-3:]
    inputs["global_grid"] = _make_global_grid(
        json.dumps(sample.metadata), dz=depth, dy=height, dx=width,
    ).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(**inputs, theta_reference=None)
        uv = denormalize_target("target_uv", pred["uv"], target_stats)[0].cpu().numpy()
        theta_prime = denormalize_target("target_theta_prime", pred["theta_prime"], target_stats)[0].cpu().numpy()
        w = denormalize_target("target_w", pred["w"], target_stats)[0].cpu().numpy()
    uv = previous_sample.target_uv + uv
    theta = sample.theta_reference + previous_sample.target_theta_prime + theta_prime
    w = previous_sample.target_w + w
    if w_strategy == "zero":
        w = np.zeros_like(w)
    elif w_strategy == "truth":
        w = sample.target_w
    elif w_strategy == "forcing_profile":
        profile_w = sample.profile[2]
        interp = np.interp(np.linspace(0, len(profile_w) - 1, depth), np.arange(len(profile_w)), profile_w)
        w = np.broadcast_to(interp[None, :, None, None], w.shape)
    elif w_strategy != "predicted":
        raise ValueError(f"Unknown w strategy: {w_strategy}")
    return np.concatenate([uv, theta, w], axis=0).astype(np.float32)
