#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from two_stage_surrogate.models import HybridGlobalLocalUNetFNOStage1  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Instantiate Stage 1 model and print shape summary.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "stage1_v12_fullprev_global_hybrid_delta_camden.yaml")
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--width", type=int, default=32)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_config = dict(config["model"])
    variant = model_config.pop("variant")
    if variant != "hybrid_global_local_unet_fno":
        raise ValueError(f"Expected the V12 hybrid variant, got {variant}")
    model = HybridGlobalLocalUNetFNOStage1(model_config)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    batch = 1
    z_size = int(config["data"]["target_grid"]["z"])
    inputs = {
        "geometry_3d": torch.randn(batch, model_config["geometry_channels"], z_size, args.height, args.width),
        "surface_2d": torch.randn(batch, model_config["surface_channels"], args.height, args.width),
        "profile": torch.randn(batch, model_config["profile_channels"], 60),
        "scalar": torch.randn(batch, model_config["scalar_channels"]),
        "theta_reference": torch.randn(batch, 1, z_size, 1, 1),
    }
    inputs["global_context"] = torch.randn(batch, model_config["global_context_channels"], z_size, args.height, args.width)
    inputs["global_grid"] = torch.zeros(batch, z_size, args.height, args.width, 3)
    with torch.no_grad():
        outputs = model(**inputs)

    summary = {
        "parameters": params,
        "model_config": model_config,
        "input_shapes": {name: list(value.shape) for name, value in inputs.items()},
        "output_shapes": {name: list(value.shape) for name, value in outputs.items()},
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
