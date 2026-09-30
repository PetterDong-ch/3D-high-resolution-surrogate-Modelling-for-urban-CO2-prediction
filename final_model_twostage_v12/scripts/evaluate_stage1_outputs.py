#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, SequentialSampler, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from two_stage_surrogate.data.stage1_cache import Stage1CacheDataset, denormalize_target  # noqa: E402
from two_stage_surrogate.models import (  # noqa: E402
    GlobalLocalDetailFNOStage1,
    GlobalLocalFNOStage1,
    HybridGlobalLocalUNetFNOStage1,
    LocalFNOStage1,
    Stage1ModelConfig,
)
from two_stage_surrogate.training import Stage1Loss, Stage1LossConfig  # noqa: E402


GLOBAL_CONTEXT_MODELS = (GlobalLocalFNOStage1, HybridGlobalLocalUNetFNOStage1)


class MetricAccumulator:
    def __init__(self) -> None:
        self.count = 0.0
        self.abs_sum = 0.0
        self.sq_sum = 0.0
        self.pred_sum = 0.0
        self.target_sum = 0.0
        self.pred_sq_sum = 0.0
        self.target_sq_sum = 0.0
        self.cross_sum = 0.0

    def update(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> None:
        mask = mask.to(dtype=torch.bool)
        while mask.ndim < pred.ndim:
            mask = mask.unsqueeze(1)
        mask = mask.expand_as(pred)
        pred_v = pred.detach()[mask].double().cpu()
        target_v = target.detach()[mask].double().cpu()
        if pred_v.numel() == 0:
            return
        diff = pred_v - target_v
        self.count += float(pred_v.numel())
        self.abs_sum += float(diff.abs().sum())
        self.sq_sum += float((diff * diff).sum())
        self.pred_sum += float(pred_v.sum())
        self.target_sum += float(target_v.sum())
        self.pred_sq_sum += float((pred_v * pred_v).sum())
        self.target_sq_sum += float((target_v * target_v).sum())
        self.cross_sum += float((pred_v * target_v).sum())

    def finalize(self) -> dict[str, float]:
        if self.count <= 0:
            return {"valid_count": 0, "R": float("nan"), "MAE": float("nan"), "RMSE": float("nan")}
        mae = self.abs_sum / self.count
        rmse = (self.sq_sum / self.count) ** 0.5
        cov = self.cross_sum - self.pred_sum * self.target_sum / self.count
        pred_var = self.pred_sq_sum - self.pred_sum * self.pred_sum / self.count
        target_var = self.target_sq_sum - self.target_sum * self.target_sum / self.count
        corr = float("nan") if pred_var <= 1e-12 or target_var <= 1e-12 else cov / ((pred_var * target_var) ** 0.5)
        return {"valid_count": int(self.count), "R": corr, "MAE": mae, "RMSE": rmse}


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in batch.items():
        out[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return out


def _build_model(checkpoint: dict[str, Any], example: dict[str, Any], device: torch.device) -> torch.nn.Module:
    model_cfg = dict(checkpoint["model_config"])
    model_cfg["geometry_channels"] = int(example["geometry_3d"].shape[0])
    model_cfg["surface_channels"] = int(example["surface_2d"].shape[0])
    model_cfg["profile_channels"] = int(example["profile"].shape[0])
    model_cfg["scalar_channels"] = int(example["scalar"].shape[0])
    if "global_context" in example:
        model_cfg["global_context_channels"] = int(example["global_context"].shape[0])
    variant = checkpoint.get("model_variant", "local_fno")
    config = Stage1ModelConfig(**model_cfg)
    if variant == "global_local_detail_fno":
        model = GlobalLocalDetailFNOStage1(config)
    elif variant == "hybrid_global_local_unet_fno":
        model = HybridGlobalLocalUNetFNOStage1(config)
    elif variant == "global_local_fno":
        model = GlobalLocalFNOStage1(config)
    elif variant == "local_fno":
        model = LocalFNOStage1(config)
    else:
        raise ValueError(f"Unknown model variant in checkpoint: {variant}")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def _predict_physical(
    model: torch.nn.Module,
    batch: dict[str, Any],
    target_stats: dict[str, torch.Tensor],
    target_mode: str = "direct",
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    kwargs = {
        "geometry_3d": batch["geometry_3d"],
        "surface_2d": batch["surface_2d"],
        "profile": batch["profile"],
        "scalar": batch["scalar"],
        "theta_reference": None,
    }
    if isinstance(model, GLOBAL_CONTEXT_MODELS):
        kwargs["global_context"] = batch["global_context"]
        kwargs["global_grid"] = batch["global_grid"]
    pred = model(**kwargs)

    uv_pred_target = denormalize_target("target_uv", pred["uv"], target_stats)
    uv_true_target = denormalize_target("target_uv", batch["target_uv"], target_stats)
    theta_prime_pred_target = denormalize_target("target_theta_prime", pred["theta_prime"], target_stats)
    theta_prime_true_target = denormalize_target("target_theta_prime", batch["target_theta_prime"], target_stats)
    if target_mode == "delta" and "prev_uv" in batch:
        uv_pred = batch["prev_uv"] + uv_pred_target
        uv_true = batch.get("target_uv_absolute", batch["prev_uv"] + uv_true_target)
        theta_prime_pred = batch["prev_theta_prime"] + theta_prime_pred_target
        theta_prime_true = batch.get("target_theta_prime_absolute", batch["prev_theta_prime"] + theta_prime_true_target)
    else:
        uv_pred = uv_pred_target
        uv_true = uv_true_target
        theta_prime_pred = theta_prime_pred_target
        theta_prime_true = theta_prime_true_target
    theta_pred = batch["theta_reference"] + theta_prime_pred

    out = {
        "u": (uv_pred[:, 0:1], uv_true[:, 0:1]),
        "v": (uv_pred[:, 1:2], uv_true[:, 1:2]),
        "theta_prime": (theta_prime_pred, theta_prime_true),
        "theta": (theta_pred, batch["target_theta"]),
    }
    if "w" in pred:
        w_pred_target = denormalize_target("target_w", pred["w"], target_stats)
        w_true_target = denormalize_target("target_w", batch["target_w"], target_stats)
        if target_mode == "delta" and "prev_w" in batch:
            out["w"] = (batch["prev_w"] + w_pred_target, batch.get("target_w_absolute", batch["prev_w"] + w_true_target))
        else:
            out["w"] = (w_pred_target, w_true_target)
    return out


def _field_metrics(pred: torch.Tensor, truth: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    acc = MetricAccumulator()
    acc.update(pred, truth, mask)
    return acc.finalize()


def _palette(name: str) -> np.ndarray:
    if name == "magma":
        anchors = np.asarray(
            [
                [0, 0, 4],
                [55, 15, 112],
                [136, 34, 106],
                [221, 73, 104],
                [253, 159, 108],
                [252, 253, 191],
            ],
            dtype=np.float32,
        )
    else:
        anchors = np.asarray(
            [
                [68, 1, 84],
                [59, 82, 139],
                [33, 145, 140],
                [94, 201, 98],
                [253, 231, 37],
            ],
            dtype=np.float32,
        )
    x = np.linspace(0, len(anchors) - 1, 256)
    lo = np.floor(x).astype(int)
    hi = np.clip(lo + 1, 0, len(anchors) - 1)
    frac = (x - lo)[:, None]
    return ((1.0 - frac) * anchors[lo] + frac * anchors[hi]).astype(np.uint8)


def _array_to_image(arr: np.ndarray, *, cmap: str, vmin: float, vmax: float, size: int = 256) -> Image.Image:
    palette = _palette(cmap)
    finite = np.isfinite(arr)
    if not finite.any() or not np.isfinite(vmin) or not np.isfinite(vmax) or abs(vmax - vmin) < 1e-12:
        norm = np.zeros(arr.shape, dtype=np.float32)
    else:
        norm = np.clip((arr - vmin) / (vmax - vmin), 0.0, 1.0)
    idx = np.nan_to_num(norm * 255.0, nan=0.0).astype(np.uint8)
    rgb = palette[idx]
    rgb[~finite] = np.asarray([255, 255, 255], dtype=np.uint8)
    return Image.fromarray(rgb, mode="RGB").resize((size, size), resample=Image.Resampling.BILINEAR)


def _colorbar(*, cmap: str, vmin: float, vmax: float, height: int = 256, width: int = 18) -> Image.Image:
    palette = _palette(cmap)
    idx = np.linspace(255, 0, height).astype(np.uint8)
    bar = np.repeat(palette[idx][:, None, :], width, axis=1)
    img = Image.fromarray(bar, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, width - 1, height - 1], outline=(40, 40, 40))
    return img


def _safe_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _plot_sample(
    *,
    fields: dict[str, tuple[torch.Tensor, torch.Tensor]],
    mask: torch.Tensor,
    metadata: dict[str, Any],
    sample_key: str,
    z_index: int,
    out_path: Path,
) -> None:
    order = [name for name in ["u", "v", "w", "theta_prime", "theta"] if name in fields]
    panel = 230
    bar_w = 16
    gap = 18
    label_h = 30
    title_h = 58
    row_h = label_h + panel + 18
    left_w = 110
    col_w = panel + bar_w + 20
    width = left_w + 3 * col_w + 4 * gap
    height = title_h + len(order) * row_h + 18
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font_title = _safe_font(20, bold=True)
    font = _safe_font(14, bold=False)
    font_bold = _safe_font(15, bold=True)
    mask_np = mask[0, 0, z_index].detach().cpu().numpy().astype(bool)
    title = (
        f"{sample_key} | month {metadata.get('month')} | t={metadata.get('time_index')} | "
        f"z0={metadata.get('z0')} local z={z_index}"
    )
    draw.text((20, 16), title, fill=(0, 0, 0), font=font_title)

    for r, name in enumerate(order):
        y_top = title_h + r * row_h
        draw.text((18, y_top + label_h + panel // 2 - 10), name, fill=(0, 0, 0), font=font_bold)
        pred = fields[name][0][0, 0, z_index].detach().cpu().numpy()
        truth = fields[name][1][0, 0, z_index].detach().cpu().numpy()
        pred = np.where(mask_np, pred, np.nan)
        truth = np.where(mask_np, truth, np.nan)
        err = np.abs(pred - truth)

        finite = np.isfinite(np.concatenate([pred.ravel(), truth.ravel()]))
        if finite.any():
            vals = np.concatenate([pred.ravel(), truth.ravel()])
            vals = vals[np.isfinite(vals)]
            vmin, vmax = np.nanpercentile(vals, [1, 99])
            if not np.isfinite(vmin) or not np.isfinite(vmax) or abs(vmax - vmin) < 1e-9:
                vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals) + 1e-6)
        else:
            vmin, vmax = 0.0, 1.0

        err_max = float(np.nanpercentile(err, 99)) if np.isfinite(err).any() else 1.0
        panels = [(pred, "prediction", "viridis", vmin, vmax), (truth, "truth", "viridis", vmin, vmax), (err, "|error|", "magma", 0.0, err_max)]
        for c, (arr, label, cmap, lo, hi) in enumerate(panels):
            x_left = left_w + gap + c * (col_w + gap)
            draw.text((x_left, y_top + 4), label, fill=(0, 0, 0), font=font)
            img = _array_to_image(arr, cmap=cmap, vmin=float(lo), vmax=float(hi), size=panel)
            canvas.paste(img, (x_left, y_top + label_h))
            canvas.paste(_colorbar(cmap=cmap, vmin=float(lo), vmax=float(hi), height=panel, width=bar_w), (x_left + panel + 6, y_top + label_h))
            draw.text((x_left, y_top + label_h + panel + 2), f"{lo:.3g} to {hi:.3g}", fill=(70, 70, 70), font=_safe_font(11))
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and visualise Stage 1 outputs.")
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", default="val", choices=["train", "val", "dev"])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--visual-samples", type=int, default=8)
    parser.add_argument("--z-index", type=int, default=7)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = args.out_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    dataset = Stage1CacheDataset(args.cache_root, split=args.split)
    target_mode = str(dataset.manifest.get("target_mode", "direct"))
    if args.max_samples is not None and args.max_samples < len(dataset):
        dataset_for_eval = Subset(dataset, list(range(args.max_samples)))
    else:
        dataset_for_eval = dataset
    loader = DataLoader(
        dataset_for_eval,
        batch_size=args.batch_size,
        sampler=SequentialSampler(dataset_for_eval),
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = _build_model(checkpoint, dataset[0], device)
    target_stats = dataset.target_stat_tensors(device)
    loss_fn = Stage1Loss(Stage1LossConfig(**checkpoint.get("loss_config", {})))

    metrics = {name: MetricAccumulator() for name in ["u", "v", "theta_prime", "theta"]}
    if model.config.predict_w:
        metrics["w"] = MetricAccumulator()
    if target_mode == "delta":
        metrics["delta_u"] = MetricAccumulator()
        metrics["delta_v"] = MetricAccumulator()
        metrics["delta_theta_prime"] = MetricAccumulator()
        if model.config.predict_w:
            metrics["delta_w"] = MetricAccumulator()
    sample_rows: list[dict[str, Any]] = []
    total_loss = 0.0
    steps = 0

    with torch.no_grad():
        for sample_i, raw_batch in enumerate(loader):
            batch = _to_device(raw_batch, device)
            pred_norm = model(
                geometry_3d=batch["geometry_3d"],
                surface_2d=batch["surface_2d"],
                profile=batch["profile"],
                scalar=batch["scalar"],
                global_context=batch.get("global_context"),
                global_grid=batch.get("global_grid"),
            ) if isinstance(model, GLOBAL_CONTEXT_MODELS) else model(
                geometry_3d=batch["geometry_3d"],
                surface_2d=batch["surface_2d"],
                profile=batch["profile"],
                scalar=batch["scalar"],
            )
            target_norm = {"uv": batch["target_uv"], "theta_prime": batch["target_theta_prime"]}
            if model.config.predict_w:
                target_norm["w"] = batch["target_w"]
            loss, _ = loss_fn(pred_norm, target_norm, batch["mask"])
            total_loss += float(loss.detach().cpu())
            steps += 1

            # Reuse already computed normalized prediction by temporarily patching a minimal dictionary.
            uv_pred_target = denormalize_target("target_uv", pred_norm["uv"], target_stats)
            uv_true_target = denormalize_target("target_uv", batch["target_uv"], target_stats)
            theta_prime_pred_target = denormalize_target("target_theta_prime", pred_norm["theta_prime"], target_stats)
            theta_prime_true_target = denormalize_target("target_theta_prime", batch["target_theta_prime"], target_stats)
            if target_mode == "delta" and "prev_uv" in batch:
                metrics["delta_u"].update(uv_pred_target[:, 0:1], uv_true_target[:, 0:1], batch["mask"])
                metrics["delta_v"].update(uv_pred_target[:, 1:2], uv_true_target[:, 1:2], batch["mask"])
                metrics["delta_theta_prime"].update(theta_prime_pred_target, theta_prime_true_target, batch["mask"])
                uv_pred = batch["prev_uv"] + uv_pred_target
                uv_true = batch.get("target_uv_absolute", batch["prev_uv"] + uv_true_target)
                theta_prime_pred = batch["prev_theta_prime"] + theta_prime_pred_target
                theta_prime_true = batch.get("target_theta_prime_absolute", batch["prev_theta_prime"] + theta_prime_true_target)
            else:
                uv_pred = uv_pred_target
                uv_true = uv_true_target
                theta_prime_pred = theta_prime_pred_target
                theta_prime_true = theta_prime_true_target
            fields = {
                "u": (uv_pred[:, 0:1], uv_true[:, 0:1]),
                "v": (uv_pred[:, 1:2], uv_true[:, 1:2]),
                "theta_prime": (theta_prime_pred, theta_prime_true),
                "theta": (batch["theta_reference"] + theta_prime_pred, batch["target_theta"]),
            }
            if model.config.predict_w:
                w_pred_target = denormalize_target("target_w", pred_norm["w"], target_stats)
                w_true_target = denormalize_target("target_w", batch["target_w"], target_stats)
                if target_mode == "delta" and "prev_w" in batch:
                    metrics["delta_w"].update(w_pred_target, w_true_target, batch["mask"])
                    w_pred = batch["prev_w"] + w_pred_target
                    w_true = batch.get("target_w_absolute", batch["prev_w"] + w_true_target)
                else:
                    w_pred = w_pred_target
                    w_true = w_true_target
                fields["w"] = (
                    w_pred,
                    w_true,
                )

            row: dict[str, Any] = {
                "sample_index": sample_i,
                "sample_key": raw_batch["sample_key"][0] if isinstance(raw_batch["sample_key"], list) else str(raw_batch["sample_key"]),
            }
            for name, (pred, truth) in fields.items():
                metrics[name].update(pred, truth, batch["mask"])
                one = _field_metrics(pred, truth, batch["mask"])
                row[f"{name}_R"] = one["R"]
                row[f"{name}_MAE"] = one["MAE"]
                row[f"{name}_RMSE"] = one["RMSE"]
            sample_rows.append(row)

            if sample_i < args.visual_samples:
                metadata_json = raw_batch["metadata_json"][0] if isinstance(raw_batch["metadata_json"], list) else raw_batch["metadata_json"]
                metadata = json.loads(metadata_json)
                z_index = max(0, min(args.z_index, int(batch["mask"].shape[2]) - 1))
                out_name = f"sample_{sample_i:03d}_z{z_index:02d}.png"
                _plot_sample(
                    fields=fields,
                    mask=batch["mask"],
                    metadata=metadata,
                    sample_key=row["sample_key"],
                    z_index=z_index,
                    out_path=vis_dir / out_name,
                )
                row["visualization"] = str(vis_dir / out_name)
            print(f"evaluated {sample_i + 1}/{len(loader)}", flush=True)

    final_metrics = {name: acc.finalize() for name, acc in metrics.items()}
    summary = {
        "checkpoint": str(args.checkpoint),
        "cache_root": str(args.cache_root),
        "split": args.split,
        "target_mode": target_mode,
        "samples": len(dataset_for_eval),
        "avg_normalized_loss": total_loss / max(1, steps),
        "metrics": final_metrics,
        "visualizations": str(vis_dir),
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["field", "valid_count", "R", "MAE", "RMSE"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for field, values in final_metrics.items():
            writer.writerow({"field": field, **values})
    if sample_rows:
        keys = sorted({key for row in sample_rows for key in row})
        with (args.out_dir / "sample_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(sample_rows)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
