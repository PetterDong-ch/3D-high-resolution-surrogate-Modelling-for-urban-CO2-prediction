"""Evaluate PALM-driven or coupled Richmond predictions on matched case footprints."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "final_model_v40/reproduction"))
sys.path.insert(0, str(ROOT / "final_model_twostage_v12/src"))
from scripts import evaluate_v15_test_outputs as transport
from twostage_v12.stage1_inference import load_stage1_checkpoint
from meteorology import airflow_fields


def replace_channels(array, values, channels, norm, scope):
    for name, value in values.items():
        idx = norm[scope + "_channels"].index(name)
        mean = np.float32(norm[scope + "_mean"][idx])
        std = np.float32(norm[scope + "_std"][idx])
        array[channels.index(name)] = (value - mean) / std


def evaluate_case(
    row, job, datasets, topo, checkpoint, model, norm, prev_norm, calendar, met, device
):
    chem, dyn, static, wind, co2 = datasets
    t, z, y, x = (row[k] for k in ("time_index", "z0", "y0", "x0"))
    d, h, w = 16, 256, 256
    shape = tuple(int(co2.sizes[k]) for k in ("zu_3d", "y", "x"))
    if (
        shape[1:] != (1600, 1200)
        or not 1 <= t < min(co2.sizes["time"], wind.sizes["time"])
        or not all(
            0 <= start <= size - length
            for start, size, length in zip((z, y, x), shape, (d, h, w))
        )
    ):
        raise ValueError(
            f"Unexpected Richmond grid or footprint for {job.name} at {t, z, y, x}"
        )
    local, truth = transport.build_input_patch(
        chem, dyn, static, wind, co2, job, t, z, y, x, (d, h, w)
    )
    mask = transport.build_topography_mask(
        topo, z, z + d, y, y + h, x, x + w, truth.shape
    )
    valid = transport.restrict_mask_to_layer_range(mask, z, 1, 10).astype(bool) & (
        truth >= 100
    )
    if not valid.any() or (
        "valid_count" in row and int(valid.sum()) != row["valid_count"]
    ):
        raise ValueError(
            f"Richmond mask differs from the reference for {job.name} at {t, z, y, x}"
        )
    target = co2[transport.TARGET_VAR].isel(time=t)
    seconds = float(target["time"].values)
    heights = target.coords["zu_3d"].isel(zu_3d=slice(z, z + d))
    emission = transport.corrected_emission_2d(chem, seconds)
    background = transport.corrected_bg_profile(
        dyn, seconds, np.asarray(heights, dtype=np.float32)
    )
    local, _ = transport.apply_v13_transform(
        local,
        mask,
        emission[y : y + h, x : x + w],
        background,
        z,
        y,
        x,
        *shape,
        checkpoint,
        norm,
    )
    previous = transport.load_co2_patch(co2, t - 1, z, z + d, y, y + h, x, x + w)
    local = transport.append_v22_prev_channel(local, previous, prev_norm)
    local, _ = transport.append_v28_advection_features(
        local, previous, norm, checkpoint
    )
    grid = transport.v13_global_grid(local, list(norm["local_channels"]), 64)
    local = transport.keep_input_channels_for_checkpoint(local, checkpoint)
    context = transport.build_global_context(
        emission, background, wind, topo, t, z, z + d, heights, *shape[1:], 80
    )
    context = transport.normalize_v13_global_context(context, norm)
    prev_global = transport.load_co2_global_lowres(co2, t - 1, z, z + d, *shape[1:], 80)
    context = transport.append_v22_prev_global(context, prev_global, prev_norm)

    names = checkpoint["kept_input_channels"]
    sine, cosine = transport.month_features(row[calendar])
    replace_channels(
        local, {"month_sin": sine, "month_cos": cosine}, names, norm, "local"
    )
    if met is not None:
        footprints, wide = met
        for arr, field, channels, scope in (
            (local, footprints[y, x], names, "local"),
            (context, wide, norm["global_channels"], "global"),
        ):
            values = dict(zip(("u", "v", "theta", "w"), field))
            values["p"] = np.float32(0)
            replace_channels(arr, values, channels, norm, scope)
    with torch.inference_mode():
        patch, wide, coords = [
            torch.from_numpy(a[None]).float().to(device) for a in (local, context, grid)
        ]
        out = model(patch, global_context=wide, global_grid=coords)
        delta = (out["final"] if isinstance(out, dict) else out).cpu().numpy()[0, 0]
    if not np.isfinite(delta[valid]).all():
        raise ValueError(
            f"Non-finite transport prediction for {job.name} at {t, z, y, x}"
        )
    stats = transport.new_stats()
    transport.update_stats(stats, delta + previous, truth, valid)
    return transport.finalize_stats(stats)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).with_name("matched_cases.json"),
        help="Richmond matched case manifest",
    )
    p.add_argument("--jobs-root", type=Path, required=True)
    p.add_argument("--topography", type=Path, required=True)
    p.add_argument("--context-normalization-root", type=Path, required=True)
    p.add_argument("--previous-normalization-root", type=Path, required=True)
    p.add_argument(
        "--checkpoint", type=Path, required=True, help="CO2 transport checkpoint"
    )
    p.add_argument("--transfer", choices=("zero-shot", "fine-tuned"), required=True)
    p.add_argument(
        "--airflow-checkpoint",
        type=Path,
        help="Supply frozen Camden Surrogate I for coupled evaluation",
    )
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if (
        ck["architecture"]
        != "v38_z001_010_event_texture_context_v7_autoregressive_delta"
    ):
        raise ValueError("Unexpected CO₂ checkpoint architecture")
    model = transport.V38EventTextureContextV7UNet3D(
        in_channels=ck["in_channels"],
        out_channels=1,
        base_channels=ck["base_channels"],
        global_channels=ck["global_channels"],
        global_feature_channels=ck["global_feature_channels"],
        context_correction_scale=ck["high_residual_scale"],
        high_delta_scale=ck["high_residual_scale"],
        min_high_gate=ck["min_high_gate"],
    )
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.to(device).eval()
    airflow = (
        load_stage1_checkpoint(args.airflow_checkpoint, device)
        if args.airflow_checkpoint
        else None
    )
    norm = transport.load_v13_normalization(str(args.context_normalization_root))
    prev_norm = transport.load_v22_prev_normalization(
        str(args.previous_normalization_root)
    )
    with transport.safe_open_dataset(str(args.topography)) as dataset:
        topo = transport.to_numpy(dataset["topo_all"])
    calendar = {
        "zero-shot": "zero_shot_archived_month",
        "fine-tuned": "fine_tuned_archived_month",
    }[args.transfer]
    groups = defaultdict(list)
    for row in json.loads(args.manifest.read_text())["cases"]:
        groups[row["job"], row["month"], row["time_index"], row["z0"]].append(row)
    if not groups:
        raise ValueError("Empty Richmond case manifest")
    results = []
    for (job_name, month, _, _), rows in groups.items():
        job = transport.locate_direct_job_root(
            str(args.jobs_root / job_name), job_name, month
        )
        if job is None:
            raise FileNotFoundError(f"Missing PALM inputs for {job_name}")
        fields = (
            airflow_fields(rows, job, args.topography, airflow, device)
            if airflow
            else None
        )
        with ExitStack() as stack:
            files = [
                stack.enter_context(transport.safe_open_dataset(getattr(job, key)))
                for key in ("chemistry", "dynamic", "static", "out3d", "av3d")
            ]
            for row in rows:
                results.append(
                    evaluate_case(
                        row,
                        job,
                        files,
                        topo,
                        ck,
                        model,
                        norm,
                        prev_norm,
                        calendar,
                        fields,
                        device,
                    )
                )
    print(
        json.dumps(
            {
                key: float(np.mean([r[key] for r in results]))
                for key in ("R", "MAE", "RMSE")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
