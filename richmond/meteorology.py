"""Apply the frozen Camden airflow model on the Richmond PALM grid."""

from dataclasses import replace
from itertools import product

import numpy as np
from two_stage_surrogate.data.stage1_direct_reader import read_stage1_sample
from twostage_v12.stage1_inference import predict_stage1_met


def tile_starts(size, width):
    return sorted(set(range(0, size - width + 1, width)) | {size - width})


def airflow_fields(rows, job, topography, checkpoint, device):
    model, target_stats, norm = checkpoint
    ny, nx = 1600, 1200
    depth, width = 16, 256
    time = rows[0]["time_index"]
    z = rows[0]["z0"]
    footprints = {(r["y0"], r["x0"]) for r in rows}
    tiles = list(product(tile_starts(ny, width), tile_starts(nx, width)))
    files = {k: getattr(job, k) for k in ("out3d", "dynamic", "static")}
    inputs = dict(patch_h=width, patch_w=width, topo_path=str(topography))
    previous_global = None
    local = {}
    whole = np.zeros((4, depth, ny, nx), dtype=np.float32)
    coverage = np.zeros((ny, nx), dtype=np.float32)
    # Real case footprints are predicted directly. Only the regular tiling
    # contributes to the wider-domain field, including its boundary overlaps.
    for y, x in sorted(footprints.difference(tiles)) + tiles:
        record = dict(
            job=job.name,
            month=job.month,
            output_time_index=time,
            z0=z,
            y0=y,
            x0=x,
            dz=depth,
            dy=width,
            dx=width,
            sample_key=f"{job.name}/{time}/{z}/{y}/{x}",
        )
        current = read_stage1_sample(record, files, **inputs)
        previous = read_stage1_sample(
            dict(record, output_time_index=time - 1),
            files,
            include_global_met_context=previous_global is None,
            **inputs,
        )
        if previous_global is None:
            previous_global = previous.global_context
        else:
            previous = replace(previous, global_context=previous_global)
        surface = current.surface_2d.copy()
        surface[3].fill(np.asarray(norm["surface_2d_mean"][3]).item())
        met = predict_stage1_met(
            model=model,
            target_stats=target_stats,
            stage1_norm=norm,
            sample=replace(current, surface_2d=surface),
            previous_sample=previous,
            device=device,
        )
        if not np.isfinite(met).all():
            raise ValueError(
                f"Non-finite airflow prediction for {record['sample_key']}"
            )
        if (y, x) in footprints:
            local[y, x] = met
        if (y, x) in tiles:
            whole[:, :, y : y + width, x : x + width] += met
            coverage[y : y + width, x : x + width] += 1
    whole /= coverage
    return local, whole.reshape(4, depth, 80, ny // 80, 80, nx // 80).mean(axis=(3, 5))
