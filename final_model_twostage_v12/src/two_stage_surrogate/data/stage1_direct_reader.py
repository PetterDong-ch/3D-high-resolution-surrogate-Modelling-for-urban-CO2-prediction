from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset

from .alignment import linear_time_match, values_to_seconds


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = Path(os.environ.get("TWOSTAGE_V12_DATA_ROOT", PROJECT_ROOT / "external_data"))
JOBS_ROOT = Path(os.environ.get("CAMDEN_JOBS_ROOT", DATA_ROOT / "camden" / "JOBS"))
TOPOGRAPHY_PATH = os.environ.get("CAMDEN_TOPOGRAPHY_PATH", str(JOBS_ROOT / "cam07_175vm_topo_surf_N02.000.nc"))


@dataclass(frozen=True)
class Stage1Arrays:
    sample_key: str
    geometry_3d: np.ndarray
    surface_2d: np.ndarray
    global_context: np.ndarray
    profile: np.ndarray
    scalar: np.ndarray
    theta_reference: np.ndarray
    target_uv: np.ndarray
    target_w: np.ndarray
    target_theta_prime: np.ndarray
    target_theta: np.ndarray
    mask: np.ndarray
    metadata: dict[str, Any]


_LOCAL_DISTANCE_CACHE: dict[tuple[str, int, int, int, int], tuple[np.ndarray, np.ndarray]] = {}
_GLOBAL_CONTEXT_CACHE: dict[tuple[str, int, int, int, int, int, int, int], np.ndarray] = {}


# Internal helper for array.
def _array(value: Any) -> np.ndarray:
    arr = np.asanyarray(value)
    if np.ma.isMaskedArray(arr):
        arr = arr.astype(np.float32).filled(np.nan)
    return np.asarray(arr, dtype=np.float32)


# Internal helper for read time seconds.
def _read_time_seconds(path: str) -> np.ndarray:
    with Dataset(path, "r") as ds:
        var = ds.variables["time"]
        return values_to_seconds(_array(var[:]), getattr(var, "units", "seconds"))


# Internal helper for linear read profile.
def _linear_read_profile(ds: Dataset, name: str, left: int, right: int, weight_right: float) -> np.ndarray:
    var = ds.variables[name]
    left_value = _array(var[left])
    right_value = _array(var[right])
    return (1.0 - weight_right) * left_value + weight_right * right_value


# Internal helper for resize nearest 2d.
def _resize_nearest_2d(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    if arr.shape == (out_h, out_w):
        return arr.astype(np.float32, copy=False)
    y_idx = np.linspace(0, arr.shape[0] - 1, out_h).round().astype(np.int64)
    x_idx = np.linspace(0, arr.shape[1] - 1, out_w).round().astype(np.int64)
    return arr[y_idx[:, None], x_idx[None, :]].astype(np.float32, copy=False)


def _resize_nearest_3d(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    if arr.shape[-2:] == (out_h, out_w):
        return arr.astype(np.float32, copy=False)
    y_idx = np.linspace(0, arr.shape[-2] - 1, out_h).round().astype(np.int64)
    x_idx = np.linspace(0, arr.shape[-1] - 1, out_w).round().astype(np.int64)
    return arr[:, y_idx[:, None], x_idx[None, :]].astype(np.float32, copy=False)


def _read_lowres_domain_3d(
    var: Any,
    *,
    time_index: int,
    z_slice: slice,
    output_ny: int,
    output_nx: int,
    context_size: int,
) -> np.ndarray:
    """Read a low-resolution full-domain 3D field without loading every cell."""

    y_stride = max(1, int(round(output_ny / context_size)))
    x_stride = max(1, int(round(output_nx / context_size)))
    arr = _array(var[time_index, z_slice, slice(0, output_ny, y_stride), slice(0, output_nx, x_stride)])
    return _resize_nearest_3d(arr, context_size, context_size)


def _dilate8(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    out[1:, 1:] |= mask[:-1, :-1]
    out[:-1, :-1] |= mask[1:, 1:]
    out[1:, :-1] |= mask[:-1, 1:]
    out[:-1, 1:] |= mask[1:, :-1]
    return out


def _distance_to_solid_cells(solid_2d: np.ndarray, max_radius: int) -> np.ndarray:
    """Approximate grid-cell distance to the nearest solid/topography cell.

    This is an 8-neighbour distance transform implemented only with numpy
    boolean operations. It is intentionally approximate but stable across the
    mixed Python environments used on the project machines.
    """

    solid = np.asarray(solid_2d, dtype=bool)
    dist = np.full(solid.shape, float(max_radius), dtype=np.float32)
    if not solid.any():
        return dist

    visited = solid.copy()
    frontier = solid.copy()
    dist[solid] = 0.0
    for radius in range(1, max_radius + 1):
        grown = _dilate8(frontier)
        new = grown & ~visited
        if not new.any():
            break
        dist[new] = float(radius)
        visited |= new
        frontier = new
    return dist


def _distance_features_for_patch(
    topo_path: str,
    *,
    y0: int,
    x0: int,
    dy: int,
    dx: int,
    topo_2d: np.ndarray,
    building_height: np.ndarray,
    max_radius_cells: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    key = (topo_path, y0, x0, dy, dx)
    cached = _LOCAL_DISTANCE_CACHE.get(key)
    if cached is not None:
        return cached

    height = np.nan_to_num(building_height, nan=0.0, posinf=0.0, neginf=0.0)
    height = np.maximum(height, 0.0)
    solid = (np.nan_to_num(topo_2d, nan=0.0) != 0.0) | (height > 0.0)
    dist_cells = _distance_to_solid_cells(solid, max_radius=max_radius_cells)
    dist_norm = np.clip(dist_cells / float(max_radius_cells), 0.0, 1.0).astype(np.float32)
    near_solid = np.exp(-dist_cells / 6.0).astype(np.float32)
    _LOCAL_DISTANCE_CACHE[key] = (dist_norm, near_solid)
    return dist_norm, near_solid


# Map output-grid coordinates to the native static-driver grid.
def _static_patch_on_output_grid(
    static_arr: np.ndarray,
    y0: int,
    x0: int,
    patch_h: int,
    patch_w: int,
    output_h: int,
    output_w: int,
) -> np.ndarray:
    src_h, src_w = static_arr.shape
    sy0 = int(round(y0 * src_h / output_h))
    sx0 = int(round(x0 * src_w / output_w))
    sy1 = int(round((y0 + patch_h) * src_h / output_h))
    sx1 = int(round((x0 + patch_w) * src_w / output_w))
    sy1 = max(sy0 + 1, min(src_h, sy1))
    sx1 = max(sx0 + 1, min(src_w, sx1))
    crop = _array(static_arr[sy0:sy1, sx0:sx1])
    return _resize_nearest_2d(crop, patch_h, patch_w)


# Internal helper for topography 3d patch.
def _topography_3d_patch(topo_path: str, z0: int, y0: int, x0: int, dz: int, dy: int, dx: int) -> np.ndarray:
    with Dataset(topo_path, "r") as ds:
        topo = ds.variables["topo_all"]
        topo_z = len(ds.dimensions["z"])
        out = np.zeros((dz, dy, dx), dtype=np.float32)
        take = max(0, min(dz, topo_z - z0))
        if take > 0:
            out[:take] = _array(topo[z0 : z0 + take, y0 : y0 + dy, x0 : x0 + dx])
    return out


# Internal helper for topography surface patch.
def _topography_surface_patch(topo_path: str, y0: int, x0: int, dy: int, dx: int) -> tuple[np.ndarray, np.ndarray]:
    with Dataset(topo_path, "r") as ds:
        zt = _array(ds.variables["zt"][y0 : y0 + dy, x0 : x0 + dx])
        topo = _array(ds.variables["topo_all"][:, y0 : y0 + dy, x0 : x0 + dx])
    topo_2d = np.max(topo, axis=0)
    return topo_2d, zt


def _full_domain_global_context(
    topo_path: str,
    *,
    z0: int,
    dz: int,
    output_nz: int,
    output_ny: int,
    output_nx: int,
    context_size: int,
    target_zu: np.ndarray,
) -> np.ndarray:
    """Build low-resolution full-domain geometry context for the Stage 1 global branch."""

    key = (topo_path, z0, dz, output_nz, output_ny, output_nx, context_size, context_size)
    cached = _GLOBAL_CONTEXT_CACHE.get(key)
    if cached is not None:
        return cached

    topo_3d = _topography_3d_patch(topo_path, z0, 0, 0, dz, output_ny, output_nx)
    topo_2d, building_height = _topography_surface_patch(topo_path, 0, 0, output_ny, output_nx)
    y_idx = np.linspace(0, output_ny - 1, context_size).round().astype(np.int64)
    x_idx = np.linspace(0, output_nx - 1, context_size).round().astype(np.int64)

    topo_3d_low = topo_3d[:, y_idx[:, None], x_idx[None, :]]
    topo_2d_low = topo_2d[y_idx[:, None], x_idx[None, :]]
    height_low = np.nan_to_num(building_height[y_idx[:, None], x_idx[None, :]], nan=0.0, posinf=0.0, neginf=0.0)
    height_low = np.maximum(height_low, 0.0)
    solid_low = (np.nan_to_num(topo_2d_low, nan=0.0) != 0.0) | (height_low > 0.0)

    fluid = (topo_3d_low == 0.0).astype(np.float32)
    building_voxel = (topo_3d_low != 0.0).astype(np.float32)
    dist_low = _distance_to_solid_cells(solid_low, max_radius=16)
    dist_norm = np.clip(dist_low / 16.0, 0.0, 1.0).astype(np.float32)
    near_solid = np.exp(-dist_low / 3.0).astype(np.float32)

    z_grid = _norm_coord(z0, dz, output_nz)[:, None, None]
    y_grid = _norm_coord(0, context_size, context_size)[None, :, None]
    x_grid = _norm_coord(0, context_size, context_size)[None, None, :]
    height_clearance = np.clip((target_zu[:, None, None] - height_low[None, :, :]) / 160.0, -1.0, 1.0)

    global_context = np.stack(
        [
            fluid,
            np.broadcast_to(x_grid, (dz, context_size, context_size)),
            np.broadcast_to(y_grid, (dz, context_size, context_size)),
            np.broadcast_to(z_grid, (dz, context_size, context_size)),
            building_voxel,
            np.clip(np.nan_to_num(topo_2d_low, nan=0.0) / 3.0, 0.0, 1.0)[None].repeat(dz, axis=0),
            np.clip(height_low / 160.0, 0.0, 2.0)[None].repeat(dz, axis=0),
            dist_norm[None].repeat(dz, axis=0),
            near_solid[None].repeat(dz, axis=0),
            height_clearance,
        ],
        axis=0,
    ).astype(np.float32)
    _GLOBAL_CONTEXT_CACHE[key] = global_context
    return global_context


# Internal helper for interpolate profile to.
def _interpolate_profile_to(values: np.ndarray, source_z: np.ndarray, target_z: np.ndarray) -> np.ndarray:
    return np.interp(target_z, source_z, values).astype(np.float32)


# Internal helper for interpolate w to zu.
def _interpolate_w_to_zu(w_zw: np.ndarray, zw: np.ndarray, target_zu: np.ndarray) -> np.ndarray:
    z_count, h, w = w_zw.shape
    flat = w_zw.reshape(z_count, -1)
    out = np.empty((target_zu.size, flat.shape[1]), dtype=np.float32)
    for idx in range(flat.shape[1]):
        out[:, idx] = np.interp(target_zu, zw, flat[:, idx])
    return out.reshape(target_zu.size, h, w)


# Internal helper for norm coord.
def _norm_coord(start: int, size: int, total: int) -> np.ndarray:
    idx = np.arange(start, start + size, dtype=np.float32)
    return 2.0 * (idx / max(1, total - 1)) - 1.0


# Internal helper for tod encoding.
def _tod_encoding(seconds: float) -> tuple[float, float]:
    angle = 2.0 * math.pi * ((seconds % 86400.0) / 86400.0)
    return math.sin(angle), math.cos(angle)


# Internal helper for month encoding.
def _month_encoding(month: int) -> tuple[float, float]:
    angle = 2.0 * math.pi * ((month - 1) / 12.0)
    return math.sin(angle), math.cos(angle)


# Load manifest records from disk or cache.
def load_manifest_records(manifest_path: str | Path, split: str = "train") -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    jobs = {job["job"]: job for job in manifest["jobs"]}
    records = [record for record in manifest["records"] if record["split"] == split]
    return records, jobs


# Read stage1 sample from disk.
def read_stage1_sample(
    record: dict[str, Any],
    job_files: dict[str, Any],
    *,
    patch_h: int,
    patch_w: int,
    global_context_size: int = 80,
    include_global_met_context: bool = False,
    topo_path: str = TOPOGRAPHY_PATH,
) -> Stage1Arrays:
    z0 = int(record["z0"])
    y0 = int(record["y0"])
    x0 = int(record["x0"])
    dz = int(record["dz"])
    dy = min(patch_h, int(record["dy"]))
    dx = min(patch_w, int(record["dx"]))
    t_idx = int(record["output_time_index"])

    with Dataset(job_files["out3d"], "r") as out_ds:
        output_seconds = values_to_seconds(_array(out_ds.variables["time"][:]), getattr(out_ds.variables["time"], "units", "seconds"))
        zu = _array(out_ds.variables["zu_3d"][:])
        zw = _array(out_ds.variables["zw_3d"][:])
        target_zu = zu[z0 : z0 + dz]
        u = _array(out_ds.variables["u"][t_idx, z0 : z0 + dz, y0 : y0 + dy, x0 : x0 + dx])
        v = _array(out_ds.variables["v"][t_idx, z0 : z0 + dz, y0 : y0 + dy, x0 : x0 + dx])
        theta = _array(out_ds.variables["theta"][t_idx, z0 : z0 + dz, y0 : y0 + dy, x0 : x0 + dx])
        w_all = _array(out_ds.variables["w"][t_idx, :, y0 : y0 + dy, x0 : x0 + dx])
        w = _interpolate_w_to_zu(w_all, zw, target_zu)
        output_nz = len(out_ds.dimensions["zu_3d"])
        output_ny = len(out_ds.dimensions["y"])
        output_nx = len(out_ds.dimensions["x"])
        out_sec = float(output_seconds[t_idx])
        global_met_low: dict[str, np.ndarray] | None = None
        if include_global_met_context:
            u_low = _read_lowres_domain_3d(
                out_ds.variables["u"],
                time_index=t_idx,
                z_slice=slice(z0, z0 + dz),
                output_ny=output_ny,
                output_nx=output_nx,
                context_size=global_context_size,
            )
            v_low = _read_lowres_domain_3d(
                out_ds.variables["v"],
                time_index=t_idx,
                z_slice=slice(z0, z0 + dz),
                output_ny=output_ny,
                output_nx=output_nx,
                context_size=global_context_size,
            )
            theta_low = _read_lowres_domain_3d(
                out_ds.variables["theta"],
                time_index=t_idx,
                z_slice=slice(z0, z0 + dz),
                output_ny=output_ny,
                output_nx=output_nx,
                context_size=global_context_size,
            )
            w_low_zw = _read_lowres_domain_3d(
                out_ds.variables["w"],
                time_index=t_idx,
                z_slice=slice(None),
                output_ny=output_ny,
                output_nx=output_nx,
                context_size=global_context_size,
            )
            global_met_low = {
                "u": u_low,
                "v": v_low,
                "theta": theta_low,
                "w": _interpolate_w_to_zu(w_low_zw, zw, target_zu),
            }

    with Dataset(job_files["dynamic"], "r") as dyn_ds:
        dyn_seconds = values_to_seconds(_array(dyn_ds.variables["time"][:]), getattr(dyn_ds.variables["time"], "units", "seconds"))
        match = linear_time_match(out_sec, dyn_seconds)
        dyn_z = _array(dyn_ds.variables["z"][:])
        dyn_zw = _array(dyn_ds.variables["zw"][:])
        wr = match.weight_right
        profile_u = _linear_read_profile(dyn_ds, "ls_forcing_right_u", match.left_index, match.right_index, wr)
        profile_v = _linear_read_profile(dyn_ds, "ls_forcing_right_v", match.left_index, match.right_index, wr)
        profile_w_raw = _linear_read_profile(dyn_ds, "ls_forcing_right_w", match.left_index, match.right_index, wr)
        profile_w = _interpolate_profile_to(profile_w_raw, dyn_zw, dyn_z)
        profile_pt = _linear_read_profile(dyn_ds, "ls_forcing_right_pt", match.left_index, match.right_index, wr)
        profile_qv = _linear_read_profile(dyn_ds, "ls_forcing_right_qv", match.left_index, match.right_index, wr)
        profile_co2 = _linear_read_profile(dyn_ds, "ls_forcing_right_CO2", match.left_index, match.right_index, wr)
        theta_reference_1d = _interpolate_profile_to(profile_pt, dyn_z, target_zu)

    profile = np.stack([profile_u, profile_v, profile_w, profile_pt, profile_qv, profile_co2], axis=0)
    theta_reference = theta_reference_1d[None, :, None, None]
    theta_prime = theta - theta_reference_1d[:, None, None]

    topo_3d = _topography_3d_patch(topo_path, z0, y0, x0, dz, dy, dx)
    topo_2d, building_height = _topography_surface_patch(topo_path, y0, x0, dy, dx)
    fluid_mask = (topo_3d == 0).astype(np.float32)
    building_voxel_mask = (topo_3d != 0).astype(np.float32)
    finite_mask = np.isfinite(u) & np.isfinite(v) & np.isfinite(w) & np.isfinite(theta_prime)
    mask = (fluid_mask > 0) & finite_mask
    distance_to_solid, near_solid = _distance_features_for_patch(
        topo_path,
        y0=y0,
        x0=x0,
        dy=dy,
        dx=dx,
        topo_2d=topo_2d,
        building_height=building_height,
    )
    height_clearance = np.clip((target_zu[:, None, None] - np.maximum(np.nan_to_num(building_height), 0.0)[None, :, :]) / 160.0, -1.0, 1.0)

    z_grid = _norm_coord(z0, dz, output_nz)[:, None, None]
    y_grid = _norm_coord(y0, dy, output_ny)[None, :, None]
    x_grid = _norm_coord(x0, dx, output_nx)[None, None, :]
    geometry = np.stack(
        [
            fluid_mask,
            np.broadcast_to(x_grid, (dz, dy, dx)),
            np.broadcast_to(y_grid, (dz, dy, dx)),
            np.broadcast_to(z_grid, (dz, dy, dx)),
            building_voxel_mask,
            np.broadcast_to(distance_to_solid[None], (dz, dy, dx)),
            np.broadcast_to(near_solid[None], (dz, dy, dx)),
            height_clearance,
        ],
        axis=0,
    ).astype(np.float32)

    with Dataset(job_files["static"], "r") as static_ds:
        surface = [
            topo_2d,
            building_height,
            _static_patch_on_output_grid(static_ds.variables["vegetation_type"], y0, x0, dy, dx, output_ny, output_nx),
            _static_patch_on_output_grid(static_ds.variables["pavement_type"], y0, x0, dy, dx, output_ny, output_nx),
            _static_patch_on_output_grid(static_ds.variables["water_type"], y0, x0, dy, dx, output_ny, output_nx),
            _static_patch_on_output_grid(static_ds.variables["albedo_type"], y0, x0, dy, dx, output_ny, output_nx),
            _static_patch_on_output_grid(static_ds.variables["evi_pft"], y0, x0, dy, dx, output_ny, output_nx),
            _static_patch_on_output_grid(static_ds.variables["lswi_pft"], y0, x0, dy, dx, output_ny, output_nx),
        ]
    surface_2d = np.stack(surface, axis=0).astype(np.float32)

    global_context = _full_domain_global_context(
        topo_path,
        z0=z0,
        dz=dz,
        output_nz=output_nz,
        output_ny=output_ny,
        output_nx=output_nx,
        context_size=global_context_size,
        target_zu=target_zu,
    )
    if global_met_low is not None:
        theta_prime_low = global_met_low["theta"] - theta_reference_1d[:, None, None]
        global_met_context = np.stack(
            [
                global_met_low["u"],
                global_met_low["v"],
                global_met_low["w"],
                theta_prime_low,
            ],
            axis=0,
        ).astype(np.float32)
        global_context = np.concatenate([global_context, global_met_context], axis=0).astype(np.float32)

    month_sin, month_cos = _month_encoding(int(record["month"]))
    tod_sin, tod_cos = _tod_encoding(out_sec)
    scalar = np.asarray([month_sin, month_cos, tod_sin, tod_cos], dtype=np.float32)

    target_uv = np.stack([u, v], axis=0).astype(np.float32)
    target_w = w[None].astype(np.float32)
    target_theta_prime = theta_prime.astype(np.float32)
    target_theta = theta.astype(np.float32)
    target_theta_prime = target_theta_prime[None]
    target_theta = target_theta[None]
    mask_out = mask[None].astype(np.float32)

    metadata = {
        "job": record["job"],
        "month": int(record["month"]),
        "time_index": t_idx,
        "output_seconds": out_sec,
        "heights_m": target_zu.tolist(),
        "z0": z0,
        "y0": y0,
        "x0": x0,
        "dz": dz,
        "dy": dy,
        "dx": dx,
        "output_nz": output_nz,
        "output_ny": output_ny,
        "output_nx": output_nx,
        "global_context_size": int(global_context_size),
        "valid_fraction": float(mask_out.mean()),
        "include_global_met_context": bool(include_global_met_context),
        "global_context_channels": int(global_context.shape[0]),
        "dynamic_left_index": match.left_index,
        "dynamic_right_index": match.right_index,
        "dynamic_weight_right": match.weight_right,
    }

    return Stage1Arrays(
        sample_key=str(record["sample_key"]),
        geometry_3d=np.nan_to_num(geometry, nan=0.0, posinf=0.0, neginf=0.0),
        surface_2d=np.nan_to_num(surface_2d, nan=0.0, posinf=0.0, neginf=0.0),
        global_context=np.nan_to_num(global_context, nan=0.0, posinf=0.0, neginf=0.0),
        profile=np.nan_to_num(profile, nan=0.0, posinf=0.0, neginf=0.0),
        scalar=scalar,
        theta_reference=np.nan_to_num(theta_reference.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0),
        target_uv=np.nan_to_num(target_uv, nan=0.0, posinf=0.0, neginf=0.0),
        target_w=np.nan_to_num(target_w, nan=0.0, posinf=0.0, neginf=0.0),
        target_theta_prime=np.nan_to_num(target_theta_prime, nan=0.0, posinf=0.0, neginf=0.0),
        target_theta=np.nan_to_num(target_theta, nan=0.0, posinf=0.0, neginf=0.0),
        mask=mask_out,
        metadata=metadata,
    )
