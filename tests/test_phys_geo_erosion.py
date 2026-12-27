"""Unit tests for erosion-epoch helper functions."""

from pathlib import Path

import geopandas as gpd  # type: ignore[import-untyped]
import numpy as np
import pytest
import rasterio  # type: ignore[import-untyped]
from pyproj import CRS
from rasterio.transform import from_origin  # type: ignore[import-untyped]
from shapely.geometry import Polygon  # type: ignore[import-untyped]

from wfrp_mapping_code.phys_geo_sim_functions import (
    _DEFAULT_EROSION_EPOCH_K,
    _ROCK_METAMORPHIC,
    _ROCK_REGOLITH,
    _ROCK_SEDIMENTARY,
    _ROCK_VOLCANIC,
    _apply_fluvial_erosion_step,
    _build_spatial_k_multiplier,
    _compress_regolith,
    _compute_gridded_flow_accumulation,
    _continental_swell_m,
    _make_erosion_step,
    _orographic_advection_kernel,
    _polynomial_smooth_max,
    _sample_wind_azimuth,
    _set_erosion_climate,
    _surface_from_geology_volume,
    _tile_coordinate_grid,
    _write_float32_raster,
    _write_geology_volume,
    make_ocean_floor,
    run_erosion_epoch,
)

CRS_CODE = "EPSG:3857"
XY_RES = 5_000
Z_RES = 100
N_Z = 150
HEIGHT = 16
WIDTH = 16


def _transform() -> rasterio.Affine:
    return from_origin(0.0, float(HEIGHT * XY_RES), float(XY_RES), float(XY_RES))


def _plane_volume(rock: int, top_k: int = 60) -> np.ndarray:
    volume = np.zeros((N_Z, HEIGHT, WIDTH), dtype=np.uint8)
    volume[: top_k + 1, :, :] = rock
    return volume


def _write_geology(path: Path, volume: np.ndarray) -> None:
    _write_geology_volume(path, volume, CRS.from_user_input(CRS_CODE), _transform())


def test_sample_wind_azimuth_fixed_full_circle_and_wrap() -> None:
    rng = np.random.default_rng(7)
    assert _sample_wind_azimuth((270.0, 270.0), rng) == 270.0
    assert _sample_wind_azimuth((360.0, 360.0), rng) == 0.0
    full = [_sample_wind_azimuth((0.0, 360.0), rng) for _ in range(32)]
    assert all(0.0 <= value < 360.0 for value in full)
    wrapped = [_sample_wind_azimuth((340.0, 20.0), rng) for _ in range(64)]
    assert all(value >= 340.0 or value <= 20.0 for value in wrapped)
    with pytest.raises(ValueError):
        _sample_wind_azimuth((-1.0, 10.0), rng)


def test_set_erosion_climate_windward_and_ocean_recharge() -> None:
    surface = np.full((HEIGHT, WIDTH), 200.0, dtype=np.float32)
    surface[:, 7:9] = 1_400.0
    sink = np.zeros((HEIGHT, WIDTH), dtype=np.bool_)
    climate = _set_erosion_climate(
        surface,
        sink,
        _transform(),
        wind_azimuth_deg=270.0,
        climate_mode="orographic",
        precip_factor_range=(0.25, 2.5),
        orographic_precip_scale=0.0008,
        perlin_amplitude=0.0,
        perlin_frequency=2.0e-6,
        seed=3,
    )
    windward = float(np.mean(climate[2:-2, 4:7]))
    leeward = float(np.mean(climate[2:-2, 9:12]))
    assert windward > leeward

    dry_surface = np.full((HEIGHT, WIDTH), 50.0, dtype=np.float32)
    wet_sink = np.zeros((HEIGHT, WIDTH), dtype=np.bool_)
    wet_sink[:, :3] = True
    dry_raw = _orographic_advection_kernel(
        dry_surface,
        np.zeros((HEIGHT, WIDTH), dtype=np.bool_),
        270.0,
        float(XY_RES),
        0.0008,
    )
    wet_raw = _orographic_advection_kernel(
        dry_surface,
        wet_sink,
        270.0,
        float(XY_RES),
        0.0008,
    )
    assert float(np.mean(wet_raw[:, 3])) > float(np.mean(dry_raw[:, 3]))


def _incision_for_rock(rock: int) -> float:
    volume = _plane_volume(rock)
    surface = _surface_from_geology_volume(volume, Z_RES)
    # West-to-east downhill plane draining to an explicit eastern ocean edge.
    cols = np.arange(WIDTH, dtype=np.float32)
    surface = surface - cols[None, :] * np.float32(8.0)
    sink = np.zeros((HEIGHT, WIDTH), dtype=np.bool_)
    sink[:, -1] = True
    precip = np.ones((HEIGHT, WIDTH), dtype=np.float32)
    _updated, eroded, _flow = _make_erosion_step(
        volume,
        surface,
        sink,
        precip,
        XY_RES,
        Z_RES,
        dt_step=0.2,
        erosion_k_by_rock=_DEFAULT_EROSION_EPOCH_K,
        hillslope_diffusivity_m2=0.0,
        talus_relaxation_passes=0,
        deposit_regolith=False,
        n_workers=1,
    )
    return float(np.mean(surface[2:-2, 2:-2] - eroded[2:-2, 2:-2]))


def test_make_erosion_step_rock_resistance_and_precip_weight() -> None:
    incision = {
        _ROCK_REGOLITH: _incision_for_rock(_ROCK_REGOLITH),
        _ROCK_SEDIMENTARY: _incision_for_rock(_ROCK_SEDIMENTARY),
        _ROCK_VOLCANIC: _incision_for_rock(_ROCK_VOLCANIC),
        _ROCK_METAMORPHIC: _incision_for_rock(_ROCK_METAMORPHIC),
    }
    assert (
        incision[_ROCK_REGOLITH]
        > incision[_ROCK_SEDIMENTARY]
        > incision[_ROCK_VOLCANIC]
        > incision[_ROCK_METAMORPHIC]
    )

    volume = _plane_volume(_ROCK_SEDIMENTARY)
    surface = _surface_from_geology_volume(volume, Z_RES)
    cols = np.arange(WIDTH, dtype=np.float32)
    surface = surface - cols[None, :] * np.float32(8.0)
    sink = np.zeros((HEIGHT, WIDTH), dtype=np.bool_)
    sink[:, -1] = True
    low = np.full((HEIGHT, WIDTH), 0.5, dtype=np.float32)
    high = np.full((HEIGHT, WIDTH), 1.5, dtype=np.float32)
    _v1, eroded_low, _f1 = _make_erosion_step(
        volume.copy(),
        surface.copy(),
        sink,
        low,
        XY_RES,
        Z_RES,
        dt_step=0.2,
        erosion_k_by_rock=_DEFAULT_EROSION_EPOCH_K,
        hillslope_diffusivity_m2=0.0,
        talus_relaxation_passes=0,
        deposit_regolith=False,
    )
    _v2, eroded_high, _f2 = _make_erosion_step(
        volume.copy(),
        surface.copy(),
        sink,
        high,
        XY_RES,
        Z_RES,
        dt_step=0.2,
        erosion_k_by_rock=_DEFAULT_EROSION_EPOCH_K,
        hillslope_diffusivity_m2=0.0,
        talus_relaxation_passes=0,
        deposit_regolith=False,
    )
    low_drop = float(np.mean(surface[2:-2, 2:-2] - eroded_low[2:-2, 2:-2]))
    high_drop = float(np.mean(surface[2:-2, 2:-2] - eroded_high[2:-2, 2:-2]))
    assert high_drop > low_drop


def test_make_erosion_step_deposit_regolith_false_parity() -> None:
    volume = _plane_volume(_ROCK_SEDIMENTARY)
    surface = _surface_from_geology_volume(volume, Z_RES)
    cols = np.arange(WIDTH, dtype=np.float32)
    surface = surface - cols[None, :] * np.float32(8.0)
    sink = np.zeros((HEIGHT, WIDTH), dtype=np.bool_)
    sink[:, -1] = True
    precip = np.ones((HEIGHT, WIDTH), dtype=np.float32)
    before_regolith = int(np.count_nonzero(volume == _ROCK_REGOLITH))
    updated, eroded, _flow = _make_erosion_step(
        volume,
        surface,
        sink,
        precip,
        XY_RES,
        Z_RES,
        dt_step=0.2,
        erosion_k_by_rock=_DEFAULT_EROSION_EPOCH_K,
        hillslope_diffusivity_m2=0.0,
        talus_relaxation_passes=0,
        deposit_regolith=False,
    )
    assert int(np.count_nonzero(updated == _ROCK_REGOLITH)) == before_regolith
    assert float(np.max(eroded - surface)) <= 1.0e-4
    geology_surface = _surface_from_geology_volume(updated, Z_RES)
    # Detachment-limited sync should not raise the continuous surface above
    # the pre-step DEM, and geology tops should track the eroded surface
    # within one voxel.
    assert float(np.max(np.abs(geology_surface - eroded))) <= float(Z_RES)


def test_compress_regolith_burial_depth() -> None:
    top_k = 60
    volume = np.zeros((N_Z, 4, 4), dtype=np.uint8)
    volume[: top_k + 1, :, :] = _ROCK_REGOLITH
    surface = np.full((4, 4), (top_k + 1) * Z_RES - 5_000.0, dtype=np.float32)
    converted = _compress_regolith(
        volume,
        surface,
        Z_RES,
        burial_depth_m=200.0,
    )
    assert converted > 0
    assert np.all(volume[top_k, :, :] == _ROCK_REGOLITH)
    assert np.all(volume[top_k - 1, :, :] == _ROCK_REGOLITH)
    assert np.all(volume[top_k - 2, :, :] == _ROCK_SEDIMENTARY)
    assert np.all(volume[: top_k - 1, :, :] == _ROCK_SEDIMENTARY)


def _epoch_volume() -> np.ndarray:
    volume = _plane_volume(_ROCK_SEDIMENTARY, top_k=60)
    volume[:50, :, :] = _ROCK_REGOLITH
    # Explicit sea-level ocean column on the east edge (surface == 0 m).
    volume[50:, :, -1] = 0
    return volume


def test_run_erosion_epoch_precip_override_and_zero_work(tmp_path: Path) -> None:
    geology_path = tmp_path / "geology.tif"
    _write_geology(geology_path, _epoch_volume())
    precip_path = tmp_path / "precip.tif"
    precip = np.full((HEIGHT, WIDTH), 10.0, dtype=np.float32)
    precip[:, :4] = 0.01
    _write_float32_raster(
        precip_path,
        precip,
        CRS.from_user_input(CRS_CODE),
        _transform(),
    )
    out_geo = tmp_path / "out_geo.tif"
    out_precip = tmp_path / "out_precip.tif"
    run_erosion_epoch(
        input_geology_raster_path=geology_path,
        output_geology_raster_path=out_geo,
        geology_z_resolution=Z_RES,
        n_steps=1,
        step_intensity=0.2,
        seed=1,
        output_precip_raster_path=out_precip,
        precip_raster_path=precip_path,
        climate_mode="uniform",
        hillslope_diffusivity_m2=0.0,
        talus_relaxation_passes=0,
        verbose=False,
    )
    with rasterio.open(out_precip) as dataset:
        written = np.asarray(dataset.read(1), dtype=np.float32)
    assert float(np.max(written)) == pytest.approx(2.5)
    assert float(np.min(written)) == pytest.approx(0.25)

    zero_geo = tmp_path / "zero_geo.tif"
    zero_precip = tmp_path / "zero_precip.tif"
    run_erosion_epoch(
        input_geology_raster_path=geology_path,
        output_geology_raster_path=zero_geo,
        geology_z_resolution=Z_RES,
        n_steps=0,
        step_intensity=0.5,
        seed=1,
        output_precip_raster_path=zero_precip,
        verbose=False,
    )
    assert not zero_precip.exists()
    with rasterio.open(zero_geo) as dataset:
        compacted = np.asarray(dataset.read(), dtype=np.uint8)
    assert np.all(compacted[0, :, :] == _ROCK_SEDIMENTARY)
    assert np.all(compacted[49, :, :-1] == _ROCK_SEDIMENTARY)

    idle_geo = tmp_path / "idle_geo.tif"
    run_erosion_epoch(
        input_geology_raster_path=geology_path,
        output_geology_raster_path=idle_geo,
        geology_z_resolution=Z_RES,
        n_steps=2,
        step_intensity=0.0,
        seed=1,
        verbose=False,
    )
    with rasterio.open(idle_geo) as dataset:
        idle = np.asarray(dataset.read(), dtype=np.uint8)
    np.testing.assert_array_equal(idle, compacted)


def test_spatial_k_heterogeneity_bounds_and_differential_incision() -> None:
    assert (
        _build_spatial_k_multiplier(
            (HEIGHT, WIDTH),
            _transform(),
            amplitude=0.0,
            frequency=1.5e-5,
            seed=1,
        )
        is None
    )
    field_a = _build_spatial_k_multiplier(
        (HEIGHT, WIDTH),
        _transform(),
        amplitude=0.35,
        frequency=1.5e-5,
        seed=42,
    )
    field_b = _build_spatial_k_multiplier(
        (HEIGHT, WIDTH),
        _transform(),
        amplitude=0.35,
        frequency=1.5e-5,
        seed=42,
    )
    assert field_a is not None and field_b is not None
    assert field_a.shape == (HEIGHT, WIDTH)
    assert field_a.dtype == np.float32
    np.testing.assert_array_equal(field_a, field_b)
    assert float(np.min(field_a)) >= 0.65 - 1e-5
    assert float(np.max(field_a)) <= 1.35 + 1e-5

    with pytest.raises(ValueError):
        _build_spatial_k_multiplier(
            (HEIGHT, WIDTH),
            _transform(),
            amplitude=0.9,
            frequency=1.5e-5,
            seed=1,
        )
    with pytest.raises(ValueError):
        _build_spatial_k_multiplier(
            (HEIGHT, WIDTH),
            _transform(),
            amplitude=0.3,
            frequency=0.0,
            seed=1,
        )

    volume = _plane_volume(_ROCK_SEDIMENTARY)
    surface = _surface_from_geology_volume(volume, Z_RES)
    cols = np.arange(WIDTH, dtype=np.float32)
    surface = surface - cols[None, :] * np.float32(8.0)
    sink = np.zeros((HEIGHT, WIDTH), dtype=np.bool_)
    sink[:, -1] = True
    precip = np.ones((HEIGHT, WIDTH), dtype=np.float32)
    k_mult = np.ones((HEIGHT, WIDTH), dtype=np.float32)
    k_mult[: HEIGHT // 2, :] = 0.65
    k_mult[HEIGHT // 2 :, :] = 1.35
    _updated, eroded, _flow = _make_erosion_step(
        volume,
        surface,
        sink,
        precip,
        XY_RES,
        Z_RES,
        dt_step=0.2,
        erosion_k_by_rock=_DEFAULT_EROSION_EPOCH_K,
        hillslope_diffusivity_m2=0.0,
        talus_relaxation_passes=0,
        deposit_regolith=False,
        k_spatial_mult=k_mult,
    )
    hard_drop = float(np.mean(surface[2 : HEIGHT // 2 - 1, 2:-2] - eroded[2 : HEIGHT // 2 - 1, 2:-2]))
    soft_drop = float(np.mean(surface[HEIGHT // 2 + 1 : -2, 2:-2] - eroded[HEIGHT // 2 + 1 : -2, 2:-2]))
    assert soft_drop > hard_drop


def test_flow_accumulation_zero_cycles_and_area_conservation() -> None:
    h, w = 48, 48
    cell_m = float(XY_RES)
    grid_x, grid_y = _tile_coordinate_grid(
        0.0,
        float(h * XY_RES),
        cell_m,
        0,
        h,
        0,
        w,
    )
    # Textured flat plain with many shallow depressions plus a flat plateau
    # adjacent to pits, draining solely to the western ocean edge.
    swell = _continental_swell_m(grid_x, grid_y, seed=77)
    surface = (np.float32(120.0) + swell).astype(np.float32)
    surface[10:18, 10:18] = np.float32(115.0)
    sink_mask = np.zeros((h, w), dtype=np.bool_)
    sink_mask[:, 0] = True
    surface[sink_mask] = np.float32(0.0)

    (
        receiver_idx,
        _receiver_dist,
        _stack_order,
        flow_acc_m2,
        eff_sinks,
        _basin_spill,
    ) = _compute_gridded_flow_accumulation(
        surface,
        sink_mask,
        cell_m,
        endorheic_min_area_km2=15_000.0,
        endorheic_min_depth_m=120.0,
        n_workers=1,
    )
    recv_flat = receiver_idx.reshape(-1)
    n_cells = h * w
    # Every cell must terminate at a sink (-1) with zero cycles.
    state = np.zeros(n_cells, dtype=np.uint8)  # 0=unvisited, 1=visiting, 2=ok
    for start in range(n_cells):
        if state[start] == 2:
            continue
        path: list[int] = []
        cur = start
        while cur >= 0 and state[cur] == 0:
            state[cur] = 1
            path.append(cur)
            cur = int(recv_flat[cur])
        assert cur < 0 or state[cur] == 2, "Cycle detected in D8 drainage graph"
        for node in path:
            state[node] = 2

    total_area = float(n_cells) * (cell_m ** 2)
    sink_area = float(np.sum(flow_acc_m2[eff_sinks]))
    assert sink_area == pytest.approx(total_area, rel=1.0e-5)


def test_flow_accumulation_ocean_only_sinks_and_immutability() -> None:
    h, w = 20, 20
    cols = np.arange(w, dtype=np.float32)
    surface = np.broadcast_to(
        (np.float32(200.0) + cols[None, :] * np.float32(5.0)).astype(np.float32),
        (h, w),
    ).copy()
    sink_mask = np.zeros((h, w), dtype=np.bool_)
    sink_mask[:, 0] = True
    surface[sink_mask] = np.float32(0.0)
    sink_before = sink_mask.copy()

    (
        receiver_idx,
        _receiver_dist,
        _stack_order,
        _flow_acc,
        eff_sinks,
        _basin_spill,
    ) = _compute_gridded_flow_accumulation(
        surface,
        sink_mask,
        float(XY_RES),
        n_workers=1,
    )
    # Caller's sink_mask must never be mutated in-place.
    np.testing.assert_array_equal(sink_mask, sink_before)
    # Non-ocean outer borders (top, bottom, right) must NOT be sinks.
    assert not bool(np.any(eff_sinks[0, 1:]))
    assert not bool(np.any(eff_sinks[-1, 1:]))
    assert not bool(np.any(eff_sinks[:, -1]))
    assert bool(np.all(receiver_idx[:, -1] >= 0))
    assert bool(np.all(receiver_idx[0, 1:] >= 0))
    assert bool(np.all(receiver_idx[-1, 1:] >= 0))

    # Empty sink_mask must fail explicitly instead of silently adding borders.
    with pytest.raises(ValueError, match="sink_mask"):
        _compute_gridded_flow_accumulation(
            surface,
            np.zeros((h, w), dtype=np.bool_),
            float(XY_RES),
            n_workers=1,
        )

    # Fluvial step must not snap inland outer borders to 0 m.
    volume = np.zeros((N_Z, h, w), dtype=np.uint8)
    volume[:54, :, :] = _ROCK_SEDIMENTARY
    volume[50:, :, 0] = 0
    _vol_out, surf_out, _fa = _apply_fluvial_erosion_step(
        volume,
        surface.copy(),
        sink_mask,
        XY_RES,
        Z_RES,
        dt_step=0.1,
        hillslope_diffusivity_m2=1.0e6,
        n_workers=1,
    )
    np.testing.assert_array_equal(sink_mask, sink_before)
    assert float(np.min(surf_out[:, -1])) > 100.0
    assert float(np.min(surf_out[0, 1:])) > 50.0
    assert float(np.min(surf_out[-1, 1:])) > 50.0


def test_polynomial_smooth_max_zero_floor() -> None:
    assert float(_polynomial_smooth_max(0.0, 0.0, 150.0)) == 0.0
    assert float(_polynomial_smooth_max(0.0, 25.0, 150.0)) == 25.0
    assert float(_polynomial_smooth_max(25.0, 0.0, 150.0)) == 25.0
    blended = float(_polynomial_smooth_max(100.0, 100.0, 150.0))
    assert blended > 100.0
    assert blended == pytest.approx(125.0)


def test_make_ocean_floor_coastal_taper(tmp_path: Path) -> None:
    bbox = (0.0, 0.0, 300_000.0, 100_000.0)
    res = 5_000.0
    ocean_gpkg = tmp_path / "ocean.gpkg"
    ocean_poly = Polygon(
        [(0.0, 0.0), (50_000.0, 0.0), (50_000.0, 100_000.0), (0.0, 100_000.0)]
    )
    gpd.GeoDataFrame(
        {"Type": ["ocean"]},
        geometry=[ocean_poly],
        crs=CRS_CODE,
    ).to_file(ocean_gpkg, layer="water_bodies", driver="GPKG")

    tapered_path = tmp_path / "ocean_tapered.tif"
    make_ocean_floor(
        ocean_floor_raster_path=tapered_path,
        ocean_floor_raster_crs=CRS_CODE,
        ocean_floor_raster_resolution=res,
        ocean_floor_raster_bbox=bbox,
        seed=5,
        max_amplitude=250.0,
        ocean_mask_gpkg=ocean_gpkg,
        ocean_mask_layer="water_bodies",
        coastal_taper_width_m=150_000.0,
        coastal_headland_variation=0.5,
        n_workers=1,
    )
    with rasterio.open(tapered_path) as dataset:
        arr = np.asarray(dataset.read(1), dtype=np.int16)
    # Western 10 columns are ocean -> 0 m; near-coast band stays lower than deep interior.
    assert np.all(arr[:, :10] == 0)
    near_coast_mean = float(np.mean(arr[:, 10:14]))
    interior_mean = float(np.mean(arr[:, 45:]))
    assert near_coast_mean < interior_mean

    with pytest.raises(ValueError, match="paired"):
        make_ocean_floor(
            ocean_floor_raster_path=tmp_path / "bad.tif",
            ocean_floor_raster_crs=CRS_CODE,
            ocean_floor_raster_resolution=res,
            ocean_floor_raster_bbox=bbox,
            seed=5,
            max_amplitude=250.0,
            ocean_mask_gpkg=ocean_gpkg,
        )
    with pytest.raises(ValueError, match="coastal_taper_width_m"):
        make_ocean_floor(
            ocean_floor_raster_path=tmp_path / "bad2.tif",
            ocean_floor_raster_crs=CRS_CODE,
            ocean_floor_raster_resolution=res,
            ocean_floor_raster_bbox=bbox,
            seed=5,
            max_amplitude=250.0,
            coastal_taper_width_m=-10.0,
        )
    with pytest.raises(ValueError, match="coastal_taper_power"):
        make_ocean_floor(
            ocean_floor_raster_path=tmp_path / "bad3.tif",
            ocean_floor_raster_crs=CRS_CODE,
            ocean_floor_raster_resolution=res,
            ocean_floor_raster_bbox=bbox,
            seed=5,
            max_amplitude=250.0,
            coastal_taper_power=0.0,
        )

    # Higher coastal_taper_power (> 1) keeps the near-coast band lower/wider.
    steep_path = tmp_path / "ocean_steep.tif"
    make_ocean_floor(
        ocean_floor_raster_path=steep_path,
        ocean_floor_raster_crs=CRS_CODE,
        ocean_floor_raster_resolution=res,
        ocean_floor_raster_bbox=bbox,
        seed=5,
        max_amplitude=250.0,
        ocean_mask_gpkg=ocean_gpkg,
        ocean_mask_layer="water_bodies",
        coastal_taper_width_m=150_000.0,
        coastal_taper_power=0.6,
        coastal_headland_variation=0.0,
        n_workers=1,
    )
    wide_path = tmp_path / "ocean_wide.tif"
    make_ocean_floor(
        ocean_floor_raster_path=wide_path,
        ocean_floor_raster_crs=CRS_CODE,
        ocean_floor_raster_resolution=res,
        ocean_floor_raster_bbox=bbox,
        seed=5,
        max_amplitude=250.0,
        ocean_mask_gpkg=ocean_gpkg,
        ocean_mask_layer="water_bodies",
        coastal_taper_width_m=150_000.0,
        coastal_taper_power=1.5,
        coastal_headland_variation=0.0,
        n_workers=1,
    )
    with rasterio.open(steep_path) as ds_s, rasterio.open(wide_path) as ds_w:
        arr_s = np.asarray(ds_s.read(1), dtype=np.float32)
        arr_w = np.asarray(ds_w.read(1), dtype=np.float32)
    assert float(np.mean(arr_w[:, 10:20])) < float(np.mean(arr_s[:, 10:20]))


def test_floodplain_deposition_prevents_raised_riverbed_ridges() -> None:
    h, w = 20, 24
    volume = np.zeros((N_Z, h, w), dtype=np.uint8)
    # Tall western mountain draining onto a gently graded eastern lowland plain -> ocean edge.
    surface = np.full((h, w), 100.0, dtype=np.float32)
    surface[:, :5] = 2_000.0
    surface[:, 5] = 600.0
    surface[:, 6:] = np.linspace(18.0, 0.0, w - 6, dtype=np.float32)[None, :]
    for r in range(h):
        for c in range(w):
            top_k = max(0, int((surface[r, c] + 5_000.0) // Z_RES) - 1)
            volume[: top_k + 1, r, c] = _ROCK_SEDIMENTARY
    sink = np.zeros((h, w), dtype=np.bool_)
    sink[:, -1] = True
    precip = np.ones((h, w), dtype=np.float32)

    cur_vol = volume
    cur_surf = surface.copy()
    for _ in range(5):
        cur_vol, cur_surf, _fa = _make_erosion_step(
            cur_vol,
            cur_surf,
            sink,
            precip,
            XY_RES,
            Z_RES,
            dt_step=0.25,
            erosion_k_by_rock=_DEFAULT_EROSION_EPOCH_K,
            hillslope_diffusivity_m2=0.0,
            deposition_slope_deg=0.6,
            sediment_deposition_frac=0.35,
            talus_relaxation_passes=0,
            deposit_regolith=True,
        )
    # On the lowland plain (cols 10..21, past the mountain-front apron), alluvial
    # deposition should spread smoothly without piling into raised 1-pixel ridges.
    plain = cur_surf[2:-2, 10:-2]
    dep_mask = plain > surface[2:-2, 10:-2] + np.float32(0.5)
    assert bool(np.any(dep_mask))
    padded = np.pad(cur_surf, 1, mode="edge")
    local_mean = np.zeros((h, w), dtype=np.float32)
    for dr in range(3):
        for dc in range(3):
            local_mean += padded[dr : dr + h, dc : dc + w]
    local_mean /= np.float32(9.0)
    excess = plain - local_mean[2:-2, 10:-2]
    assert float(np.max(excess[dep_mask])) < 6.0
