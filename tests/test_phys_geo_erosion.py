"""Unit tests for erosion-epoch helper functions."""

from pathlib import Path

import numpy as np
import pytest
import rasterio  # type: ignore[import-untyped]
from pyproj import CRS
from rasterio.transform import from_origin  # type: ignore[import-untyped]

from wfrp_mapping_code.phys_geo_sim_functions import (
    _DEFAULT_EROSION_EPOCH_K,
    _ROCK_METAMORPHIC,
    _ROCK_REGOLITH,
    _ROCK_SEDIMENTARY,
    _ROCK_VOLCANIC,
    _build_spatial_k_multiplier,
    _compress_regolith,
    _make_erosion_step,
    _orographic_advection_kernel,
    _sample_wind_azimuth,
    _set_erosion_climate,
    _surface_from_geology_volume,
    _write_float32_raster,
    _write_geology_volume,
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
    # West-to-east downhill plane so interior cells have a receiver.
    cols = np.arange(WIDTH, dtype=np.float32)
    surface = surface - cols[None, :] * np.float32(8.0)
    sink = np.zeros((HEIGHT, WIDTH), dtype=np.bool_)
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
    assert np.all(compacted[49, :, :] == _ROCK_SEDIMENTARY)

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
