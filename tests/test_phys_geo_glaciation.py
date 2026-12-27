"""Unit tests for glaciation helper functions."""

from pathlib import Path
from typing import Literal

import geopandas as gpd  # type: ignore[import-untyped]
import numpy as np
import pytest
import rasterio  # type: ignore[import-untyped]
from pyproj import CRS
from rasterio.transform import from_origin  # type: ignore[import-untyped]
from shapely.geometry import LineString, Polygon  # type: ignore[import-untyped]

from wfrp_mapping_code.phys_geo_sim_functions import (
    _DEFAULT_GLACIAL_SCOUR_ERODIBILITY,
    _ROCK_METAMORPHIC,
    _ROCK_REGOLITH,
    _ROCK_SEDIMENTARY,
    _ROCK_VOLCANIC,
    _apply_drumlin_kettle_crop,
    _apply_glacial_scour_crop,
    _apply_moraine_outwash_crop,
    _build_ice_flow_field,
    _eval_flow_aligned_noise,
    _load_glacial_epoch,
    _surface_from_geology_volume,
    _sync_glacial_geology_crop,
    _tile_coordinate_grid,
    _warp_glacial_margin_distances,
    _write_float32_raster,
    _write_geology_volume,
    glacierize,
)

CRS_CODE = "EPSG:3857"
XY_RES = 5_000
Z_RES = 100
N_Z = 150
HEIGHT = 24
WIDTH = 24
CELL_M = float(XY_RES)


def _transform() -> rasterio.Affine:
    return from_origin(0.0, float(HEIGHT * XY_RES), float(XY_RES), float(XY_RES))


def _square(minx: float, miny: float, size: float) -> Polygon:
    return Polygon(
        [
            (minx, miny),
            (minx + size, miny),
            (minx + size, miny + size),
            (minx, miny + size),
        ]
    )


def _write_glacial_gpkg(
    path: Path,
    rows: list[dict[str, object]],
    crs: str | None = CRS_CODE,
) -> None:
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)
    gdf.to_file(path, layer="glacial_province", driver="GPKG")


def _plane_volume(rock: int, top_k: int = 60) -> np.ndarray:
    volume = np.zeros((N_Z, HEIGHT, WIDTH), dtype=np.uint8)
    volume[: top_k + 1, :, :] = rock
    return volume


def _write_geology(path: Path, volume: np.ndarray) -> None:
    _write_geology_volume(path, volume, CRS.from_user_input(CRS_CODE), _transform())


def _south_flow(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    vx = np.zeros((height, width), dtype=np.float32)
    vy = np.full((height, width), -1.0, dtype=np.float32)
    return vx, vy


def test_load_glacial_epoch_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _load_glacial_epoch(tmp_path / "missing.gpkg", "glacial_province", 1)


def test_load_glacial_epoch_filters_and_validates(tmp_path: Path) -> None:
    path = tmp_path / "glacial.gpkg"
    _write_glacial_gpkg(
        path,
        [
            {
                "glaciation_epoch": 1,
                "geometry": _square(0.0, 0.0, 20_000.0),
            },
            {
                "glaciation_epoch": 2,
                "geometry": _square(30_000.0, 0.0, 10_000.0),
            },
        ],
    )
    epoch = _load_glacial_epoch(path, "glacial_province", 1)
    assert len(epoch) == 1
    assert int(epoch.loc[0, "glaciation_epoch"]) == 1
    empty = _load_glacial_epoch(path, "glacial_province", 9)
    assert empty.empty

    missing_crs = tmp_path / "no_crs.gpkg"
    _write_glacial_gpkg(
        missing_crs,
        [{"glaciation_epoch": 1, "geometry": _square(0.0, 0.0, 5_000.0)}],
        crs=None,
    )
    with pytest.raises(ValueError, match="CRS"):
        _load_glacial_epoch(missing_crs, "glacial_province", 1)

    bad_geom = tmp_path / "bad_geom.gpkg"
    _write_glacial_gpkg(
        bad_geom,
        [
            {
                "glaciation_epoch": 1,
                "geometry": LineString([(0.0, 0.0), (1_000.0, 0.0)]),
            }
        ],
    )
    with pytest.raises(ValueError, match="Polygon"):
        _load_glacial_epoch(bad_geom, "glacial_province", 1)


def test_build_ice_flow_field_unit_advance_and_margin_fan() -> None:
    height, width = 21, 21
    grid_x, grid_y = _tile_coordinate_grid(
        0.0,
        float(height * XY_RES),
        CELL_M,
        0,
        height,
        0,
        width,
    )
    surf = np.full((height, width), 400.0, dtype=np.float32)
    inside = np.zeros((height, width), dtype=np.bool_)
    inside[3:18, 3:18] = True
    dist_in = np.zeros((height, width), dtype=np.float32)
    rows, cols = np.indices((height, width))
    dist_in[inside] = (
        np.minimum.reduce(
            [
                rows[inside] - 3,
                17 - rows[inside],
                cols[inside] - 3,
                17 - cols[inside],
            ]
        ).astype(np.float32)
        * np.float32(CELL_M)
    )
    vx, vy = _build_ice_flow_field(
        surf,
        inside,
        dist_in,
        grid_x,
        grid_y,
        advance_deg=180.0,
        cell_size_m=CELL_M,
        margin_spread_weight=0.85,
        topo_steer_weight=0.0,
        seed=4,
    )
    speed = np.hypot(vx, vy)
    assert np.allclose(speed, 1.0, atol=1.0e-5)
    assert float(np.mean(vy[inside])) < 0.0

    south_margin = inside & (rows == 17)
    assert float(np.mean(vy[south_margin])) < 0.0
    west_margin = inside & (cols == 3)
    east_margin = inside & (cols == 17)
    assert float(np.mean(vx[west_margin])) < float(np.mean(vx[east_margin]))


def test_eval_flow_aligned_noise_modes_and_range() -> None:
    height, width = 16, 16
    grid_x, grid_y = _tile_coordinate_grid(
        0.0,
        float(height * XY_RES),
        CELL_M,
        0,
        height,
        0,
        width,
    )
    vx, vy = _south_flow(height, width)
    modes: tuple[Literal["perlin", "ridged", "worley_f1"], ...] = (
        "perlin",
        "ridged",
        "worley_f1",
    )
    for mode in modes:
        noise = _eval_flow_aligned_noise(
            grid_x,
            grid_y,
            vx,
            vy,
            frequency=3.5e-5,
            anisotropy=4.0,
            mode=mode,
            seed=8,
        )
        assert noise.shape == (height, width)
        assert noise.dtype == np.float32
        assert float(np.min(noise)) >= 0.0
        assert float(np.max(noise)) <= 1.0
    with pytest.raises(ValueError):
        _eval_flow_aligned_noise(
            grid_x,
            grid_y,
            vx,
            vy,
            frequency=3.5e-5,
            anisotropy=0.5,
            mode="perlin",
            seed=8,
        )


def _scour_volume_for_rock(rock: int) -> tuple[float, np.ndarray]:
    volume = _plane_volume(rock)
    surf = _surface_from_geology_volume(volume, Z_RES)
    sink = np.zeros((HEIGHT, WIDTH), dtype=np.bool_)
    inside = np.zeros((HEIGHT, WIDTH), dtype=np.bool_)
    inside[4:20, 4:20] = True
    d_norm = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    d_norm[inside] = 0.8
    grid_x, grid_y = _tile_coordinate_grid(
        0.0,
        float(HEIGHT * XY_RES),
        CELL_M,
        0,
        HEIGHT,
        0,
        WIDTH,
    )
    vx, vy = _south_flow(HEIGHT, WIDTH)
    scoured = _apply_glacial_scour_crop(
        volume,
        surf,
        sink,
        inside,
        d_norm,
        grid_x,
        grid_y,
        vx,
        vy,
        intensity=1.0,
        scour_depth_m=180.0,
        trough_depth_m=220.0,
        scour_anisotropy=4.5,
        smoothing_passes=0,
        scour_erodibility_by_rock=_DEFAULT_GLACIAL_SCOUR_ERODIBILITY,
        geology_xy_resolution=XY_RES,
        geology_z_resolution=Z_RES,
        seed=2,
        n_workers=1,
        tile_size=None,
    )
    return scoured, surf


def test_apply_glacial_scour_crop_rock_erodibility() -> None:
    sed_vol, sed_surf = _scour_volume_for_rock(_ROCK_SEDIMENTARY)
    meta_vol, meta_surf = _scour_volume_for_rock(_ROCK_METAMORPHIC)
    reg_vol, _reg_surf = _scour_volume_for_rock(_ROCK_REGOLITH)
    assert sed_vol > 0.0
    assert reg_vol > sed_vol > meta_vol
    before = float(_surface_from_geology_volume(_plane_volume(_ROCK_SEDIMENTARY), Z_RES)[12, 12])
    assert float(sed_surf[12, 12]) < before
    assert float(meta_surf[12, 12]) > float(sed_surf[12, 12])


def test_apply_drumlin_kettle_crop_signed_delta() -> None:
    surf = np.full((HEIGHT, WIDTH), 500.0, dtype=np.float32)
    sink = np.zeros((HEIGHT, WIDTH), dtype=np.bool_)
    inside = np.ones((HEIGHT, WIDTH), dtype=np.bool_)
    d_norm = np.full((HEIGHT, WIDTH), 0.35, dtype=np.float32)
    grid_x, grid_y = _tile_coordinate_grid(
        0.0,
        float(HEIGHT * XY_RES),
        CELL_M,
        0,
        HEIGHT,
        0,
        WIDTH,
    )
    vx, vy = _south_flow(HEIGHT, WIDTH)
    before = surf.copy()
    delta = _apply_drumlin_kettle_crop(
        surf,
        sink,
        inside,
        d_norm,
        grid_x,
        grid_y,
        vx,
        vy,
        intensity=1.0,
        drumlin_height_m=45.0,
        kettle_depth_m=35.0,
        drumlin_anisotropy=4.0,
        seed=5,
    )
    assert delta.shape == surf.shape
    assert np.allclose(surf, before + delta)
    assert float(np.max(delta)) > 0.0
    assert float(np.min(delta)) < 0.0


def test_apply_moraine_outwash_crop_mass_cap_and_apron() -> None:
    surf = np.full((HEIGHT, WIDTH), 300.0, dtype=np.float32)
    sink = np.zeros((HEIGHT, WIDTH), dtype=np.bool_)
    inside = np.zeros((HEIGHT, WIDTH), dtype=np.bool_)
    inside[6:18, 6:18] = True
    dist_in = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    dist_out = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    rows, cols = np.indices((HEIGHT, WIDTH))
    dist_in[inside] = (
        np.minimum.reduce(
            [
                rows[inside] - 6,
                17 - rows[inside],
                cols[inside] - 6,
                17 - cols[inside],
            ]
        ).astype(np.float32)
        * np.float32(CELL_M)
    )
    dist_out[~inside] = (
        np.minimum(
            np.minimum(np.abs(rows[~inside] - 6), np.abs(rows[~inside] - 17)),
            np.minimum(np.abs(cols[~inside] - 6), np.abs(cols[~inside] - 17)),
        ).astype(np.float32)
        * np.float32(CELL_M)
    )
    grid_x, grid_y = _tile_coordinate_grid(
        0.0,
        float(HEIGHT * XY_RES),
        CELL_M,
        0,
        HEIGHT,
        0,
        WIDTH,
    )
    before = surf.copy()
    dep = _apply_moraine_outwash_crop(
        surf,
        sink,
        inside,
        dist_in,
        dist_out,
        grid_x,
        grid_y,
        intensity=1.0,
        moraine_height_m=110.0,
        moraine_belt_width_m=20_000.0,
        moraine_n_bands=2,
        outwash_width_m=15_000.0,
        outwash_thickness_m=45.0,
        scoured_volume_m3=1.0e12,
        cell_size_m=CELL_M,
        seed=6,
    )
    assert float(np.min(dep)) >= 0.0
    assert float(np.max(dep[inside])) > 0.0
    assert float(np.max(dep[~inside])) > 0.0
    assert np.allclose(surf, before + dep)

    capped_surf = before.copy()
    capped = _apply_moraine_outwash_crop(
        capped_surf,
        sink,
        inside,
        dist_in,
        dist_out,
        grid_x,
        grid_y,
        intensity=1.0,
        moraine_height_m=110.0,
        moraine_belt_width_m=20_000.0,
        moraine_n_bands=2,
        outwash_width_m=15_000.0,
        outwash_thickness_m=45.0,
        scoured_volume_m3=1.0e6,
        cell_size_m=CELL_M,
        seed=6,
    )
    raw_vol = float(np.sum(dep)) * (CELL_M ** 2)
    cap_vol = float(np.sum(capped)) * (CELL_M ** 2)
    assert raw_vol > 1.25e6
    assert cap_vol == pytest.approx(1.25e6, rel=1.0e-5)


def test_sync_glacial_geology_crop_scour_and_deposit() -> None:
    volume = _plane_volume(_ROCK_SEDIMENTARY, top_k=60)
    before = _surface_from_geology_volume(volume, Z_RES)
    after = before.copy()
    after[4, 4] = before[4, 4] - 250.0
    after[8, 8] = before[8, 8] + 250.0
    untouched = volume[:, 12, 12].copy()
    _sync_glacial_geology_crop(volume, before, after, Z_RES)
    assert int(volume[60, 4, 4]) == 0
    assert int(volume[62, 8, 8]) == _ROCK_REGOLITH
    assert np.array_equal(volume[:, 12, 12], untouched)


def test_glacierize_copy_through_and_ocean_pin(tmp_path: Path) -> None:
    geology_in = tmp_path / "geology_in.tif"
    geology_empty = tmp_path / "geology_empty.tif"
    geology_zero = tmp_path / "geology_zero.tif"
    geology_out = tmp_path / "geology_out.tif"
    surface_in = tmp_path / "surface_in.tif"
    surface_empty = tmp_path / "surface_empty.tif"
    surface_zero = tmp_path / "surface_zero.tif"
    surface_out = tmp_path / "surface_out.tif"
    glacial_path = tmp_path / "glacial.gpkg"
    ocean_path = tmp_path / "ocean.gpkg"

    volume = _plane_volume(_ROCK_SEDIMENTARY)
    _write_geology(geology_in, volume)
    surface = _surface_from_geology_volume(volume, Z_RES)
    _write_float32_raster(
        surface_in,
        surface,
        CRS.from_user_input(CRS_CODE),
        _transform(),
    )
    _write_glacial_gpkg(
        glacial_path,
        [{"glaciation_epoch": 2, "geometry": _square(20_000.0, 20_000.0, 40_000.0)}],
    )
    ocean = gpd.GeoDataFrame(
        {"Type": ["ocean"], "geometry": [_square(0.0, 0.0, 15_000.0)]},
        geometry="geometry",
        crs=CRS_CODE,
    )
    ocean.to_file(ocean_path, layer="water_bodies", driver="GPKG")

    glacierize(
        glacial_province_gpkg=glacial_path,
        glacial_province_layer="glacial_province",
        glaciation_epoch=1,
        input_geology_raster_path=geology_in,
        output_geology_raster_path=geology_empty,
        geology_z_resolution=Z_RES,
        seed=1,
        input_surface_raster_path=surface_in,
        output_surface_raster_path=surface_empty,
        ocean_mask_gpkg=ocean_path,
        ocean_mask_layer="water_bodies",
        n_workers=1,
        verbose=False,
    )
    glacierize(
        glacial_province_gpkg=glacial_path,
        glacial_province_layer="glacial_province",
        glaciation_epoch=2,
        input_geology_raster_path=geology_in,
        output_geology_raster_path=geology_zero,
        geology_z_resolution=Z_RES,
        seed=1,
        input_surface_raster_path=surface_in,
        output_surface_raster_path=surface_zero,
        ocean_mask_gpkg=ocean_path,
        ocean_mask_layer="water_bodies",
        intensity=0.0,
        n_workers=1,
        verbose=False,
    )
    with rasterio.open(geology_in) as src:
        original_vol = src.read()
    with rasterio.open(geology_empty) as src:
        assert np.array_equal(src.read(), original_vol)
    with rasterio.open(geology_zero) as src:
        assert np.array_equal(src.read(), original_vol)
    with rasterio.open(surface_in) as src:
        original_surf = src.read(1)
    with rasterio.open(surface_empty) as src:
        assert np.allclose(src.read(1), original_surf)
    with rasterio.open(surface_zero) as src:
        assert np.allclose(src.read(1), original_surf)

    glacierize(
        glacial_province_gpkg=glacial_path,
        glacial_province_layer="glacial_province",
        glaciation_epoch=2,
        input_geology_raster_path=geology_in,
        output_geology_raster_path=geology_out,
        geology_z_resolution=Z_RES,
        seed=1,
        input_surface_raster_path=surface_in,
        output_surface_raster_path=surface_out,
        ocean_mask_gpkg=ocean_path,
        ocean_mask_layer="water_bodies",
        intensity=1.0,
        n_workers=1,
        verbose=False,
    )
    with rasterio.open(surface_out) as src:
        glaciated = src.read(1)
    # Ocean polygon covers the south-west 3x3 cells of this north-up grid.
    assert np.allclose(glaciated[-3:, :3], original_surf[-3:, :3])


def test_warp_glacial_margin_distances_warps_boundary_finitely() -> None:
    height, width = 32, 32
    grid_x, grid_y = _tile_coordinate_grid(
        0.0,
        float(height * XY_RES),
        CELL_M,
        0,
        height,
        0,
        width,
    )
    inside = np.zeros((height, width), dtype=np.bool_)
    inside[:16, :] = True
    rows = np.arange(height, dtype=np.float32)[:, None]
    dist_in = np.where(inside, (16.0 - rows) * CELL_M, 0.0).astype(np.float32)
    dist_out = np.where(~inside, (rows - 15.0) * CELL_M, 0.0).astype(np.float32)
    dist_in = np.broadcast_to(dist_in, (height, width)).copy()
    dist_out = np.broadcast_to(dist_out, (height, width)).copy()

    w_in, w_dist_in, w_dist_out, w_d_norm = _warp_glacial_margin_distances(
        inside,
        dist_in,
        dist_out,
        grid_x,
        grid_y,
        cell_size_m=CELL_M,
        margin_warp_amplitude_m=30_000.0,
        seed=7,
    )
    assert np.all(np.isfinite(w_dist_in))
    assert np.all(np.isfinite(w_dist_out))
    assert float(np.min(w_d_norm)) >= 0.0
    assert float(np.max(w_d_norm)) <= 1.0 + 1e-5
    # Warped boundary should differ from the straight horizontal row-16 cut.
    assert not np.array_equal(w_in, inside)


def test_scour_base_level_floor_and_mountain_planation() -> None:
    # Lowland at 120 m stays floored at scour_base_level_m (30 m), while a
    # 2,400 m peak loses significant protruding relief.
    volume = _plane_volume(_ROCK_SEDIMENTARY, top_k=51)
    surf = np.full((HEIGHT, WIDTH), 120.0, dtype=np.float32)
    surf[10:14, 10:14] = 2_400.0
    sink = np.zeros((HEIGHT, WIDTH), dtype=np.bool_)
    inside = np.ones((HEIGHT, WIDTH), dtype=np.bool_)
    d_norm = np.full((HEIGHT, WIDTH), 0.8, dtype=np.float32)
    grid_x, grid_y = _tile_coordinate_grid(
        0.0,
        float(HEIGHT * XY_RES),
        CELL_M,
        0,
        HEIGHT,
        0,
        WIDTH,
    )
    vx, vy = _south_flow(HEIGHT, WIDTH)
    _apply_glacial_scour_crop(
        volume,
        surf,
        sink,
        inside,
        d_norm,
        grid_x,
        grid_y,
        vx,
        vy,
        intensity=1.0,
        scour_depth_m=180.0,
        trough_depth_m=220.0,
        scour_anisotropy=4.5,
        smoothing_passes=0,
        scour_erodibility_by_rock=_DEFAULT_GLACIAL_SCOUR_ERODIBILITY,
        geology_xy_resolution=XY_RES,
        geology_z_resolution=Z_RES,
        seed=3,
        scour_base_level_m=30.0,
        planation_frac=0.45,
    )
    assert float(np.min(surf)) >= 30.0 - 1e-3
    assert float(np.mean(surf[10:14, 10:14])) < 1_500.0


def test_sync_glacial_geology_subvoxel_regolith_paint() -> None:
    volume = _plane_volume(_ROCK_SEDIMENTARY, top_k=60)
    before = _surface_from_geology_volume(volume, Z_RES)
    after = before.copy()
    # +40 m till (< 100 m voxel slice) should still paint top slice as regolith.
    after[6, 6] = before[6, 6] + 40.0
    # +5 m (< 15 m threshold) should remain sedimentary.
    after[8, 8] = before[8, 8] + 5.0
    _sync_glacial_geology_crop(
        volume,
        before,
        after,
        Z_RES,
        regolith_paint_threshold_m=15.0,
    )
    assert int(volume[60, 6, 6]) == _ROCK_REGOLITH
    assert int(volume[60, 8, 8]) == _ROCK_SEDIMENTARY


def test_glacial_smoothing_preserves_volcanic_cones_over_sedimentary() -> None:
    def _peak_after_smoothing(rock: int) -> float:
        volume = _plane_volume(rock, top_k=52)
        surf = np.full((HEIGHT, WIDTH), 200.0, dtype=np.float32)
        surf[11:13, 11:13] = 1_400.0
        sink = np.zeros((HEIGHT, WIDTH), dtype=np.bool_)
        inside = np.ones((HEIGHT, WIDTH), dtype=np.bool_)
        d_norm = np.full((HEIGHT, WIDTH), 0.7, dtype=np.float32)
        grid_x, grid_y = _tile_coordinate_grid(
            0.0,
            float(HEIGHT * XY_RES),
            CELL_M,
            0,
            HEIGHT,
            0,
            WIDTH,
        )
        vx, vy = _south_flow(HEIGHT, WIDTH)
        _apply_glacial_scour_crop(
            volume,
            surf,
            sink,
            inside,
            d_norm,
            grid_x,
            grid_y,
            vx,
            vy,
            intensity=1.0,
            scour_depth_m=0.0,
            trough_depth_m=0.0,
            scour_anisotropy=4.5,
            smoothing_passes=25,
            scour_erodibility_by_rock=_DEFAULT_GLACIAL_SCOUR_ERODIBILITY,
            geology_xy_resolution=XY_RES,
            geology_z_resolution=Z_RES,
            seed=9,
            scour_base_level_m=105.0,
            planation_frac=0.0,
        )
        return float(np.max(surf[11:13, 11:13]))

    volc_peak = _peak_after_smoothing(_ROCK_VOLCANIC)
    sed_peak = _peak_after_smoothing(_ROCK_SEDIMENTARY)
    assert volc_peak > sed_peak + 150.0


def test_build_ice_flow_field_multi_dome_validation_and_fanning() -> None:
    height, width = 24, 36
    grid_x, grid_y = _tile_coordinate_grid(
        0.0,
        float(height * XY_RES),
        CELL_M,
        0,
        height,
        0,
        width,
    )
    surf = np.full((height, width), 300.0, dtype=np.float32)
    inside = np.zeros((height, width), dtype=np.bool_)
    inside[2:22, 2:34] = True
    rows, cols = np.indices((height, width))
    dist_in = np.zeros((height, width), dtype=np.float32)
    dist_in[inside] = (
        np.minimum.reduce(
            [
                rows[inside] - 2,
                21 - rows[inside],
                cols[inside] - 2,
                33 - cols[inside],
            ]
        ).astype(np.float32)
        * np.float32(CELL_M)
    )
    vx1, _vy1 = _build_ice_flow_field(
        surf,
        inside,
        dist_in,
        grid_x,
        grid_y,
        advance_deg=180.0,
        cell_size_m=CELL_M,
        margin_spread_weight=0.5,
        topo_steer_weight=0.0,
        seed=11,
        n_domes=1,
    )
    vx3, vy3 = _build_ice_flow_field(
        surf,
        inside,
        dist_in,
        grid_x,
        grid_y,
        advance_deg=180.0,
        cell_size_m=CELL_M,
        margin_spread_weight=0.5,
        topo_steer_weight=0.0,
        seed=11,
        n_domes=3,
    )
    assert np.allclose(np.hypot(vx3, vy3), 1.0, atol=1.0e-5)
    assert not np.allclose(vx1[inside], vx3[inside])
    with pytest.raises(ValueError, match="n_domes"):
        _build_ice_flow_field(
            surf,
            inside,
            dist_in,
            grid_x,
            grid_y,
            advance_deg=180.0,
            cell_size_m=CELL_M,
            margin_spread_weight=0.5,
            topo_steer_weight=0.0,
            seed=11,
            n_domes=0,
        )


def test_eval_flow_aligned_noise_rotates_with_local_flow() -> None:
    height, width = 20, 20
    grid_x, grid_y = _tile_coordinate_grid(
        0.0,
        float(height * XY_RES),
        CELL_M,
        0,
        height,
        0,
        width,
    )
    vx_s, vy_s = _south_flow(height, width)
    vx_e = np.ones((height, width), dtype=np.float32)
    vy_e = np.zeros((height, width), dtype=np.float32)
    ns = _eval_flow_aligned_noise(
        grid_x,
        grid_y,
        vx_s,
        vy_s,
        frequency=3.0e-5,
        anisotropy=4.5,
        mode="perlin",
        seed=12,
    )
    ne = _eval_flow_aligned_noise(
        grid_x,
        grid_y,
        vx_e,
        vy_e,
        frequency=3.0e-5,
        anisotropy=4.5,
        mode="perlin",
        seed=12,
    )
    assert float(np.min(ne)) >= 0.0 and float(np.max(ne)) <= 1.0
    assert not np.allclose(ns, ne)
