"""Unit tests for volcanism helper functions."""

from pathlib import Path

import geopandas as gpd  # type: ignore[import-untyped]
import numpy as np
import pytest
import rasterio  # type: ignore[import-untyped]
from rasterio.transform import from_origin  # type: ignore[import-untyped]
from shapely.geometry import LineString, Polygon  # type: ignore[import-untyped]

from wfrp_mapping_code.phys_geo_sim_functions import (
    _ROCK_AIR,
    _ROCK_METAMORPHIC,
    _ROCK_SEDIMENTARY,
    _ROCK_VOLCANIC,
    _apply_thermal_dome_crop,
    _build_volcanic_edifice_crop,
    _crop_province_window,
    _emplace_subsurface_intrusion_crop,
    _load_magmatic_epoch,
    _punch_feeder_conduits_crop,
    _select_volcanic_vents,
    _spread_lava_flow_crop,
    _sync_volcanic_surface_crop,
    _tile_coordinate_grid,
)

CRS = "EPSG:3857"
CELL_M = 1_000.0
Z_RES = 100
N_Z = 20
FLOOR_M = -5_000.0


def _write_province_gpkg(
    path: Path,
    rows: list[dict[str, object]],
    crs: str | None = CRS,
) -> None:
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)
    gdf.to_file(path, layer="magmatic_provinces", driver="GPKG")


def _square(minx: float, miny: float, size: float) -> Polygon:
    return Polygon(
        [
            (minx, miny),
            (minx + size, miny),
            (minx + size, miny + size),
            (minx, miny + size),
        ]
    )


def _solid_column_volume(
    height: int,
    width: int,
    top_k: int,
    rock: int = _ROCK_SEDIMENTARY,
) -> np.ndarray:
    volume = np.zeros((N_Z, height, width), dtype=np.uint8)
    volume[: top_k + 1, :, :] = rock
    return volume


def test_load_magmatic_epoch_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _load_magmatic_epoch(tmp_path / "missing.gpkg", "magmatic_provinces", 1)


def test_load_magmatic_epoch_filters_and_validates(tmp_path: Path) -> None:
    path = tmp_path / "provinces.gpkg"
    _write_province_gpkg(
        path,
        [
            {
                "province_name": "keep",
                "province_type": " hotspot ",
                "volc_epoch": 1,
                "intensity": 1.2,
                "geometry": _square(0.0, 0.0, 10_000.0),
            },
            {
                "province_name": "skip",
                "province_type": "hotspot",
                "volc_epoch": 2,
                "intensity": 1.0,
                "geometry": _square(20_000.0, 0.0, 10_000.0),
            },
        ],
    )
    loaded = _load_magmatic_epoch(path, "magmatic_provinces", 1)
    assert list(loaded["province_name"]) == ["keep"]
    assert list(loaded.index) == [0]


def test_load_magmatic_epoch_empty_epoch_returns_empty(tmp_path: Path) -> None:
    path = tmp_path / "provinces.gpkg"
    _write_province_gpkg(
        path,
        [
            {
                "province_name": "later",
                "province_type": "hotspot",
                "volc_epoch": 2,
                "intensity": 1.0,
                "geometry": _square(0.0, 0.0, 10_000.0),
            }
        ],
    )
    loaded = _load_magmatic_epoch(path, "magmatic_provinces", 1)
    assert loaded.empty


def test_load_magmatic_epoch_rejects_bad_rows(tmp_path: Path) -> None:
    path = tmp_path / "bad.gpkg"
    _write_province_gpkg(
        path,
        [
            {
                "province_name": "bad",
                "province_type": "plume",
                "volc_epoch": 1,
                "intensity": 1.0,
                "geometry": _square(0.0, 0.0, 10_000.0),
            }
        ],
    )
    with pytest.raises(ValueError, match="Unknown province_type"):
        _load_magmatic_epoch(path, "magmatic_provinces", 1)

    path.unlink()
    _write_province_gpkg(
        path,
        [
            {
                "province_name": "bad",
                "province_type": "hotspot",
                "volc_epoch": 1,
                "intensity": 0.0,
                "geometry": _square(0.0, 0.0, 10_000.0),
            }
        ],
    )
    with pytest.raises(ValueError, match="intensity"):
        _load_magmatic_epoch(path, "magmatic_provinces", 1)

    path.unlink()
    _write_province_gpkg(
        path,
        [
            {
                "province_name": "bad",
                "province_type": "hotspot",
                "volc_epoch": 1,
                "intensity": 1.0,
                "geometry": LineString([(0.0, 0.0), (1.0, 1.0)]),
            }
        ],
    )
    with pytest.raises(ValueError, match="Polygon"):
        _load_magmatic_epoch(path, "magmatic_provinces", 1)


def test_load_magmatic_epoch_missing_crs_or_columns(tmp_path: Path) -> None:
    path = tmp_path / "nocrs.gpkg"
    _write_province_gpkg(
        path,
        [
            {
                "province_name": "a",
                "province_type": "hotspot",
                "volc_epoch": 1,
                "intensity": 1.0,
                "geometry": _square(0.0, 0.0, 10_000.0),
            }
        ],
        crs=None,
    )
    with pytest.raises(ValueError, match="CRS"):
        _load_magmatic_epoch(path, "magmatic_provinces", 1)

    path = tmp_path / "nocols.gpkg"
    gdf = gpd.GeoDataFrame(
        {"name": ["a"], "geometry": [_square(0.0, 0.0, 10_000.0)]},
        crs=CRS,
    )
    gdf.to_file(path, layer="magmatic_provinces", driver="GPKG")
    with pytest.raises(ValueError, match="required columns"):
        _load_magmatic_epoch(path, "magmatic_provinces", 1)


def test_crop_province_window_builds_weight_and_rejects_bad_inputs() -> None:
    transform = from_origin(0.0, 20_000.0, CELL_M, CELL_M)
    geom = _square(4_000.0, 4_000.0, 8_000.0)
    r0, r1, c0, c1, grid_x, grid_y, inside, weight = _crop_province_window(
        geom,
        transform,
        (20, 20),
        margin_m=2_000.0,
    )
    assert r0 < r1 and c0 < c1
    assert grid_x.shape == inside.shape == weight.shape
    assert grid_y.shape == inside.shape
    assert np.all(weight[~inside] == 0.0)
    assert float(weight[inside].max()) > float(weight[inside].min())
    assert float(weight.max()) <= 1.0

    with pytest.raises(ValueError, match="margin_m"):
        _crop_province_window(geom, transform, (20, 20), margin_m=-1.0)
    bad = rasterio.Affine(CELL_M, 0.0, 0.0, 0.0, CELL_M, 20_000.0)
    with pytest.raises(ValueError, match="north-up"):
        _crop_province_window(geom, bad, (20, 20), margin_m=0.0)
    outside = _square(100_000.0, 100_000.0, 1_000.0)
    with pytest.raises(ValueError, match="outside"):
        _crop_province_window(outside, transform, (20, 20), margin_m=0.0)


def test_apply_thermal_dome_crop_shifts_column_and_surface() -> None:
    volume = _solid_column_volume(3, 3, top_k=9)
    surface = np.full((3, 3), -4_000.0, dtype=np.float32)
    dome = np.zeros((3, 3), dtype=np.float32)
    dome[1, 1] = 200.0
    before = volume[:, 1, 1].copy()
    _apply_thermal_dome_crop(volume, surface, dome, Z_RES)
    assert surface[1, 1] == pytest.approx(-3_800.0)
    assert surface[0, 0] == pytest.approx(-4_000.0)
    assert volume[0, 1, 1] == _ROCK_METAMORPHIC
    assert volume[1, 1, 1] == _ROCK_METAMORPHIC
    assert np.array_equal(volume[2:12, 1, 1], before[:10])
    assert np.all(volume[:, 0, 0] == _solid_column_volume(3, 3, 9)[:, 0, 0])


def test_emplace_subsurface_intrusion_crop_writes_volcanic_below_surface() -> None:
    volume = _solid_column_volume(2, 2, top_k=9)
    surface = np.full((2, 2), -4_000.0, dtype=np.float32)
    roof = np.full((2, 2), -4_200.0, dtype=np.float32)
    mask = np.array([[True, False], [False, False]])
    surface_before = surface.copy()
    _emplace_subsurface_intrusion_crop(
        volume,
        surface,
        roof,
        FLOOR_M,
        Z_RES,
        mask=mask,
    )
    assert np.array_equal(surface, surface_before)
    assert np.any(volume[:, 0, 0] == _ROCK_VOLCANIC)
    assert np.all(volume[:, 0, 1] == _solid_column_volume(2, 2, 9)[:, 0, 1])
    assert np.all(volume[10:, 0, 0] == _ROCK_AIR)


def test_select_volcanic_vents_respects_mask_spacing_and_seed() -> None:
    score = np.zeros((6, 6), dtype=np.float32)
    inside = np.zeros((6, 6), dtype=bool)
    inside[1:5, 1:5] = True
    score[2, 2] = 5.0
    score[2, 4] = 4.0
    score[4, 2] = 3.0
    first = _select_volcanic_vents(
        score,
        inside,
        count=2,
        min_spacing_m=1_500.0,
        cell_size_m=1_000.0,
        seed=7,
        jitter_frac=0.0,
    )
    second = _select_volcanic_vents(
        score,
        inside,
        count=2,
        min_spacing_m=1_500.0,
        cell_size_m=1_000.0,
        seed=7,
        jitter_frac=0.0,
    )
    assert first == second
    assert first[0] == (2, 2)
    assert len(first) == 2
    assert all(inside[row, col] for row, col in first)
    assert _select_volcanic_vents(score, inside, 0, 0.0, 1_000.0, 1) == []


def test_punch_feeder_conduits_crop_fills_center_and_skips_air() -> None:
    volume = _solid_column_volume(5, 5, top_k=9)
    volume[9, 2, 2] = _ROCK_AIR
    surface = np.full((5, 5), -4_000.0, dtype=np.float32)
    _punch_feeder_conduits_crop(
        volume,
        surface,
        [(2, 2)],
        conduit_radius_m=100.0,
        base_elev_m=FLOOR_M,
        cell_size_m=CELL_M,
        geology_z_resolution=Z_RES,
    )
    assert volume[0, 2, 2] == _ROCK_VOLCANIC
    assert volume[8, 2, 2] == _ROCK_VOLCANIC
    assert volume[9, 2, 2] == _ROCK_AIR
    assert volume[0, 0, 0] == _ROCK_SEDIMENTARY


def test_build_volcanic_edifice_crop_profiles() -> None:
    transform = from_origin(0.0, 10_000.0, CELL_M, CELL_M)
    grid_x, grid_y = _tile_coordinate_grid(0.0, 10_000.0, CELL_M, 0, 10, 0, 10)
    vent_xy = (float(grid_x[5, 5]), float(grid_y[5, 5]))
    shield = np.full((10, 10), 100.0, dtype=np.float32)
    _build_volcanic_edifice_crop(
        shield,
        grid_x,
        grid_y,
        vent_xy,
        height_m=200.0,
        radius_m=4_000.0,
        profile="shield",
        seed=1,
    )
    assert shield[5, 5] > 100.0
    assert shield[0, 0] == pytest.approx(100.0)

    maar = np.full((10, 10), 100.0, dtype=np.float32)
    _build_volcanic_edifice_crop(
        maar,
        grid_x,
        grid_y,
        vent_xy,
        height_m=80.0,
        radius_m=4_000.0,
        profile="maar",
        seed=1,
    )
    assert maar[5, 5] < 100.0

    unchanged = np.full((10, 10), 100.0, dtype=np.float32)
    _build_volcanic_edifice_crop(
        unchanged,
        grid_x,
        grid_y,
        vent_xy,
        height_m=0.0,
        radius_m=4_000.0,
        profile="cinder",
        seed=1,
    )
    assert np.all(unchanged == 100.0)

    with pytest.raises(ValueError, match="profile"):
        _build_volcanic_edifice_crop(
            unchanged,
            grid_x,
            grid_y,
            vent_xy,
            height_m=10.0,
            radius_m=4_000.0,
            profile="cone",  # type: ignore[arg-type]
            seed=1,
        )
    del transform


def test_spread_lava_flow_crop_runs_downhill_and_quenches() -> None:
    surface = np.array(
        [
            [40.0, 30.0, 20.0, 10.0],
            [40.0, 30.0, 20.0, -1.0],
            [40.0, 30.0, 20.0, 10.0],
            [40.0, 30.0, 20.0, 10.0],
        ],
        dtype=np.float32,
    )
    before = surface.copy()
    _spread_lava_flow_crop(
        surface,
        [(1, 0)],
        max_distance_m=5_000.0,
        max_thickness_m=5.0,
        volume_budget_m3=20_000_000.0,
        cell_size_m=1_000.0,
        cooling_slope_drop_m_per_km=0.0,
    )
    assert surface[1, 0] > before[1, 0]
    assert surface[1, 1] >= before[1, 1]
    assert surface[1, 3] == pytest.approx(before[1, 3])

    disabled = before.copy()
    _spread_lava_flow_crop(
        disabled,
        [(1, 0)],
        max_distance_m=0.0,
        max_thickness_m=5.0,
        volume_budget_m3=20_000_000.0,
        cell_size_m=1_000.0,
    )
    assert np.array_equal(disabled, before)


def test_sync_volcanic_surface_crop_raises_and_excavates() -> None:
    volume = _solid_column_volume(2, 2, top_k=9)
    before = np.full((2, 2), -4_000.0, dtype=np.float32)
    after = before.copy()
    after[0, 0] = -3_800.0
    after[0, 1] = -4_200.0
    after[1, 0] = -3_999.5
    _sync_volcanic_surface_crop(volume, before, after, Z_RES)
    assert volume[10, 0, 0] == _ROCK_VOLCANIC
    assert volume[11, 0, 0] == _ROCK_VOLCANIC
    assert volume[9, 0, 1] == _ROCK_AIR
    assert volume[8, 0, 1] == _ROCK_AIR
    assert volume[9, 1, 0] == _ROCK_SEDIMENTARY
