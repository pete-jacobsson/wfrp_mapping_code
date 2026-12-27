"""Build 20261227_uplift_review_notebook.ipynb."""

from __future__ import annotations

import json
from pathlib import Path

NOTEBOOK_PATH = Path("/workspaces/wfrp_mapping_code/20261227_uplift_review_notebook.ipynb")


def md(source: str) -> dict[str, object]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.strip("\n").splitlines(keepends=True),
    }


def code(source: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip("\n").splitlines(keepends=True),
    }


cells: list[dict[str, object]] = []

cells.append(
    md(
        """
# Tectonic uplift walkthrough

This notebook opens the black box of `elevate_geology` and `update_topography`.
It is a reading aid: each later cell isolates one component, states the equation
that component actually evaluates, and shows a small synthetic plot of what that
equation does.

The toy domain is 400 km × 400 km at 5 km geology resolution and 1 km topography
resolution. That is large enough for the default widths (tens to hundreds of km)
to appear, and small enough to recompute quickly.

Run the setup cell first. Later cells reuse those in-memory arrays.
"""
    )
)

cells.append(
    code(
        """
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from pyproj import CRS
from rasterio.transform import from_origin
from shapely.geometry import LineString, Polygon, box

import wfrp_mapping_code.phys_geo_sim_functions as pg

SEED = 7
XY_RES = 5_000
Z_RES = 100
TOPO_RES = 1_000
BBOX = (0.0, 0.0, 400_000.0, 400_000.0)
MINX, MINY, MAXX, MAXY = BBOX
HEIGHT = int((MAXY - MINY) / XY_RES)
WIDTH = int((MAXX - MINX) / XY_RES)
N_Z = 150
CRS_TOY = CRS.from_epsg(3857)
TRANSFORM = from_origin(MINX, MAXY, XY_RES, XY_RES)
TOPO_HEIGHT = int((MAXY - MINY) / TOPO_RES)
TOPO_WIDTH = int((MAXX - MINX) / TOPO_RES)
TOPO_TRANSFORM = from_origin(MINX, MAXY, TOPO_RES, TOPO_RES)
DATUM_M = 5_000.0
OUT_DIR = Path("/workspaces/wfrp_mapping_code/outputs/uplift_review")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ROCK_COLORS = ["#F2F2F2", "#E6D59B", "#8C6BB1", "#C84B31", "#66A68D"]
ROCK_CMAP = ListedColormap(ROCK_COLORS)
ROCK_NAMES = {0: "air", 1: "sedimentary", 2: "metamorphic", 3: "volcanic", 4: "regolith"}


def slice_top_m(k: int) -> float:
    return (k + 1) * Z_RES - DATUM_M


def make_volume(surface_m: np.ndarray) -> np.ndarray:
    volume = np.zeros((N_Z, HEIGHT, WIDTH), dtype=np.uint8)
    for k in range(N_Z):
        z_top = slice_top_m(k)
        if z_top <= 0.0:
            volume[k] = 2
        else:
            volume[k] = np.where(surface_m >= z_top, 1, 0)
    ocean = surface_m <= 0.0
    for k in range(N_Z):
        z_top = slice_top_m(k)
        if z_top <= 0.0:
            volume[k][ocean] = 2
        else:
            volume[k][ocean] = 0
    return volume


def write_geology(path: Path, volume: np.ndarray) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=HEIGHT,
        width=WIDTH,
        count=N_Z,
        dtype="uint8",
        crs=CRS_TOY.to_wkt(),
        transform=TRANSFORM,
    ) as dataset:
        dataset.write(volume)


def write_float_raster(path: Path, band: np.ndarray, transform, height, width) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs=CRS_TOY.to_wkt(),
        transform=transform,
    ) as dataset:
        dataset.write(np.asarray(band, dtype=np.float32), 1)


def write_int16_raster(path: Path, band: np.ndarray, transform, height, width) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="int16",
        crs=CRS_TOY.to_wkt(),
        transform=transform,
    ) as dataset:
        dataset.write(np.asarray(band, dtype=np.int16), 1)


def show_map(field, title, cmap="terrain", vmin=None, vmax=None, spines=None, quiver=None):
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    image = ax.imshow(
        field,
        origin="upper",
        extent=(MINX, MAXX, MINY, MAXY),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    if spines is not None:
        spines.plot(ax=ax, color="k", linewidth=1.2)
    if quiver is not None:
        vx, vy, step = quiver
        rows = np.arange(0, HEIGHT, step)
        cols = np.arange(0, WIDTH, step)
        xs = MINX + (cols + 0.5) * XY_RES
        ys = MAXY - (rows + 0.5) * XY_RES
        xx, yy = np.meshgrid(xs, ys)
        ax.quiver(xx, yy, vx[np.ix_(rows, cols)], vy[np.ix_(rows, cols)], color="k")
    ax.set_title(title)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    plt.show()


def show_section(volume, row, title):
    fig, ax = plt.subplots(figsize=(8.0, 3.4))
    ax.imshow(
        volume[:, row, :],
        origin="lower",
        aspect="auto",
        cmap=ROCK_CMAP,
        vmin=0,
        vmax=4,
        extent=(MINX, MAXX, -DATUM_M, -DATUM_M + N_Z * Z_RES),
    )
    ax.set_title(title)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("elevation (m)")
    fig.tight_layout()
    plt.show()


# Toy spines: one E-W master, one N-S branch, plus a second master used only
# by the province-bridge plot.
master = LineString([(40_000.0, 200_000.0), (360_000.0, 200_000.0)])
branch = LineString([(200_000.0, 200_000.0), (200_000.0, 330_000.0)])
second_master = LineString([(40_000.0, 330_000.0), (360_000.0, 330_000.0)])
spines = gpd.GeoDataFrame(
    {
        "spine_id": [1, 2],
        "parent_id": [-1, 1],
        "generation": [0, 1],
        "spine_name": ["toy_master", "toy_branch"],
        "uplift_epoch": [1, 1],
        "uplift_strength": [1.0, 0.7],
        "geometry": [master, branch],
    },
    crs=CRS_TOY,
)
spines["length_m"] = spines.geometry.length.astype(float)
province_spines = gpd.GeoDataFrame(
    {
        "spine_id": [1, 3],
        "parent_id": [-1, -1],
        "generation": [0, 0],
        "spine_name": ["toy_master", "toy_north"],
        "uplift_epoch": [1, 1],
        "uplift_strength": [1.0, 1.0],
        "geometry": [master, second_master],
    },
    crs=CRS_TOY,
)
province_spines["length_m"] = province_spines.geometry.length.astype(float)

# Land at 200 m, western ocean strip at -80 m, plus a gentle north-south tilt
# so drainage has a preferred direction.
xs = MINX + (np.arange(WIDTH) + 0.5) * XY_RES
ys = MAXY - (np.arange(HEIGHT) + 0.5) * XY_RES
xx, yy = np.meshgrid(xs, ys)
base_surface = 200.0 + 0.00015 * (yy - 200_000.0)
base_surface = np.where(xx < 50_000.0, -80.0, base_surface).astype(np.float32)
base_volume = make_volume(base_surface)

GEOLOGY_IN = OUT_DIR / "toy_base_geology.tif"
SPINE_GPKG = OUT_DIR / "toy_spines.gpkg"
SURFACE_IN = OUT_DIR / "toy_base_surface.tif"
OCEAN_GPKG = OUT_DIR / "toy_ocean.gpkg"
write_geology(GEOLOGY_IN, base_volume)
spines.to_file(SPINE_GPKG, layer="spines", driver="GPKG")
write_float_raster(SURFACE_IN, base_surface, TRANSFORM, HEIGHT, WIDTH)
ocean = gpd.GeoDataFrame(
    {
        "Type": ["ocean", "lake"],
        "geometry": [
            box(MINX, MINY, 50_000.0, MAXY),
            Polygon([(300_000.0, 40_000.0), (340_000.0, 40_000.0), (340_000.0, 80_000.0), (300_000.0, 80_000.0)]),
        ],
    },
    crs=CRS_TOY,
)
ocean.to_file(OCEAN_GPKG, layer="water_bodies", driver="GPKG")

print(f"grid={HEIGHT}x{WIDTH}  z_slices={N_Z}  toy files -> {OUT_DIR}")
show_map(base_surface, "Toy starting surface (m)", spines=spines)
show_section(base_volume, HEIGHT // 2, "Toy starting geology, east-west section at y = 200 km")
"""
    )
)

cells.append(
    md(
        """
# Dependencies of the two orchestrators

`elevate_geology` and `update_topography` do not invent the geology themselves.
They call the helpers below. Names starting with `_` are private module helpers.

## Shared I/O, grid, and runtime

| Dependency | What it does |
|---|---|
| `_configure_numba` | Sets the Numba thread count used by later `@njit` kernels. |
| `_validate_n_workers_tile_size` | Rejects `n_workers < 1` and a non-positive `tile_size`. |
| `_validate_geology_grid` | Checks that `grid_shape`, resolution, and bbox describe the same raster. |
| `_iter_xy_tiles` | Splits a 2D grid into `(row0, row1, col0, col1)` tiles. `tile_size=None` means one full-grid tile. |
| `_tile_bounds_m` | Converts a pixel tile into CRS metre bounds. |
| `_log_sim` | Optional timing / percentile printout. |
| `_read_geology_volume` | Loads the 3D `uint8` geology stack and checks CRS, bbox, xy resolution, and band count. |
| `_write_geology_volume` | Writes the updated 3D geology GeoTIFF, preserving CRS and transform. |
| `_read_float32_raster` | Reads a single-band surface raster and casts it to `float32`. |
| `_write_float32_raster` | Writes a continuous `float32` surface or flow-accumulation raster. |
| `_resample_surface_to_geology` | Area-average reprojects a surface raster onto the geology grid. |
| `_north_up_square_pixels` | Requires a north-up square-pixel affine: `a > 0`, `e == -a`, `b == 0`, `d == 0`. |

## Spine geometry used by uplift and nappes

| Dependency | What it does |
|---|---|
| `_load_uplift_spines` | Reads one epoch of mountain spines, reprojects them to the geology CRS, and stores `length_m`. |
| `_require_uplift_spine_schema` | Checks lineage columns and LineString geometry. |
| `_normalized_chain_key` | Groups master segments that share a `spine_name`. |
| `_assign_spine_vergence` | Gives each master chain a foreland side `+1` / `-1` and copies that sign down the branch tree. |
| `_spine_unit_tangent` | Local along-spine direction, averaged over a 50 km window. |
| `_foreland_normal` | 90° rotation of the tangent. `+1` is the left normal, `-1` the right normal. |
| `_place_spine_peaks` | Places jittered peak slots about every `peak_spacing_m`. |
| `_truncated_exponential` | Draws a `[0, 1]` height fraction that makes the tallest peaks rare. |
| `_map_peak_height` | Maps that fraction onto metres and scales by `uplift_strength` and generation. |
| `_saddle_crest_height` | Crest height between peaks, using exponential decay into cols. |
| `_dense_spine_distances` | Samples each spine at about one geology pixel. |
| `_pack_uplift_profile_samples` | Packs `(x, y, crest, nx, ny, spine, arc)` arrays for the uplift kernel. |
| `_infer_master_vergence_from_field` | Recovers a master-chain foreland side from the uplift vergence field. |
| `_pack_master_nappe_samples` | Packs master-axis samples used by the nappe kernel. |
| `_filter_samples_to_halo` | Keeps only samples that can influence the current tile. |
| `_sample_bin_layout` / `_build_sample_bins` | Spatial hash so each pixel searches nearby samples only. |

## Field builders and blending

| Dependency | What it does |
|---|---|
| `_build_spine_uplift_field` | Builds the 2D orogenic uplift map and unit foreland vectors. |
| `_uplift_tile_kernel` | Per-pixel uplift: warp, nearest-sample distance, asymmetric decay, optional crumple, smooth-max blend. |
| `_build_tectonic_province_field` | Optional broad welt around each master chain plus plateaus between converging chains. |
| `_province_tile_kernel` | Per-pixel province uplift. |
| `_smooth_max_2d` / `_polynomial_smooth_max` | Soft union of two uplift fields so overlapping ranges join without a crease. |
| `_build_nappe_displacement_field` | Builds thin-skinned foreland fold displacements `(ux, uy, uz)`. |
| `_nappe_tile_kernel` | Per-pixel nappe envelope, asymmetric fold, optional patch mask and crest roughness. |
| `_smoothstep` / `_smoothstep_tail` / `_njit_smoothstep` | Cubic ease used as a fade-to-zero at field edges. |
| `perlin_noise_2d` / `_njit_perlin_2d` / `_njit_fbm_2d` / `_njit_ridged_2d` | Coordinate warp, patch mask, crumple, and province relief. |

## Surface, sinks, and 3D kinematics

| Dependency | What it does |
|---|---|
| `_surface_from_geology_volume` | Continuous surface from the highest non-air voxel: `(top_k + 1) * z_res - 5000`. |
| `_rasterize_ocean_sink_mask` | Rasterizes polygons with `Type == "ocean"` as fixed drainage sinks. |
| `_pull_warp_surface_kernel` | Moves the continuous surface with bilinear pull-warp plus vertical uplift. |
| `_advect_geology_step` | One 3D backward-advection step of the rock volume. |
| `_advect_tile_kernel` | Per-voxel source lookup, including thrust dip, cover thinning, and nappe motion above the décollement. |
| `_extract_top_k_kernel` | Highest occupied z-index in each column. |
| `_extract_surface_rock_kernel` | Rock code at that top index. |

## Syn-tectonic erosion and talus

| Dependency | What it does |
|---|---|
| `_apply_fluvial_erosion_step` | One implicit stream-power + diffusion + sediment step on `surface_m` and the geology volume. |
| `_compute_gridded_flow_accumulation` | Priority-flood, D8 receivers, Fastscape stack order, and drainage area. |
| `_priority_flood_kernel` / `_label_depressions_kernel` / `_basin_reflood_kernel` | Fill or retain closed basins. |
| `_d8_receivers_kernel` | Steepest-descent neighbour, with a small slope jitter. |
| `_build_stack_order_kernel` / `_accumulate_flow_kernel` | Topological order and upstream area. |
| `_reroute_filled_pits_kernel` / `_grade_filled_pits_kernel` | Drain filled pits without leaving flats. |
| `_fastscape_incision_kernel` | Braun–Willett implicit incision. |
| `_diffusion_sweep_kernel` | 4-neighbour hillslope diffusion, substepped for stability. |
| `_sediment_route_kernel` | Routes eroded volume downstream and deposits on gentle slopes and closed basins. |
| `_sync_geology_to_surface_kernel` | Adds or removes voxels so the rock column matches `surface_m`. |
| `_apply_talus_sloughing` | Strips over-steep top voxels and optionally deposits regolith downslope. |
| `_talus_mark_kernel` / `_talus_apply_kernel` | Mark unstable columns, then strip / deposit. |

## `update_topography` components

| Dependency | What it does |
|---|---|
| `_extract_geology_surface` | Top-down scan of a geology GeoTIFF: surface elevation and surface rock. |
| `_upsample_geology_delta` | Reprojects coarse `updated - baseline` onto the fine topography grid; nearest-neighbour rock. |
| `_coarse_local_minmax` | 3×3 coarse min/max used to clamp cubic/lanczos overshoot. |
| `_synthesize_rock_micro_relief` | Gated, rock-weighted ridged noise added only where geology changed. |
| `ridged_multifractal` | Multi-octave ridged Perlin field in `[0, 1]`. |
| `_tile_coordinate_grid` | CRS coordinates for one micro-relief tile. |
| `_apply_topography_fluvial_dissection` | Optional fine-grid Fastscape incision on the uplifted crop. |
"""
    )
)

cells.append(
    md(
        """
# `elevate_geology`: how the components interact

`elevate_geology` is the epoch orchestrator. It never builds a 3D float displacement
volume. All tectonic fields stay 2D; the rock stack is moved by looking up a source
voxel.

```
 geology GeoTIFF                         spine GeoPackage
        |                                        |
        v                                        v
 _read_geology_volume                    _load_uplift_spines
        |                                        |
        |                    +-------------------+-------------------+
        |                    |                                       |
        |                    v                                       v
        |         _build_spine_uplift_field              _build_nappe_displacement_field
        |           uplift_m, vergence_x/y                 nappe_ux, nappe_uy, nappe_uz
        |                    |
        |                    |  if enable_province_field
        |                    v
        |         _build_tectonic_province_field
        |                    |
        |                    v
        |              _smooth_max_2d   (k = 150 m)
        |                    |
        |                    +-------------------+
        |                                        |
        |         surface init                   |
        |         _resample_surface_to_geology   |
        |           or _surface_from_geology     |
        |         sinks: ocean mask or z <= 0    |
        |                                        |
        +--------------------+-------------------+
                             |
                             v
              divide fields by n_steps; keep residuals
                             |
              +--------------v---------------+
              | for each tectonic step:      |
              |   _pull_warp_surface_kernel  |  continuous surface_m
              |   snap residuals to voxels   |
              |   _advect_geology_step       |  3D rock volume
              |   [_apply_fluvial_erosion]   |  optional
              |   _apply_talus_sloughing     |
              |   [erosion_step_fn hook]     |
              +--------------+---------------+
                             |
              optional post-uplift fluvial + talus loop
                             |
                             v
              write geology, optional surface_m, optional flow_acc
```

Inside one fluvial step the nested order is:

```
 surface_m --> _compute_gridded_flow_accumulation
                    |
                    v
           _fastscape_incision_kernel
                    |
                    v
           _diffusion_sweep_kernel   (substepped)
                    |
                    v
           _sediment_route_kernel
                    |
                    v
           _sync_geology_to_surface_kernel
```
"""
    )
)

cells.append(
    md(
        """
# `update_topography`: how the components interact

`update_topography` does not re-run tectonics. It measures how much the geology
surface moved, pastes that change onto the fine base DEM, then optionally adds
rock-weighted roughness and fine-grid incision.

```
 baseline geology ----+                  optional continuous surfaces
 updated geology  ----+                         |
        |                                       |
        | voxel path                            | continuous path
        v                                       v
 _extract_geology_surface          _resample_surface_to_geology
   elev, rock                        (both rasters, area-average)
        |                                       |
        +-------------------+-------------------+
                            |
                            v
                 delta_coarse = updated_elev - baseline_elev
                            |
                            v
                 _upsample_geology_delta
                   cubic/lanczos/bilinear delta
                   nearest-neighbour rock
                   optional 3x3 overshoot clamp
                            |
          +-----------------+------------------+
          |                                    |
          v                                    v
 base topography                    _synthesize_rock_micro_relief
   int16 DEM                          ridged_multifractal
                                      * smoothstep(|delta|)
                                      * rock roughness weight
          |                                    |
          +-----------------+------------------+
                            |
                            v
              combined = base + delta_up + micro_relief
                            |
                            |  if fluvial_erosion_steps > 0
                            v
              _apply_topography_fluvial_dissection
                 crop where |delta| > 25 m
                 D8 + Fastscape + diffusion
                 pin |delta| <= 25 m and z <= 0
                            |
                            v
                   round / clip to int16 GeoTIFF
```
"""
    )
)

# --- component cells ---

cells.append(
    md(
        """
# `_load_uplift_spines`

**Plain language.** This is the spine reader for one tectonic epoch. It opens the
GeoPackage layer, keeps only rows whose `uplift_epoch` matches the requested epoch,
explodes multipart lines, reprojects to the geology CRS, and records each line
length in metres. Later field builders never see the raw file.

**Equation.** There is no physical equation. The filter is:

```
spines_epoch = { feature | feature.uplift_epoch == spine_epoch }
length_m     = length(geometry in geology CRS)
```

**Parameters.**

- `spine_epoch`: selects which generation of ranges is active. A wrong epoch either
  raises (`no spines match`) or uplifts the wrong chains.
- `spine_layer_name`: must exist; an empty name is rejected.
- CRS must be projected. Geographic degrees would make every later metre-based
  width meaningless.
"""
    )
)
cells.append(
    code(
        """
loaded = pg._load_uplift_spines(SPINE_GPKG, "spines", 1, CRS_TOY)
print(loaded[["spine_id", "parent_id", "generation", "spine_name", "uplift_strength", "length_m"]])
fig, ax = plt.subplots(figsize=(6.2, 5.2))
loaded.plot(ax=ax, column="generation", legend=True, linewidth=2)
ax.set_xlim(MINX, MAXX)
ax.set_ylim(MINY, MAXY)
ax.set_title("Loaded epoch-1 spines")
ax.set_aspect("equal")
plt.show()
"""
    )
)

cells.append(
    md(
        """
# `_read_geology_volume`

**Plain language.** Loads the 3D rock stack. Band 1 is the deepest slice. Each
voxel is a rock code: `0` air, `1` sedimentary, `2` metamorphic, `3` volcanic,
`4` regolith. The reader refuses a file whose shape, bbox, or pixel size does not
match the caller's metadata, because every later metre conversion assumes those
numbers.

**Equation.** Slice index `k` (0-based) occupies the elevation interval

```
z_base(k) = k * z_res - 5000
z_top(k)  = (k + 1) * z_res - 5000
```

Band count must equal `ceil(15000 / z_res)`, because the volume spans `-5000 m`
to `+10000 m`.

**Parameters.**

- `geology_xy_resolution` and `geology_bbox` are checks, not resampling controls.
  A mismatch raises rather than silently warping the stack.
- `geology_z_resolution` sets the vertical quantum. At `100 m`, a 250 m uplift
  becomes two or three slices after residual tracking.
"""
    )
)
cells.append(
    code(
        """
volume, crs, transform = pg._read_geology_volume(GEOLOGY_IN, XY_RES, Z_RES, BBOX)
print("volume", volume.shape, volume.dtype, "crs", crs)
show_section(volume, HEIGHT // 2, "Loaded geology volume, mid-domain section")
print("unique rock codes", sorted(int(v) for v in np.unique(volume)))
"""
    )
)

cells.append(
    md(
        """
# `_build_spine_uplift_field`

**Plain language.** Turns the spine lines into a continuous uplift map. Peaks sit
along each spine. Between peaks the crest drops into saddles. Away from the spine
the uplift dies out, faster on the steep foreland side than on the broader
hinterland side. Overlapping spines are joined with a smooth maximum so a branch
meeting a master chain becomes one massif.

**Equations.**

Peak count and jittered slots:

```
n_peaks = max(1, round(L / peak_spacing_m))
slot    = L / n_peaks
d_i     = clamp( (i + 0.5)*slot + U(-0.25, 0.25)*slot , 0, L )
```

Peak height. `u` is a truncated exponential on `[0, 1]` with scale
`peak_height_decay_scale`:

```
H = (H_min + u * (H_max - H_min)) * uplift_strength * generation_height_decay ** generation
```

Crest between neighbouring peaks:

```
H_crest(d) = max( H_L * exp(-saddle_decay_rate * |d - d_L|),
                  H_R * exp(-saddle_decay_rate * |d - d_R|) )
```

Cross-ridge decay. `cos_side` is `+1` on the foreland normal and `-1` on the
hinterland. Half-width blends between the two sides:

```
half_w = hinterland + 0.5 * (1 + cos_side) * (foreland - hinterland)
cutoff = 2 * half_w
w(d)   = exp( -2 * (d / half_w) ** ridge_profile_power ) * smoothstep_tail(d, 1.6*half_w, cutoff)
uplift = smooth_max over spines of (H_crest * w(d) * crumple_mod)
```

Optional domain warp, before distances are measured:

```
(qx, qy) = (px, py) + (2*fbm - 1) * domain_warp_amplitude_m
```

Optional crumple, faded to 1 at the cutoff:

```
mod = max(0, 1 + crumple_amplitude_frac * (2*ridge - 1))
```

Vergence at a pixel is the uplift-weighted average of nearby foreland normals,
then renormalised.

**Parameters.**

- `peak_spacing_m` up: fewer, more isolated summits. Down: a more continuous wall.
- `peak_height_range_m`: sets the master-peak uplift budget before strength scaling.
- `peak_height_decay_scale` down: tallest peaks become rarer.
- `generation_height_decay` down: branches stay low relative to the master chain.
- `saddle_decay_rate` up: deeper cols between peaks.
- `foreland_half_width_m` down: steeper thrust front. `hinterland_half_width_m` up:
  a broader back-slope.
- `ridge_profile_power = 1`: sharp cusp on the spine. `1.8–2.0`: a flatter welt.
- `domain_warp_amplitude_m` up: the range axis itself wanders.
- `crumple_amplitude_frac` up: strike-parallel corrugation on the flanks.
- `vergence_column`: pins which side is the steep foreland. `None` draws one sign
  per named master chain from the seed.
"""
    )
)
cells.append(
    code(
        """
rng = np.random.default_rng(SEED)
uplift_m, vergence_x, vergence_y = pg._build_spine_uplift_field(
    spines,
    (HEIGHT, WIDTH),
    XY_RES,
    BBOX,
    rng,
    vergence_column=None,
)
show_map(uplift_m, "Default spine uplift (m)", spines=spines, quiver=(vergence_x, vergence_y, 6))

# Cross-ridge profile through the master spine at x = 200 km.
col = int((200_000.0 - MINX) / XY_RES)
northing = MAXY - (np.arange(HEIGHT) + 0.5) * XY_RES
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6), sharey=True)
variants = [
    ("defaults", {}),
    ("power=2 welt", {"ridge_profile_power": 2.0}),
    ("narrow foreland 30 km", {"foreland_half_width_m": 30_000.0}),
]
for ax, (label, kwargs) in zip(axes, variants):
    field, _, _ = pg._build_spine_uplift_field(
        spines, (HEIGHT, WIDTH), XY_RES, BBOX, np.random.default_rng(SEED), **kwargs
    )
    ax.plot(northing / 1000.0, field[:, col])
    ax.axvline(200.0, color="k", linewidth=0.8)
    ax.set_title(label)
    ax.set_xlabel("northing (km)")
axes[0].set_ylabel("uplift (m)")
fig.suptitle("Cross-ridge profiles: power and foreland width")
fig.tight_layout()
plt.show()

warped, _, _ = pg._build_spine_uplift_field(
    spines,
    (HEIGHT, WIDTH),
    XY_RES,
    BBOX,
    np.random.default_rng(SEED),
    domain_warp_amplitude_m=25_000.0,
    crumple_amplitude_frac=0.35,
)
show_map(warped, "Same spines with 25 km warp and 0.35 crumple", spines=spines)
"""
    )
)

cells.append(
    md(
        """
# `_build_tectonic_province_field`

**Plain language.** Optional broad uplift that is not a sharp ridge. Each master
chain grows a wide Gaussian welt. Where two *different* chains face each other
and the sum of distances is small enough, the ground between them rises into an
intermontane plateau. Internal Perlin relief keeps that plateau from looking like
a table. `elevate_geology` then blends this field with the spine uplift using
smooth-max, so the ridges still stand above the plateau.

**Equations.** After an optional coordinate warp, the kernel tracks the nearest
and second-nearest distinct master chains `(d1, d2)`.

```
w_welt   = exp( -(d1 / half_width)^2 ) * smoothstep_tail(d1, 1.5*half_width, 2*half_width)
h_welt   = max_uplift * welt_fraction * min(1, 0.65 + 0.15*s1) * w_welt

w_bridge = smoothstep_tail(d1+d2, 0.55*bridge_distance, bridge_distance)
between  = smoothstep( clip( -n1·n2 / 0.65 , 0, 1) )
h_bridge = max_uplift * min(1, 0.6 + 0.2*sqrt(s1*s2)) * w_bridge * between

h_base   = min( max_uplift, smooth_max(h_welt, h_bridge, k=100) )
h_out    = clamp( h_base * (1 + variation * (2*fbm - 1)) , 0, max_uplift )
```

`between` is near 1 only when the vectors to the two chains point opposite ways,
so a plateau forms *between* converging arcs.

**Parameters.**

- `enable_province_field`: off by default. On, lowlands between ranges rise.
- `province_half_width_m` up: a wider single-chain welt.
- `province_bridge_distance_m` up: more distant chain pairs still fill the gap.
- `province_max_uplift_m`: ceiling for both welt and plateau.
- `province_welt_fraction` up: isolated chains gain a broader shoulder.
- `province_warp_amplitude_m` up: province margins wander.
- `province_relief_variation_frac` up: stronger internal hills and basins.
"""
    )
)
cells.append(
    code(
        """
province_m = pg._build_tectonic_province_field(
    province_spines,
    (HEIGHT, WIDTH),
    XY_RES,
    BBOX,
    np.random.default_rng(SEED),
)
show_map(province_m, "Province field: two facing master chains (m)", spines=province_spines)

one_chain = pg._build_tectonic_province_field(
    spines.iloc[[0]].copy(),
    (HEIGHT, WIDTH),
    XY_RES,
    BBOX,
    np.random.default_rng(SEED),
)
show_map(one_chain, "Province field: single master chain welt only (m)", spines=spines.iloc[[0]])

col = WIDTH // 2
northing = MAXY - (np.arange(HEIGHT) + 0.5) * XY_RES
fig, ax = plt.subplots(figsize=(7.0, 3.6))
ax.plot(northing / 1000.0, province_m[:, col], label="two chains")
ax.plot(northing / 1000.0, one_chain[:, col], label="one chain")
ax.set_xlabel("northing (km)")
ax.set_ylabel("province uplift (m)")
ax.set_title("North-south profile: bridge fills the gap between chains")
ax.legend()
fig.tight_layout()
plt.show()
"""
    )
)

cells.append(
    md(
        """
# `_smooth_max_2d`

**Plain language.** Ordinary `max(a, b)` leaves a crease where two fields cross.
Smooth-max lifts the join so the larger field still wins, but the transition is
rounded over a vertical scale `k`. `elevate_geology` uses `k = 150 m` when it
joins spine uplift to the province field. The uplift kernel itself uses
`k = 120 m` when it joins overlapping spines.

**Equation.**

```
h = max(k - |a - b|, 0) / k
smooth_max(a, b, k) = max(a, b) + h^2 * k / 4
```

When `|a - b| >= k`, the result equals `max(a, b)`. When `a == b`, the result is
`a + k/4`.

**Parameters.**

- Larger `k`: a broader, higher join. Smaller `k`: closer to a hard maximum.
- This helper has no public orchestrator argument; the two `k` values are module
  constants / call-site literals.
"""
    )
)
cells.append(
    code(
        """
x = np.linspace(-400.0, 400.0, 401)
a = np.clip(300.0 - 0.8 * np.abs(x + 80.0), 0.0, None)
b = np.clip(220.0 - 0.6 * np.abs(x - 90.0), 0.0, None)
hard = np.maximum(a, b)
soft = np.array([pg._polynomial_smooth_max(float(ai), float(bi), 150.0) for ai, bi in zip(a, b)])
fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.plot(x, a, label="field A")
ax.plot(x, b, label="field B")
ax.plot(x, hard, "--", label="hard max")
ax.plot(x, soft, label="smooth max, k=150 m")
ax.set_xlabel("synthetic cross-section")
ax.set_ylabel("uplift (m)")
ax.set_title("Smooth-max rounds the join and lifts the overlap")
ax.legend()
fig.tight_layout()
plt.show()
"""
    )
)

cells.append(
    md(
        """
# `_build_nappe_displacement_field`

**Plain language.** Builds the thin-skinned fold-and-thrust belt on the foreland
side of each master chain. The belt starts `nappe_offset_m` out from the axis and
runs for `nappe_belt_width_m`. Inside that belt the sedimentary cover buckles into
parallel anticlines and is shoved horizontally toward the foreland. Basement
below the décollement is left for `_advect_geology_step` to ignore.

**Equations.** Foreland distance is warped, then normalised:

```
d_warped = d_master + (2*perlin - 1) * nappe_perlin_warp_m
t        = (d_warped - nappe_offset_m) / nappe_belt_width_m
E        = sin(pi * t)^2     for t in [0, 1], else 0
```

`E` is also multiplied by an end-fade when the pixel is not squarely on the
foreland side (`cos_foreland < 0.4`), and by an optional patch mask.

Asymmetric fold and displacements:

```
phase = 2*pi * (d_warped - nappe_offset_m) / nappe_wavelength_m + phase0
F     = 0.5 * (1 + sin(phase + nappe_asymmetry * sin(phase)))
uz    = strength * E * nappe_amplitude_m * F
(ux, uy) = strength * E * nappe_shortening_m * vergence_unit
```

Optional crest roughness is added only to `uz`, then `uz` is clamped at 0.

**Parameters.**

- `nappe_offset_m` up: the fold belt starts farther from the range axis.
- `nappe_belt_width_m` up: a wider foreland belt.
- `nappe_wavelength_m` up: fewer, broader anticlines.
- `nappe_amplitude_m` up: taller fold hills.
- `nappe_shortening_m` up: stronger horizontal overthrust.
- `nappe_asymmetry` up: steeper foreland limb, gentler hinterland limb.
- `nappe_perlin_warp_m` up: more curved salients and recesses.
- `nappe_patch_threshold > 0`: breaks the belt into discrete patches.
- `nappe_roughness_amplitude_m > 0`: strike-aligned roughness on fold crests.
"""
    )
)
cells.append(
    code(
        """
nappe_ux, nappe_uy, nappe_uz = pg._build_nappe_displacement_field(
    spines,
    vergence_x,
    vergence_y,
    (HEIGHT, WIDTH),
    XY_RES,
    BBOX,
    np.random.default_rng(SEED),
)
show_map(nappe_uz, "Nappe vertical fold amplitude uz (m)", spines=spines, quiver=(nappe_ux, nappe_uy, 6))

col = int((200_000.0 - MINX) / XY_RES)
northing = MAXY - (np.arange(HEIGHT) + 0.5) * XY_RES
_, _, uz_asym0 = pg._build_nappe_displacement_field(
    spines, vergence_x, vergence_y, (HEIGHT, WIDTH), XY_RES, BBOX,
    np.random.default_rng(SEED), nappe_asymmetry=0.0,
)
_, _, uz_short = pg._build_nappe_displacement_field(
    spines, vergence_x, vergence_y, (HEIGHT, WIDTH), XY_RES, BBOX,
    np.random.default_rng(SEED), nappe_wavelength_m=30_000.0,
)
fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.plot(northing / 1000.0, nappe_uz[:, col], label="default asymmetry 0.35")
ax.plot(northing / 1000.0, uz_asym0[:, col], label="asymmetry 0")
ax.plot(northing / 1000.0, uz_short[:, col], label="wavelength 30 km")
ax.set_xlabel("northing (km)")
ax.set_ylabel("nappe uz (m)")
ax.set_title("Nappe profile across the master foreland / hinterland")
ax.legend()
fig.tight_layout()
plt.show()
"""
    )
)

cells.append(
    md(
        """
# `_surface_from_geology_volume`

**Plain language.** If no continuous input surface is supplied, the starting
`surface_m` is read off the rock stack: find the highest non-air voxel in each
column and take the elevation of its top face. Empty columns become `-5000 m`.

**Equation.**

```
top_k = max { k | volume[k, y, x] != 0 }     or -1 if the column is all air
surface_m = (top_k + 1) * z_res - 5000       if top_k >= 0 else -5000
```

**Parameters.**

- `geology_z_resolution` is the only numeric control. At 100 m the extracted
  surface is terraced in 100 m steps. That is why `elevate_geology` prefers a
  continuous `input_surface_raster_path` when drainage needs sub-slice relief.
"""
    )
)
cells.append(
    code(
        """
voxel_surface = pg._surface_from_geology_volume(base_volume, Z_RES)
show_map(voxel_surface, "Surface extracted from the geology volume (m)", spines=spines)
print("unique extracted elevations", np.unique(voxel_surface)[:12], "...")
print("continuous input vs voxel extraction, max abs diff", float(np.max(np.abs(voxel_surface - base_surface))))
"""
    )
)

cells.append(
    md(
        """
# `_resample_surface_to_geology`

**Plain language.** When a continuous surface raster is provided (Epoch 1 usually
uses `ocean_floor.tif`), this helper area-averages it onto the geology grid. The
result is the starting `surface_m` that later advection and drainage see.

**Equation.** Rasterio `Resampling.average`: each geology pixel is the mean of
the source pixels that fall inside it, after CRS/transform reprojection.

**Parameters.**

- The source path is the only scientific input. A finer source keeps more of the
  original relief after averaging.
- Destination CRS, transform, and shape come from the geology raster, so the
  surface and the rock stack stay aligned.
"""
    )
)
cells.append(
    code(
        """
# Write a 1 km surface with extra short-wavelength relief, then average it to 5 km.
topo_xs = MINX + (np.arange(TOPO_WIDTH) + 0.5) * TOPO_RES
topo_ys = MAXY - (np.arange(TOPO_HEIGHT) + 0.5) * TOPO_RES
txx, tyy = np.meshgrid(topo_xs, topo_ys)
fine_surface = (
    200.0
    + 0.00015 * (tyy - 200_000.0)
    + 40.0 * np.sin(txx / 8_000.0) * np.cos(tyy / 9_000.0)
)
fine_surface = np.where(txx < 50_000.0, -80.0, fine_surface).astype(np.float32)
fine_path = OUT_DIR / "toy_fine_surface.tif"
write_float_raster(fine_path, fine_surface, TOPO_TRANSFORM, TOPO_HEIGHT, TOPO_WIDTH)
resampled = pg._resample_surface_to_geology(fine_path, CRS_TOY, TRANSFORM, (HEIGHT, WIDTH))
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
axes[0].imshow(fine_surface, origin="upper", cmap="terrain")
axes[0].set_title("1 km source surface")
axes[1].imshow(resampled, origin="upper", cmap="terrain")
axes[1].set_title("Area-average on the 5 km geology grid")
fig.tight_layout()
plt.show()
"""
    )
)

cells.append(
    md(
        """
# `_rasterize_ocean_sink_mask`

**Plain language.** Builds the fixed coastline used by drainage. It reads a
vector layer, keeps only rows whose `Type` is exactly `ocean`, reprojects those
polygons, and burns them onto the geology grid. Ocean cells stay pinned at
`z <= 0` for the whole epoch. Lakes are ignored by this filter.

**Equation.** Raster burn:

```
sink_mask[y, x] = True  if the pixel centre falls in a Type=="ocean" polygon
```

If the path is omitted, `elevate_geology` falls back to `surface_m <= 0`.

**Parameters.**

- `ocean_mask_path` / `ocean_mask_layer`: which file and layer to read.
- `ocean_mask_name` is accepted and unused. Selection is only `Type == "ocean"`.
- A missing `Type` column raises. An empty ocean selection returns an all-false
  mask rather than raising.
"""
    )
)
cells.append(
    code(
        """
sink_mask = pg._rasterize_ocean_sink_mask(
    OCEAN_GPKG, "water_bodies", None, CRS_TOY, TRANSFORM, (HEIGHT, WIDTH)
)
show_map(sink_mask.astype(np.float32), "Ocean sink mask (lake polygon is ignored)", cmap="Blues")
print("sink pixels", int(sink_mask.sum()), "of", sink_mask.size)
"""
    )
)

cells.append(
    md(
        """
# `_pull_warp_surface_kernel`

**Plain language.** Before the rock volume is advected, the continuous surface is
moved by the same horizontal thrust + nappe shift and then lifted by the vertical
increment. The kernel looks *backward*: the new value at a pixel is sampled from
the old surface at the place that material came from, using bilinear
interpolation, then `du_z` is added.

**Equations.** North-up raster, `+x` east, `+y` north:

```
x_src = col - du_x / xy_res
y_src = row + du_y / xy_res
surface_new = bilinear(surface_old, x_src, y_src) + du_z
```

`elevate_geology` then clamps ocean sinks: `surface_m[sink] = min(surface_m[sink], 0)`.

**Parameters.** This kernel has no independent tuning knobs. Its inputs are the
per-step fields:

- larger `thrust_dip` wait, smaller dip: `cot(dip)` grows, so horizontal pull
  grows and the surface slides farther toward the foreland.
- more `n_steps`: each call sees a smaller increment, so bilinear smearing per
  step is smaller.
"""
    )
)
cells.append(
    code(
        """
n_steps = 8
cot_dip = 1.0 / np.tan(np.deg2rad(35.0))
inc_uz = (uplift_m / n_steps).astype(np.float32)
inc_ux = (inc_uz * cot_dip * vergence_x + nappe_ux / n_steps).astype(np.float32)
inc_uy = (inc_uz * cot_dip * vergence_y + nappe_uy / n_steps).astype(np.float32)
inc_dz = (inc_uz + nappe_uz / n_steps).astype(np.float32)
warped = np.empty_like(base_surface)
pg._pull_warp_surface_kernel(base_surface, inc_ux, inc_uy, inc_dz, float(XY_RES), warped)
show_map(base_surface, "Surface before one pull-warp step", spines=spines)
show_map(warped, "Surface after one pull-warp step", spines=spines)
show_map(warped - base_surface, "One-step surface change (m)", cmap="coolwarm", spines=spines)
"""
    )
)

cells.append(
    md(
        """
# `_advect_geology_step`

**Plain language.** This is the 3D tectonic move. For every output voxel the
kernel asks: where did this rock come from? Deep-seated uplift raises the column
and also slides it toward the foreland along a dipping thrust. Above the
décollement the nappe field adds a second, thin-skinned shift. If cumulative
uplift is large, the sedimentary cover is lifted a little less than the basement,
so high cores can pierce their cover. The lookup is nearest-neighbour, so rock
codes stay categorical.

**Equations.**

```
thrust_ratio = 1 / tan(thrust_dip)          # 0 if dip == 90
du_z = step_uplift
du_x = du_z * thrust_ratio * vergence_x
du_y = du_z * thrust_ratio * vergence_y
```

Cover thinning, only when `cumulative_uplift > core_pierce_threshold` and the
voxel sits above `decollement + cumulative_uplift`:

```
alpha_t = clip( (z_m - decollement - cumulative_uplift) / 1500 , 0, 1 )
voxel_du_z = du_z * (1 - cover_thinning_factor * alpha_t)
```

Nappe motion is added only when `z_m > decollement_elevation_m`.

Backward index, north-up:

```
k_src = round(k - voxel_du_z / z_res)
y_src = clip(round(row + voxel_du_y / xy_res))
x_src = clip(round(col - voxel_du_x / xy_res))
```

`k_src < 0` samples metamorphic basement. `k_src >= n_z` samples air.

**Parameters.**

- `thrust_dip_deg` down toward 5°: stronger horizontal overhang. `90°`: purely
  vertical uplift.
- `decollement_elevation_m` up: a thicker package moves with the nappes.
- `core_pierce_threshold_m` down: cover starts thinning at lower uplift.
- `cover_thinning_factor` up: faster unroofing of high cores. `0` disables it.
- `n_steps` does not appear here; the orchestrator passes already-split
  `step_uplift_m` and nappe increments. More steps means smaller nearest-neighbour
  jumps and less stair-stepping.
"""
    )
)
cells.append(
    code(
        """
step_uplift = np.rint(uplift_m / Z_RES).astype(np.float32) * Z_RES
step_nux = np.rint(nappe_ux / XY_RES).astype(np.float32) * XY_RES
step_nuy = np.rint(nappe_uy / XY_RES).astype(np.float32) * XY_RES
step_nuz = np.rint(nappe_uz / Z_RES).astype(np.float32) * Z_RES
advected = pg._advect_geology_step(
    base_volume,
    step_uplift,
    vergence_x,
    vergence_y,
    step_nux,
    step_nuy,
    step_nuz,
    XY_RES,
    Z_RES,
    cumulative_uplift_m=step_uplift,
)
show_section(base_volume, HEIGHT // 2, "Geology before one full-epoch advection")
show_section(advected, HEIGHT // 2, "Geology after one full-epoch advection, dip 35 deg")
vertical = pg._advect_geology_step(
    base_volume,
    step_uplift,
    vergence_x,
    vergence_y,
    step_nux,
    step_nuy,
    step_nuz,
    XY_RES,
    Z_RES,
    thrust_dip_deg=90.0,
    cumulative_uplift_m=step_uplift,
)
show_section(vertical, HEIGHT // 2, "Same uplift with thrust_dip_deg = 90 (no lateral thrust)")
"""
    )
)

cells.append(
    md(
        """
# `_compute_gridded_flow_accumulation`

**Plain language.** Builds a temporary drainage graph on the continuous surface.
Ocean cells and the raster border are sinks. Small pits are filled or carved so
water can escape. Large, deep closed basins can be kept as inland sinks. Each
remaining cell then points to its steepest downhill neighbour, and upstream area
is summed. Nothing is saved as a vector river; the graph lives only for this
erosion step.

**Equations.**

D8 receiver: the neighbour with the largest positive drop per metre. Distance is
`dx` on a cardinal step and `dx * sqrt(2)` on a diagonal. Positive slopes are
jittered by up to 8% so flats do not lock onto one axis.

Priority-flood raises pit cells to a spill elevation. A depression is retained
as endorheic only when both:

```
area >= endorheic_min_area_km2
spill_depth >= endorheic_min_depth_m
```

Flow accumulation, walking reverse stack order (headwaters first):

```
A_i = cell_area + sum(A_donors)
```

**Parameters.**

- `endorheic_min_area_km2` / `endorheic_min_depth_m` down: more inland seas survive.
  Up: more pits are forced to drain outward.
- `cell_size_m` scales both neighbour distance and `A`.
- The ocean `sink_mask` pins the coastline. Without it, only the raster border
  is an open sink.
"""
    )
)
cells.append(
    code(
        """
uplifted_surface = (base_surface + uplift_m + nappe_uz).astype(np.float32)
uplifted_surface[sink_mask] = np.minimum(uplifted_surface[sink_mask], 0.0)
receivers, rec_dist, stack, flow_acc, eff_sinks, spill = pg._compute_gridded_flow_accumulation(
    uplifted_surface,
    sink_mask,
    float(XY_RES),
)
show_map(uplifted_surface, "Surface used for the drainage demo (m)", spines=spines)
show_map(np.log10(np.maximum(flow_acc, 1.0)), "log10 flow accumulation (m^2)", cmap="Blues", spines=spines)
print("retained internal sink pixels", int(np.count_nonzero(eff_sinks & ~sink_mask)))
"""
    )
)

cells.append(
    md(
        """
# `_apply_fluvial_erosion_step`

**Plain language.** One syn-tectonic erosion pulse. It rebuilds drainage, cuts
valleys with the stream-power law, smooths hillslopes, routes the eroded volume
downstream, and then edits the geology columns so they match the new surface.
Soft rock (`regolith`, then sedimentary) cuts faster than metamorphic cores.

**Equations.**

Stream power, solved implicitly in Fastscape order (base level first):

```
dz/dt = K(rock) * A^m * S^n
S     = (z_i - z_receiver) / L
```

For `n = 1` the closed form is

```
z_i_new = (z_i_old + alpha * z_receiver_new) / (1 + alpha)
alpha   = dt * K * A^m / L
```

For `n != 1` the same residual is solved with four Newton iterations.

Hillslope diffusion:

```
dz/dt = kappa * laplacian(z)
```

The 4-neighbour stencil is substepped so `kappa * dt_sub / dx^2 <= 0.2`.

Sediment: each cell starts with load `max(0, z_before - z_after)`. On slopes
gentler than `deposition_slope_deg`, a fraction `sediment_deposition_frac` is
dropped, never enough to reverse the slope. Retained inland basins fill up to
their spill elevation.

Geology sync:

```
target_k = clip( round( (z_new + 5000) / z_res ) - 1 )
```

Columns that lost height become air. Columns that gained more than 1 m of net
deposit receive regolith.

**Parameters.**

- `enable_fluvial_erosion`: off by default in `elevate_geology`.
- `erosion_k_by_rock`: higher `K` cuts that rock faster. Defaults:
  air 0, sedimentary 2.5, metamorphic 0.4, volcanic 0.8, regolith 5.0.
- `erosion_m` up: large rivers cut disproportionately more.
- `erosion_n` up: steep reaches cut disproportionately more. `1.0` uses the
  closed form.
- `hillslope_diffusivity_m2` up: smoother divides, weaker local relief.
- `deposition_slope_deg` up: deposition reaches steeper valleys.
- `sediment_deposition_frac` up: more of the routed load stays in the valley.
- `dt_step`: `elevate_geology` passes `1 / n_steps`, so the epoch budget is
  split across tectonic increments.
- `n_post_erosion_steps`: extra zero-uplift fluvial+talus pulses after the
  tectonic loop.
"""
    )
)
cells.append(
    code(
        """
# Build a one-step uplifted volume, then run one fluvial pulse on it.
uplifted_volume = pg._advect_geology_step(
    base_volume,
    step_uplift,
    vergence_x,
    vergence_y,
    step_nux,
    step_nuy,
    step_nuz,
    XY_RES,
    Z_RES,
    cumulative_uplift_m=step_uplift,
)
fluv_volume, fluv_surface, fluv_flow = pg._apply_fluvial_erosion_step(
    uplifted_volume,
    uplifted_surface,
    sink_mask,
    XY_RES,
    Z_RES,
    dt_step=1.0,
)
show_map(uplifted_surface, "Surface before fluvial step (m)", spines=spines)
show_map(fluv_surface, "Surface after one fluvial step (m)", spines=spines)
show_map(fluv_surface - uplifted_surface, "Fluvial elevation change (m)", cmap="coolwarm", spines=spines)
show_section(fluv_volume, HEIGHT // 2, "Geology after fluvial sync")
"""
    )
)

cells.append(
    md(
        """
# `_apply_talus_sloughing`

**Plain language.** After uplift (and optional fluvial erosion), any column whose
drop to a neighbour is steeper than the angle of repose loses its top voxel.
If `deposit_regolith` is true, that material reappears as regolith on the
steepest downslope neighbour. Gentle nappes and low spurs usually sit below the
threshold and keep their cover. High cores shed.

**Equations.**

```
max_dz_slices = floor( xy_res * tan(critical_slope_deg) / z_res )
unstable      if (top_k - min_neighbour_top_k) > max_dz_slices
```

Each relaxation pass strips one voxel from every currently unstable column.
Passes stop early if nothing is unstable. At 5 km pixels and 100 m slices,
`tan(32°) * 5000 / 100 ≈ 31` slices, so only drops larger than about 3.1 km
across one pixel fail. The same angle is much stricter on a 500 m production
grid.

**Parameters.**

- `critical_slope_deg` down: more columns fail, more talus.
- `talus_relaxation_passes` / `max_relaxation_passes` up: more voxels can leave
  a cliff in one tectonic step. `0` disables sloughing.
- `deposit_regolith=True`: mass is conserved as code `4` downslope.
  `False`: stripped material is exported.
"""
    )
)
cells.append(
    code(
        """
# Dedicated steep stack: 1 km pixels so a 32 deg threshold is a few slices, not 3 km.
talus_xy = 1_000
talus_h = talus_w = 24
talus_vol = np.zeros((N_Z, talus_h, talus_w), dtype=np.uint8)
talus_vol[:51] = 2
talus_vol[51:53] = 1
# Raise a 2.5 km tower of sedimentary cover in the centre.
talus_vol[51:76, 12, 12] = 1
before_top = np.array([
    [(np.where(talus_vol[:, r, c] != 0)[0].max() + 1) * Z_RES - DATUM_M for c in range(talus_w)]
    for r in range(talus_h)
])
after_vol = pg._apply_talus_sloughing(
    talus_vol,
    talus_xy,
    Z_RES,
    critical_slope_deg=32.0,
    max_relaxation_passes=8,
    deposit_regolith=True,
)
after_top = np.array([
    [(np.where(after_vol[:, r, c] != 0)[0].max() + 1) * Z_RES - DATUM_M
     if np.any(after_vol[:, r, c] != 0) else -DATUM_M
     for c in range(talus_w)]
    for r in range(talus_h)
])
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))
axes[0].imshow(before_top, origin="upper", cmap="terrain")
axes[0].set_title("Talus demo: surface before")
axes[1].imshow(after_top, origin="upper", cmap="terrain")
axes[1].set_title("Surface after 8 repose passes")
axes[2].imshow(after_vol[:, 12, :], origin="lower", aspect="auto", cmap=ROCK_CMAP, vmin=0, vmax=4)
axes[2].set_title("Section through the tower (regolith = green)")
fig.tight_layout()
plt.show()
print("centre height before/after", before_top[12, 12], after_top[12, 12])
"""
    )
)

cells.append(
    md(
        """
# `_extract_geology_surface`

**Plain language.** `update_topography` uses this to read a geology GeoTIFF
without loading the whole 3D stack into RAM. It walks bands from the top down
and, for each column, records the first non-air hit. Elevation is the top face
of that voxel; rock is the code stored there.

**Equation.** Same datum rule as `_surface_from_geology_volume`:

```
surface_elevation_m = (top_k + 1) * z_res - 5000
surface_rock        = volume[top_k]
```

Using the top face on both baseline and updated rasters cancels the constant
offset when the two surfaces are subtracted.

**Parameters.**

- `geology_z_resolution` converts slice index to metres.
- On the continuous-surface path, this function is still used for `updated`
  surface rock and for CRS / transform / band-count checks. Elevations then
  come from the continuous rasters instead.
"""
    )
)
cells.append(
    code(
        """
updated_volume = fluv_volume
UPDATED_GEOLOGY = OUT_DIR / "toy_updated_geology.tif"
write_geology(UPDATED_GEOLOGY, updated_volume)
base_elev, base_rock, _, _, _ = pg._extract_geology_surface(GEOLOGY_IN, Z_RES)
upd_elev, upd_rock, _, _, _ = pg._extract_geology_surface(UPDATED_GEOLOGY, Z_RES)
show_map(base_elev, "Baseline geology surface (m)")
show_map(upd_elev, "Updated geology surface (m)")
show_map(upd_rock.astype(np.float32), "Updated surface rock code", cmap=ROCK_CMAP, vmin=0, vmax=4)
show_map(upd_elev - base_elev, "Voxel delta updated - baseline (m)", cmap="coolwarm")
"""
    )
)

cells.append(
    md(
        """
# `_upsample_geology_delta`

**Plain language.** The geology delta lives on the coarse geology grid. This
helper reprojects that delta onto the fine topography grid so the 1 km DEM can
move with the mountains. Rock codes are nearest-neighbour, so a metamorphic
pixel stays metamorphic. Pixels outside the geology footprint stay at delta 0
and keep the base topography unchanged.

**Equations.**

```
delta_coarse = updated_elev - baseline_elev
delta_up     = reproject(delta_coarse, method = bilinear | cubic | lanczos)
rock_up      = reproject(surface_rock, method = nearest)
```

If `clamp_overshoot` is true, cubic/lanczos ringing is clipped to the 3×3
coarse neighbourhood:

```
delta_up = clip(delta_up, nearest(local_min_3x3), nearest(local_max_3x3))
```

Where the coarse neighbourhood is entirely 0, the upsampled delta stays 0.

**Parameters.**

- `resampling_method`: `bilinear` is smoother and safer; `cubic` (default) and
  `lanczos` are sharper and more prone to overshoot.
- `clamp_overshoot=True`: prevents fake moats around an uplifted range.
"""
    )
)
cells.append(
    code(
        """
delta_coarse = (upd_elev - base_elev).astype(np.float32)
delta_cubic, rock_up = pg._upsample_geology_delta(
    delta_coarse, upd_rock, CRS_TOY, TRANSFORM,
    (TOPO_HEIGHT, TOPO_WIDTH), CRS_TOY, TOPO_TRANSFORM,
    resampling_method="cubic", clamp_overshoot=True,
)
delta_unclamped, _ = pg._upsample_geology_delta(
    delta_coarse, upd_rock, CRS_TOY, TRANSFORM,
    (TOPO_HEIGHT, TOPO_WIDTH), CRS_TOY, TOPO_TRANSFORM,
    resampling_method="cubic", clamp_overshoot=False,
)
fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6))
axes[0].imshow(delta_coarse, origin="upper", cmap="coolwarm")
axes[0].set_title("Coarse delta")
axes[1].imshow(delta_unclamped, origin="upper", cmap="coolwarm")
axes[1].set_title("Cubic upsample, no clamp")
axes[2].imshow(delta_cubic, origin="upper", cmap="coolwarm")
axes[2].set_title("Cubic upsample, clamped")
fig.tight_layout()
plt.show()
print("unclamped min", float(delta_unclamped.min()), "clamped min", float(delta_cubic.min()))
"""
    )
)

cells.append(
    md(
        """
# `ridged_multifractal`

**Plain language.** Public noise helper used by micro-relief. Each Perlin octave
is folded into a ridge: values near 0.5 become crests, values near 0 or 1 become
valleys. Later octaves are stronger where the previous octave was already high,
so detail concentrates on the ridges.

**Equations.**

```
signal_i = (1 - |2 * perlin_i - 1|) ** sharpness
weight_0 = 1
result   = signal_0
weight   = signal_0
for i >= 1:
    weight   = clip(weight * gain, 0, 1)
    result  += signal_i * weight
output = result / octaves          # stays in [0, 1]
```

Octave `i` uses frequency `frequency * lacunarity ** i` and seed `seed + i`.

**Parameters.**

- `frequency` up: shorter wavelength, tighter ridges.
- `octaves` up: more fine detail.
- `lacunarity` up: each extra octave jumps farther in frequency.
- `gain` up: fine octaves stay visible farther from the main crests.
- `sharpness` up: narrower crests.
"""
    )
)
cells.append(
    code(
        """
grid_x, grid_y = pg._tile_coordinate_grid(MINX, MAXY, float(TOPO_RES), 0, TOPO_HEIGHT, 0, TOPO_WIDTH)
ridged = pg.ridged_multifractal(
    grid_x, grid_y, SEED, frequency=4.0e-5, octaves=4, lacunarity=2.0, gain=0.5, sharpness=2.0
)
ridged_sharp = pg.ridged_multifractal(
    grid_x, grid_y, SEED, frequency=4.0e-5, octaves=4, lacunarity=2.0, gain=0.5, sharpness=4.0
)
fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
axes[0].imshow(ridged, origin="upper", cmap="gray")
axes[0].set_title("ridged_multifractal, sharpness 2")
axes[1].imshow(ridged_sharp, origin="upper", cmap="gray")
axes[1].set_title("same seed, sharpness 4")
fig.tight_layout()
plt.show()
"""
    )
)

cells.append(
    md(
        """
# `_synthesize_rock_micro_relief`

**Plain language.** Adds alpine roughness only where the geology actually
changed. Untouched ocean floor and lowlands keep their original DEM. The noise
is signed, so the mean elevation of a mountain does not drift upward. Exposed
metamorphic cores are roughest; regolith aprons are smoothest.

**Equation.**

```
gate        = smoothstep(0, gate_delta_m, |delta_up|)
w_rock      = roughness[rock]
micro       = amplitude_m * gate * w_rock * (2 * ridged - 1)
micro       = 0 where delta_up == 0
```

Default roughness: air 0.00, sedimentary 0.45, metamorphic 1.00, volcanic 0.85,
regolith 0.20.

**Parameters.**

- `micro_relief_amplitude_m` up: taller crags. `0` disables the whole term.
- `micro_relief_gate_delta_m` up: roughness fades in more slowly as `|delta|`
  grows. Full amplitude is reached at this threshold.
- `micro_relief_frequency` up: shorter-wavelength texture.
- `octaves`, `lacunarity`, `gain`, `sharpness`: same meanings as in
  `ridged_multifractal`.
- `rock_roughness_weights`: override the default per-rock multipliers.
- `clamp_micro_relief_to_base` (orchestrator, not this helper): on uplifted
  pixels, `micro = max(micro, -0.5 * delta)`, which stops roughness from
  carving below the original DEM.
"""
    )
)
cells.append(
    code(
        """
micro = pg._synthesize_rock_micro_relief(
    delta_cubic,
    rock_up,
    TOPO_TRANSFORM,
    SEED,
)
show_map_topo = True
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
axes[0].imshow(delta_cubic, origin="upper", cmap="coolwarm")
axes[0].set_title("Upsampled delta (gate source)")
im = axes[1].imshow(micro, origin="upper", cmap="coolwarm")
axes[1].set_title("Rock-weighted micro-relief (m)")
fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
fig.tight_layout()
plt.show()
print("micro min/max", float(micro.min()), float(micro.max()))
print("micro is zero wherever delta is zero:", bool(np.all(micro[delta_cubic == 0.0] == 0.0)))
"""
    )
)

cells.append(
    md(
        """
# `_apply_topography_fluvial_dissection`

**Plain language.** Optional fine-grid incision after the coarse delta and
micro-relief have been added. It crops to the bounding box of pixels whose
`|delta| > 25 m`, treats low-change and submarine cells as sinks, and runs
Fastscape incision plus diffusion for `fluvial_erosion_steps` pulses. Coastal
lowlands outside that mask are written back unchanged. This is how 3–12 km
gorges appear below the geology-grid Nyquist limit.

**Equations.** Same stream-power and diffusion laws as the geology-grid fluvial
step, with topography defaults:

```
K defaults: air 0.0, sedimentary 0.8, metamorphic 0.18, volcanic 0.35, regolith 1.5
dt_step    = 1 / fluvial_erosion_steps
active     = |delta_up| > 25 m
sink       = ~active  or  z <= 0  or nodata  or crop border
```

Endorheic thresholds inside this crop are fixed at 5,000 km² and 80 m.

**Parameters.**

- `fluvial_erosion_steps = 0`: skip. Higher: more dissection, and each step uses
  a smaller `dt`.
- `fluvial_erosion_k_by_rock`: same meaning as geology-grid `K`, different
  defaults.
- `fluvial_erosion_m` / `fluvial_erosion_n`: area and slope exponents.
- `fluvial_diffusivity_m2` up: less jagged divide texture. Default `4e4` is much
  smaller than the geology-grid `1.5e6`, because the fine grid already carries
  short-wavelength relief.
"""
    )
)
cells.append(
    code(
        """
# Fine base DEM: resample the continuous toy surface, then add delta + micro-relief.
base_topo = np.zeros((TOPO_HEIGHT, TOPO_WIDTH), dtype=np.float32)
from rasterio.warp import reproject, Resampling
reproject(
    source=base_surface,
    destination=base_topo,
    src_transform=TRANSFORM,
    src_crs=CRS_TOY,
    dst_transform=TOPO_TRANSFORM,
    dst_crs=CRS_TOY,
    resampling=Resampling.cubic,
)
combined = (base_topo + delta_cubic + micro).astype(np.float32)
dissected = pg._apply_topography_fluvial_dissection(
    combined,
    delta_cubic,
    rock_up,
    None,
    float(TOPO_RES),
    fluvial_erosion_steps=4,
    fluvial_erosion_k_by_rock=None,
    fluvial_erosion_m=0.45,
    fluvial_erosion_n=1.0,
    fluvial_diffusivity_m2=4.0e4,
    n_workers=1,
    tile_size=512,
    verbose=True,
)
fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6))
axes[0].imshow(combined, origin="upper", cmap="terrain")
axes[0].set_title("DEM before fine incision")
axes[1].imshow(dissected, origin="upper", cmap="terrain")
axes[1].set_title("DEM after 4 fine fluvial steps")
axes[2].imshow(dissected - combined, origin="upper", cmap="coolwarm")
axes[2].set_title("Fine incision change (m)")
fig.tight_layout()
plt.show()
"""
    )
)

cells.append(
    md(
        """
# End-to-end check on the toy domain

The cells above isolate operators. This last cell runs the two orchestrators
with the same toy inputs, so the composed result can be compared with the
parts. Province uplift and geology-grid fluvial erosion are switched on here
so those optional branches are visible.
"""
    )
)
cells.append(
    code(
        """
geology_out = OUT_DIR / "toy_elevate_geology.tif"
surface_out = OUT_DIR / "toy_elevate_surface.tif"
flow_out = OUT_DIR / "toy_elevate_flow.tif"
topo_out = OUT_DIR / "toy_update_topography.tif"
base_topo_path = OUT_DIR / "toy_base_topo.tif"
write_int16_raster(
    base_topo_path,
    np.rint(base_topo).astype(np.int16),
    TOPO_TRANSFORM,
    TOPO_HEIGHT,
    TOPO_WIDTH,
)

pg.elevate_geology(
    geology_input_raster_path=GEOLOGY_IN,
    geology_output_raster_path=geology_out,
    spine_gpkg_path=SPINE_GPKG,
    spine_layer_name="spines",
    spine_epoch=1,
    geology_xy_resolution=XY_RES,
    geology_z_resolution=Z_RES,
    geology_bbox=BBOX,
    seed=SEED,
    n_steps=4,
    enable_province_field=True,
    input_surface_raster_path=SURFACE_IN,
    ocean_mask_path=OCEAN_GPKG,
    ocean_mask_layer="water_bodies",
    output_surface_raster_path=surface_out,
    enable_fluvial_erosion=True,
    n_post_erosion_steps=1,
    output_flow_acc_raster_path=flow_out,
    n_workers=1,
    verbose=True,
)
pg.update_topography(
    base_topography_raster_path=base_topo_path,
    baseline_geology_raster_path=GEOLOGY_IN,
    updated_geology_raster_path=geology_out,
    output_topography_raster_path=topo_out,
    geology_z_resolution=Z_RES,
    seed=SEED,
    baseline_surface_raster_path=SURFACE_IN,
    updated_surface_raster_path=surface_out,
    fluvial_erosion_steps=2,
    n_workers=1,
    verbose=True,
)

elev_surface, _, _, _, _ = pg._extract_geology_surface(geology_out, Z_RES)
with rasterio.open(surface_out) as dataset:
    cont_surface = dataset.read(1)
with rasterio.open(topo_out) as dataset:
    topo = dataset.read(1)
show_map(elev_surface, "Orchestrator: voxel surface after elevate_geology (m)", spines=spines)
show_map(cont_surface, "Orchestrator: continuous surface_m (m)", spines=spines)
fig, ax = plt.subplots(figsize=(6.2, 5.2))
image = ax.imshow(topo, origin="upper", cmap="terrain")
ax.set_title("Orchestrator: update_topography output (m)")
fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
plt.show()
"""
    )
)

cells.append(
    md(
        """
# Spec notes noticed while reading the code

These are implementation facts that differ from nearby comments or from unused
arguments. They do not change the walkthrough above; they are listed so the
black box is described as it runs.

- `_advect_geology_step` cover-thinning depth is `_COVER_THINNING_DEPTH_M = 1500`.
  Some comments in the same function still say `5000`.
- Cover thinning uses `z_interface = decollement_elevation_m + cumulative_uplift_m`,
  so the thinning window rides upward with the rising column.
- `_build_tectonic_province_field` comments sketch `min(s1, 1.5)` and
  `sqrt(s1*s2)` strength scales. The kernel uses
  `min(1, 0.65 + 0.15*s1)` and `min(1, 0.6 + 0.2*sqrt(s1*s2))`.
- `ocean_mask_name` is unused. Ocean features are `Type == "ocean"`.
- `update_topography` resamples optional continuous surfaces onto the geology
  grid before checking shape and dtype. The docstring still says those files
  must already match.
- At 5 km geology pixels, the default 32° talus threshold corresponds to a
  multi-kilometre drop per pixel. Talus is therefore much more active on a
  500 m production grid than on this toy grid.
"""
    )
)

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "wfrp-mapping-code",
            "language": "python",
            "name": "wfrp-mapping-code",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": cells,
}

NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"wrote {NOTEBOOK_PATH} with {len(cells)} cells")
