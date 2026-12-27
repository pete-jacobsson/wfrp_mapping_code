"""Visualization functions for the WFRP physical geography mapping pipeline."""

### IMPORTS ###
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import geopandas as gpd  # type: ignore[import-untyped]
import matplotlib.pyplot as plt
import numpy as np
import rasterio  # type: ignore[import-untyped]
from geopandas import GeoDataFrame
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.colors import (
    BoundaryNorm,
    LightSource,
    ListedColormap,
    LogNorm,
    Normalize,
)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from numpy.typing import NDArray
from pyproj import CRS
from rasterio.warp import Resampling, reproject  # type: ignore[import-untyped]

_GEOLOGY_DATUM_OFFSET_M = 5_000
_LOG_ELEVATION_TICKS_M = (0.0, 100.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0)
_DEFAULT_GEOLOGY_PALETTE: dict[int, tuple[str, str]] = {
    0: ("Air", "#F2F2F2"),
    1: ("Sedimentary", "#E6D59B"),
    2: ("Metamorphic", "#8C6BB1"),
    3: ("Volcanic", "#C84B31"),
    4: ("Regolith", "#66A68D"),
}


def _load_vector_masks(
    mask_paths: Sequence[str | Path],
    mask_layers: Sequence[str | None] | None = None,
    mask_names: Sequence[str] | None = None,
    target_crs: str | CRS | None = None,
) -> list[tuple[str, GeoDataFrame]]:
    """
    Read one or more vector mask files and align them to a target CRS.

    Shared helper called by both `visualize_raster` and `visualize_geology` so
    multiple vector overlays (e.g., oceans, lakes, glacial extents) are loaded
    and reprojected consistently.

    ARGS:
        mask_paths (Sequence[str | Path]): One or more paths to vector files
            (e.g., `.gpkg`, `.shp`, `.geojson`).
        mask_layers (Sequence[str | None] | None): Optional layer names matching
            `mask_paths` (used for multi-layer GeoPackages). Pass `None` entries
            for single-layer files or omit to read each file's default layer.
        mask_names (Sequence[str] | None): Optional human-readable labels for
            each mask (used in legends). Defaults to the layer name or file
            stem when omitted.
        target_crs (str | CRS | None): Optional CRS to reproject all loaded
            masks into so they match the base raster. Defaults to `None` (keep
            each mask's native CRS).

    RETURNS:
        list[tuple[str, GeoDataFrame]]: List of `(label, gdf)` tuples in the
            same order as `mask_paths`.

    RAISES:
        FileNotFoundError: If any path in `mask_paths` does not exist.
        ValueError: If `mask_layers` or `mask_names` is provided with a length
            different from `mask_paths`.

    Tests:
        - None (visual test by the user)
    """
    if mask_layers is not None and len(mask_layers) != len(mask_paths):
        raise ValueError("mask_layers length must match mask_paths")
    if mask_names is not None and len(mask_names) != len(mask_paths):
        raise ValueError("mask_names length must match mask_paths")

    loaded: list[tuple[str, GeoDataFrame]] = []
    for index, mask_path in enumerate(mask_paths):
        path = Path(mask_path)
        if not path.exists():
            raise FileNotFoundError(f"Mask file does not exist: {path}")

        layer = None if mask_layers is None else mask_layers[index]
        if layer is None:
            gdf = gpd.read_file(path)
        else:
            gdf = gpd.read_file(path, layer=layer)
        if "Type" in gdf.columns:
            gdf = gdf[gdf["Type"] == "ocean"]

        if mask_names is not None:
            label = mask_names[index]
        elif layer is not None:
            label = layer
        else:
            label = path.stem

        if target_crs is not None:
            gdf = gdf.to_crs(target_crs)
        loaded.append((label, gdf))
    return loaded


def _plot_vector_masks(
    ax: Any,
    masks: Sequence[tuple[str, GeoDataFrame]],
    mask_color: str | Sequence[str] = "#3B4B59",
    mask_alpha: float = 0.85,
    mask_edgecolor: str = "#1F2933",
    mask_linewidth: float = 0.6,
) -> Any:
    """
    Draw one or more vector mask overlays onto an existing Matplotlib axes.

    Shared helper called by both `visualize_raster` and `visualize_geology` to
    render mask polygons in a distinct solid color (defaulting to dark
    steel-gray) separate from the raster color scale.

    ARGS:
        ax (Any): Matplotlib `Axes` object onto which the masks are drawn.
        masks (Sequence[tuple[str, GeoDataFrame]]): Sequence of `(label, gdf)`
            pairs as returned by `_load_vector_masks`.
        mask_color (str | Sequence[str]): Fill color applied to all masks, or a
            per-mask sequence of colors matching `masks`. Defaults to dark
            steel-gray (`"#3B4B59"`).
        mask_alpha (float): Opacity of the mask fill in `[0.0, 1.0]`. Defaults
            to `0.85`.
        mask_edgecolor (str): Outline color for mask geometries. Defaults to
            `"#1F2933"`.
        mask_linewidth (float): Outline width in points. Defaults to `0.6`.

    RETURNS:
        Any: The updated Matplotlib `Axes` object (with mask overlays plotted).

    RAISES:
        ValueError: If `mask_color` is a sequence (not `str`) whose length does
            not match `masks`, or if `mask_alpha` is outside `[0.0, 1.0]`.

    Tests:
        - None (visual test by the user)
    """
    if mask_alpha < 0.0 or mask_alpha > 1.0:
        raise ValueError("mask_alpha must be in [0.0, 1.0]")
    if not isinstance(mask_color, str) and len(mask_color) != len(masks):
        raise ValueError("mask_color sequence length must match masks")

    for index, (_label, gdf) in enumerate(masks):
        color = mask_color if isinstance(mask_color, str) else mask_color[index]
        gdf.plot(
            ax=ax,
            color=color,
            alpha=mask_alpha,
            edgecolor=mask_edgecolor,
            linewidth=mask_linewidth,
        )
    return ax


def _set_log_elevation_colorbar_ticks(colorbar: Colorbar, vmax_m: float) -> None:
    ticks_m = [tick for tick in _LOG_ELEVATION_TICKS_M if tick <= vmax_m]
    if not ticks_m or ticks_m[-1] < vmax_m:
        ticks_m.append(float(vmax_m))
    colorbar.set_ticks([tick + 1.0 for tick in ticks_m])
    colorbar.set_ticklabels([str(round(tick)) for tick in ticks_m])


def visualize_topography(
    raster_path: str | Path,
    mask_paths: Sequence[str | Path] | None = None,
    mask_layers: Sequence[str | None] | None = None,
    mask_names: Sequence[str] | None = None,
    cmap: str = "terrain",
    mask_color: str | Sequence[str] = "#3B4B59",
    stretch_gamma: float = 1.0,
    hillshade: bool = False,
    flow_acc_raster_path: str | Path | None = None,
    flow_acc_quantile: float = 0.97,
    title: str | None = None,
    figsize: tuple[float, float] = (12.0, 10.0),
) -> None:
    """
    Visualize a continuous topography raster with optional vector mask overlays.

    Wrapper that reads the raster via `rasterio`, renders it with a continuous
    color gradient (`cmap`, defaulting to `"terrain"`) and colorbar, and
    optionally loads and overlays one or more vector masks via
    `_load_vector_masks` and `_plot_vector_masks` in a separate solid color
    (defaulting to dark steel-gray).

    Optional diagnostic relief enhancements (all disabled by default for
    backward compatibility):
        - `stretch_gamma != 1.0` (e.g., `0.55`): clamps display floor to
          `0.0` (`band_display = np.maximum(band_filled, 0.0)`), sets
          `vmax_m = max(1.0, float(np.nanmax(band_display)))`, and applies
          `LogNorm(vmin=1.0, vmax=vmax_m + 1.0)` to `band_display + 1.0` so
          lowland relief stays legible alongside `6,000–8,000 m` peaks. The
          colorbar remains labeled in meters. The numeric `stretch_gamma`
          value is unused beyond enabling this log stretch.
        - `hillshade=True`: renders via
          `matplotlib.colors.LightSource(azdeg=315, altdeg=35).shade_rgb(rgb,
          band_display, blend_mode="soft", vert_exag=3.0, dx=res_m, dy=res_m)`
          using the same `z <= 0` clamped `band_display` where
          `rgb = cmap(norm(color_band))[..., :3]` and `color_band` is
          `band_display + 1.0` under the log stretch, otherwise
          `band_display`. The colorbar is attached to
          `ScalarMappable(norm=norm, cmap=cmap)`.
        - `flow_acc_raster_path`: nearest-neighbor reprojects `flow_acc_m2`
          onto the topography grid (`Resampling.nearest`) and overlays pixels
          strictly above `flow_acc_quantile` in blue (`"#1F77B4"`) at
          `alpha=0.55` for dev checks.

    ARGS:
        raster_path (str | Path): Path to the raster file (e.g., GeoTIFF) to
            visualize.
        mask_paths (Sequence[str | Path] | None): Optional sequence of vector
            mask file paths to overlay on the raster. Defaults to `None`.
        mask_layers (Sequence[str | None] | None): Optional layer names
            corresponding to `mask_paths` (for multi-layer GeoPackages).
            Defaults to `None`.
        mask_names (Sequence[str] | None): Optional display labels for the
            masks in the legend. Defaults to `None`.
        cmap (str): Name of the Matplotlib color gradient used for raster
            values. Defaults to `"terrain"` for topography.
        mask_color (str | Sequence[str]): Separate color (or per-mask colors)
            used to draw mask overlays. Defaults to dark steel-gray
            (`"#3B4B59"`).
        stretch_gamma (float): Positive switch for hypsometric color scaling
            (`1.0` = linear; any other value enables the log elevation
            stretch). Defaults to `1.0`.
        hillshade (bool): [Planned] Whether to blend NW-lit shaded relief over
            the topography colormap. Defaults to `False`.
        flow_acc_raster_path (str | Path | None): [Planned] Optional path to
            diagnostic `flow_acc_m2` GeoTIFF from `elevate_geology` overlaid as
            semi-transparent drainage channels. Defaults to `None`.
        flow_acc_quantile (float): [Planned] Quantile in `(0.0, 1.0)` above
            which `flow_acc_m2` pixels are drawn as channel overlays. Defaults
            to `0.97`.
        title (str | None): Optional plot title. Defaults to `None`.
        figsize (tuple[float, float]): Figure `(width, height)` in inches.
            Defaults to `(12.0, 10.0)`.

    RETURNS:
        None: Displays the raster visualization in the Jupyter cell output.

    RAISES:
        FileNotFoundError: If `raster_path`, `flow_acc_raster_path` (when
            provided), or any path in `mask_paths` does not exist.
        ValueError: If mask argument lengths mismatch, `cmap` is invalid,
            `stretch_gamma <= 0`, or `flow_acc_quantile` is outside `(0, 1)`.

    Tests:
        - None (visual test by the user)
    """
    raster_file = Path(raster_path)
    if not raster_file.exists():
        raise FileNotFoundError(f"Raster file does not exist: {raster_file}")

    try:
        cmap_obj = plt.get_cmap(cmap)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Invalid cmap: {cmap}") from exc
    if stretch_gamma <= 0.0:
        raise ValueError("stretch_gamma must be > 0")
    if flow_acc_quantile <= 0.0 or flow_acc_quantile >= 1.0:
        raise ValueError("flow_acc_quantile must be in (0, 1)")

    if mask_paths is None:
        if mask_layers is not None or mask_names is not None:
            raise ValueError("mask_layers and mask_names require mask_paths")
    else:
        if mask_layers is not None and len(mask_layers) != len(mask_paths):
            raise ValueError("mask_layers length must match mask_paths")
        if mask_names is not None and len(mask_names) != len(mask_paths):
            raise ValueError("mask_names length must match mask_paths")

    with rasterio.open(raster_file) as dataset:
        band = dataset.read(1, masked=True)
        extent = (
            dataset.bounds.left,
            dataset.bounds.right,
            dataset.bounds.bottom,
            dataset.bounds.top,
        )
        raster_crs = dataset.crs
        raster_transform = dataset.transform
        raster_height = int(dataset.height)
        raster_width = int(dataset.width)
        res_m = abs(float(dataset.transform.a))

    band_filled = np.asarray(band.filled(np.nan), dtype=np.float32)
    if stretch_gamma != 1.0 or hillshade:
        band_display = np.maximum(band_filled, 0.0)
    else:
        band_display = band_filled
    color_band = band_display
    vmax_m = 1.0
    if stretch_gamma != 1.0:
        finite = band_display[np.isfinite(band_display)]
        vmax_m = 1.0 if finite.size == 0 else max(1.0, float(np.nanmax(finite)))
        color_band = band_display + np.float32(1.0)
        norm: LogNorm | None = LogNorm(
            vmin=1.0,
            vmax=vmax_m + 1.0,
        )
    else:
        norm = None

    figure, ax = plt.subplots(figsize=figsize)
    if hillshade:
        display_norm = (
            norm
            if norm is not None
            else Normalize(
                vmin=float(np.nanmin(band_display)),
                vmax=float(np.nanmax(band_display)),
            )
        )
        shade_values = color_band if norm is not None else band_display
        rgb = cmap_obj(display_norm(shade_values))[..., :3]
        shaded = LightSource(azdeg=315, altdeg=35).shade_rgb(
            rgb,
            band_display,
            blend_mode="soft",
            vert_exag=3.0,
            dx=res_m,
            dy=res_m,
        )
        ax.imshow(
            shaded,
            extent=extent,
            origin="upper",
            interpolation="nearest",
        )
        colorbar = figure.colorbar(
            ScalarMappable(norm=display_norm, cmap=cmap_obj),
            ax=ax,
            fraction=0.046,
            pad=0.04,
        )
    else:
        image = ax.imshow(
            color_band if stretch_gamma != 1.0 else band,
            cmap=cmap,
            extent=extent,
            origin="upper",
            interpolation="nearest",
            norm=norm,
        )
        colorbar = figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    if stretch_gamma != 1.0:
        _set_log_elevation_colorbar_ticks(colorbar, vmax_m)

    if flow_acc_raster_path is not None:
        flow_path = Path(flow_acc_raster_path)
        if not flow_path.exists():
            raise FileNotFoundError(
                f"Flow accumulation raster does not exist: {flow_path}"
            )
        with rasterio.open(flow_path) as flow_ds:
            flow_src = np.asarray(flow_ds.read(1), dtype=np.float32)
            flow_dst = np.zeros((raster_height, raster_width), dtype=np.float32)
            reproject(
                source=flow_src,
                destination=flow_dst,
                src_transform=flow_ds.transform,
                src_crs=flow_ds.crs,
                dst_transform=raster_transform,
                dst_crs=raster_crs,
                resampling=Resampling.nearest,
            )
        finite_flow = flow_dst[np.isfinite(flow_dst)]
        if finite_flow.size > 0:
            threshold = float(np.quantile(finite_flow, flow_acc_quantile))
            overlay = np.ma.masked_where(flow_dst <= threshold, flow_dst)
            ax.imshow(
                overlay,
                cmap=ListedColormap(["#1F77B4"]),
                extent=extent,
                origin="upper",
                interpolation="nearest",
                alpha=0.55,
            )

    if mask_paths is not None:
        masks = _load_vector_masks(
            mask_paths,
            mask_layers=mask_layers,
            mask_names=mask_names,
            target_crs=raster_crs,
        )
        _plot_vector_masks(
            ax,
            masks,
            mask_color=mask_color,
            mask_alpha=1.0,
        )
        legend_handles = []
        for index, (label, _gdf) in enumerate(masks):
            color = mask_color if isinstance(mask_color, str) else mask_color[index]
            legend_handles.append(
                Patch(
                    facecolor=color,
                    edgecolor=color,
                    label=label,
                    alpha=1.0,
                )
            )
        if legend_handles:
            ax.legend(handles=legend_handles, loc="lower right")

    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_autoscale_on(False)
    for artist in (*ax.collections, *ax.patches, *ax.images, *ax.lines):
        artist.set_clip_on(True)
        artist.set_clip_path(ax.patch)

    if title is not None:
        ax.set_title(title)
    ax.set_xlabel("Easting")
    ax.set_ylabel("Northing")
    figure.tight_layout()
    plt.show()


def _extract_surface_geology(
    geology_volume: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    """
    Derive the 2D surface geology map from a 3D geology volume.

    For each `(y, x)` column in `geology_volume` (ordered from lowest z-slice
    at index `0` to highest z-slice at index `n_z - 1`), selects the value of
    the highest non-air (`!= 0`) voxel. Columns containing only air (`0`)
    remain `0`.

    ARGS:
        geology_volume (NDArray[np.uint8]): 3D geology array of shape
            `(n_z, height, width)` with rock-type codes `0`–`4`.

    RETURNS:
        NDArray[np.uint8]: 2D surface geology array of shape `(height, width)`.

    RAISES:
        ValueError: If `geology_volume` is not a 3D array or has zero z-slices.

    Tests:
        - None (visual test by the user)
    """
    if geology_volume.ndim != 3 or geology_volume.shape[0] == 0:
        raise ValueError("geology_volume must be a 3D array with at least one z-slice")

    non_air = geology_volume != 0
    has_rock = non_air.any(axis=0)
    highest_from_top = non_air[::-1, :, :].argmax(axis=0)
    z_index = geology_volume.shape[0] - 1 - highest_from_top
    surface = np.take_along_axis(
        geology_volume,
        z_index[np.newaxis, :, :],
        axis=0,
    )[0]
    surface = np.where(has_rock, surface, np.uint8(0))
    return np.asarray(surface, dtype=np.uint8)


def _extract_geology_slice(
    geology_volume: NDArray[np.uint8],
    elevation_m: float,
    z_resolution: int,
    datum_offset_m: int = _GEOLOGY_DATUM_OFFSET_M,
) -> NDArray[np.uint8]:
    """
    Extract a single 2D horizontal slice at a given elevation relative to datum.

    Converts `elevation_m` (where `0` m is the topographic datum and negative
    values lie below datum) into a z-slice index using
    `floor((elevation_m + datum_offset_m) / z_resolution)`.

    ARGS:
        geology_volume (NDArray[np.uint8]): 3D geology array of shape
            `(n_z, height, width)`.
        elevation_m (float): Target elevation in meters relative to datum
            (e.g., `0.0` for datum, `-500.0` for 500 m below datum).
        z_resolution (int): Vertical slice thickness in meters.
        datum_offset_m (int): Height of datum above the base of the geology
            volume in meters. Defaults to `5000`.

    RETURNS:
        NDArray[np.uint8]: 2D horizontal geology slice of shape
            `(height, width)`.

    RAISES:
        ValueError: If `geology_volume` is not 3D, `z_resolution <= 0`, or the
            requested `elevation_m` maps outside `[0, n_z - 1]`.

    Tests:
        - None (visual test by the user)
    """
    if geology_volume.ndim != 3:
        raise ValueError("geology_volume must be a 3D array")
    if z_resolution <= 0:
        raise ValueError("z_resolution must be > 0")

    slice_index = math.floor((elevation_m + datum_offset_m) / z_resolution)
    if slice_index < 0 or slice_index >= geology_volume.shape[0]:
        raise ValueError("elevation_m maps outside the geology volume")
    return np.asarray(geology_volume[slice_index], dtype=np.uint8)


def _build_geology_palette(
    palette: Mapping[int, tuple[str, str]] | None = None,
) -> tuple[ListedColormap, BoundaryNorm, list[Patch]]:
    """
    Build a discrete colormap, norm, and legend patches for geology rock types.

    Uses a tone-based, color-blind friendly discrete palette by default
    (`_DEFAULT_GEOLOGY_PALETTE`) covering rock codes `0` (Air) through
    `4` (Regolith), distinct from the dark steel-gray vector mask color.

    ARGS:
        palette (Mapping[int, tuple[str, str]] | None): Optional mapping from
            integer rock code to `(label, hex_color)`. Defaults to
            `_DEFAULT_GEOLOGY_PALETTE`.

    RETURNS:
        tuple[ListedColormap, BoundaryNorm, list[Patch]]: Discrete Matplotlib
            colormap, boundary normalization aligning each integer code to its
            color bin, and legend `Patch` handles for all rock classes.

    RAISES:
        ValueError: If `palette` is empty or contains non-contiguous/negative
            rock codes.

    Tests:
        - None (visual test by the user)
    """
    resolved_palette = _DEFAULT_GEOLOGY_PALETTE if palette is None else palette
    if len(resolved_palette) == 0:
        raise ValueError("palette must not be empty")

    codes = sorted(resolved_palette)
    if codes[0] < 0:
        raise ValueError("palette rock codes must be non-negative")
    if codes != list(range(codes[0], codes[-1] + 1)):
        raise ValueError("palette rock codes must be contiguous")

    colors = [resolved_palette[code][1] for code in codes]
    cmap = ListedColormap(colors)
    boundaries = np.arange(codes[0] - 0.5, codes[-1] + 1.0, 1.0)
    norm = BoundaryNorm(boundaries, ncolors=cmap.N)
    legend_handles = [
        Patch(
            facecolor=resolved_palette[code][1],
            edgecolor=resolved_palette[code][1],
            label=resolved_palette[code][0],
            alpha=1.0,
        )
        for code in codes
    ]
    return cmap, norm, legend_handles


def visualize_geology(
    raster_path: str | Path,
    z_resolution: int = 100,
    mask_paths: Sequence[str | Path] | None = None,
    mask_layers: Sequence[str | None] | None = None,
    mask_names: Sequence[str] | None = None,
    palette: Mapping[int, tuple[str, str]] | None = None,
    mask_color: str | Sequence[str] = "#3B4B59",
    title: str | None = None,
    figsize: tuple[float, float] = (18.0, 6.0),
) -> None:
    """
    Visualize a 3D geology raster across three horizontal panels with a shared legend.

    Reads a multi-band `uint8` geology GeoTIFF of shape `(n_z, height, width)`
    where bands are ordered bottom-to-top and datum (`0` m) sits at `5,000` m
    above the base, then displays three horizontally arranged panels:
        1. **Surface geology** — highest non-air (`!= 0`) rock code per pixel;
           vector masks overlaid.
        2. **Datum (`0` m)** — horizontal slice at topographic datum; vector
           masks overlaid.
        3. **Subsurface (`-500` m)** — horizontal slice 500 m below datum;
           displayed unmasked.

    Re-uses `_load_vector_masks` and `_plot_vector_masks` for consistent mask
    handling across visualization functions, and renders all three panels with
    a single shared figure-level legend using a tone-based, color-blind
    friendly categorical palette.

    ARGS:
        raster_path (str | Path): Path to the 3D multi-band `uint8` geology
            GeoTIFF raster.
        z_resolution (int): Vertical slice thickness in meters used to index
            elevation slices. Defaults to `100`.
        mask_paths (Sequence[str | Path] | None): Optional sequence of vector
            mask file paths (e.g., ocean polygon) to overlay on the surface and
            datum panels only. Defaults to `None`.
        mask_layers (Sequence[str | None] | None): Optional layer names
            corresponding to `mask_paths` (for multi-layer GeoPackages).
            Defaults to `None`.
        mask_names (Sequence[str] | None): Optional display labels for masks in
            the shared legend. Defaults to `None`.
        palette (Mapping[int, tuple[str, str]] | None): Optional mapping of
            rock code to `(label, hex_color)`. Defaults to the module's
            tone-based color-blind friendly palette (`_DEFAULT_GEOLOGY_PALETTE`).
        mask_color (str | Sequence[str]): Fill color (or per-mask colors) for
            vector mask overlays on the surface and datum panels. Defaults to
            dark steel-gray (`"#3B4B59"`).
        title (str | None): Optional overall figure title (`suptitle`).
            Defaults to `None`.
        figsize (tuple[float, float]): Figure `(width, height)` in inches for
            the 1×3 horizontal layout. Defaults to `(18.0, 6.0)`.

    RETURNS:
        None: Displays the 3-panel geology figure in the Jupyter cell output.

    RAISES:
        FileNotFoundError: If `raster_path` or any path in `mask_paths` does
            not exist.
        ValueError: If `z_resolution <= 0`, mask argument lengths mismatch, or
            slice extraction fails.

    Tests:
        - None (visual test by the user)
    """
    raster_file = Path(raster_path)
    if not raster_file.exists():
        raise FileNotFoundError(f"Raster file does not exist: {raster_file}")
    if z_resolution <= 0:
        raise ValueError("z_resolution must be > 0")
    if mask_paths is not None:
        if mask_layers is not None and len(mask_layers) != len(mask_paths):
            raise ValueError("mask_layers length must match mask_paths")
        if mask_names is not None and len(mask_names) != len(mask_paths):
            raise ValueError("mask_names length must match mask_paths")
        if not isinstance(mask_color, str) and len(mask_color) != len(mask_paths):
            raise ValueError("mask_color sequence length must match mask_paths")

    with rasterio.open(raster_file) as dataset:
        volume = np.asarray(dataset.read(), dtype=np.uint8)
        extent = (
            dataset.bounds.left,
            dataset.bounds.right,
            dataset.bounds.bottom,
            dataset.bounds.top,
        )
        raster_crs = dataset.crs

    surface_map = _extract_surface_geology(volume)
    datum_slice = _extract_geology_slice(
        volume,
        elevation_m=0.0,
        z_resolution=z_resolution,
    )
    subsurface_slice = _extract_geology_slice(
        volume,
        elevation_m=-500.0,
        z_resolution=z_resolution,
    )
    cmap, norm, legend_handles = _build_geology_palette(palette)

    masks: list[tuple[str, GeoDataFrame]] = []
    if mask_paths is not None:
        masks = _load_vector_masks(
            mask_paths,
            mask_layers=mask_layers,
            mask_names=mask_names,
            target_crs=raster_crs,
        )
        for index, (label, _gdf) in enumerate(masks):
            color = mask_color if isinstance(mask_color, str) else mask_color[index]
            legend_handles.append(
                Patch(
                    facecolor=color,
                    edgecolor=color,
                    label=label,
                    alpha=1.0,
                )
            )

    figure, axes = plt.subplots(1, 3, figsize=figsize, sharex=True, sharey=True)
    panels = (
        (axes[0], "Surface Geology", surface_map, True),
        (axes[1], "Datum (0 m)", datum_slice, True),
        (axes[2], "Subsurface (-500 m)", subsurface_slice, False),
    )
    for ax, panel_title, data_2d, apply_masks in panels:
        ax.imshow(
            data_2d,
            cmap=cmap,
            norm=norm,
            extent=extent,
            origin="upper",
            interpolation="nearest",
        )
        if apply_masks and masks:
            _plot_vector_masks(
                ax,
                masks,
                mask_color=mask_color,
                mask_alpha=1.0,
            )
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_autoscale_on(False)
        for artist in (*ax.collections, *ax.patches, *ax.images, *ax.lines):
            artist.set_clip_on(True)
            artist.set_clip_path(ax.patch)
        ax.set_title(panel_title)
        ax.set_xlabel("Easting")
    axes[0].set_ylabel("Northing")

    figure.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=min(len(legend_handles), 6),
        bbox_to_anchor=(0.5, -0.02),
    )
    if title is not None:
        figure.suptitle(title)
    figure.tight_layout()
    figure.subplots_adjust(bottom=0.22)
    plt.show()



def _read_spines(
    spine_gpkg_path: str | Path,
    spine_layer_name: str,
    spine_epoch: int,
) -> GeoDataFrame:
    """
    Read, validate, and epoch-filter a mountain spine layer from a GeoPackage.

    Confirms the GeoPackage file exists and contains `spine_layer_name`, checks
    for the required columns (`geometry`, `generation`, `uplift_epoch`), and
    returns only rows matching `spine_epoch`.

    ARGS:
        spine_gpkg_path (str | Path): Path to the GeoPackage containing the
            generated mountain spine network.
        spine_layer_name (str): Name of the layer to read from the GeoPackage.
        spine_epoch (int): Tectonic epoch to filter on
            (`uplift_epoch == spine_epoch`).

    RETURNS:
        GeoDataFrame: Filtered spine network containing `geometry`,
            `generation`, and `uplift_epoch` (plus any lineage metadata).

    RAISES:
        FileNotFoundError: If `spine_gpkg_path` does not exist.
        ValueError: If `spine_layer_name` is empty or missing from the
            GeoPackage, required columns are missing, or no rows match
            `spine_epoch`.

    Tests:
        - None (visual test by the user)
    """
    spine_path = Path(spine_gpkg_path)
    if not spine_path.exists():
        raise FileNotFoundError(f"Spine GeoPackage does not exist: {spine_path}")
    if spine_layer_name == "":
        raise ValueError("spine_layer_name must be non-empty")

    layers = gpd.list_layers(spine_path)
    layer_names = {str(name) for name in layers["name"].tolist()}
    if spine_layer_name not in layer_names:
        raise ValueError(f"spine_layer_name not found: {spine_layer_name}")

    spines = gpd.read_file(spine_path, layer=spine_layer_name)
    required_columns = {"geometry", "generation", "uplift_epoch"}
    if not required_columns <= set(spines.columns):
        raise ValueError("spine layer is missing required columns")

    filtered = spines[spines["uplift_epoch"] == spine_epoch]
    if filtered.empty:
        raise ValueError(f"no spines match spine_epoch={spine_epoch}")
    return filtered


def _build_spine_generation_style(
    generations: Sequence[int],
    cmap_name: str = "Greys_r",
    max_shade: float = 0.5,
    base_linewidth: float = 2.0,
    min_linewidth: float = 0.6,
) -> tuple[dict[int, Any], dict[int, float], list[Line2D]]:
    """
    Build per-generation colors, linewidths, and legend handles for spines.

    Maps sorted unique `generation` integers evenly onto `[0.0, max_shade]` of
    `cmap_name` (defaulting to inverted Matplotlib `"Greys_r"` capped at `0.5`
    so canonical master spines at generation `0` are darkest and the highest
    generation stops at mid-gray). Optionally tapers linewidths from
    `base_linewidth` (generation `0`) down to `min_linewidth` (highest
    generation).

    ARGS:
        generations (Sequence[int]): Generation indices present in the spine
            network (e.g., `[0, 1, 2]`).
        cmap_name (str): Matplotlib colormap name used to assign grayscale
            shades. Defaults to `"Greys_r"`.
        max_shade (float): Upper cutoff in `(0.0, 1.0]` along the colormap so
            the finest generation remains visible. Defaults to `0.5`.
        base_linewidth (float): Line width in points for the lowest generation
            (canonical master spines). Defaults to `2.0`.
        min_linewidth (float): Line width in points for the highest generation.
            Defaults to `0.6`.

    RETURNS:
        tuple[dict[int, Any], dict[int, float], list[Line2D]]:
            - `color_map`: maps `generation -> RGBA color`.
            - `linewidth_map`: maps `generation -> linewidth`.
            - `legend_handles`: `Line2D` handles ordered from lowest to highest
              generation.

    RAISES:
        ValueError: If `generations` is empty, `cmap_name` is invalid,
            `max_shade` is outside `(0.0, 1.0]`, or linewidths are non-positive
            / `min_linewidth > base_linewidth`.

    Tests:
        - None (visual test by the user)
    """
    if len(generations) == 0:
        raise ValueError("generations must be non-empty")
    try:
        cmap = plt.get_cmap(cmap_name)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Invalid cmap_name: {cmap_name}") from exc
    if max_shade <= 0.0 or max_shade > 1.0:
        raise ValueError("max_shade must be in (0.0, 1.0]")
    if base_linewidth <= 0.0 or min_linewidth <= 0.0:
        raise ValueError("linewidths must be positive")
    if min_linewidth > base_linewidth:
        raise ValueError("min_linewidth must be <= base_linewidth")

    sorted_gens = sorted({int(generation) for generation in generations})
    n_gens = len(sorted_gens)
    if n_gens == 1:
        positions = [0.0]
        linewidths = [base_linewidth]
    else:
        positions = np.linspace(0.0, max_shade, n_gens).tolist()
        linewidths = np.linspace(base_linewidth, min_linewidth, n_gens).tolist()

    color_map: dict[int, Any] = {}
    linewidth_map: dict[int, float] = {}
    legend_handles: list[Line2D] = []
    for generation, position, linewidth in zip(
        sorted_gens,
        positions,
        linewidths,
        strict=True,
    ):
        color = cmap(float(position))
        color_map[generation] = color
        linewidth_map[generation] = float(linewidth)
        label = "Gen 0 (master)" if generation == 0 else f"Gen {generation}"
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                linewidth=float(linewidth),
                label=label,
            )
        )
    return color_map, linewidth_map, legend_handles


def visualize_mountain_spines(
    spine_gpkg_path: str | Path,
    spine_layer_name: str,
    spine_epoch: int,
    bbox: tuple[float, float, float, float],
    mask_paths: Sequence[str | Path] | None = None,
    mask_layers: Sequence[str | None] | None = None,
    mask_names: Sequence[str] | None = None,
    mask_color: str | Sequence[str] = "#3B4B59",
    cmap_name: str = "Greys_r",
    max_shade: float = 0.5,
    base_linewidth: float = 2.0,
    min_linewidth: float = 0.6,
    title: str | None = None,
    figsize: tuple[float, float] = (12.0, 10.0),
) -> None:
    """
    Visualize the mountain spine network for a single epoch within a fixed bbox.

    Renders a single figure color-coded by fractal `generation` using inverted
    Matplotlib grays (darkest for canonical master spines at generation `0`,
    lightest at the final generation capped midway through the colormap at
    `max_shade`). Re-uses `_load_vector_masks` and `_plot_vector_masks` to
    overlay optional vector masks (e.g., ocean polygons) aligned to the spine
    network CRS. Spines are drawn in descending `generation` order so canonical
    master axes sit cleanly on top of finer derived spurs.

    ARGS:
        spine_gpkg_path (str | Path): Path to the GeoPackage containing the
            mountain spine network.
        spine_layer_name (str): Name of the layer in the GeoPackage containing
            the mountain spine network.
        spine_epoch (int): Tectonic epoch of the mountain spine network to
            visualize (e.g., `1` for the first epoch).
        bbox (tuple[float, float, float, float]): Display bounding box
            `(minx, miny, maxx, maxy)` in the spine CRS.
        mask_paths (Sequence[str | Path] | None): Optional sequence of vector
            mask file paths to overlay on the plot. Defaults to `None`.
        mask_layers (Sequence[str | None] | None): Optional layer names
            corresponding to `mask_paths` (for multi-layer GeoPackages).
            Defaults to `None`.
        mask_names (Sequence[str] | None): Optional display labels for the
            masks in the legend. Defaults to `None`.
        mask_color (str | Sequence[str]): Fill color (or per-mask colors) used
            to draw mask overlays. Defaults to dark steel-gray (`"#3B4B59"`).
        cmap_name (str): Matplotlib colormap name for generation shading.
            Defaults to `"Greys_r"`.
        max_shade (float): Upper cutoff in `(0.0, 1.0]` along `cmap_name` so
            the finest generation stays legible. Defaults to `0.5`.
        base_linewidth (float): Line width in points for canonical master
            spines (`generation == 0`). Defaults to `2.0`.
        min_linewidth (float): Line width in points for the highest generation.
            Defaults to `0.6`.
        title (str | None): Optional plot title. Defaults to `None`.
        figsize (tuple[float, float]): Figure `(width, height)` in inches.
            Defaults to `(12.0, 10.0)`.

    RETURNS:
        None: Displays the mountain spine network visualization in the Jupyter
            cell output.

    RAISES:
        FileNotFoundError: If `spine_gpkg_path` or any path in `mask_paths` does
            not exist.
        ValueError: If `spine_layer_name` does not exist or yields no rows for
            `spine_epoch`, `bbox` has non-positive width or height, mask
            argument lengths mismatch, or style parameters are invalid.

    Tests:
        - None (visual test by the user)
    """
    minx, miny, maxx, maxy = bbox
    if maxx <= minx or maxy <= miny:
        raise ValueError("bbox must have positive width and height")
    if mask_paths is not None:
        if mask_layers is not None and len(mask_layers) != len(mask_paths):
            raise ValueError("mask_layers length must match mask_paths")
        if mask_names is not None and len(mask_names) != len(mask_paths):
            raise ValueError("mask_names length must match mask_paths")
        if not isinstance(mask_color, str) and len(mask_color) != len(mask_paths):
            raise ValueError("mask_color sequence length must match mask_paths")

    spines = _read_spines(spine_gpkg_path, spine_layer_name, spine_epoch)
    color_map, linewidth_map, spine_legend_handles = _build_spine_generation_style(
        [int(generation) for generation in spines["generation"].tolist()],
        cmap_name=cmap_name,
        max_shade=max_shade,
        base_linewidth=base_linewidth,
        min_linewidth=min_linewidth,
    )
    legend_handles: list[Line2D | Patch] = list(spine_legend_handles)

    figure, ax = plt.subplots(figsize=figsize)
    if mask_paths is not None:
        masks = _load_vector_masks(
            mask_paths,
            mask_layers=mask_layers,
            mask_names=mask_names,
            target_crs=spines.crs,
        )
        _plot_vector_masks(
            ax,
            masks,
            mask_color=mask_color,
            mask_alpha=1.0,
        )
        for index, (label, _gdf) in enumerate(masks):
            color = mask_color if isinstance(mask_color, str) else mask_color[index]
            legend_handles.append(
                Patch(
                    facecolor=color,
                    edgecolor=color,
                    label=label,
                    alpha=1.0,
                )
            )

    for generation in sorted(color_map, reverse=True):
        subset = spines[spines["generation"] == generation]
        subset.plot(
            ax=ax,
            color=color_map[generation],
            linewidth=linewidth_map[generation],
        )

    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_aspect("equal")
    ax.set_autoscale_on(False)
    for artist in (*ax.collections, *ax.patches, *ax.images, *ax.lines):
        artist.set_clip_on(True)
        artist.set_clip_path(ax.patch)

    ax.legend(handles=legend_handles, loc="lower right")
    if title is not None:
        ax.set_title(title)
    ax.set_xlabel("Easting")
    ax.set_ylabel("Northing")
    figure.tight_layout()
    plt.show()


def make_topo_diagnostic(
    topography_raster_path: str | Path,
    geology_raster_path: str | Path,
    print_summary: bool = True,
) -> dict[str, dict[str, float | int]]:
    """
    Compute elevation percentiles and surface rock counts for a simulation output.

    Reads the single-band topography GeoTIFF and multi-band 3D `uint8` geology
    GeoTIFF, prints concise `[summary:topo]` and `[summary:surface_rock]` lines
    when `print_summary=True`, and returns the diagnostic dictionary.

    ARGS:
        topography_raster_path (str | Path): Path to the updated topography
            GeoTIFF raster.
        geology_raster_path (str | Path): Path to the corresponding 3D `uint8`
            geology GeoTIFF raster.
        print_summary (bool): Whether to print formatted summary lines.
            Defaults to `True`.

    RETURNS:
        dict[str, dict[str, float | int]]: Dictionary with keys `"topography"`
            (`min`, `p50`, `p75`, `p90`, `p95`, `p99`, `max` in meters) and
            `"surface_rock"` (`air`, `sed`, `meta`, `volc`, `regolith` pixel
            counts).

    RAISES:
        FileNotFoundError: If either raster path does not exist.
        ValueError: If the topography raster contains no valid pixels.
    """
    topo_path = Path(topography_raster_path)
    geo_path = Path(geology_raster_path)
    if not topo_path.exists():
        raise FileNotFoundError(f"Topography raster does not exist: {topo_path}")
    if not geo_path.exists():
        raise FileNotFoundError(f"Geology raster does not exist: {geo_path}")

    with rasterio.open(topo_path) as dataset:
        topo = np.asarray(dataset.read(1))
        nodata = dataset.nodata
        valid = topo[topo != nodata] if nodata is not None else topo.ravel()
    if valid.size == 0:
        raise ValueError("Topography raster contains no valid pixels")

    q = np.percentile(valid, [0, 50, 75, 90, 95, 99, 100])
    topo_stats: dict[str, float | int] = {
        "min": float(q[0]),
        "p50": float(q[1]),
        "p75": float(q[2]),
        "p90": float(q[3]),
        "p95": float(q[4]),
        "p99": float(q[5]),
        "max": float(q[6]),
    }

    with rasterio.open(geo_path) as dataset:
        volume = np.asarray(dataset.read())
    nonzero = volume != 0
    top_band = (volume.shape[0] - 1) - np.argmax(nonzero[::-1], axis=0)
    rows, cols = np.indices(top_band.shape)
    surface_rock = np.where(nonzero.any(axis=0), volume[top_band, rows, cols], 0)
    rock_counts: dict[str, float | int] = {
        "air": int(np.sum(surface_rock == 0)),
        "sed": int(np.sum(surface_rock == 1)),
        "meta": int(np.sum(surface_rock == 2)),
        "volc": int(np.sum(surface_rock == 3)),
        "regolith": int(np.sum(surface_rock == 4)),
    }

    if print_summary:
        print(
            f"[summary:topo] min={topo_stats['min']:.0f} "
            f"p50={topo_stats['p50']:.0f} p75={topo_stats['p75']:.0f} "
            f"p90={topo_stats['p90']:.0f} p95={topo_stats['p95']:.0f} "
            f"p99={topo_stats['p99']:.0f} max={topo_stats['max']:.0f} m"
        )
        print(
            f"[summary:surface_rock] air={rock_counts['air']} "
            f"sed={rock_counts['sed']} meta={rock_counts['meta']} "
            f"volc={rock_counts['volc']} regolith={rock_counts['regolith']}"
        )

    return {
        "topography": topo_stats,
        "surface_rock": rock_counts,
    }
