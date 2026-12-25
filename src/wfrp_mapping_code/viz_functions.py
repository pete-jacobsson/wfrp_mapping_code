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
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from numpy.typing import NDArray
from pyproj import CRS

_GEOLOGY_DATUM_OFFSET_M = 5_000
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


def visualize_topography(
    raster_path: str | Path,
    mask_paths: Sequence[str | Path] | None = None,
    mask_layers: Sequence[str | None] | None = None,
    mask_names: Sequence[str] | None = None,
    cmap: str = "terrain",
    mask_color: str | Sequence[str] = "#3B4B59",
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
        title (str | None): Optional plot title. Defaults to `None`.
        figsize (tuple[float, float]): Figure `(width, height)` in inches.
            Defaults to `(12.0, 10.0)`.

    RETURNS:
        None: Displays the raster visualization in the Jupyter cell output.

    RAISES:
        FileNotFoundError: If `raster_path` or any path in `mask_paths` does
            not exist.
        ValueError: If mask argument lengths mismatch or `cmap` is invalid.

    Tests:
        - None (visual test by the user)
    """
    raster_file = Path(raster_path)
    if not raster_file.exists():
        raise FileNotFoundError(f"Raster file does not exist: {raster_file}")

    try:
        plt.get_cmap(cmap)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Invalid cmap: {cmap}") from exc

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

    figure, ax = plt.subplots(figsize=figsize)
    image = ax.imshow(
        band,
        cmap=cmap,
        extent=extent,
        origin="upper",
        interpolation="nearest",
    )
    figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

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
