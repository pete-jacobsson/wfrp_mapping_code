"""Visualization functions for the WFRP physical geography mapping pipeline."""

### IMPORTS ###
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import geopandas as gpd  # type: ignore[import-untyped]
import matplotlib.pyplot as plt
import rasterio  # type: ignore[import-untyped]
from geopandas import GeoDataFrame
from matplotlib.patches import Patch
from pyproj import CRS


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


def visualize_geology(
    raster_path: str | Path,
    mask_paths: Sequence[str | Path] | None = None,
    mask_layers: Sequence[str | None] | None = None,
    mask_names: Sequence[str] | None = None,
    cmap: str = "tab20",
    mask_color: str | Sequence[str] = "#3B4B59",
    facet_by_band: bool = False,
) -> None:
    """
    Visualize a categorical/multi-layer geology raster with vector masks.

    Sparse placeholder sharing the same mask loading and plotting helpers
    (`_load_vector_masks`, `_plot_vector_masks`) as `visualize_raster`. Differs
    from `visualize_raster` in three main ways (to be expanded once geology
    layers are defined):
        - Discrete/categorical color scale for rock types instead of a
          continuous topography gradient.
        - Categorical legend (rock classes + mask labels) instead of a
          continuous colorbar.
        - Optional multi-panel faceting across geology bands/epochs.

    ARGS:
        raster_path (str | Path): Path to the geology raster file to visualize.
        mask_paths (Sequence[str | Path] | None): Optional sequence of vector
            mask file paths to overlay on the raster. Defaults to `None`.
        mask_layers (Sequence[str | None] | None): Optional layer names
            corresponding to `mask_paths`. Defaults to `None`.
        mask_names (Sequence[str] | None): Optional display labels for masks.
            Defaults to `None`.
        cmap (str): Discrete Matplotlib colormap name for rock-type classes.
            Defaults to `"tab20"`.
        mask_color (str | Sequence[str]): Separate color (or per-mask colors)
            used to draw mask overlays. Defaults to dark steel-gray
            (`"#3B4B59"`).
        facet_by_band (bool): Whether to facet multi-band geology rasters into
            separate subplots. Defaults to `False`.

    RETURNS:
        None: Displays the geology visualization in the Jupyter cell output.

    Tests:
        - None (visual test by the user)
    """
