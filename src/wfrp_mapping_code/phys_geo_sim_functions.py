"""Physical geography simulation functions for the WFRP mapping pipeline."""

### IMPORTS ###
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pyproj import CRS


def perlin_noise_2d(
    x: NDArray[np.float32],
    y: NDArray[np.float32],
    seed: int,
) -> NDArray[np.float32]:
    """
    Evaluate single-octave 2D Perlin gradient noise on a 2D coordinate grid.

    Uses a deterministic permutation table derived from `seed` to assign
    pseudo-random unit gradients to integer lattice points and smoothly
    interpolates dot products across each cell with a quintic fade curve.
    The signed gradient field is remapped onto a positive scale so callers
    receive values in `[0.0, 1.0]`.

    REFERENCES:
        - Perlin noise: https://en.wikipedia.org/wiki/Perlin_noise
        - Improved Perlin Noise (Ken Perlin, 2002):
          https://mrl.cs.nyu.edu/~perlin/paper445.pdf

    ARGS:
        x (NDArray[np.float32]): 2D array of x-coordinates in noise space.
        y (NDArray[np.float32]): 2D array of y-coordinates in noise space,
            matching the shape of `x`.
        seed (int): Random seed for reproducible gradient permutation.

    RETURNS:
        NDArray[np.float32]: 2D array of noise values in `[0.0, 1.0]` with the
            same shape as `x` and `y`. Output is coordinate-pure and
            tile-invariant (safe for parallel tiled calls).

    RAISES:
        ValueError: If `x` and `y` do not have the same 2D shape.

    Tests:
        - None (visual test by the user)
    """


def worley_noise_2d(
    x: NDArray[np.float32],
    y: NDArray[np.float32],
    seed: int,
    distance_mode: Literal["f1", "f2", "f2_minus_f1"] = "f2_minus_f1",
) -> NDArray[np.float32]:
    """
    Evaluate 2D Worley (cellular / Voronoi) noise on a 2D coordinate grid.

    Scatters deterministic feature points across unit grid cells and computes
    distances from each sample coordinate to the nearest (`f1`) and
    second-nearest (`f2`) feature points. The `f2_minus_f1` metric highlights
    cell boundaries, making it useful for tectonic trench networks.

    REFERENCES:
        - Worley noise: https://en.wikipedia.org/wiki/Worley_noise
        - Voronoi diagram: https://en.wikipedia.org/wiki/Voronoi_diagram

    ARGS:
        x (NDArray[np.float32]): 2D array of x-coordinates in noise space.
        y (NDArray[np.float32]): 2D array of y-coordinates in noise space,
            matching the shape of `x`.
        seed (int): Random seed for reproducible feature point placement.
        distance_mode (Literal["f1", "f2", "f2_minus_f1"]): Distance metric to
            return: nearest point (`"f1"`), second-nearest (`"f2"`), or cell
            edge distance (`"f2_minus_f1"`). Defaults to `"f2_minus_f1"`.

    RETURNS:
        NDArray[np.float32]: 2D array of non-negative distance values with the
            same shape as `x` and `y`. Output is coordinate-pure and
            tile-invariant (safe for parallel tiled calls).

    RAISES:
        ValueError: If `x` and `y` do not have the same 2D shape, or if
            `distance_mode` is not one of the supported modes.

    Tests:
        - None (visual test by the user)
    """


def apply_domain_warp(
    x: NDArray[np.float32],
    y: NDArray[np.float32],
    seed: int,
    frequency: float = 0.0001,
    warp_strength: float = 5000.0,
    octaves: int = 2,
    lacunarity: float = 2.0,
    gain: float = 0.5,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """
    Apply low-frequency Perlin domain warping to a 2D coordinate grid.

    Computes two decorrelated low-frequency Perlin fBm offset fields on the
    positive `[0.0, 1.0]` noise scale, remaps those fields to signed
    displacements so the grid can shift in either direction, and adds them
    (scaled by `warp_strength`) to `(x, y)` so downstream ridges, trenches,
    and basins curve into organic, sinuous tectonic arcs.

    REFERENCES:
        - Domain warping (Inigo Quilez): https://iquilezles.org/articles/warp/
        - Perlin noise: https://en.wikipedia.org/wiki/Perlin_noise

    ARGS:
        x (NDArray[np.float32]): 2D array of world x-coordinates.
        y (NDArray[np.float32]): 2D array of world y-coordinates, matching the
            shape of `x`.
        seed (int): Random seed for reproducible warp fields.
        frequency (float): Base spatial frequency of the warp noise (cycles per
            coordinate unit). Defaults to `0.0001`.
        warp_strength (float): Maximum coordinate displacement magnitude in
            coordinate units (e.g., meters). Defaults to `5000.0`.
        octaves (int): Number of Perlin octaves summed for the warp field.
            Defaults to `2`.
        lacunarity (float): Frequency multiplier between successive octaves.
            Defaults to `2.0`.
        gain (float): Amplitude multiplier (persistence) between successive
            octaves. Defaults to `0.5`.

    RETURNS:
        tuple[NDArray[np.float32], NDArray[np.float32]]: A `(warped_x, warped_y)`
            pair of 2D coordinate arrays with the same shape as `x` and `y`.
            Output is coordinate-pure and tile-invariant (safe for parallel
            tiled calls).

    RAISES:
        ValueError: If `x` and `y` shapes mismatch, `frequency <= 0`,
            `warp_strength < 0`, or `octaves < 1`.

    Tests:
        - None (visual test by the user)
    """


def perlin_hybrid_multifractal(
    x: NDArray[np.float32],
    y: NDArray[np.float32],
    seed: int,
    frequency: float = 0.0002,
    octaves: int = 6,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    offset: float = 0.7,
) -> NDArray[np.float32]:
    """
    Generate base ocean floor topography using a Perlin hybrid multifractal.

    Combines additive and multiplicative octave weighting (Musgrave's hybrid
    multifractal) so low-lying abyssal plains stay relatively smooth while
    higher-relief regions accumulate sharper, rougher detail across octaves.
    Each octave is taken from positive `[0.0, 1.0]` Perlin noise.

    REFERENCES:
        - Multifractal system: https://en.wikipedia.org/wiki/Multifractal_system
        - Fractional Brownian motion:
          https://en.wikipedia.org/wiki/Fractional_Brownian_motion
        - Fractal landscape: https://en.wikipedia.org/wiki/Fractal_landscape

    ARGS:
        x (NDArray[np.float32]): 2D array of (typically warped) x-coordinates.
        y (NDArray[np.float32]): 2D array of (typically warped) y-coordinates,
            matching the shape of `x`.
        seed (int): Random seed for reproducible octave generation.
        frequency (float): Base spatial frequency of the first octave. Defaults
            to `0.0002`.
        octaves (int): Number of fractal octaves to combine. Defaults to `6`.
        lacunarity (float): Frequency multiplier per octave. Defaults to `2.0`.
        gain (float): Amplitude decay factor per octave. Defaults to `0.5`.
        offset (float): Vertical shift added to each octave before weighting,
            controlling the smoothness contrast between plains and rough areas.
            Defaults to `0.7`.

    RETURNS:
        NDArray[np.float32]: 2D array of analytically bounded base topography
            values in approximately `[0.0, 1.0]` with the same shape as `x` and
            `y`. Must use analytical scaling (never array `min`/`max`) so
            parallel tiled evaluation stays seamless and tile-invariant.

    RAISES:
        ValueError: If `x` and `y` shapes mismatch, `frequency <= 0`, or
            `octaves < 1`.

    Tests:
        - None (visual test by the user)
    """


def ridged_multifractal(
    x: NDArray[np.float32],
    y: NDArray[np.float32],
    seed: int,
    frequency: float = 0.0003,
    octaves: int = 5,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    sharpness: float = 2.0,
) -> NDArray[np.float32]:
    """
    Generate sharp, branching mid-ocean ridges via ridged multifractal noise.

    Transforms each positive `[0.0, 1.0]` Perlin octave using
    `(1 - |2*noise - 1|)^sharpness` to fold mid-scale crossings into narrow
    crests, weighting finer octaves by the previous octave's signal so detail
    concentrates along ridge spines.

    REFERENCES:
        - Fractal landscape: https://en.wikipedia.org/wiki/Fractal_landscape
        - Perlin noise: https://en.wikipedia.org/wiki/Perlin_noise
        - Mid-ocean ridge: https://en.wikipedia.org/wiki/Mid-ocean_ridge

    ARGS:
        x (NDArray[np.float32]): 2D array of (typically warped) x-coordinates.
        y (NDArray[np.float32]): 2D array of (typically warped) y-coordinates,
            matching the shape of `x`.
        seed (int): Random seed for reproducible ridge generation.
        frequency (float): Base spatial frequency of the ridge network.
            Defaults to `0.0003`.
        octaves (int): Number of ridged octaves to combine. Defaults to `5`.
        lacunarity (float): Frequency multiplier per octave. Defaults to `2.0`.
        gain (float): Feedback weight controlling how strongly ridge crests
            amplify subsequent octaves. Defaults to `0.5`.
        sharpness (float): Exponent applied to `(1 - |2*noise - 1|)` to
            sharpen ridge crests. Defaults to `2.0`.

    RETURNS:
        NDArray[np.float32]: 2D array of analytically bounded ridge elevation
            values in `[0.0, 1.0]` with the same shape as `x` and `y`. Must use
            analytical scaling (never array `min`/`max`) so parallel tiled
            evaluation stays seamless and tile-invariant.

    RAISES:
        ValueError: If `x` and `y` shapes mismatch, `frequency <= 0`,
            `octaves < 1`, or `sharpness <= 0`.

    Tests:
        - None (visual test by the user)
    """


def trench_noise(
    x: NDArray[np.float32],
    y: NDArray[np.float32],
    seed: int,
    frequency: float = 0.00015,
    octaves: int = 3,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    sharpness: float = 3.0,
    method: Literal["inverted_ridged", "worley"] = "inverted_ridged",
) -> NDArray[np.float32]:
    """
    Generate narrow, deep oceanic trench depressions along plate-like bands.

    Produces positive trench-depth values representing subduction trenches
    using either an inverted ridged multifractal
    (`(1 - |2*perlin - 1|)^sharpness`) or inverted Worley `F2 - F1` cell
    boundaries. Larger values mark deeper trench axes.

    REFERENCES:
        - Oceanic trench: https://en.wikipedia.org/wiki/Oceanic_trench
        - Worley noise: https://en.wikipedia.org/wiki/Worley_noise
        - Fractal landscape: https://en.wikipedia.org/wiki/Fractal_landscape

    ARGS:
        x (NDArray[np.float32]): 2D array of (typically warped) x-coordinates.
        y (NDArray[np.float32]): 2D array of (typically warped) y-coordinates,
            matching the shape of `x`.
        seed (int): Random seed for reproducible trench placement.
        frequency (float): Base spatial frequency of the trench bands. Defaults
            to `0.00015`.
        octaves (int): Number of octaves used when `method="inverted_ridged"`.
            Defaults to `3`.
        lacunarity (float): Frequency multiplier per octave. Defaults to `2.0`.
        gain (float): Amplitude multiplier per octave. Defaults to `0.5`.
        sharpness (float): Exponent controlling how narrow and steep the trench
            profiles are. Defaults to `3.0`.
        method (Literal["inverted_ridged", "worley"]): Algorithm used to carve
            trenches (`"inverted_ridged"` or `"worley"`). Defaults to
            `"inverted_ridged"`.

    RETURNS:
        NDArray[np.float32]: 2D array of analytically bounded trench depth
            values in `[0.0, 1.0]` with the same shape as `x` and `y`. Must
            use analytical scaling (never array `min`/`max`) so parallel tiled
            evaluation stays seamless and tile-invariant.

    RAISES:
        ValueError: If `x` and `y` shapes mismatch, `frequency <= 0`,
            `octaves < 1`, `sharpness <= 0`, or `method` is invalid.

    Tests:
        - None (visual test by the user)
    """


def seamount_noise(
    x: NDArray[np.float32],
    y: NDArray[np.float32],
    seed: int,
    frequency: float = 0.001,
    mask_frequency: float = 0.0002,
    mask_threshold: float = 0.4,
    octaves: int = 3,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    method: Literal["billow", "worley"] = "billow",
) -> NDArray[np.float32]:
    """
    Generate localized volcanic seamounts and abyssal hills with a cluster mask.

    Generates high-frequency mounds using either billow noise
    (`|2*perlin - 1|` fBm on the positive `[0.0, 1.0]` Perlin scale) or
    inverted Worley `f1` peaks, then gates them with a low-frequency Perlin
    mask so seamounts appear in natural chains and volcanic provinces rather
    than uniformly across the seafloor.

    REFERENCES:
        - Seamount: https://en.wikipedia.org/wiki/Seamount
        - Abyssal hill: https://en.wikipedia.org/wiki/Abyssal_hill
        - Perlin noise: https://en.wikipedia.org/wiki/Perlin_noise
        - Worley noise: https://en.wikipedia.org/wiki/Worley_noise

    ARGS:
        x (NDArray[np.float32]): 2D array of x-coordinates.
        y (NDArray[np.float32]): 2D array of y-coordinates, matching the shape
            of `x`.
        seed (int): Random seed for reproducible seamount and mask fields.
        frequency (float): Spatial frequency of individual seamounts/hills.
            Defaults to `0.001`.
        mask_frequency (float): Low spatial frequency of the clustering mask.
            Defaults to `0.0002`.
        mask_threshold (float): Threshold in `[0.0, 1.0]` below which the mask
            suppresses seamount amplitudes. Defaults to `0.4`.
        octaves (int): Number of octaves for billow noise when
            `method="billow"`. Defaults to `3`.
        lacunarity (float): Frequency multiplier per octave. Defaults to `2.0`.
        gain (float): Amplitude multiplier per octave. Defaults to `0.5`.
        method (Literal["billow", "worley"]): Seamount profile generator
            (`"billow"` or `"worley"`). Defaults to `"billow"`.

    RETURNS:
        NDArray[np.float32]: 2D array of analytically bounded seamount
            elevation values in `[0.0, 1.0]` with the same shape as `x` and
            `y`. Must use analytical scaling (never array `min`/`max`) so
            parallel tiled evaluation stays seamless and tile-invariant.

    RAISES:
        ValueError: If `x` and `y` shapes mismatch, frequencies `<= 0`,
            `mask_threshold` is outside `[0.0, 1.0]`, `octaves < 1`, or
            `method` is invalid.

    Tests:
        - None (visual test by the user)
    """


def make_ocean_floor(
    ocean_floor_raster_path: str | Path,
    ocean_floor_raster_crs: str | CRS,
    ocean_floor_raster_resolution: float,
    ocean_floor_raster_bbox: tuple[float, float, float, float],
    seed: int,
    max_amplitude: float,
    warp_frequency: float = 0.0001,
    warp_strength: float = 5000.0,
    warp_octaves: int = 2,
    warp_lacunarity: float = 2.0,
    warp_gain: float = 0.5,
    base_frequency: float = 0.0002,
    base_octaves: int = 6,
    base_lacunarity: float = 2.0,
    base_gain: float = 0.5,
    base_offset: float = 0.7,
    base_weight: float = 1.0,
    ridge_frequency: float = 0.0003,
    ridge_octaves: int = 5,
    ridge_lacunarity: float = 2.0,
    ridge_gain: float = 0.5,
    ridge_sharpness: float = 2.0,
    ridge_weight: float = 0.45,
    trench_frequency: float = 0.00015,
    trench_octaves: int = 3,
    trench_lacunarity: float = 2.0,
    trench_gain: float = 0.5,
    trench_sharpness: float = 3.0,
    trench_method: Literal["inverted_ridged", "worley"] = "inverted_ridged",
    trench_weight: float = 0.35,
    seamount_frequency: float = 0.001,
    seamount_mask_frequency: float = 0.0002,
    seamount_mask_threshold: float = 0.4,
    seamount_octaves: int = 3,
    seamount_lacunarity: float = 2.0,
    seamount_gain: float = 0.5,
    seamount_method: Literal["billow", "worley"] = "billow",
    seamount_weight: float = 0.15,
    n_workers: int = 1,
    tile_size: int = 512,
) -> None:
    """
    Generate a synthetic ocean floor bathymetry raster from layered noise.

    Acts as the high-level wrapper orchestrating the pure-NumPy noise functions
    in this module to build a 2D elevation grid (abyssal plains, mid-ocean
    ridges, oceanic trenches, and seamounts) and export it as a GeoTIFF raster.

    NOISE LAYERS & IMPLEMENTATION ORDER:
        1. Domain Warping (`apply_domain_warp`): Offsets the 2D coordinate grid
           with low-frequency Perlin noise so subsequent tectonic features curve
           into sinuous arcs rather than grid-aligned bands.
        2. Base Topography (`perlin_hybrid_multifractal`): Generates broad ocean
           basins with smooth abyssal plains and progressively rougher detail at
           higher relief.
        3. Mid-Ocean Ridges (`ridged_multifractal`): Adds sharp, branching ridge
           systems derived from `(1 - |2*perlin - 1|)^p` on the warped
           coordinates.
        4. Oceanic Trenches (`trench_noise`): Subtracts narrow, deep trench
           bands along tectonic-like boundaries. `trench_noise` returns
           positive depth in `[0.0, 1.0]`; blending subtracts
           `trench_weight * trench`.
        5. Seamounts & Abyssal Hills (`seamount_noise`): Adds localized volcanic
           seamounts and hills modulated by a low-frequency cluster mask.
        6. Blending & Scaling: Combines weighted layers on a positive scale,
           normalizes/scales to `[0.0, max_amplitude]`, and exports the
           resulting elevation array as an `int16` GeoTIFF raster.

    PARALLELIZATION & SEAMLESSNESS:
        - Splits the raster grid into independent tiles of size `tile_size ×
          tile_size` (clipped at raster edges) and evaluates steps 1–5 per tile
          concurrently across `n_workers` threads using
          `concurrent.futures.ThreadPoolExecutor` (NumPy releases the GIL for
          vectorized array operations; `n_workers=1` runs sequentially).
        - Uses `float32` for all working arrays, including coordinate grids
          and noise layers, to keep memory footprint and L3 cache pressure
          low on large rasters. The stitched elevation field is quantized to
          `int16` only at GeoTIFF write time.
        - Seamlessness guarantees:
            1. Deterministic global seeding: permutation/hash tables are
               derived solely from the global `seed` (and octave index), never
               per-tile RNG state, so adjacent tiles sample identical lattice
               corners and feature points.
            2. No per-tile `min`/`max` normalization: per-tile layer functions
               use fixed analytical bounds only; global normalization and
               scaling to `max_amplitude` happen once on the full stitched
               elevation array, guaranteeing bit-for-bit identical output
               regardless of `n_workers` or `tile_size`.

    REFERENCES:
        - Perlin noise: https://en.wikipedia.org/wiki/Perlin_noise
        - Multifractal system: https://en.wikipedia.org/wiki/Multifractal_system
        - Worley noise: https://en.wikipedia.org/wiki/Worley_noise
        - Domain warping (Inigo Quilez): https://iquilezles.org/articles/warp/
        - Bathymetry: https://en.wikipedia.org/wiki/Bathymetry

    ARGS:
        ocean_floor_raster_path (str | Path): File path where the generated
            ocean floor GeoTIFF raster will be saved as `int16`.
        ocean_floor_raster_crs (str | CRS): Coordinate reference system for the
            output raster (e.g., WKT, EPSG string, or `pyproj.CRS`).
        ocean_floor_raster_resolution (float): Spatial resolution of the
            raster in CRS units (typically meters) per pixel.
        ocean_floor_raster_bbox (tuple[float, float, float, float]): Bounding
            box coordinates `(minx, miny, maxx, maxy)` for the raster extent.
        seed (int): Random seed for reproducible results across all layers.
        max_amplitude (float): Maximum vertical amplitude controlling the total
            depth variation of the ocean floor. The written raster uses a
            positive scale from `0` to `max_amplitude`.
        warp_frequency (float): Base spatial frequency of the domain warp noise
            (cycles per CRS unit). Defaults to `0.0001`.
        warp_strength (float): Maximum coordinate displacement magnitude of the
            domain warp in CRS units. Defaults to `5000.0`.
        warp_octaves (int): Number of Perlin octaves summed for the domain warp
            field. Defaults to `2`.
        warp_lacunarity (float): Frequency multiplier between successive warp
            octaves. Defaults to `2.0`.
        warp_gain (float): Amplitude multiplier between successive warp octaves.
            Defaults to `0.5`.
        base_frequency (float): Base spatial frequency of the hybrid
            multifractal ocean basin layer. Defaults to `0.0002`.
        base_octaves (int): Number of octaves in the base topography layer.
            Defaults to `6`.
        base_lacunarity (float): Frequency multiplier per octave in the base
            topography layer. Defaults to `2.0`.
        base_gain (float): Amplitude decay factor per octave in the base
            topography layer. Defaults to `0.5`.
        base_offset (float): Vertical shift applied per octave before weighting
            in the hybrid multifractal; controls smoothness contrast between
            abyssal plains and rougher areas. Defaults to `0.7`.
        base_weight (float): Blend weight applied to the base topography layer.
            Defaults to `1.0`.
        ridge_frequency (float): Base spatial frequency of the mid-ocean ridge
            network. Defaults to `0.0003`.
        ridge_octaves (int): Number of octaves in the ridged multifractal layer.
            Defaults to `5`.
        ridge_lacunarity (float): Frequency multiplier per octave in the ridge
            layer. Defaults to `2.0`.
        ridge_gain (float): Feedback weight controlling how strongly ridge
            crests amplify subsequent octaves. Defaults to `0.5`.
        ridge_sharpness (float): Exponent applied to `(1 - |2*noise - 1|)` to
            sharpen ridge crests. Defaults to `2.0`.
        ridge_weight (float): Blend weight applied to the mid-ocean ridge layer.
            Defaults to `0.45`.
        trench_frequency (float): Base spatial frequency of oceanic trench
            bands. Defaults to `0.00015`.
        trench_octaves (int): Number of octaves used for trenches when
            `trench_method="inverted_ridged"`. Defaults to `3`.
        trench_lacunarity (float): Frequency multiplier per octave in the trench
            layer. Defaults to `2.0`.
        trench_gain (float): Amplitude multiplier per octave in the trench
            layer. Defaults to `0.5`.
        trench_sharpness (float): Exponent controlling how narrow and steep the
            trench profiles are. Defaults to `3.0`.
        trench_method (Literal["inverted_ridged", "worley"]): Algorithm used to
            carve trenches (`"inverted_ridged"` or `"worley"`). Defaults to
            `"inverted_ridged"`.
        trench_weight (float): Blend weight controlling trench depth relative to
            other layers. Defaults to `0.35`.
        seamount_frequency (float): Spatial frequency of individual volcanic
            seamounts and abyssal hills. Defaults to `0.001`.
        seamount_mask_frequency (float): Low spatial frequency of the mask that
            clusters seamounts into chains/provinces. Defaults to `0.0002`.
        seamount_mask_threshold (float): Threshold in `[0.0, 1.0]` below which
            the cluster mask suppresses seamounts. Defaults to `0.4`.
        seamount_octaves (int): Number of octaves for billow noise when
            `seamount_method="billow"`. Defaults to `3`.
        seamount_lacunarity (float): Frequency multiplier per octave in the
            seamount layer. Defaults to `2.0`.
        seamount_gain (float): Amplitude multiplier per octave in the seamount
            layer. Defaults to `0.5`.
        seamount_method (Literal["billow", "worley"]): Profile generator for
            seamounts (`"billow"` or `"worley"`). Defaults to `"billow"`.
        seamount_weight (float): Blend weight applied to the seamount layer.
            Defaults to `0.15`.
        n_workers (int): Number of worker threads (CPU cores) used to process
            tiles concurrently via `ThreadPoolExecutor`. Use `1` for sequential
            execution. Defaults to `1`.
        tile_size (int): Edge length in pixels of each processing tile used for
            parallel chunked execution (balances cache locality and peak RAM).
            Defaults to `512`.

    RETURNS:
        None: Saves the generated `int16` raster to `ocean_floor_raster_path`.
            Pixel values lie on a positive scale in `[0, max_amplitude]`.

    RAISES:
        ValueError: If resolution `<= 0`, `max_amplitude <= 0`, `n_workers < 1`,
            `tile_size < 1`, the bounding box has non-positive width or height
            (`maxx <= minx` or `maxy <= miny`), or any layer parameter fails
            validation.

    Tests:
        - None (visual test by the user)
    """
