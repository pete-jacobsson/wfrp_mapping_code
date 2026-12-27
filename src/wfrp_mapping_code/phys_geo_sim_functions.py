"""Physical geography simulation functions for the WFRP mapping pipeline."""

### IMPORTS ###
import itertools
import math
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, cast

import geopandas as gpd  # type: ignore[import-untyped]
import numba
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import rasterio  # type: ignore[import-untyped]
from geopandas import GeoDataFrame
from numba import njit, prange
from numpy.typing import NDArray
from pyproj import CRS
from rasterio.features import rasterize  # type: ignore[import-untyped]
from rasterio.transform import from_origin  # type: ignore[import-untyped]
from rasterio.warp import Resampling, reproject  # type: ignore[import-untyped]
from shapely.geometry import LineString, Point  # type: ignore[import-untyped]
from shapely.geometry.base import BaseGeometry  # type: ignore[import-untyped]
from shapely.ops import unary_union  # type: ignore[import-untyped]
from shapely.strtree import STRtree  # type: ignore[import-untyped]

from wfrp_mapping_code.cart_functions import cross_check_crs

#### CONSTANTS & utilities ###~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

_PERM_CACHE: dict[int, NDArray[np.int32]] = {}
_GRAD2: NDArray[np.float32] = np.array(
    [
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],
        [0.70710677, 0.70710677],
        [-0.70710677, 0.70710677],
        [0.70710677, -0.70710677],
        [-0.70710677, -0.70710677],
    ],
    dtype=np.float32,
)
_SQRT2 = np.float32(math.sqrt(2.0))
_WORLEY_MODES = frozenset({"f1", "f2", "f2_minus_f1"})
_TRENCH_METHODS = frozenset({"inverted_ridged", "worley"})
_SEAMOUNT_METHODS = frozenset({"billow", "worley"})
_PROVINCE_ARC_MERGE_DIST_M = 25_000.0


def _log_sim(stage: str, message: str, verbose: bool = True) -> None:
    if verbose:
        print(f"[{stage}] {message}", flush=True)


def _check_xy_shape(
    x: NDArray[np.float32],
    y: NDArray[np.float32],
) -> None:
    if x.ndim != 2 or y.ndim != 2 or x.shape != y.shape:
        raise ValueError("x and y must have the same 2D shape")


def _permutation_table(seed: int) -> NDArray[np.int32]:
    cached = _PERM_CACHE.get(seed)
    if cached is not None:
        return cached
    rng = np.random.default_rng(seed)
    table = np.arange(256, dtype=np.int32)
    rng.shuffle(table)
    doubled = np.concatenate([table, table])
    _PERM_CACHE[seed] = doubled
    return doubled


@njit()
def _njit_fade(t: float) -> float:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


@njit()
def _njit_grad_component(hash_id: int, axis: int) -> float:
    hid = hash_id % 8
    if hid == 0:
        return 1.0 if axis == 0 else 0.0
    if hid == 1:
        return -1.0 if axis == 0 else 0.0
    if hid == 2:
        return 0.0 if axis == 0 else 1.0
    if hid == 3:
        return 0.0 if axis == 0 else -1.0
    if hid == 4:
        return 0.70710677
    if hid == 5:
        return -0.70710677 if axis == 0 else 0.70710677
    if hid == 6:
        return 0.70710677 if axis == 0 else -0.70710677
    return -0.70710677


@njit()
def _njit_wrap256(value: int) -> int:
    wrapped = value % 256
    if wrapped < 0:
        wrapped += 256
    return wrapped


@njit()
def _njit_hash01(ix: int, iy: int, seed: int) -> float:
    n = (
        np.int64(ix) * np.int64(374761393)
        + np.int64(iy) * np.int64(668265263)
        + np.int64(seed) * np.int64(1442695041)
    ) & np.int64(0xFFFFFFFF)
    n = n ^ (n >> np.int64(13))
    n = (n * np.int64(1274126177)) & np.int64(0xFFFFFFFF)
    n = n ^ (n >> np.int64(16))
    return float(n) / 4294967296.0


@njit()
def _njit_perlin_2d(
    x: float,
    y: float,
    perm: NDArray[np.int32],
) -> float:
    x0 = math.floor(x)
    y0 = math.floor(y)
    xf = x - x0
    yf = y - y0
    u = _njit_fade(xf)
    v = _njit_fade(yf)
    ix = _njit_wrap256(int(x0))
    iy = _njit_wrap256(int(y0))
    ix1 = _njit_wrap256(ix + 1)
    iy1 = _njit_wrap256(iy + 1)
    h00 = int(perm[int(perm[ix]) + iy])
    h10 = int(perm[int(perm[ix1]) + iy])
    h01 = int(perm[int(perm[ix]) + iy1])
    h11 = int(perm[int(perm[ix1]) + iy1])
    n00 = _njit_grad_component(h00, 0) * xf + _njit_grad_component(h00, 1) * yf
    n10 = (
        _njit_grad_component(h10, 0) * (xf - 1.0)
        + _njit_grad_component(h10, 1) * yf
    )
    n01 = (
        _njit_grad_component(h01, 0) * xf
        + _njit_grad_component(h01, 1) * (yf - 1.0)
    )
    n11 = (
        _njit_grad_component(h11, 0) * (xf - 1.0)
        + _njit_grad_component(h11, 1) * (yf - 1.0)
    )
    nx0 = n00 + u * (n10 - n00)
    nx1 = n01 + u * (n11 - n01)
    signed = nx0 + v * (nx1 - nx0)
    positive = (signed + 1.0) * 0.5
    if positive < 0.0:
        return 0.0
    if positive > 1.0:
        return 1.0
    return positive


@njit()
def _njit_fbm_2d(
    x: float,
    y: float,
    perm: NDArray[np.int32],
    frequency: float,
    octaves: int,
    lacunarity: float,
    persistence: float,
) -> float:
    total = 0.0
    amplitude = 1.0
    amplitude_sum = 0.0
    freq = frequency
    for _octave in range(octaves):
        total += amplitude * _njit_perlin_2d(x * freq, y * freq, perm)
        amplitude_sum += amplitude
        freq *= lacunarity
        amplitude *= persistence
    if amplitude_sum <= 0.0:
        return 0.0
    return total / amplitude_sum


@njit()
def _njit_ridged_2d(
    x: float,
    y: float,
    perm_stack: NDArray[np.int32],
    frequency: float,
    octaves: int,
    lacunarity: float,
    gain: float,
    sharpness: float,
) -> float:
    freq = frequency
    perlin_0 = _njit_perlin_2d(x * freq, y * freq, perm_stack[0])
    signal = (1.0 - abs(2.0 * perlin_0 - 1.0)) ** sharpness
    result = signal
    weight = signal
    for octave in range(1, octaves):
        weight = weight * gain
        if weight < 0.0:
            weight = 0.0
        elif weight > 1.0:
            weight = 1.0
        freq *= lacunarity
        perlin_i = _njit_perlin_2d(x * freq, y * freq, perm_stack[octave])
        signal = ((1.0 - abs(2.0 * perlin_i - 1.0)) ** sharpness) * weight
        result += signal
        weight = signal
    if octaves <= 0:
        return 0.0
    return float(result / float(octaves))


def _stack_perm_tables(seed: int, octaves: int) -> NDArray[np.int32]:
    stacked = np.empty((max(octaves, 1), 512), dtype=np.int32)
    for octave in range(max(octaves, 1)):
        stacked[octave] = _permutation_table(seed + octave)
    return stacked


def _fade(t: NDArray[np.float32]) -> NDArray[np.float32]:
    faded = t * t * t * (
        t * (t * np.float32(6.0) - np.float32(15.0)) + np.float32(10.0)
    )
    return np.asarray(faded, dtype=np.float32)


def _lerp(
    a: NDArray[np.float32],
    b: NDArray[np.float32],
    t: NDArray[np.float32],
) -> NDArray[np.float32]:
    return (a + t * (b - a)).astype(np.float32)


def _hash_u32(
    ix: NDArray[np.int32],
    iy: NDArray[np.int32],
    seed: int,
) -> NDArray[np.uint32]:
    n = (
        ix.astype(np.int64) * 374761393
        + iy.astype(np.int64) * 668265263
        + np.int64(seed) * 1442695041
    ) & np.int64(0xFFFFFFFF)
    n = np.asarray(n, dtype=np.uint32)
    n = n ^ (n >> np.uint32(13))
    n = n * np.uint32(1274126177)
    n = n ^ (n >> np.uint32(16))
    return np.asarray(n, dtype=np.uint32)


def _cell_feature_points(
    ix: NDArray[np.int32],
    iy: NDArray[np.int32],
    seed: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    hx = _hash_u32(ix, iy, seed)
    hy = _hash_u32(ix, iy, seed + 1013904223)
    scale = np.float32(1.0 / 4294967296.0)
    px = ix.astype(np.float32) + hx.astype(np.float32) * scale
    py = iy.astype(np.float32) + hy.astype(np.float32) * scale
    return px, py


def _fbm_perlin(
    x: NDArray[np.float32],
    y: NDArray[np.float32],
    seed: int,
    frequency: float,
    octaves: int,
    lacunarity: float,
    gain: float,
) -> NDArray[np.float32]:
    total = np.zeros(x.shape, dtype=np.float32)
    amplitude = np.float32(1.0)
    amplitude_sum = np.float32(0.0)
    freq = np.float32(frequency)
    for _octave in range(octaves):
        total = total + amplitude * perlin_noise_2d(
            x * freq,
            y * freq,
            seed,
        )
        amplitude_sum = amplitude_sum + amplitude
        freq = freq * np.float32(lacunarity)
        amplitude = amplitude * np.float32(gain)
    return (total / amplitude_sum).astype(np.float32)


def _hybrid_bounds(offset: float, gain: float, octaves: int) -> tuple[float, float]:
    def _run(perlin_value: float) -> float:
        signal = perlin_value + offset
        result = signal
        weight = signal
        for octave in range(1, octaves):
            weight = min(weight, 1.0)
            signal = (perlin_value + offset) * (gain**octave)
            result = result + weight * signal
            weight = weight * signal
        return result

    return _run(0.0), _run(1.0)


def _smoothstep(
    edge0: float,
    edge1: float,
    values: NDArray[np.float32],
) -> NDArray[np.float32]:
    if edge1 <= edge0:
        return (values > np.float32(edge0)).astype(np.float32)
    t = np.clip(
        (values - np.float32(edge0)) / np.float32(edge1 - edge0),
        np.float32(0.0),
        np.float32(1.0),
    )
    faded = t * t * (np.float32(3.0) - np.float32(2.0) * t)
    return np.asarray(faded, dtype=np.float32)


def _tile_coordinate_grid(
    minx: float,
    maxy: float,
    resolution: float,
    row0: int,
    row1: int,
    col0: int,
    col1: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    cols = np.arange(col0, col1, dtype=np.float32)
    rows = np.arange(row0, row1, dtype=np.float32)
    xs = np.float32(minx) + (cols + np.float32(0.5)) * np.float32(resolution)
    ys = np.float32(maxy) - (rows + np.float32(0.5)) * np.float32(resolution)
    grid_x, grid_y = np.meshgrid(xs, ys)
    return grid_x.astype(np.float32), grid_y.astype(np.float32)



#### Base topography (ancient seafloor) ###~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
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
    The signed gradient field is remapped onto a positive scale with
    `(n + 1) / 2` and clipped to `[0.0, 1.0]` so callers receive values in
    that closed interval.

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
    _check_xy_shape(x, y)
    perm = _permutation_table(seed)

    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    xf = (x - x0.astype(np.float32)).astype(np.float32)
    yf = (y - y0.astype(np.float32)).astype(np.float32)
    u = _fade(xf)
    v = _fade(yf)

    ix = np.mod(x0, 256)
    iy = np.mod(y0, 256)
    ix1 = np.mod(x0 + 1, 256)
    iy1 = np.mod(y0 + 1, 256)

    def _corner_dot(
        lattice_x: NDArray[np.int32],
        lattice_y: NDArray[np.int32],
        dx: NDArray[np.float32],
        dy: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        hashed = perm[perm[lattice_x] + lattice_y]
        gradients = _GRAD2[hashed % 8]
        dotted = gradients[..., 0] * dx + gradients[..., 1] * dy
        return np.asarray(dotted, dtype=np.float32)

    n00 = _corner_dot(ix, iy, xf, yf)
    n10 = _corner_dot(ix1, iy, xf - np.float32(1.0), yf)
    n01 = _corner_dot(ix, iy1, xf, yf - np.float32(1.0))
    n11 = _corner_dot(ix1, iy1, xf - np.float32(1.0), yf - np.float32(1.0))
    signed = _lerp(_lerp(n00, n10, u), _lerp(n01, n11, u), v)
    positive = (signed + np.float32(1.0)) / np.float32(2.0)
    return np.clip(positive, np.float32(0.0), np.float32(1.0)).astype(np.float32)


def worley_noise_2d(
    x: NDArray[np.float32],
    y: NDArray[np.float32],
    seed: int,
    distance_mode: Literal["f1", "f2", "f2_minus_f1"] = "f2_minus_f1",
) -> NDArray[np.float32]:
    """
    Evaluate 2D Worley (cellular / Voronoi) noise on a 2D coordinate grid.

    Places one deterministic feature point in each unit grid cell using a
    hash of `seed` and the integer cell coordinates. Distances are Euclidean.
    Each sample inspects the 3×3 neighbourhood of cells around its containing
    cell, which is sufficient for `f1` and `f2` with one point per cell.
    Returned values are raw, un-normalized distances. The `f2_minus_f1`
    metric highlights cell boundaries, making it useful for tectonic trench
    networks.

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
    _check_xy_shape(x, y)
    if distance_mode not in _WORLEY_MODES:
        raise ValueError("distance_mode is not one of the supported modes")

    cell_x = np.floor(x).astype(np.int32)
    cell_y = np.floor(y).astype(np.int32)
    f1 = np.full(x.shape, np.float32(np.inf), dtype=np.float32)
    f2 = np.full(x.shape, np.float32(np.inf), dtype=np.float32)

    for offset_y in (-1, 0, 1):
        for offset_x in (-1, 0, 1):
            px, py = _cell_feature_points(
                cell_x + offset_x,
                cell_y + offset_y,
                seed,
            )
            dist = np.hypot(x - px, y - py).astype(np.float32)
            closer = dist < f1
            f2 = np.where(closer, f1, np.minimum(f2, dist)).astype(np.float32)
            f1 = np.where(closer, dist, f1).astype(np.float32)

    if distance_mode == "f1":
        return f1
    if distance_mode == "f2":
        return f2
    return (f2 - f1).astype(np.float32)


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

    Builds two decorrelated fBm fields from positive `[0.0, 1.0]` Perlin
    octaves: the x-offset field uses `seed`, and the y-offset field uses
    `seed + 1`. Each fBm sums `octaves` Perlin samples with frequency
    multiplied by `lacunarity` and amplitude multiplied by `gain` after each
    octave, then divides by the sum of octave amplitudes so the field stays
    in `[0.0, 1.0]`. Each field is remapped to a signed displacement with
    `2 * fbm - 1` and scaled by `warp_strength`. `warp_strength` is a
    per-axis maximum: `|dx|` and `|dy|` are each at most `warp_strength`.
    The signed offsets are added to `(x, y)` so downstream ridges, trenches,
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
        warp_strength (float): Per-axis maximum coordinate displacement in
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
    if x.shape != y.shape:
        raise ValueError("x and y shapes mismatch")
    _check_xy_shape(x, y)
    if frequency <= 0:
        raise ValueError("frequency must be > 0")
    if warp_strength < 0:
        raise ValueError("warp_strength must be >= 0")
    if octaves < 1:
        raise ValueError("octaves must be >= 1")

    fbm_x = _fbm_perlin(x, y, seed, frequency, octaves, lacunarity, gain)
    fbm_y = _fbm_perlin(x, y, seed + 1, frequency, octaves, lacunarity, gain)
    dx = (np.float32(2.0) * fbm_x - np.float32(1.0)) * np.float32(warp_strength)
    dy = (np.float32(2.0) * fbm_y - np.float32(1.0)) * np.float32(warp_strength)
    return (x + dx).astype(np.float32), (y + dy).astype(np.float32)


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
    Each octave is taken from positive `[0.0, 1.0]` Perlin noise. Octave `i`
    uses seed `seed + i`, frequency `frequency * lacunarity**i`, and
    amplitude `gain**i`.

    Recurrence:
        signal_0 = perlin_0 + offset
        result = signal_0
        weight = signal_0
        for i >= 1:
            weight = min(weight, 1.0)
            signal_i = (perlin_i + offset) * gain**i
            result = result + weight * signal_i
            weight = weight * signal_i

    The result is scaled into `[0.0, 1.0]` with fixed analytical bounds
    derived from `offset`, `gain`, and `octaves`, never from array
    `min`/`max`.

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
            values in `[0.0, 1.0]` with the same shape as `x` and
            `y`. Must use analytical scaling (never array `min`/`max`) so
            parallel tiled evaluation stays seamless and tile-invariant.

    RAISES:
        ValueError: If `x` and `y` shapes mismatch, `frequency <= 0`, or
            `octaves < 1`.

    Tests:
        - None (visual test by the user)
    """
    if x.shape != y.shape:
        raise ValueError("x and y shapes mismatch")
    _check_xy_shape(x, y)
    if frequency <= 0:
        raise ValueError("frequency must be > 0")
    if octaves < 1:
        raise ValueError("octaves must be >= 1")

    freq = np.float32(frequency)
    perlin_0 = perlin_noise_2d(x * freq, y * freq, seed)
    signal = perlin_0 + np.float32(offset)
    result = signal.astype(np.float32)
    weight = signal.astype(np.float32)
    for octave in range(1, octaves):
        weight = np.minimum(weight, np.float32(1.0)).astype(np.float32)
        freq = freq * np.float32(lacunarity)
        perlin_i = perlin_noise_2d(x * freq, y * freq, seed + octave)
        signal = (perlin_i + np.float32(offset)) * np.float32(gain**octave)
        result = (result + weight * signal).astype(np.float32)
        weight = (weight * signal).astype(np.float32)

    low, high = _hybrid_bounds(offset, gain, octaves)
    if high == low:
        return np.zeros(x.shape, dtype=np.float32)
    scaled = (result - np.float32(low)) / np.float32(high - low)
    return np.clip(scaled, np.float32(0.0), np.float32(1.0)).astype(np.float32)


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
    concentrates along ridge spines. Octave `i` uses seed `seed + i` and
    frequency `frequency * lacunarity**i`.

    Recurrence:
        signal_i = (1 - |2*perlin_i - 1|)^sharpness
        weight_0 = 1.0
        result = signal_0
        weight = signal_0
        for i >= 1:
            weight = clip(weight * gain, 0.0, 1.0)
            signal_i = signal_i * weight
            result = result + signal_i

    The result is divided by `octaves` so the analytically bounded output
    lies in `[0.0, 1.0]`. Array `min`/`max` is never used.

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
    if x.shape != y.shape:
        raise ValueError("x and y shapes mismatch")
    _check_xy_shape(x, y)
    if frequency <= 0:
        raise ValueError("frequency must be > 0")
    if octaves < 1:
        raise ValueError("octaves must be >= 1")
    if sharpness <= 0:
        raise ValueError("sharpness must be > 0")

    freq = np.float32(frequency)
    perlin_0 = perlin_noise_2d(x * freq, y * freq, seed)
    signal = np.power(
        np.float32(1.0) - np.abs(np.float32(2.0) * perlin_0 - np.float32(1.0)),
        np.float32(sharpness),
    ).astype(np.float32)
    result = signal
    weight = signal
    for octave in range(1, octaves):
        weight = np.clip(
            weight * np.float32(gain),
            np.float32(0.0),
            np.float32(1.0),
        ).astype(np.float32)
        freq = freq * np.float32(lacunarity)
        perlin_i = perlin_noise_2d(x * freq, y * freq, seed + octave)
        signal = np.power(
            np.float32(1.0) - np.abs(np.float32(2.0) * perlin_i - np.float32(1.0)),
            np.float32(sharpness),
        ).astype(np.float32)
        signal = (signal * weight).astype(np.float32)
        result = (result + signal).astype(np.float32)
        weight = signal
    return (result / np.float32(octaves)).astype(np.float32)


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

    Produces positive trench-depth values representing subduction trenches.
    Larger values mark deeper trench axes. Both methods scale coordinates by
    `frequency` and apply `sharpness` so the trench profile stays narrow.

    `"inverted_ridged"`: sums `octaves` inverted ridged Perlin octaves.
    Octave `i` uses seed `seed + i`, frequency
    `frequency * lacunarity**i`, and amplitude `gain**i`. Each octave is
    `(1 - |2*perlin - 1|)^sharpness`. The weighted sum is divided by the sum
    of octave amplitudes so the result lies in `[0.0, 1.0]`.

    `"worley"`: evaluates `worley_noise_2d` in `"f2_minus_f1"` mode on
    coordinates scaled by `frequency`. `octaves`, `lacunarity`, and `gain`
    are unused. Raw `F2 - F1` is scaled by the analytical bound `sqrt(2)`
    for one point per unit cell, clipped to `[0.0, 1.0]`, inverted, and
    raised to `sharpness`:
        depth = (1 - clip((F2 - F1) / sqrt(2), 0, 1))^sharpness
    Cell boundaries therefore become the deep trench axes.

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
    if x.shape != y.shape:
        raise ValueError("x and y shapes mismatch")
    _check_xy_shape(x, y)
    if frequency <= 0:
        raise ValueError("frequency must be > 0")
    if octaves < 1:
        raise ValueError("octaves must be >= 1")
    if sharpness <= 0:
        raise ValueError("sharpness must be > 0")
    if method not in _TRENCH_METHODS:
        raise ValueError("method is invalid")

    if method == "worley":
        f2_minus_f1 = worley_noise_2d(
            x * np.float32(frequency),
            y * np.float32(frequency),
            seed,
            "f2_minus_f1",
        )
        scaled = np.clip(
            f2_minus_f1 / _SQRT2,
            np.float32(0.0),
            np.float32(1.0),
        )
        depth = np.power(np.float32(1.0) - scaled, np.float32(sharpness))
        return np.asarray(depth, dtype=np.float32)

    total = np.zeros(x.shape, dtype=np.float32)
    amplitude = np.float32(1.0)
    amplitude_sum = np.float32(0.0)
    freq = np.float32(frequency)
    for octave in range(octaves):
        perlin = perlin_noise_2d(x * freq, y * freq, seed + octave)
        ridge = np.power(
            np.float32(1.0) - np.abs(np.float32(2.0) * perlin - np.float32(1.0)),
            np.float32(sharpness),
        ).astype(np.float32)
        total = (total + amplitude * ridge).astype(np.float32)
        amplitude_sum = amplitude_sum + amplitude
        freq = freq * np.float32(lacunarity)
        amplitude = amplitude * np.float32(gain)
    return (total / amplitude_sum).astype(np.float32)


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

    Generates high-frequency mounds, then gates them with a low-frequency
    Perlin mask so seamounts appear in natural chains and volcanic provinces
    rather than uniformly across the seafloor. Callers typically pass warped
    coordinates so the provinces follow the same curved fabric as ridges and
    trenches.

    `"billow"`: sums `octaves` billow Perlin octaves of `|2*perlin - 1|`.
    Octave `i` uses seed `seed + i`, frequency
    `frequency * lacunarity**i`, and amplitude `gain**i`. The weighted sum
    is divided by the sum of octave amplitudes so the mound field lies in
    `[0.0, 1.0]`.

    `"worley"`: evaluates `worley_noise_2d` in `"f1"` mode on coordinates
    scaled by `frequency`, using `seed`. `octaves`, `lacunarity`, and `gain`
    are unused. Peaks sit on feature points:
        mounds = 1 - clip(f1 / sqrt(2), 0, 1)

    Mask: one Perlin octave at `mask_frequency` with seed `seed + 1000`,
    already on `[0.0, 1.0]`. Seamount amplitude is multiplied by a
    smoothstep fade from `0` at `mask_threshold` to `1` at
    `mask_threshold + 0.1` (clamped so the fade end never exceeds `1.0`).
    Values at or below `mask_threshold` are fully suppressed.

    REFERENCES:
        - Seamount: https://en.wikipedia.org/wiki/Seamount
        - Abyssal hill: https://en.wikipedia.org/wiki/Abyssal_hill
        - Perlin noise: https://en.wikipedia.org/wiki/Perlin_noise
        - Worley noise: https://en.wikipedia.org/wiki/Worley_noise

    ARGS:
        x (NDArray[np.float32]): 2D array of (typically warped) x-coordinates.
        y (NDArray[np.float32]): 2D array of (typically warped) y-coordinates,
            matching the shape of `x`.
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
    if x.shape != y.shape:
        raise ValueError("x and y shapes mismatch")
    _check_xy_shape(x, y)
    if frequency <= 0 or mask_frequency <= 0:
        raise ValueError("frequencies must be > 0")
    if mask_threshold < 0.0 or mask_threshold > 1.0:
        raise ValueError("mask_threshold must be in [0.0, 1.0]")
    if octaves < 1:
        raise ValueError("octaves must be >= 1")
    if method not in _SEAMOUNT_METHODS:
        raise ValueError("method is invalid")

    if method == "worley":
        f1 = worley_noise_2d(
            x * np.float32(frequency),
            y * np.float32(frequency),
            seed,
            "f1",
        )
        mounds = np.float32(1.0) - np.clip(
            f1 / _SQRT2,
            np.float32(0.0),
            np.float32(1.0),
        )
        mounds = mounds.astype(np.float32)
    else:
        total = np.zeros(x.shape, dtype=np.float32)
        amplitude = np.float32(1.0)
        amplitude_sum = np.float32(0.0)
        freq = np.float32(frequency)
        for octave in range(octaves):
            perlin = perlin_noise_2d(x * freq, y * freq, seed + octave)
            billow = np.abs(np.float32(2.0) * perlin - np.float32(1.0))
            total = (total + amplitude * billow).astype(np.float32)
            amplitude_sum = amplitude_sum + amplitude
            freq = freq * np.float32(lacunarity)
            amplitude = amplitude * np.float32(gain)
        mounds = (total / amplitude_sum).astype(np.float32)

    mask = perlin_noise_2d(
        x * np.float32(mask_frequency),
        y * np.float32(mask_frequency),
        seed + 1000,
    )
    fade_end = min(mask_threshold + 0.1, 1.0)
    gate = _smoothstep(mask_threshold, fade_end, mask)
    gated = np.clip(mounds * gate, np.float32(0.0), np.float32(1.0))
    return np.asarray(gated, dtype=np.float32)


_SWELL_WAVELENGTH_M = 75_000.0
_SWELL_AMPLITUDE_M = 22.0
_SWELL_OCTAVES = 3
_SWELL_SEED_OFFSET = 500


def _continental_swell_m(
    x: NDArray[np.float32],
    y: NDArray[np.float32],
    seed: int,
) -> NDArray[np.float32]:
    frequency = np.float32(1.0 / _SWELL_WAVELENGTH_M)
    total = np.zeros(x.shape, dtype=np.float32)
    amplitude = np.float32(1.0)
    amplitude_sum = np.float32(0.0)
    freq = frequency
    for octave in range(_SWELL_OCTAVES):
        perlin = perlin_noise_2d(x * freq, y * freq, seed + octave)
        total = (total + amplitude * perlin).astype(np.float32)
        amplitude_sum = amplitude_sum + amplitude
        freq = freq * np.float32(2.0)
        amplitude = amplitude * np.float32(0.5)
    field = (total / amplitude_sum).astype(np.float32)
    signed = (np.float32(2.0) * field - np.float32(1.0)).astype(np.float32)
    return (np.float32(_SWELL_AMPLITUDE_M) * signed).astype(np.float32)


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
    ocean_mask_gpkg: str | Path | None = None,
    ocean_mask_layer: str | None = None,
    ocean_mask_name: str = "Ocean",
    coastal_taper_width_m: float = 220_000.0,
    coastal_taper_power: float = 1.4,
    coastal_headland_variation: float = 0.55,
    n_workers: int = 1,
    tile_size: int = 512,
) -> None:
    """
    Generate a synthetic ocean floor bathymetry raster from layered noise.

    Acts as the high-level wrapper orchestrating the pure-NumPy noise functions
    in this module to build a 2D elevation grid (abyssal plains, mid-ocean
    ridges, oceanic trenches, and seamounts) and export it as a GeoTIFF raster.

    Layer seeds derived from the global `seed`:
        warp: `seed`
        base: `seed + 100`
        ridges: `seed + 200`
        trenches: `seed + 300`
        seamounts: `seed + 400`

    NOISE LAYERS & IMPLEMENTATION ORDER:
        1. Domain Warping (`apply_domain_warp`): Offsets the 2D coordinate grid
           with low-frequency Perlin noise so subsequent tectonic features curve
           into sinuous arcs rather than grid-aligned bands.
        2. Base Topography (`perlin_hybrid_multifractal`): Generates broad ocean
           basins with smooth abyssal plains and progressively rougher detail at
           higher relief, evaluated on the warped coordinates.
        3. Mid-Ocean Ridges (`ridged_multifractal`): Adds sharp, branching ridge
           systems derived from `(1 - |2*perlin - 1|)^p` on the warped
           coordinates.
        4. Oceanic Trenches (`trench_noise`): Subtracts narrow, deep trench
           bands along tectonic-like boundaries. `trench_noise` returns
           positive depth in `[0.0, 1.0]`; blending subtracts
           `trench_weight * trench`. Evaluated on the warped coordinates.
        5. Seamounts & Abyssal Hills (`seamount_noise`): Adds localized volcanic
           seamounts and hills modulated by a low-frequency cluster mask.
           Evaluated on the same warped coordinates as the other layers.
        6. Blending & Scaling: Combines weighted layers on a positive scale:
               blend = base_weight * base
                     + ridge_weight * ridge
                     - trench_weight * trench
                     + seamount_weight * seamount
           After all tiles are stitched, one global min-max stretch maps the
           blend onto `[0.0, max_amplitude]`. Values are rounded to nearest
           integer and written as an `int16` GeoTIFF. The project amplitude
           is `1000` m, which fits in `int16`.

    RASTER LAYOUT:
        - Grid size is `ceil((maxx - minx) / resolution)` by
          `ceil((maxy - miny) / resolution)`.
        - Pixel coordinates are cell centres, north-up, pixel-is-area.
        - The affine transform is built from `(minx, miny, maxx, maxy)` and
          `resolution`.
        - Working arrays, including coordinate grids, are `float32`.
        - The GeoTIFF stores `int16` pixels and the supplied CRS.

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
            positive scale from `0` to `max_amplitude`. The project value is
            `1000` m.
        warp_frequency (float): Base spatial frequency of the domain warp noise
            (cycles per CRS unit). Defaults to `0.0001`.
        warp_strength (float): Per-axis maximum coordinate displacement of the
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
        ocean_mask_gpkg (str | Path | None): Optional GeoPackage containing the
            ocean polygon (`Type == "ocean"`). When paired with
            `ocean_mask_layer` and `coastal_taper_width_m > 0`, zeroes ocean
            cells and tapers land elevation smoothly from `0 m` at the coast
            inland over `coastal_taper_width_m` (avoiding universal shoreline
            step cliffs). Defaults to `None`.
        ocean_mask_layer (str | None): Layer name inside `ocean_mask_gpkg`.
            Must be paired with `ocean_mask_gpkg`. Defaults to `None`.
        ocean_mask_name (str): Retained for signature parity with downstream
            simulation functions (`_rasterize_ocean_sink_mask` selects
            `Type == "ocean"`). Defaults to `"Ocean"`.
        coastal_taper_width_m (float): Nominal inland distance in meters
            (`>= 0.0`) over which coastal elevation ramps from `0 m` to full
            interior relief when `ocean_mask_gpkg` is provided (`0.0` disables
            tapering). Defaults to `220_000.0`.
        coastal_taper_power (float): Exponent (`> 0.0`) shaping the coastal
            ramp `clip(d / W_eff, 0, 1) ** coastal_taper_power`. Values `< 1`
            rise sharply near shore; values `> 1` (e.g. `1.4`) produce wider,
            gentler coastal lowlands. Defaults to `1.4`.
        coastal_headland_variation (float): Low-frequency Perlin modulation
            strength in `[0.0, 1.0]` varying the effective coastal ramp width
            between gentle alluvial bays and steeper coastal headlands.
            Defaults to `0.55`.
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
        ValueError: If resolution `<= 0`, `max_amplitude <= 0`,
            `max_amplitude > 32767`, `n_workers < 1`, `tile_size < 1`, the
            bounding box has non-positive width or height (`maxx <= minx` or
            `maxy <= miny`), or any layer parameter fails validation.

    Tests:
        - None (visual test by the user)
    """
    if ocean_floor_raster_resolution <= 0:
        raise ValueError("resolution must be > 0")
    if max_amplitude <= 0:
        raise ValueError("max_amplitude must be > 0")
    if max_amplitude > 32767:
        raise ValueError("max_amplitude must be <= 32767")
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    if tile_size < 1:
        raise ValueError("tile_size must be >= 1")
    if (ocean_mask_gpkg is None) != (ocean_mask_layer is None):
        raise ValueError("ocean mask args must be paired")
    if coastal_taper_width_m < 0.0:
        raise ValueError("coastal_taper_width_m must be >= 0.0")
    if coastal_taper_power <= 0.0:
        raise ValueError("coastal_taper_power must be > 0.0")
    if coastal_headland_variation < 0.0 or coastal_headland_variation > 1.0:
        raise ValueError("coastal_headland_variation must be in [0.0, 1.0]")

    minx, miny, maxx, maxy = ocean_floor_raster_bbox
    if maxx <= minx or maxy <= miny:
        raise ValueError("bounding box must have positive width and height")

    if warp_frequency <= 0 or warp_octaves < 1 or warp_strength < 0:
        raise ValueError("warp parameters failed validation")
    if base_frequency <= 0 or base_octaves < 1:
        raise ValueError("base topography parameters failed validation")
    if ridge_frequency <= 0 or ridge_octaves < 1 or ridge_sharpness <= 0:
        raise ValueError("ridge parameters failed validation")
    if (
        trench_frequency <= 0
        or trench_octaves < 1
        or trench_sharpness <= 0
        or trench_method not in _TRENCH_METHODS
    ):
        raise ValueError("trench parameters failed validation")
    if (
        seamount_frequency <= 0
        or seamount_mask_frequency <= 0
        or seamount_mask_threshold < 0.0
        or seamount_mask_threshold > 1.0
        or seamount_octaves < 1
        or seamount_method not in _SEAMOUNT_METHODS
    ):
        raise ValueError("seamount parameters failed validation")

    width = math.ceil((maxx - minx) / ocean_floor_raster_resolution)
    height = math.ceil((maxy - miny) / ocean_floor_raster_resolution)
    blend = np.zeros((height, width), dtype=np.float32)

    tiles: list[tuple[int, int, int, int]] = []
    for row0 in range(0, height, tile_size):
        row1 = min(row0 + tile_size, height)
        for col0 in range(0, width, tile_size):
            col1 = min(col0 + tile_size, width)
            tiles.append((row0, row1, col0, col1))

    def _evaluate_tile(
        tile: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int, NDArray[np.float32]]:
        row0, row1, col0, col1 = tile
        grid_x, grid_y = _tile_coordinate_grid(
            minx,
            maxy,
            ocean_floor_raster_resolution,
            row0,
            row1,
            col0,
            col1,
        )
        warped_x, warped_y = apply_domain_warp(
            grid_x,
            grid_y,
            seed,
            frequency=warp_frequency,
            warp_strength=warp_strength,
            octaves=warp_octaves,
            lacunarity=warp_lacunarity,
            gain=warp_gain,
        )
        base = perlin_hybrid_multifractal(
            warped_x,
            warped_y,
            seed + 100,
            frequency=base_frequency,
            octaves=base_octaves,
            lacunarity=base_lacunarity,
            gain=base_gain,
            offset=base_offset,
        )
        ridge = ridged_multifractal(
            warped_x,
            warped_y,
            seed + 200,
            frequency=ridge_frequency,
            octaves=ridge_octaves,
            lacunarity=ridge_lacunarity,
            gain=ridge_gain,
            sharpness=ridge_sharpness,
        )
        trench = trench_noise(
            warped_x,
            warped_y,
            seed + 300,
            frequency=trench_frequency,
            octaves=trench_octaves,
            lacunarity=trench_lacunarity,
            gain=trench_gain,
            sharpness=trench_sharpness,
            method=trench_method,
        )
        seamount = seamount_noise(
            warped_x,
            warped_y,
            seed + 400,
            frequency=seamount_frequency,
            mask_frequency=seamount_mask_frequency,
            mask_threshold=seamount_mask_threshold,
            octaves=seamount_octaves,
            lacunarity=seamount_lacunarity,
            gain=seamount_gain,
            method=seamount_method,
        )
        tile_blend = (
            np.float32(base_weight) * base
            + np.float32(ridge_weight) * ridge
            - np.float32(trench_weight) * trench
            + np.float32(seamount_weight) * seamount
        ).astype(np.float32)
        return row0, row1, col0, col1, tile_blend

    if n_workers == 1:
        tile_results = [_evaluate_tile(tile) for tile in tiles]
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            tile_results = list(executor.map(_evaluate_tile, tiles))

    for row0, row1, col0, col1, tile_blend in tile_results:
        blend[row0:row1, col0:col1] = tile_blend

    blend_min = float(np.min(blend))
    blend_max = float(np.max(blend))
    if blend_max == blend_min:
        scaled = np.zeros(blend.shape, dtype=np.float32)
    else:
        scaled = (
            (blend - np.float32(blend_min))
            / np.float32(blend_max - blend_min)
            * np.float32(max_amplitude)
        ).astype(np.float32)

    swell_m = np.zeros((height, width), dtype=np.float32)

    def _evaluate_swell_tile(
        tile: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int, NDArray[np.float32]]:
        row0, row1, col0, col1 = tile
        grid_x, grid_y = _tile_coordinate_grid(
            minx,
            maxy,
            ocean_floor_raster_resolution,
            row0,
            row1,
            col0,
            col1,
        )
        warped_x, warped_y = apply_domain_warp(
            grid_x,
            grid_y,
            seed,
            frequency=warp_frequency,
            warp_strength=warp_strength,
            octaves=warp_octaves,
            lacunarity=warp_lacunarity,
            gain=warp_gain,
        )
        tile_swell = _continental_swell_m(
            warped_x,
            warped_y,
            seed + _SWELL_SEED_OFFSET,
        )
        return row0, row1, col0, col1, tile_swell

    if n_workers == 1:
        swell_results = [_evaluate_swell_tile(tile) for tile in tiles]
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            swell_results = list(executor.map(_evaluate_swell_tile, tiles))

    for row0, row1, col0, col1, tile_swell in swell_results:
        swell_m[row0:row1, col0:col1] = tile_swell

    crs = CRS.from_user_input(ocean_floor_raster_crs)
    transform = from_origin(
        minx,
        maxy,
        ocean_floor_raster_resolution,
        ocean_floor_raster_resolution,
    )

    taper_applied = False
    if ocean_mask_gpkg is not None:
        mask_path = Path(ocean_mask_gpkg)
        if not mask_path.exists():
            raise FileNotFoundError(f"Ocean mask does not exist: {mask_path}")
        mask_gdf = gpd.read_file(mask_path, layer=ocean_mask_layer)
        if mask_gdf.crs is None or not bool(
            cross_check_crs(  # type: ignore[no-untyped-call]
                mask_gdf.crs,
                crs,
            )
        ):
            raise ValueError("CRS values are missing or do not match")
        ocean_mask = _rasterize_ocean_sink_mask(
            ocean_mask_gpkg,
            ocean_mask_layer,
            ocean_mask_name,
            crs,
            transform,
            (height, width),
        )
        if coastal_taper_width_m > 0.0 and bool(np.any(ocean_mask)):
            taper_applied = True
            _configure_numba(n_workers)
            dist_inland_m = (
                np.sqrt(_squared_edt_2d(ocean_mask)).astype(np.float32)
                * np.float32(ocean_floor_raster_resolution)
            )
            taper = np.empty((height, width), dtype=np.float32)
            headland_var = float(coastal_headland_variation)
            taper_w = float(coastal_taper_width_m)

            def _evaluate_taper_tile(
                tile: tuple[int, int, int, int],
            ) -> tuple[int, int, int, int, NDArray[np.float32]]:
                row0, row1, col0, col1 = tile
                d_tile = dist_inland_m[row0:row1, col0:col1]
                if headland_var > 0.0:
                    gx, gy = _tile_coordinate_grid(
                        minx,
                        maxy,
                        ocean_floor_raster_resolution,
                        row0,
                        row1,
                        col0,
                        col1,
                    )
                    hp = perlin_noise_2d(
                        (gx * np.float32(2.5e-6)).astype(np.float32),
                        (gy * np.float32(2.5e-6)).astype(np.float32),
                        seed + 600,
                    )
                    p_mid = perlin_noise_2d(
                        (gx * np.float32(7.0e-6)).astype(np.float32),
                        (gy * np.float32(7.0e-6)).astype(np.float32),
                        seed + 601,
                    )
                    p_fine = perlin_noise_2d(
                        (gx * np.float32(1.8e-5)).astype(np.float32),
                        (gy * np.float32(1.8e-5)).astype(np.float32),
                        seed + 602,
                    )
                    eff_w = np.maximum(
                        np.float32(0.25 * taper_w),
                        np.float32(taper_w)
                        * (
                            np.float32(1.0)
                            + np.float32(headland_var)
                            * (np.float32(1.5) * hp - np.float32(0.65))
                        ),
                    ).astype(np.float32)
                    # Multi-scale Perlin warp on inland distance (faded to 0 at shore)
                    # bends coastal contours into sinuous valleys & spurs instead of
                    # straight parallel ramp normals.
                    shore_gate = _smoothstep(0.0, 40_000.0, d_tile)
                    warp_signed = (
                        np.float32(0.65)
                        * (np.float32(2.0) * p_mid - np.float32(1.0))
                        + np.float32(0.35)
                        * (np.float32(2.0) * p_fine - np.float32(1.0))
                    ).astype(np.float32)
                    d_warp = (
                        np.float32(0.38 * taper_w * headland_var)
                        * shore_gate
                        * warp_signed
                    ).astype(np.float32)
                    d_eff = np.maximum(
                        np.float32(0.0),
                        d_tile + d_warp,
                    ).astype(np.float32)
                else:
                    eff_w = np.full(
                        d_tile.shape,
                        np.float32(taper_w),
                        dtype=np.float32,
                    )
                    d_eff = d_tile
                u_tile = np.clip(
                    d_eff / eff_w,
                    np.float32(0.0),
                    np.float32(1.0),
                ).astype(np.float32)
                tile_taper = np.power(
                    u_tile,
                    np.float32(coastal_taper_power),
                ).astype(np.float32)
                return row0, row1, col0, col1, tile_taper

            if n_workers == 1:
                taper_results = [_evaluate_taper_tile(tile) for tile in tiles]
            else:
                with ThreadPoolExecutor(max_workers=n_workers) as executor:
                    taper_results = list(
                        executor.map(_evaluate_taper_tile, tiles)
                    )
            for row0, row1, col0, col1, tile_taper in taper_results:
                taper[row0:row1, col0:col1] = tile_taper
            scaled_tapered = (scaled * taper).astype(np.float32)
            # Apply continental swell AFTER tapering (faded only over the final
            # 20 km to the beach) so rolling hills steer coastal streams into
            # dendritic basins instead of straight perpendicular rills.
            beach_fade = _smoothstep(0.0, 20_000.0, dist_inland_m)
            coastal_floor = (np.float32(0.20) * scaled_tapered).astype(
                np.float32
            )
            scaled = np.clip(
                np.maximum(
                    coastal_floor,
                    scaled_tapered + swell_m * beach_fade,
                ),
                np.float32(0.0),
                np.float32(max_amplitude),
            ).astype(np.float32)
            scaled[ocean_mask] = np.float32(0.0)

    if not taper_applied:
        scaled = np.clip(
            scaled + swell_m,
            np.float32(0.0),
            np.float32(max_amplitude),
        ).astype(np.float32)

    raster = np.rint(scaled).astype(np.int16)

    output_path = Path(ocean_floor_raster_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="int16",
        crs=crs.to_wkt(),
        transform=transform,
    ) as dataset:
        dataset.write(raster, 1)



#### Base geology (ancient seafloor) ###~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

_GEOLOGY_TOTAL_HEIGHT_M = 15_000
_GEOLOGY_DATUM_OFFSET_M = 5_000
_GEOLOGY_SEDIMENT_THICKNESS_M = 1_000
_VALID_ROCK_TYPES = frozenset({0, 1, 2, 3, 4})
_ROCK_AIR = 0
_ROCK_SEDIMENTARY = 1
_ROCK_METAMORPHIC = 2
_ROCK_VOLCANIC = 3
_ROCK_REGOLITH = 4
_UPLIFT_SMOOTH_MAX_K_M = 120.0
_COVER_THINNING_DEPTH_M = 1_500.0
_SPINE_TANGENT_WINDOW_M = 50_000.0


def _make_base_geology_blank(
    base_geology_xy_raster_resolution: int,
    base_geology_z_raster_resolution: int,
    base_geology_raster_bbox: tuple[float, float, float, float],
) -> NDArray[np.uint8]:
    """
    Allocate a blank 3D base geology array filled with air (`0`).

    Uses rasterio's band-first layout `(n_z, height, width)` where `n_z` covers
    a total column height of `15,000` m sliced at
    `base_geology_z_raster_resolution`.

    ARGS:
        base_geology_xy_raster_resolution (int): Horizontal pixel size in CRS
            units (meters).
        base_geology_z_raster_resolution (int): Vertical slice thickness in
            meters.
        base_geology_raster_bbox (tuple[float, float, float, float]): Bounding
            box `(minx, miny, maxx, maxy)` for the horizontal extent.

    RETURNS:
        NDArray[np.uint8]: Zero-initialized (`0` = air) array of shape
            `(n_z, height, width)`.

    RAISES:
        ValueError: If either resolution is `<= 0` or the bounding box has
            non-positive width or height.
    """
    if base_geology_xy_raster_resolution <= 0:
        raise ValueError("base_geology_xy_raster_resolution must be > 0")
    if base_geology_z_raster_resolution <= 0:
        raise ValueError("base_geology_z_raster_resolution must be > 0")

    minx, miny, maxx, maxy = base_geology_raster_bbox
    if maxx <= minx or maxy <= miny:
        raise ValueError("bounding box must have positive width and height")

    width = math.ceil((maxx - minx) / base_geology_xy_raster_resolution)
    height = math.ceil((maxy - miny) / base_geology_xy_raster_resolution)
    n_z = math.ceil(_GEOLOGY_TOTAL_HEIGHT_M / base_geology_z_raster_resolution)
    return np.zeros((n_z, height, width), dtype=np.uint8)


def _populate_base_geo(
    base_geo_raster: NDArray[np.uint8],
    rock_type: int,
    slice_dimensions: NDArray[np.bool_],
) -> NDArray[np.uint8]:
    """
    Assign a rock-type code to voxels selected by a boolean mask.

    ARGS:
        base_geo_raster (NDArray[np.uint8]): 3D geology array of shape
            `(n_z, height, width)`.
        rock_type (int): Rock code in `{0, 1, 2, 3, 4}` (`0`=air,
            `1`=sedimentary, `2`=metamorphic, `3`=volcanic, `4`=regolith).
        slice_dimensions (NDArray[np.bool_]): Boolean mask with the same shape
            as `base_geo_raster`.

    RETURNS:
        NDArray[np.uint8]: The updated `base_geo_raster` array.

    RAISES:
        ValueError: If `base_geo_raster` is not 3D, `rock_type` is invalid, or
            `slice_dimensions` shape does not match `base_geo_raster`.
    """
    if base_geo_raster.ndim != 3:
        raise ValueError("base_geo_raster must be a 3D array")
    if rock_type not in _VALID_ROCK_TYPES:
        raise ValueError("rock_type must be one of 0, 1, 2, 3, 4")
    if slice_dimensions.shape != base_geo_raster.shape:
        raise ValueError("slice_dimensions shape must match base_geo_raster")

    base_geo_raster[slice_dimensions] = np.uint8(rock_type)
    return base_geo_raster


def _create_topography_mask(
    base_topography_raster_path: str | Path,
    base_geology_raster_crs: str | CRS,
    base_geology_xy_raster_resolution: int,
    base_geology_z_raster_resolution: int,
    base_geology_raster_bbox: tuple[float, float, float, float],
) -> NDArray[np.bool_]:
    """
    Build a 3D boolean mask for voxels from datum (`0` m) up to topography.

    Downsamples `base_topography_raster_path` onto the geology horizontal grid
    using average resampling, then marks every vertical slice whose base
    elevation `z` satisfies `0 <= z < local_elevation`. Slice index `0` starts
    at `-5,000` m below datum.

    ARGS:
        base_topography_raster_path (str | Path): Path to the 2D base
            topography raster (elevations in meters relative to datum `0`).
        base_geology_raster_crs (str | CRS): Target CRS for the geology grid.
        base_geology_xy_raster_resolution (int): Horizontal pixel size in CRS
            units (meters).
        base_geology_z_raster_resolution (int): Vertical slice thickness in
            meters.
        base_geology_raster_bbox (tuple[float, float, float, float]): Bounding
            box `(minx, miny, maxx, maxy)` for the horizontal extent.

    RETURNS:
        NDArray[np.bool_]: Boolean mask of shape `(n_z, height, width)` where
            `True` indicates voxels between `0` m datum and local topography.

    RAISES:
        ValueError: If either resolution is `<= 0` or the bounding box has
            non-positive width or height.
    """
    if base_geology_xy_raster_resolution <= 0:
        raise ValueError("base_geology_xy_raster_resolution must be > 0")
    if base_geology_z_raster_resolution <= 0:
        raise ValueError("base_geology_z_raster_resolution must be > 0")

    minx, miny, maxx, maxy = base_geology_raster_bbox
    if maxx <= minx or maxy <= miny:
        raise ValueError("bounding box must have positive width and height")

    width = math.ceil((maxx - minx) / base_geology_xy_raster_resolution)
    height = math.ceil((maxy - miny) / base_geology_xy_raster_resolution)
    n_z = math.ceil(_GEOLOGY_TOTAL_HEIGHT_M / base_geology_z_raster_resolution)

    dst_crs = CRS.from_user_input(base_geology_raster_crs)
    dst_transform = from_origin(
        minx,
        maxy,
        base_geology_xy_raster_resolution,
        base_geology_xy_raster_resolution,
    )
    topo_downsampled = np.zeros((height, width), dtype=np.float32)

    with rasterio.open(Path(base_topography_raster_path)) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=topo_downsampled,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs.to_wkt(),
            resampling=Resampling.average,
        )

    z_elevations = (
        np.arange(n_z, dtype=np.float32)
        * np.float32(base_geology_z_raster_resolution)
        - np.float32(_GEOLOGY_DATUM_OFFSET_M)
    )[:, None, None]

    return (z_elevations >= np.float32(0.0)) & (z_elevations < topo_downsampled[None, :, :])


def _slice_base_elevations(
    n_z: int,
    base_geology_z_raster_resolution: int,
) -> NDArray[np.float32]:
    return (
        np.arange(n_z, dtype=np.float32)
        * np.float32(base_geology_z_raster_resolution)
        - np.float32(_GEOLOGY_DATUM_OFFSET_M)
    )


def _z_range_mask(
    shape: tuple[int, int, int],
    z_elevations: NDArray[np.float32],
    z_min: float,
    z_max: float,
) -> NDArray[np.bool_]:
    in_range = (z_elevations >= np.float32(z_min)) & (z_elevations < np.float32(z_max))
    return np.broadcast_to(in_range[:, None, None], shape).copy()


def make_base_geology(
    base_geology_raster_path: str | Path,
    base_topography_raster_path: str | Path,
    base_geology_raster_crs: str | CRS,
    base_geology_xy_raster_resolution: int,
    base_geology_z_raster_resolution: int,
    base_geology_raster_bbox: tuple[float, float, float, float],
) -> None:
    """
    Create the base geology raster from the base topography raster.
    3. Generate the base geology raster (make_base_geology)
        3.1 Structure of the geology raster
            * A three-dimensional raster where xy are horizontal directions (xy) and z is altitude
            * The total height of the raster is 15,000m, with slice thickness determine by z resolution (e.g. z_resolution makes for slices where one slice is 100m thick)
            * The 5,000m point corresponds to datum (zero) on the topography raster
            * At base geology the individual pixels are set up as follows:
                - Pixels at 1,000 - 5,000m below datum (first 4000m of geology): metamorphic rock
                - Pixels at 0 - 1,000 m below datum (geology 4000 to 5000m): sedimentary rock
                - Pixels at 0m above datum up to local altitude from the topography are sedimentary
                - Pixels above tpography are 0 reflecting that they are "air"
            * The general coding of values of the raster is:
                - 0 = air
                - 1 = sedimentary
                - 2 = metamorphic
                - 3 = volcanic
                - 4 = regolith
            * We use unint 8
        3.2 Derivation of the geology raster
            * Downsize the topography raster to the geology_xy_res
            * Write an all-zero (air = 0) 3D raster of the required dimensions
            * Fill in the first two layers (metamorphic rock and sedimentary rock up to the topographic datum)
            * Fill in sedimentary rock up to the heights indicated on the in-memory downsized topographic raster
            * Sink raster to disk

    ARGS:
        base_geology_raster_path (str | Path): File path where the generated
            base geology GeoTIFF raster will be saved as `uint8`.
        base_topography_raster_path (str | Path): File path to the base topography raster.
        base_geology_raster_crs (str | CRS): Coordinate reference system for the
            output raster (e.g., WKT, EPSG string, or `pyproj.CRS`).
        base_geology_xy_raster_resolution (int): Spatial resolution of the
            raster in CRS units (typically meters) per pixel.
        base_geology_z_raster_resolution (int): Vertical resolution of the
            raster in CRS units (typically meters) per pixel.
        base_geology_raster_bbox (tuple[float, float, float, float]): Bounding
            box coordinates `(minx, miny, maxx, maxy)` for the raster extent.

    RETURNS:
        None: Saves the generated `uint8` raster to `base_geology_raster_path`.
            Pixel values lie on a scale where 0=air, 1=sedimentary, 2=metamorphic, 3=volcanic, 4=regolith. 

    """

    base_geo_raster = _make_base_geology_blank(
        base_geology_xy_raster_resolution,
        base_geology_z_raster_resolution,
        base_geology_raster_bbox,
    )
    z_elevations = _slice_base_elevations(
        base_geo_raster.shape[0],
        base_geology_z_raster_resolution,
    )

    slice_1_dimensions = _z_range_mask(
        base_geo_raster.shape,
        z_elevations,
        -float(_GEOLOGY_DATUM_OFFSET_M),
        -float(_GEOLOGY_SEDIMENT_THICKNESS_M),
    )
    base_geo_raster = _populate_base_geo(
        base_geo_raster,
        rock_type=_ROCK_METAMORPHIC,
        slice_dimensions=slice_1_dimensions,
    )

    slice_2_dimensions = _z_range_mask(
        base_geo_raster.shape,
        z_elevations,
        -float(_GEOLOGY_SEDIMENT_THICKNESS_M),
        0.0,
    )
    base_geo_raster = _populate_base_geo(
        base_geo_raster,
        rock_type=_ROCK_SEDIMENTARY,
        slice_dimensions=slice_2_dimensions,
    )

    slice_3_dimensions = _create_topography_mask(
        base_topography_raster_path,
        base_geology_raster_crs,
        base_geology_xy_raster_resolution,
        base_geology_z_raster_resolution,
        base_geology_raster_bbox,
    )
    base_geo_raster = _populate_base_geo(
        base_geo_raster,
        rock_type=_ROCK_SEDIMENTARY,
        slice_dimensions=slice_3_dimensions,
    )

    output_path = Path(base_geology_raster_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    minx, _miny, _maxx, maxy = base_geology_raster_bbox
    crs = CRS.from_user_input(base_geology_raster_crs)
    transform = from_origin(
        minx,
        maxy,
        base_geology_xy_raster_resolution,
        base_geology_xy_raster_resolution,
    )
    n_z, height, width = base_geo_raster.shape
    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=n_z,
        dtype="uint8",
        crs=crs.to_wkt(),
        transform=transform,
    ) as dataset:
        dataset.write(base_geo_raster.astype(np.uint8))



##########################################################################################################################
#### DRAW MOUNTAIN SPINES ###~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
##########################################################################################################################

_SPINE_REQUIRED_COLUMNS = frozenset(
    {"geometry", "uplift_epoch", "uplift_strength", "spine_name"}
)
_SPINE_LINEAGE_COLUMNS = frozenset(
    {
        "geometry",
        "spine_id",
        "parent_id",
        "generation",
        "length_m",
        "spine_name",
        "uplift_epoch",
        "uplift_strength",
    }
)
_STRTREE_REBUILD_BATCH_SIZE = 64
_SPINE_EPS_M = 1.0
_BREAK_HALVING_RETRIES = 4


def _as_linestring(geom: object) -> LineString:
    if isinstance(geom, LineString):
        return geom
    raise ValueError("spine geometry must be a LineString")


def _line_coords(line: LineString) -> list[tuple[float, float]]:
    return [(float(x), float(y)) for x, y, *_rest in line.coords]


def _rotate_xy(
    x: float,
    y: float,
    origin_x: float,
    origin_y: float,
    theta_rad: float,
) -> tuple[float, float]:
    dx = x - origin_x
    dy = y - origin_y
    cos_t = math.cos(theta_rad)
    sin_t = math.sin(theta_rad)
    return (
        origin_x + cos_t * dx - sin_t * dy,
        origin_y + sin_t * dx + cos_t * dy,
    )


def _rotate_linestring(
    line: LineString,
    origin: tuple[float, float],
    theta_rad: float,
) -> LineString:
    rotated = [
        _rotate_xy(x, y, origin[0], origin[1], theta_rad)
        for x, y in _line_coords(line)
    ]
    return LineString(rotated)


def _unit_perp(dx: float, dy: float) -> tuple[float, float]:
    length = math.hypot(dx, dy)
    if length <= 0.0:
        return (0.0, 0.0)
    return (-dy / length, dx / length)


def _collect_points(geom: BaseGeometry) -> list[Point]:
    if geom.is_empty:
        return []
    if geom.geom_type == "Point" and isinstance(geom, Point):
        return [geom]
    if geom.geom_type in {"MultiPoint", "GeometryCollection"}:
        points: list[Point] = []
        for part in geom.geoms:
            points.extend(_collect_points(part))
        return points
    if geom.geom_type in {"LineString", "LinearRing"}:
        coords = list(geom.coords)
        return [Point(coords[0]), Point(coords[-1])]
    if geom.geom_type == "MultiLineString":
        points = []
        for part in geom.geoms:
            points.extend(_collect_points(part))
        return points
    return []


def _insert_distances_on_line(
    line: LineString,
    distances: list[float],
) -> LineString:
    length = float(line.length)
    sample_distances = {0.0, length}
    travelled = 0.0
    coords = _line_coords(line)
    sample_distances.add(0.0)
    for start, end in itertools.pairwise(coords):
        travelled += math.hypot(end[0] - start[0], end[1] - start[1])
        sample_distances.add(travelled)
    for distance in distances:
        if 0.0 < distance < length:
            sample_distances.add(distance)
    ordered = sorted(sample_distances)
    new_coords = [
        (float(line.interpolate(distance).x), float(line.interpolate(distance).y))
        for distance in ordered
    ]
    return LineString(new_coords)


def _truncated_exponential(
    rng: np.random.Generator,
    scale: float,
    upper: float,
) -> float:
    if upper <= 0.0:
        return 0.0
    cdf_upper = 1.0 - math.exp(-upper / scale)
    sample_u = float(rng.uniform(0.0, cdf_upper))
    return -scale * math.log(1.0 - sample_u)


def _parent_child_conflict(parent: LineString, child: LineString) -> bool:
    child_start = Point(child.coords[0])
    if float(child_start.distance(parent)) > _SPINE_EPS_M:
        return True
    if parent.crosses(child):
        return True
    inter = parent.intersection(child)
    if inter.is_empty:
        return True
    if inter.geom_type in {"LineString", "MultiLineString"}:
        return True
    points = _collect_points(inter)
    extra_points = [
        point
        for point in points
        if float(point.distance(child_start)) > _SPINE_EPS_M
    ]
    return len(extra_points) > 0


def _load_epoch_spines(
    spine_input_gpkg_path: str | Path,
    input_layer: str,
    spine_epoch: int,
) -> GeoDataFrame:
    """
    Load, validate, and normalize manual mountain spines for a single epoch.

    Reads the caller-specified GeoPackage layer, validates the required schema
    (`geometry`, `uplift_epoch`, `uplift_strength`, `spine_name`), checks that
    the CRS is projected (linear meter units), filters to `spine_epoch`,
    explodes any `MultiLineString` geometries into single `LineString` rows,
    and initializes lineage columns (`spine_id`, `parent_id`, `generation`,
    `length_m`) used across fractal iterations and downstream uplift steps.
    A missing `input_layer` raises `ValueError`.

    ARGS:
        spine_input_gpkg_path (str | Path): Path to the input GeoPackage
            containing manually drawn mountain axes.
        input_layer (str): Layer name inside the input GeoPackage (defined by
            the caller in the runner notebook).
        spine_epoch (int): Orogeny epoch to filter on
            (`uplift_epoch == spine_epoch`).

    RETURNS:
        GeoDataFrame: Filtered `LineString` GeoDataFrame for `spine_epoch` with
            lineage columns (`spine_id`, `parent_id`, `generation`, `length_m`,
            `spine_name`, `uplift_epoch`, `uplift_strength`, `geometry`).

    RAISES:
        FileNotFoundError: If `spine_input_gpkg_path` does not exist.
        ValueError: If `input_layer` is empty or missing from the GeoPackage,
            required columns are missing, the CRS is missing or non-projected,
            non-line geometries are present, or no spines match `spine_epoch`.

    TESTS:
        - None (visual test by the user)
    """
    spine_path = Path(spine_input_gpkg_path)
    if not spine_path.exists():
        raise FileNotFoundError(f"Spine GeoPackage does not exist: {spine_path}")
    if input_layer == "":
        raise ValueError("input_layer must be non-empty")

    layers = gpd.list_layers(spine_path)
    layer_names = {str(name) for name in layers["name"].tolist()}
    if input_layer not in layer_names:
        raise ValueError(f"input_layer not found: {input_layer}")

    spines = gpd.read_file(spine_path, layer=input_layer)
    if spines.crs is None or not spines.crs.is_projected:
        raise ValueError("spine CRS must be present and projected")
    if not _SPINE_REQUIRED_COLUMNS <= set(spines.columns):
        raise ValueError("spine layer is missing required columns")

    filtered = spines[spines["uplift_epoch"] == spine_epoch].copy()
    if filtered.empty:
        raise ValueError(f"no spines match spine_epoch={spine_epoch}")

    exploded = filtered.explode(index_parts=False).reset_index(drop=True)
    for geom in exploded.geometry:
        if geom is None or geom.is_empty or geom.geom_type != "LineString":
            raise ValueError("spine geometries must be valid LineStrings")
        if not geom.is_valid:
            raise ValueError("spine geometries must be valid LineStrings")

    exploded["spine_id"] = np.arange(len(exploded), dtype=np.int64)
    exploded["parent_id"] = -1
    exploded["generation"] = 0
    exploded["length_m"] = exploded.geometry.length.astype(float)
    return exploded


def _branch_int(value: object) -> int:
    return int(cast(int, value))


def _branch_line(value: object) -> LineString:
    return _as_linestring(value)


def _seed_distances(length_m: float, spacing_m: float) -> list[float]:
    if length_m <= 0.0:
        return []
    distances = [
        float(distance)
        for distance in np.arange(0.0, length_m, spacing_m)
    ]
    if not distances or length_m - distances[-1] > _SPINE_EPS_M:
        distances.append(length_m)
    return distances


def _sample_corridor_attractors(
    corridor: BaseGeometry,
    master_union: BaseGeometry,
    corridor_half_width_m: float,
    spacing_m: float,
    kill_radius_m: float,
    rng: np.random.Generator,
    falloff_power: float = 1.5,
    perlin_frequency: float = 3.0e-6,
    perlin_floor: float = 0.25,
) -> list[tuple[float, float]]:
    minx, miny, maxx, maxy = corridor.bounds
    if maxx < minx or maxy < miny:
        return []
    xs = np.arange(minx, maxx + spacing_m, spacing_m)
    ys = np.arange(miny, maxy + spacing_m, spacing_m)
    candidates: list[tuple[float, float]] = []
    candidate_distances: list[float] = []
    jitter_scale = 0.45 * spacing_m
    for x_coord in xs:
        for y_coord in ys:
            jitter_x = float(rng.uniform(-jitter_scale, jitter_scale))
            jitter_y = float(rng.uniform(-jitter_scale, jitter_scale))
            point = Point(float(x_coord) + jitter_x, float(y_coord) + jitter_y)
            if not corridor.contains(point):
                continue
            distance = float(point.distance(master_union))
            if distance <= kill_radius_m:
                continue
            candidates.append((float(point.x), float(point.y)))
            candidate_distances.append(distance)

    if not candidates:
        return []

    n_candidates = len(candidates)
    distances_arr = np.asarray(candidate_distances, dtype=np.float64)
    if falloff_power == 0.0:
        radial_weights = np.ones(n_candidates, dtype=np.float64)
    else:
        normalized = np.clip(
            1.0 - distances_arr / corridor_half_width_m,
            0.0,
            1.0,
        )
        radial_weights = np.power(normalized, falloff_power)

    if perlin_floor == 1.0:
        perlin_weights = np.ones(n_candidates, dtype=np.float64)
    else:
        coords_arr = np.asarray(candidates, dtype=np.float64)
        perlin_seed = int(rng.integers(0, 2**31 - 1))
        perlin_x = (coords_arr[:, 0] * perlin_frequency).astype(np.float32)[None, :]
        perlin_y = (coords_arr[:, 1] * perlin_frequency).astype(np.float32)[None, :]
        perlin_vals = perlin_noise_2d(
            perlin_x,
            perlin_y,
            perlin_seed,
        )[0].astype(np.float64)
        perlin_weights = perlin_floor + (1.0 - perlin_floor) * perlin_vals

    keep_probs = radial_weights * perlin_weights
    draws = rng.random(n_candidates)
    return [
        coord
        for coord, keep in zip(candidates, draws < keep_probs, strict=True)
        if bool(keep)
    ]


def _xy_hash_layout(
    xy: NDArray[np.float64],
    cell_size_m: float,
) -> tuple[float, float, int, int]:
    min_x = float(np.min(xy[:, 0]))
    min_y = float(np.min(xy[:, 1]))
    max_x = float(np.max(xy[:, 0]))
    max_y = float(np.max(xy[:, 1]))
    n_bins_x = max(1, math.floor((max_x - min_x) / cell_size_m) + 1)
    n_bins_y = max(1, math.floor((max_y - min_y) / cell_size_m) + 1)
    return min_x, min_y, n_bins_x, n_bins_y


@njit()
def _build_xy_hash_bins(
    xy: NDArray[np.float64],
    origin_x: float,
    origin_y: float,
    cell_size_m: float,
    n_bins_x: int,
    n_bins_y: int,
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    n_points = xy.shape[0]
    n_bins = n_bins_x * n_bins_y
    counts = np.zeros(n_bins, dtype=np.int32)
    bin_ids = np.empty(n_points, dtype=np.int32)
    for index in range(n_points):
        bin_x = int((xy[index, 0] - origin_x) / cell_size_m)
        bin_y = int((xy[index, 1] - origin_y) / cell_size_m)
        if bin_x < 0:
            bin_x = 0
        elif bin_x >= n_bins_x:
            bin_x = n_bins_x - 1
        if bin_y < 0:
            bin_y = 0
        elif bin_y >= n_bins_y:
            bin_y = n_bins_y - 1
        bin_id = bin_y * n_bins_x + bin_x
        bin_ids[index] = bin_id
        counts[bin_id] += 1
    offsets = np.zeros(n_bins + 1, dtype=np.int32)
    running = 0
    for bin_id in range(n_bins):
        offsets[bin_id] = running
        running += counts[bin_id]
    offsets[n_bins] = running
    indices = np.empty(n_points, dtype=np.int32)
    cursor = offsets[:-1].copy()
    for index in range(n_points):
        bin_id = int(bin_ids[index])
        indices[int(cursor[bin_id])] = index
        cursor[bin_id] += 1
    return offsets, indices


@njit(parallel=True)
def _kill_consumed_kernel(
    attractor_xy: NDArray[np.float64],
    node_xy: NDArray[np.float64],
    bin_offsets: NDArray[np.int32],
    bin_indices: NDArray[np.int32],
    origin_x: float,
    origin_y: float,
    cell_size_m: float,
    n_bins_x: int,
    n_bins_y: int,
    kill_radius_m: float,
    keep: NDArray[np.uint8],
) -> None:
    kill_sq = kill_radius_m * kill_radius_m
    for attractor_i in prange(attractor_xy.shape[0]):
        ax = attractor_xy[attractor_i, 0]
        ay = attractor_xy[attractor_i, 1]
        bin_x = int((ax - origin_x) / cell_size_m)
        bin_y = int((ay - origin_y) / cell_size_m)
        consumed = False
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                nx = bin_x + dx
                ny = bin_y + dy
                if nx < 0 or ny < 0 or nx >= n_bins_x or ny >= n_bins_y:
                    continue
                bin_id = ny * n_bins_x + nx
                start = int(bin_offsets[bin_id])
                stop = int(bin_offsets[bin_id + 1])
                for cursor in range(start, stop):
                    node_i = int(bin_indices[cursor])
                    ddx = ax - node_xy[node_i, 0]
                    ddy = ay - node_xy[node_i, 1]
                    if ddx * ddx + ddy * ddy <= kill_sq:
                        consumed = True
                        break
                if consumed:
                    break
            if consumed:
                break
        keep[attractor_i] = 0 if consumed else 1


@njit(parallel=True)
def _assign_pull_kernel(
    attractor_xy: NDArray[np.float64],
    node_xy: NDArray[np.float64],
    bin_offsets: NDArray[np.int32],
    bin_indices: NDArray[np.int32],
    origin_x: float,
    origin_y: float,
    cell_size_m: float,
    n_bins_x: int,
    n_bins_y: int,
    influence_radius_m: float,
    nearest_idx: NDArray[np.int32],
) -> None:
    influence_sq = influence_radius_m * influence_radius_m
    for attractor_i in prange(attractor_xy.shape[0]):
        ax = attractor_xy[attractor_i, 0]
        ay = attractor_xy[attractor_i, 1]
        bin_x = int((ax - origin_x) / cell_size_m)
        bin_y = int((ay - origin_y) / cell_size_m)
        best_sq = influence_sq
        best_i = -1
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                nx = bin_x + dx
                ny = bin_y + dy
                if nx < 0 or ny < 0 or nx >= n_bins_x or ny >= n_bins_y:
                    continue
                bin_id = ny * n_bins_x + nx
                start = int(bin_offsets[bin_id])
                stop = int(bin_offsets[bin_id + 1])
                for cursor in range(start, stop):
                    node_i = int(bin_indices[cursor])
                    ddx = ax - node_xy[node_i, 0]
                    ddy = ay - node_xy[node_i, 1]
                    dist_sq = ddx * ddx + ddy * ddy
                    if dist_sq < best_sq or (
                        dist_sq == best_sq and (best_i < 0 or node_i < best_i)
                    ):
                        best_sq = dist_sq
                        best_i = node_i
        nearest_idx[attractor_i] = best_i


def _kill_consumed_attractors(
    attractors: list[tuple[float, float]],
    node_xy: list[tuple[float, float]],
    kill_radius_m: float,
    n_workers: int = 1,
) -> list[tuple[float, float]]:
    if not attractors or not node_xy:
        return attractors
    _configure_numba(n_workers)
    attractor_xy = np.ascontiguousarray(attractors, dtype=np.float64)
    nodes = np.ascontiguousarray(node_xy, dtype=np.float64)
    origin_x, origin_y, n_bins_x, n_bins_y = _xy_hash_layout(
        np.vstack((nodes, attractor_xy)),
        kill_radius_m,
    )
    bin_offsets, bin_indices = _build_xy_hash_bins(
        nodes,
        origin_x,
        origin_y,
        kill_radius_m,
        n_bins_x,
        n_bins_y,
    )
    keep = np.empty(attractor_xy.shape[0], dtype=np.uint8)
    _kill_consumed_kernel(
        attractor_xy,
        nodes,
        bin_offsets,
        bin_indices,
        origin_x,
        origin_y,
        kill_radius_m,
        n_bins_x,
        n_bins_y,
        kill_radius_m,
        keep,
    )
    return [
        (float(x_coord), float(y_coord))
        for (x_coord, y_coord), kept in zip(attractors, keep, strict=True)
        if int(kept) == 1
    ]


def _assign_attractor_pulls(
    attractors: list[tuple[float, float]],
    node_xy: list[tuple[float, float]],
    influence_radius_m: float,
    n_workers: int = 1,
) -> dict[int, list[tuple[float, float]]]:
    if not attractors or not node_xy:
        return {}
    _configure_numba(n_workers)
    attractor_xy = np.ascontiguousarray(attractors, dtype=np.float64)
    nodes = np.ascontiguousarray(node_xy, dtype=np.float64)
    origin_x, origin_y, n_bins_x, n_bins_y = _xy_hash_layout(
        np.vstack((nodes, attractor_xy)),
        influence_radius_m,
    )
    bin_offsets, bin_indices = _build_xy_hash_bins(
        nodes,
        origin_x,
        origin_y,
        influence_radius_m,
        n_bins_x,
        n_bins_y,
    )
    nearest_idx = np.empty(attractor_xy.shape[0], dtype=np.int32)
    _assign_pull_kernel(
        attractor_xy,
        nodes,
        bin_offsets,
        bin_indices,
        origin_x,
        origin_y,
        influence_radius_m,
        n_bins_x,
        n_bins_y,
        influence_radius_m,
        nearest_idx,
    )
    pulls: dict[int, list[tuple[float, float]]] = {}
    for attractor, node_idx in zip(attractors, nearest_idx, strict=True):
        if int(node_idx) >= 0:
            pulls.setdefault(int(node_idx), []).append(attractor)
    return pulls


def _mean_unit_direction(
    node: tuple[float, float],
    attractors: list[tuple[float, float]],
) -> tuple[float, float] | None:
    sum_x = 0.0
    sum_y = 0.0
    for attractor in attractors:
        dx = attractor[0] - node[0]
        dy = attractor[1] - node[1]
        length = math.hypot(dx, dy)
        if length <= _SPINE_EPS_M:
            continue
        sum_x += dx / length
        sum_y += dy / length
    magnitude = math.hypot(sum_x, sum_y)
    if magnitude <= _SPINE_EPS_M:
        return None
    return (sum_x / magnitude, sum_y / magnitude)


def _colonization_parent_geom(
    node_idx: int,
    node_xy: list[tuple[float, float]],
    node_parent: list[int],
    node_root: list[int],
    master_geoms: dict[int, LineString],
) -> LineString:
    parent_idx = node_parent[node_idx]
    if parent_idx < 0:
        return master_geoms[node_root[node_idx]]
    return LineString([node_xy[parent_idx], node_xy[node_idx]])


def _intersection_is_shared_junction(
    geom_a: LineString,
    geom_b: LineString,
) -> bool:
    if geom_a.crosses(geom_b):
        return False
    inter = geom_a.intersection(geom_b)
    if inter.is_empty:
        return False
    if inter.geom_type in {"LineString", "MultiLineString"}:
        return False
    points = _collect_points(inter)
    if not points:
        return False
    ends_a = (Point(geom_a.coords[0]), Point(geom_a.coords[-1]))
    ends_b = (Point(geom_b.coords[0]), Point(geom_b.coords[-1]))
    for point in points:
        near_a = min(float(point.distance(end)) for end in ends_a) <= _SPINE_EPS_M
        near_b = min(float(point.distance(end)) for end in ends_b) <= _SPINE_EPS_M
        if not (near_a and near_b):
            return False
    return True


def _colonization_candidate_ok(
    candidate: LineString,
    parent_geom: LineString,
    indexed_geoms: list[LineString],
    spatial_index: STRtree,
    pending_geoms: list[LineString],
    min_clearance_m: float,
) -> bool:
    if candidate.is_empty or float(candidate.length) <= _SPINE_EPS_M:
        return False
    if not candidate.is_simple:
        return False
    if _parent_child_conflict(parent_geom, candidate):
        return False
    query_distance = max(min_clearance_m, _SPINE_EPS_M)
    hit_idx = spatial_index.query(
        candidate,
        predicate="dwithin",
        distance=query_distance,
    )
    neighbors = [indexed_geoms[int(index)] for index in hit_idx]
    neighbors.extend(pending_geoms)
    seen: set[int] = set()
    for other in neighbors:
        other_key = id(other)
        if other_key in seen or other is parent_geom:
            continue
        seen.add(other_key)
        if other.equals(parent_geom):
            continue
        if _intersection_is_shared_junction(candidate, other):
            continue
        if candidate.crosses(other):
            return False
        if float(candidate.distance(other)) < min_clearance_m:
            return False
    return True


def _node_degree(
    node_idx: int,
    node_parent: list[int],
    node_children: list[list[int]],
) -> int:
    degree = len(node_children[node_idx])
    if node_parent[node_idx] >= 0:
        degree += 1
    return degree


def _walk_branch_nodes(
    start_idx: int,
    next_idx: int,
    node_parent: list[int],
    node_children: list[list[int]],
) -> list[int]:
    chain = [start_idx, next_idx]
    current = next_idx
    while _node_degree(current, node_parent, node_children) == 2:
        children = node_children[current]
        if len(children) != 1:
            break
        current = children[0]
        chain.append(current)
    return chain


def _extract_colonized_branches(
    node_xy: list[tuple[float, float]],
    node_parent: list[int],
    node_root: list[int],
    node_children: list[list[int]],
    min_spur_length_m: float,
) -> list[dict[str, object]]:
    raw_branches: list[dict[str, object]] = []
    next_branch_id = 0
    start_nodes = [
        node_idx
        for node_idx in range(len(node_xy))
        if node_children[node_idx]
        and (
            node_parent[node_idx] < 0
            or _node_degree(node_idx, node_parent, node_children) != 2
        )
    ]
    branch_ending_at: dict[int, int] = {}
    for start_idx in start_nodes:
        for child_idx in node_children[start_idx]:
            chain = _walk_branch_nodes(
                start_idx,
                child_idx,
                node_parent,
                node_children,
            )
            geom = LineString([node_xy[node_idx] for node_idx in chain])
            if float(geom.length) <= _SPINE_EPS_M:
                continue
            raw_branches.append(
                {
                    "branch_id": next_branch_id,
                    "start_idx": start_idx,
                    "end_idx": chain[-1],
                    "root_spine_id": node_root[start_idx],
                    "geometry": geom,
                    "parent_branch_id": None,
                }
            )
            branch_ending_at[chain[-1]] = next_branch_id
            next_branch_id += 1

    for branch in raw_branches:
        start_idx = _branch_int(branch["start_idx"])
        if node_parent[start_idx] >= 0:
            branch["parent_branch_id"] = branch_ending_at.get(start_idx)

    changed = True
    while changed:
        changed = False
        children_of: dict[int, list[int]] = {
            _branch_int(branch["branch_id"]): [] for branch in raw_branches
        }
        for branch in raw_branches:
            parent_branch_id = branch["parent_branch_id"]
            if parent_branch_id is not None:
                children_of[_branch_int(parent_branch_id)].append(
                    _branch_int(branch["branch_id"])
                )
        survivors: list[dict[str, object]] = []
        for branch in raw_branches:
            branch_id = _branch_int(branch["branch_id"])
            geom = _branch_line(branch["geometry"])
            is_terminal = not children_of[branch_id]
            if is_terminal and float(geom.length) < min_spur_length_m:
                changed = True
                continue
            survivors.append(branch)
        raw_branches = survivors

    if not raw_branches:
        return []

    # Re-collapse any degree-2 joints left by pruning.
    by_id = {
        _branch_int(branch["branch_id"]): branch for branch in raw_branches
    }
    children_of = {branch_id: [] for branch_id in by_id}
    for branch in raw_branches:
        parent_branch_id = branch["parent_branch_id"]
        if (
            parent_branch_id is not None
            and _branch_int(parent_branch_id) in by_id
        ):
            children_of[_branch_int(parent_branch_id)].append(
                _branch_int(branch["branch_id"])
            )
        elif parent_branch_id is not None:
            branch["parent_branch_id"] = None

    collapsed: list[dict[str, object]] = []
    consumed: set[int] = set()

    def _collapse_from(branch_id: int) -> dict[str, object]:
        branch = by_id[branch_id]
        coords = _line_coords(_branch_line(branch["geometry"]))
        current_id = branch_id
        while len(children_of[current_id]) == 1:
            child_id = children_of[current_id][0]
            child_coords = _line_coords(_branch_line(by_id[child_id]["geometry"]))
            coords.extend(child_coords[1:])
            consumed.add(child_id)
            current_id = child_id
        collapsed_branch = dict(branch)
        collapsed_branch["geometry"] = LineString(coords)
        collapsed_branch["end_idx"] = by_id[current_id]["end_idx"]
        collapsed_branch["child_source_id"] = current_id
        return collapsed_branch

    roots = [
        _branch_int(branch["branch_id"])
        for branch in raw_branches
        if branch["parent_branch_id"] is None
    ]
    queue = list(roots)
    collapsed_by_source: dict[int, dict[str, object]] = {}
    while queue:
        branch_id = queue.pop(0)
        if branch_id in consumed:
            continue
        collapsed_branch = _collapse_from(branch_id)
        collapsed.append(collapsed_branch)
        collapsed_by_source[branch_id] = collapsed_branch
        source_id = _branch_int(collapsed_branch["child_source_id"])
        queue.extend(children_of[source_id])

    for collapsed_branch in collapsed:
        parent_branch_id = collapsed_branch["parent_branch_id"]
        if parent_branch_id is None:
            continue
        parent_source = _branch_int(parent_branch_id)
        while parent_source in consumed:
            parent_branch = by_id[parent_source]
            ancestor = parent_branch["parent_branch_id"]
            if ancestor is None:
                break
            parent_source = _branch_int(ancestor)
        if parent_source in collapsed_by_source:
            collapsed_branch["parent_branch_id"] = parent_source
        else:
            collapsed_branch["parent_branch_id"] = None

    children_collapsed: dict[int, list[int]] = {
        _branch_int(branch["branch_id"]): [] for branch in collapsed
    }
    for branch in collapsed:
        parent_branch_id = branch["parent_branch_id"]
        if parent_branch_id is not None:
            children_collapsed[_branch_int(parent_branch_id)].append(
                _branch_int(branch["branch_id"])
            )

    strahler: dict[int, int] = {}

    def _assign_strahler(branch_id: int) -> int:
        child_ids = children_collapsed[branch_id]
        if not child_ids:
            strahler[branch_id] = 1
            return 1
        child_orders = [_assign_strahler(child_id) for child_id in child_ids]
        highest = max(child_orders)
        if child_orders.count(highest) >= 2:
            strahler[branch_id] = highest + 1
        else:
            strahler[branch_id] = highest
        return strahler[branch_id]

    for branch in collapsed:
        if branch["parent_branch_id"] is None:
            _assign_strahler(_branch_int(branch["branch_id"]))
    for branch in collapsed:
        branch["strahler"] = strahler[_branch_int(branch["branch_id"])]

    # Stable outward order so parent ids are assigned before children.
    ordered: list[dict[str, object]] = []
    remaining = {
        _branch_int(branch["branch_id"]): branch for branch in collapsed
    }
    ready = [
        branch
        for branch in collapsed
        if branch["parent_branch_id"] is None
    ]
    while ready:
        branch = ready.pop(0)
        ordered.append(branch)
        remaining.pop(_branch_int(branch["branch_id"]), None)
        ready.extend(
            remaining[child_id]
            for child_id in children_collapsed[_branch_int(branch["branch_id"])]
            if child_id in remaining
        )
    return ordered


def _map_inverted_strahler(
    order: int,
    order_max: int,
    max_generations: int,
) -> int:
    if max_generations <= 1 or order_max <= 1:
        return 1
    scaled = (order_max - order) / (order_max - 1)
    generation = 1 + int(scaled * (max_generations - 1) + 0.5)
    return min(max_generations, max(1, generation))


def _colonize_mountain_spines(
    spines: GeoDataFrame,
    rng: np.random.Generator,
    corridor_half_width_m: float = 250_000.0,
    attractor_spacing_m: float = 35_000.0,
    attractor_falloff_power: float = 1.5,
    attractor_perlin_frequency: float = 3.0e-6,
    attractor_perlin_floor: float = 0.25,
    influence_radius_m: float = 180_000.0,
    kill_radius_m: float = 30_000.0,
    step_length_m: float = 20_000.0,
    seed_node_spacing_m: float = 40_000.0,
    max_steps: int = 200,
    max_generations: int = 3,
    min_spur_length_m: float = 15_000.0,
    min_clearance_m: float = 4_000.0,
    direction_jitter_deg: float = 8.0,
    exclusion_mask_geoms: Sequence[BaseGeometry] | None = None,
    n_workers: int = 1,
) -> GeoDataFrame:
    """
    Grow a non-overlapping branching mountain spine network via Space Colonization.

    Scatters attractor points inside an uplift corridor around the canonical
    master spines (`generation == 0`)—optionally excluding forbidden zones such
    as ocean polygons—thinned by radial distance falloff from the master spines
    and a low-frequency 2D Perlin density field (`perlin_noise_2d`) so mountain
    belts taper naturally into outer foothills and form organic salients rather
    than uniform-width bands. Iteratively grows ridge branches outward from
    seed nodes sampled along the master spines; on each tick, every active
    attractor pulls only its nearest ridge node within `influence_radius_m`, so
    competing branches naturally curve away from each other, fill the mountain
    belt, and terminate once attractors are consumed within `kill_radius_m`.

    After growth stops, the emergent node-edge tree is decomposed into branch
    `LineString`s, pruned below `min_spur_length_m`, and assigned hierarchical
    `generation` values in `1..max_generations` by inverting Horton–Strahler
    branch order (so major primary spurs receive `generation == 1` and the
    finest outer foothills receive `generation == max_generations`). Uses pure
    NumPy + Shapely `STRtree` (batched rebuilds every
    `_STRTREE_REBUILD_BATCH_SIZE` segments) with no extra package dependencies.

    ARGS:
        spines (GeoDataFrame): Master spine network (`generation == 0`) loaded
            by `_load_epoch_spines`.
        rng (np.random.Generator): Seeded random generator passed from
            `draw_mountain_spines` for deterministic reproducibility.
        corridor_half_width_m (float): Maximum distance in meters from master
            spines defining the attractor scattering belt (scales mountain-belt
            width). Defaults to `250_000.0`.
        attractor_spacing_m (float): Nominal spacing in meters between jittered
            attractor points (smaller = denser, bushier ridge network).
            Defaults to `35_000.0`.
        attractor_falloff_power (float): Exponent (`>= 0.0`) for radial
            distance thinning `(1 - d / corridor_half_width_m) ** power`;
            `0.0` disables radial decay, higher values concentrate spurs near
            the master axis and taper outer foothills. Defaults to `1.5`.
        attractor_perlin_frequency (float): Spatial frequency in cycles per
            meter (`> 0.0`) for low-frequency Perlin clustering of attractors
            into salients and massifs. Defaults to `3.0e-6`.
        attractor_perlin_floor (float): Minimum multiplier in `[0.0, 1.0]` for
            Perlin troughs (`floor + (1 - floor) * perlin`); `1.0` disables
            Perlin modulation. Defaults to `0.25`.
        influence_radius_m (float): Maximum distance in meters at which an
            attractor can attract a ridge node (`> kill_radius_m`). Defaults to
            `180_000.0`.
        kill_radius_m (float): Distance in meters within which a ridge node
            consumes and removes nearby attractors (`>= step_length_m`).
            Defaults to `30_000.0`.
        step_length_m (float): Growth increment in meters added per active node
            on each colonization tick. Defaults to `20_000.0`.
        seed_node_spacing_m (float): Arc-length spacing in meters for initial
            seed nodes placed along each master spine. Defaults to `40_000.0`.
        max_steps (int): Hard cap on colonization ticks to guarantee
            termination. Defaults to `200`.
        max_generations (int): Maximum derived generation depth (`>= 1`) mapped
            from inverted Strahler branch order. Defaults to `3`.
        min_spur_length_m (float): Minimum branch length in meters retained
            after tree extraction; shorter terminal stubs are pruned. Defaults
            to `15_000.0`.
        min_clearance_m (float): Minimum separation in meters enforced between
            newly grown segments and non-parent ridges. Defaults to `4_000.0`.
        direction_jitter_deg (float): Small angular noise in degrees added to
            each growth step for organic curvature. Defaults to `8.0`.
        exclusion_mask_geoms (Sequence[BaseGeometry] | None): Optional polygons
            (e.g., ocean masks) in the spine CRS where attractors are discarded
            so spurs stop/curve short of coastlines. Defaults to `None`.
        n_workers (int): Number of Numba CPU threads (`>= 1`) used for
            spatial-hash attractor queries (`_kill_consumed_attractors`,
            `_assign_attractor_pulls`). Defaults to `1`.

    RETURNS:
        GeoDataFrame: Multi-generation `LineString` spine network containing
            the original `generation == 0` master spines plus colonized derived
            branches (`generation` in `1..max_generations`) preserving the
            standard lineage schema (`spine_id`, `parent_id`, `generation`,
            `length_m`, `spine_name`, `uplift_epoch`, `uplift_strength`,
            `geometry`).

    RAISES:
        ValueError: If lineage columns are missing, distance/radius bounds are
            inconsistent (`kill_radius_m >= influence_radius_m`,
            `step_length_m <= 0`, `corridor_half_width_m <= 0`,
            `attractor_spacing_m <= 0`), `attractor_falloff_power < 0`,
            `attractor_perlin_frequency <= 0`, `attractor_perlin_floor` is
            outside `[0.0, 1.0]`, `max_steps < 1`, `max_generations < 1`, or
            `n_workers < 1`.

    TESTS:
        - None (visual test by the user)
    """
    ## 1. Validate lineage columns, n_workers >= 1, and geometric parameter bounds
    ##    (0 < step_length_m <= kill_radius_m < influence_radius_m,
    ##     corridor_half_width_m > 0, attractor_spacing_m > 0, max_steps >= 1, max_generations >= 1);
    ##    configure numba threads via _configure_numba(n_workers)
    ## 2. Build uplift corridor union around generation == 0 master spines buffered by corridor_half_width_m
    ##    (optionally weighted per spine by uplift_strength); subtract exclusion_mask_geoms if provided
    ## 3. Sample jittered attractor points across the corridor at nominal spacing attractor_spacing_m,
    ##    thinned by radial distance falloff and low-frequency Perlin density modulation:
    ##      - Generate grid over corridor bounds, add uniform jitter in [-0.45, 0.45] * spacing
    ##      - Filter to points strictly inside the corridor and farther than kill_radius_m from master spines
    ##      - Keep each point with probability (1 - d / corridor_half_width_m)**falloff * (floor + (1 - floor) * perlin)
    ## 4. Seed initial graph nodes along every master spine at seed_node_spacing_m:
    ##      - Each seed node stores (xy, root_spine_id, parent_node_idx=-1, master_metadata)
    ##      - Initialize batched STRtree over existing master LineStrings + empty pending_segments list
    ## 5. Run space colonization loop for up to max_steps ticks (stopping early if no attractors remain
    ##    or no node is pulled):
    ##      a. Remove attractors within kill_radius_m of any existing ridge node via
    ##         _kill_consumed_attractors(..., n_workers=n_workers) using pure-Numba 2D uniform
    ##         spatial hash bins (cell size = kill_radius_m, 3x3 neighbor scan)
    ##      b. For each remaining attractor, find nearest ridge node within influence_radius_m via
    ##         _assign_attractor_pulls(..., n_workers=n_workers) using pure-Numba 2D uniform
    ##         spatial hash bins (cell size = influence_radius_m, 3x3 neighbor scan)
    ##      c. For each pulled node, average unit vectors toward its assigned attractors,
    ##         apply small random rotation in [-direction_jitter_deg, +direction_jitter_deg],
    ##         and propose new_node = node_xy + step_length_m * unit_dir
    ##      d. Reject proposed segment if it crosses or violates min_clearance_m against non-parent segments
    ##         (checked via batched STRtree + pending_segments; rebuild STRtree every _STRTREE_REBUILD_BATCH_SIZE)
    ##      e. Append accepted node & directed tree edge (parent_node -> child_node)
    ## 6. Extract branch LineStrings from the directed node tree:
    ##      - Collapse degree-2 chains between branch forks / tips into single LineStrings
    ##      - Prune terminal stub branches shorter than min_spur_length_m
    ##      - Compute Horton-Strahler order bottom-up from tips to master junctions, then map inverted order
    ##        onto generation in 1..max_generations (largest/longest branches -> 1, finest tips -> max_generations)
    ##      - Assign sequential spine_id, parent_id (parent branch or master spine_id), length_m,
    ##        and inherit (spine_name, uplift_epoch, uplift_strength) from the root master spine
    ## 7. Concatenate master spines with derived branch GeoDataFrame (preserving CRS) and return
    if not _SPINE_LINEAGE_COLUMNS <= set(spines.columns):
        raise ValueError("spines are missing required lineage columns")
    if step_length_m <= 0.0:
        raise ValueError("step_length_m must be > 0")
    if corridor_half_width_m <= 0.0:
        raise ValueError("corridor_half_width_m must be > 0")
    if attractor_spacing_m <= 0.0:
        raise ValueError("attractor_spacing_m must be > 0")
    if attractor_falloff_power < 0.0:
        raise ValueError("attractor_falloff_power must be >= 0")
    if attractor_perlin_frequency <= 0.0:
        raise ValueError("attractor_perlin_frequency must be > 0")
    if attractor_perlin_floor < 0.0 or attractor_perlin_floor > 1.0:
        raise ValueError("attractor_perlin_floor must be in [0.0, 1.0]")
    if kill_radius_m >= influence_radius_m:
        raise ValueError("kill_radius_m must be < influence_radius_m")
    if kill_radius_m < step_length_m:
        raise ValueError("kill_radius_m must be >= step_length_m")
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")
    if max_generations < 1:
        raise ValueError("max_generations must be >= 1")
    if seed_node_spacing_m <= 0.0:
        raise ValueError("seed_node_spacing_m must be > 0")
    if min_spur_length_m < 0.0:
        raise ValueError("min_spur_length_m must be >= 0")
    if min_clearance_m < 0.0:
        raise ValueError("min_clearance_m must be >= 0")
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    _configure_numba(n_workers)

    masters = spines[spines["generation"] == 0].copy().reset_index(drop=True)
    if masters.empty:
        return spines.copy()

    master_ids = [int(spine_id) for spine_id in masters["spine_id"].tolist()]
    master_geoms = {
        int(row.spine_id): _as_linestring(row.geometry)
        for row in masters.itertuples(index=False)
    }
    master_meta = {
        int(row.spine_id): (
            row.spine_name,
            row.uplift_epoch,
            row.uplift_strength,
        )
        for row in masters.itertuples(index=False)
    }
    master_union = unary_union(list(master_geoms.values()))
    corridor: BaseGeometry = unary_union(
        [
            geom.buffer(corridor_half_width_m)
            for geom in master_geoms.values()
        ]
    )
    if exclusion_mask_geoms:
        exclusion_union = unary_union(
            [
                geom
                for geom in exclusion_mask_geoms
                if geom is not None and not geom.is_empty
            ]
        )
        if not exclusion_union.is_empty:
            corridor = corridor.difference(exclusion_union)
    if corridor.is_empty:
        return masters

    attractors = _sample_corridor_attractors(
        corridor,
        master_union,
        corridor_half_width_m,
        attractor_spacing_m,
        kill_radius_m,
        rng,
        falloff_power=attractor_falloff_power,
        perlin_frequency=attractor_perlin_frequency,
        perlin_floor=attractor_perlin_floor,
    )

    node_xy: list[tuple[float, float]] = []
    node_parent: list[int] = []
    node_root: list[int] = []
    node_children: list[list[int]] = []
    for master_id in master_ids:
        master_line = master_geoms[master_id]
        for distance in _seed_distances(
            float(master_line.length),
            seed_node_spacing_m,
        ):
            point = master_line.interpolate(distance)
            node_xy.append((float(point.x), float(point.y)))
            node_parent.append(-1)
            node_root.append(master_id)
            node_children.append([])

    grown_geoms: list[LineString] = []
    grown_nodes: list[int] = []
    indexed_geoms: list[LineString] = [
        master_geoms[master_id] for master_id in master_ids
    ]
    spatial_index = STRtree(indexed_geoms)
    pending_geoms: list[LineString] = []
    pending_nodes: list[int] = []

    for _step in range(max_steps):
        if not attractors:
            break
        attractors = _kill_consumed_attractors(
            attractors,
            node_xy,
            kill_radius_m,
            n_workers=n_workers,
        )
        if not attractors:
            break
        pulls = _assign_attractor_pulls(
            attractors,
            node_xy,
            influence_radius_m,
            n_workers=n_workers,
        )
        if not pulls:
            break

        grew = False
        for node_idx in sorted(pulls):
            direction = _mean_unit_direction(node_xy[node_idx], pulls[node_idx])
            if direction is None:
                continue
            jitter_deg = float(
                rng.uniform(-direction_jitter_deg, direction_jitter_deg)
            )
            heading = math.atan2(direction[1], direction[0]) + math.radians(
                jitter_deg
            )
            start_xy = node_xy[node_idx]
            end_xy = (
                start_xy[0] + step_length_m * math.cos(heading),
                start_xy[1] + step_length_m * math.sin(heading),
            )
            candidate = LineString([start_xy, end_xy])
            parent_geom = _colonization_parent_geom(
                node_idx,
                node_xy,
                node_parent,
                node_root,
                master_geoms,
            )
            if not _colonization_candidate_ok(
                candidate,
                parent_geom,
                indexed_geoms,
                spatial_index,
                pending_geoms,
                min_clearance_m,
            ):
                continue
            child_idx = len(node_xy)
            node_xy.append(end_xy)
            node_parent.append(node_idx)
            node_root.append(node_root[node_idx])
            node_children.append([])
            node_children[node_idx].append(child_idx)
            pending_geoms.append(candidate)
            pending_nodes.append(child_idx)
            grew = True
            if len(pending_geoms) >= _STRTREE_REBUILD_BATCH_SIZE:
                indexed_geoms.extend(pending_geoms)
                grown_geoms.extend(pending_geoms)
                grown_nodes.extend(pending_nodes)
                pending_geoms.clear()
                pending_nodes.clear()
                spatial_index = STRtree(indexed_geoms)
        if pending_geoms:
            indexed_geoms.extend(pending_geoms)
            grown_geoms.extend(pending_geoms)
            grown_nodes.extend(pending_nodes)
            pending_geoms.clear()
            pending_nodes.clear()
            spatial_index = STRtree(indexed_geoms)
        if not grew:
            break

    branches = _extract_colonized_branches(
        node_xy,
        node_parent,
        node_root,
        node_children,
        min_spur_length_m,
    )
    if not branches:
        masters["length_m"] = masters.geometry.length.astype(float)
        return GeoDataFrame(masters, crs=spines.crs)

    order_max = max(_branch_int(branch["strahler"]) for branch in branches)
    next_spine_id = int(masters["spine_id"].max()) + 1
    branch_spine_id: dict[int, int] = {}
    records: list[dict[str, object]] = []
    for branch in branches:
        spine_id = next_spine_id
        next_spine_id += 1
        branch_spine_id[_branch_int(branch["branch_id"])] = spine_id
        parent_branch_id = branch["parent_branch_id"]
        if parent_branch_id is None:
            parent_id = _branch_int(branch["root_spine_id"])
        else:
            parent_id = branch_spine_id[_branch_int(parent_branch_id)]
        geom = _branch_line(branch["geometry"])
        spine_name, uplift_epoch, uplift_strength = master_meta[
            _branch_int(branch["root_spine_id"])
        ]
        records.append(
            {
                "spine_id": spine_id,
                "parent_id": parent_id,
                "generation": _map_inverted_strahler(
                    _branch_int(branch["strahler"]),
                    order_max,
                    max_generations,
                ),
                "length_m": float(geom.length),
                "spine_name": spine_name,
                "uplift_epoch": uplift_epoch,
                "uplift_strength": uplift_strength,
                "geometry": geom,
            }
        )

    derived = GeoDataFrame(records, crs=spines.crs)
    masters["length_m"] = masters.geometry.length.astype(float)
    combined = pd.concat([masters, derived], ignore_index=True)
    return GeoDataFrame(combined, crs=spines.crs)


def _displace_spines_midpoint(
    spines: GeoDataFrame,
    rng: np.random.Generator,
    recursion_depth: int = 4,
    roughness: float = 0.25,
    hurst: float = 0.7,
    multifractal_spread: float = 0.35,
    min_segment_length_m: float = 5_000.0,
    max_displacement_m: float = 25_000.0,
    perturb_master_spines: bool = True,
    junction_snap_tolerance_m: float = 1.0,
    min_clearance_m: float = 4_000.0,
) -> GeoDataFrame:
    """
    Apply collision-checked recursive multifractal midpoint displacement to spines.

    Nodes every parent `LineString` at all direct child origin points (within
    `junction_snap_tolerance_m`) and marks those junction vertices—plus spine
    endpoints—as pinned so the ridge graph remains strictly connected. Each
    straight span between consecutive vertices is then recursively subdivided
    up to `recursion_depth` levels (stopping when a sub-segment falls below
    `min_segment_length_m`), displacing each midpoint perpendicular to its
    chord by a scale-decaying fractal amplitude (`2 ** (-hurst * level)`)
    modulated by a local multiplicative cascade (`multifractal_spread`) so
    roughness clusters organically into craggy cores and smoother flanks.

    Every candidate midpoint displacement is capped at `max_displacement_m`
    (keeping canonical axes within tens of kilometers) and verified against
    BOTH intra-spine simplicity (no self-crossing) and inter-spine clearance
    (`min_clearance_m`, excluding exact parent–child junction touches) via a
    batched `STRtree` plus `dirty_geoms` overlay rebuilt every
    `_STRTREE_REBUILD_BATCH_SIZE` updates. On collision, the midpoint's shift
    is halved up to 4 retries or zeroed so the output remains strictly
    non-overlapping.

    ARGS:
        spines (GeoDataFrame): Multi-generation spine network (e.g., from
            `_colonize_mountain_spines`).
        rng (np.random.Generator): Seeded random generator passed from
            `draw_mountain_spines` for deterministic reproducibility.
        recursion_depth (int): Maximum number of midpoint-subdivision levels
            (`>= 0`). Higher values add finer-scale alpine cragginess. Defaults
            to `4`.
        roughness (float): Base lateral displacement scale as a fraction of
            segment length at recursion level `0` (e.g., `0.25`). Defaults to
            `0.25`.
        hurst (float): Fractal persistence exponent in `(0.0, 1.0)`; lower
            values produce rougher/more jagged ridges, higher values produce
            smoother arcs. Defaults to `0.7`.
        multifractal_spread (float): Standard deviation (`>= 0.0`) of the
            log-normal multiplicative cascade applied across sub-segments to
            create spatially varying (multifractal) roughness; `0.0` reduces to
            monofractal fBm. Defaults to `0.35`.
        min_segment_length_m (float): Minimum segment length in meters below
            which subdivision stops (match to DEM/geology grid resolution).
            Defaults to `5_000.0`.
        max_displacement_m (float): Hard upper bound in meters on any single
            midpoint displacement (order of tens of kilometers). Defaults to
            `25_000.0`.
        perturb_master_spines (bool): Whether to apply midpoint displacement to
            canonical master spines (`generation == 0`) between pinned child
            junctions. Defaults to `True`.
        junction_snap_tolerance_m (float): Distance tolerance in meters when
            noding child origins onto parent spines. Defaults to `1.0`.
        min_clearance_m (float): Minimum separation in meters enforced between
            non-adjacent spines during displacement. Defaults to `4_000.0`.

    RETURNS:
        GeoDataFrame: Noded, multifractally displaced spine network preserving
            all lineage columns, CRS, junction connectivity, and strict
            non-overlap.

    RAISES:
        ValueError: If lineage columns are missing, `recursion_depth < 0`,
            `roughness < 0`, `hurst` is outside `(0.0, 1.0)`,
            `multifractal_spread < 0`, `min_segment_length_m <= 0`,
            `max_displacement_m < 0`, `min_clearance_m < 0`, or a child origin
            exceeds `junction_snap_tolerance_m` from its parent.

    TESTS:
        - None (visual test by the user)
    """
    ## 1. Validate lineage columns and parameters (recursion_depth >= 0, roughness >= 0,
    ##    0 < hurst < 1, multifractal_spread >= 0, min_segment_length_m > 0, max_displacement_m >= 0)
    ## 2. Node every parent spine at exact direct-child origin points (within junction_snap_tolerance_m)
    ##    and mark all endpoints + child junction coordinates as pinned vertices
    ## 3. If recursion_depth == 0 or roughness == 0.0 or max_displacement_m == 0.0:
    ##      recompute length_m and return noded GeoDataFrame
    ## 4. Build initial spatial_index = STRtree(current_geoms) and empty dirty_geoms: dict[int, LineString]
    ## 5. Traverse spines in ascending (generation, spine_id) order:
    ##      - If generation == 0 and not perturb_master_spines: skip displacement
    ##      - Initialize per-segment multifractal weight = 1.0 along the spine's initial chords
    ##      - For level in range(recursion_depth):
    ##          - Iterate over current segments (A, B) with length >= 2 * min_segment_length_m:
    ##              a. Draw child multifractal multipliers m_left, m_right ~ exp(Normal(0, multifractal_spread))
    ##                 normalized to preserve mean scale (clamped to avoid extreme spikes)
    ##              b. Compute midpoint M = 0.5 * (A + B) and unit normal N perpendicular to (A -> B)
    ##              c. Compute signed offset delta = rng.normal(0, 1) * roughness * seg_len
    ##                 * (2 ** (-hurst * level)) * local_multifractal_weight,
    ##                 clamped to [-max_displacement_m, +max_displacement_m]
    ##              d. Test candidate spine with M' = M + delta * N inserted between A and B:
    ##                   - Intra-spine check: candidate.is_simple (no self-crossing)
    ##                   - Inter-spine check: query batched STRtree (skipping dirty_geoms) + linear scan
    ##                     over dirty_geoms; verify _parent_child_conflict for parent/child pairs and
    ##                     distance >= min_clearance_m for all other spines
    ##              e. If conflict: halve delta (up to 4 retries), or fall back to unshifted midpoint M
    ##          - Commit updated spine into current_geoms & dirty_geoms
    ##          - If len(dirty_geoms) >= _STRTREE_REBUILD_BATCH_SIZE:
    ##              rebuild spatial_index = STRtree(current_geoms) and clear dirty_geoms
    ## 6. Recompute length_m for all spines and return updated GeoDataFrame preserving CRS and lineage
    if not _SPINE_LINEAGE_COLUMNS <= set(spines.columns):
        raise ValueError("spines are missing required lineage columns")
    if recursion_depth < 0:
        raise ValueError("recursion_depth must be >= 0")
    if roughness < 0.0:
        raise ValueError("roughness must be >= 0")
    if not (0.0 < hurst < 1.0):
        raise ValueError("hurst must be in (0.0, 1.0)")
    if multifractal_spread < 0.0:
        raise ValueError("multifractal_spread must be >= 0")
    if min_segment_length_m <= 0.0:
        raise ValueError("min_segment_length_m must be > 0")
    if max_displacement_m < 0.0:
        raise ValueError("max_displacement_m must be >= 0")
    if min_clearance_m < 0.0:
        raise ValueError("min_clearance_m must be >= 0")
    if junction_snap_tolerance_m < 0.0:
        raise ValueError("junction_snap_tolerance_m must be >= 0")

    working = spines.copy().reset_index(drop=True)
    geom_by_id: dict[int, LineString] = {
        int(row.spine_id): _as_linestring(row.geometry)
        for row in working.itertuples(index=False)
    }
    parent_of: dict[int, int] = {
        int(row.spine_id): int(row.parent_id)
        for row in working.itertuples(index=False)
    }
    generation_of: dict[int, int] = {
        int(row.spine_id): int(row.generation)
        for row in working.itertuples(index=False)
    }
    children_of: dict[int, list[int]] = {spine_id: [] for spine_id in geom_by_id}
    for spine_id, parent_id in parent_of.items():
        if parent_id >= 0:
            if parent_id not in children_of:
                raise ValueError("parent_id does not match any spine_id")
            children_of[parent_id].append(spine_id)

    for parent_id, child_ids in children_of.items():
        parent_line = geom_by_id[parent_id]
        junction_distances: list[float] = []
        for child_id in child_ids:
            child_line = geom_by_id[child_id]
            child_start = Point(child_line.coords[0])
            if float(child_start.distance(parent_line)) > junction_snap_tolerance_m:
                raise ValueError(
                    "child origin is farther than junction_snap_tolerance_m"
                )
            snap_distance = float(parent_line.project(child_start))
            snapped = parent_line.interpolate(snap_distance)
            child_coords = _line_coords(child_line)
            child_coords[0] = (float(snapped.x), float(snapped.y))
            geom_by_id[child_id] = LineString(child_coords)
            junction_distances.append(snap_distance)
        geom_by_id[parent_id] = _insert_distances_on_line(
            parent_line,
            junction_distances,
        )

    if (
        recursion_depth == 0
        or roughness == 0.0
        or max_displacement_m == 0.0
    ):
        working["geometry"] = [
            geom_by_id[int(spine_id)]
            for spine_id in working["spine_id"].tolist()
        ]
        working["length_m"] = working.geometry.length.astype(float)
        return GeoDataFrame(working, crs=spines.crs)

    spine_ids = [
        int(spine_id)
        for spine_id in working.sort_values(
            ["generation", "spine_id"]
        )["spine_id"].tolist()
    ]
    current_ids = list(geom_by_id)
    current_geoms = [geom_by_id[spine_id] for spine_id in current_ids]
    spatial_index = STRtree(current_geoms)
    dirty_geoms: dict[int, LineString] = {}
    id_to_index = {
        spine_id: index for index, spine_id in enumerate(current_ids)
    }

    def _geom_for(spine_id: int, candidate: LineString | None = None) -> LineString:
        if candidate is not None:
            return candidate
        if spine_id in dirty_geoms:
            return dirty_geoms[spine_id]
        return geom_by_id[spine_id]

    def _candidate_ok(spine_id: int, candidate: LineString) -> bool:
        if not candidate.is_simple:
            return False
        query_distance = max(min_clearance_m, _SPINE_EPS_M)
        hit_idx = spatial_index.query(
            candidate,
            predicate="dwithin",
            distance=query_distance,
        )
        neighbor_ids = {
            current_ids[int(index)]
            for index in hit_idx
            if current_ids[int(index)] not in dirty_geoms
            and current_ids[int(index)] != spine_id
        }
        neighbor_ids.update(
            dirty_id for dirty_id in dirty_geoms if dirty_id != spine_id
        )
        for other_id in neighbor_ids:
            other_geom = _geom_for(other_id)
            parent_child = (
                parent_of.get(spine_id) == other_id
                or parent_of.get(other_id) == spine_id
            )
            if parent_child:
                if parent_of.get(spine_id) == other_id:
                    conflict = _parent_child_conflict(other_geom, candidate)
                else:
                    conflict = _parent_child_conflict(candidate, other_geom)
            elif _intersection_is_shared_junction(candidate, other_geom):
                conflict = False
            else:
                conflict = float(candidate.distance(other_geom)) < min_clearance_m
            if conflict:
                return False
        return True

    def _cascade_pair() -> tuple[float, float]:
        if multifractal_spread == 0.0:
            return (1.0, 1.0)
        raw_left = math.exp(float(rng.normal(0.0, multifractal_spread)))
        raw_right = math.exp(float(rng.normal(0.0, multifractal_spread)))
        mean = 0.5 * (raw_left + raw_right)
        left = raw_left / mean
        right = raw_right / mean
        left = min(4.0, max(0.25, left))
        right = min(4.0, max(0.25, right))
        renorm = 0.5 * (left + right)
        return (left / renorm, right / renorm)

    for spine_id in spine_ids:
        if generation_of[spine_id] == 0 and not perturb_master_spines:
            continue
        coords = _line_coords(geom_by_id[spine_id])
        if len(coords) < 2:
            continue
        weights = [1.0] * (len(coords) - 1)
        spine_changed = False
        for level in range(recursion_depth):
            new_coords = [coords[0]]
            new_weights: list[float] = []
            for seg_index, (start, end) in enumerate(
                itertools.pairwise(coords)
            ):
                seg_len = math.hypot(end[0] - start[0], end[1] - start[1])
                if seg_len < 2.0 * min_segment_length_m:
                    new_coords.append(end)
                    new_weights.append(weights[seg_index])
                    continue
                left_mult, right_mult = _cascade_pair()
                mid = (
                    0.5 * (start[0] + end[0]),
                    0.5 * (start[1] + end[1]),
                )
                perp_x, perp_y = _unit_perp(
                    end[0] - start[0],
                    end[1] - start[1],
                )
                delta = (
                    float(rng.normal(0.0, 1.0))
                    * roughness
                    * seg_len
                    * (2.0 ** (-hurst * level))
                    * weights[seg_index]
                )
                delta = min(max_displacement_m, max(-max_displacement_m, delta))
                accepted_mid = mid
                for _retry in range(_BREAK_HALVING_RETRIES + 1):
                    trial_mid = (
                        mid[0] + delta * perp_x,
                        mid[1] + delta * perp_y,
                    )
                    trial_coords = new_coords + [trial_mid, end]
                    trial_coords.extend(coords[seg_index + 2 :])
                    trial_geom = LineString(trial_coords)
                    if _candidate_ok(spine_id, trial_geom):
                        accepted_mid = trial_mid
                        break
                    delta *= 0.5
                else:
                    accepted_mid = mid
                new_coords.append(accepted_mid)
                new_coords.append(end)
                new_weights.append(weights[seg_index] * left_mult)
                new_weights.append(weights[seg_index] * right_mult)
                spine_changed = True
            coords = new_coords
            weights = new_weights
            geom_by_id[spine_id] = LineString(coords)
            current_geoms[id_to_index[spine_id]] = geom_by_id[spine_id]
            dirty_geoms[spine_id] = geom_by_id[spine_id]
            if len(dirty_geoms) >= _STRTREE_REBUILD_BATCH_SIZE:
                current_geoms = [
                    geom_by_id[current_id] for current_id in current_ids
                ]
                spatial_index = STRtree(current_geoms)
                dirty_geoms.clear()
        if spine_changed:
            dirty_geoms[spine_id] = geom_by_id[spine_id]

    working["geometry"] = [
        geom_by_id[int(spine_id)] for spine_id in working["spine_id"].tolist()
    ]
    working["length_m"] = working.geometry.length.astype(float)
    return GeoDataFrame(working, crs=spines.crs)


def _macro_warp_master_spines(
    spines: GeoDataFrame,
    seed: int,
    macro_warp_amplitude_m: float = 45_000.0,
    macro_warp_frequency: float = 2.5e-6,
    macro_warp_octaves: int = 2,
    sample_spacing_m: float = 20_000.0,
    pin_endpoints: bool = True,
    exclusion_mask_geoms: Sequence[BaseGeometry] | None = None,
) -> GeoDataFrame:
    """
    Apply smooth long/medium-wavelength 2D Perlin macro-waviness to master spines.

    Eliminates ruler-straight stretches on manually digitized canonical spines
    (`generation == 0`) *before* space colonization so both derived spurs and
    downstream uplift/nappe/province fields inherit organic geological arcs
    (`100–400 km` wavelengths). Uses pure NumPy/Numba vectorized Perlin
    evaluation over packed vertex coordinates (zero extra dependencies).

    ARGS:
        spines (GeoDataFrame): Epoch master spine GeoDataFrame (`generation == 0`).
        seed (int): Deterministic seed for the 2D Perlin displacement vector
            field `(dx, dy)` (orthogonal seed offsets for `x` and `y`).
        macro_warp_amplitude_m (float): Maximum displacement magnitude in
            meters (`0.0` returns an unmodified copy). Defaults to `45_000.0`.
        macro_warp_frequency (float): Base spatial frequency in cycles per
            meter (`~2.5e-6` = `400 km` wavelength). Defaults to `2.5e-6`.
        macro_warp_octaves (int): Number of smooth fBm Perlin octaves (`>= 1`).
            Defaults to `2`.
        sample_spacing_m (float): Vertex densification spacing in meters before
            warping so long straight segments curve smoothly. Defaults to
            `20_000.0`.
        pin_endpoints (bool): If `True`, multiply displacement by a smooth sine
            taper `sin(pi * t)` along arc fraction `t in [0, 1]` so spine
            endpoints remain anchored. Defaults to `True`.
        exclusion_mask_geoms (Sequence[BaseGeometry] | None): Optional prepared
            exclusion geometries (e.g., ocean polygons); vertices pushed into a
            forbidden zone halve their displacement up to 6 times (`0.5**k`,
            fallback `0.0`). Defaults to `None`.

    RETURNS:
        GeoDataFrame: Copy of `spines` with smoothly curved `LineString`
            geometries and updated `length_m`.
    """
    ## 1. Validate macro_warp_amplitude_m >= 0, macro_warp_frequency > 0,
    ##    macro_warp_octaves >= 1, sample_spacing_m > 0; return copy if amplitude == 0
    ## 2. Densify each master LineString at ~sample_spacing_m (preserving endpoints)
    ##    and pack all vertices across all master spines into contiguous 1D float32 arrays
    ##    (vx, vy, arc_frac_t, spine_slice_offsets) for one vectorized noise call
    ## 3. Evaluate zero-centered 2D fBm Perlin displacement fields dx, dy via perlin_noise_2d
    ##    (reshaped to (1, N_verts)): remap each octave n in [0, 1] via (2.0 * n - 1.0),
    ##    sum across macro_warp_octaves with lacunarity=2.0, persistence=0.5, and divide by
    ##    the sum of octave weights so dx, dy lie in [-1.0, 1.0] (zero mean, no NE drift)
    ## 4. If pin_endpoints: scale (dx, dy) by sin(pi * arc_frac_t) so ends stay pinned
    ## 5. Apply (vx_new, vy_new) = (vx + macro_warp_amplitude_m * dx, vy + macro_warp_amplitude_m * dy)
    ## 6. If exclusion_mask_geoms is not None:
    ##      - Build unary_union / prepared geometry once
    ##      - For any vertex landing inside exclusion mask, halve its displacement up to
    ##        6 times (scale = 0.5**k; fallback 0.0) so warped axes never cross into ocean
    ## 7. Rebuild LineStrings; if a rebuilt LineString fails `.is_simple`, halve that
    ##    spine's entire displacement vector up to 5 times (re-applying exclusion check),
    ##    falling back to the original unwarped spine if still non-simple; update length_m
    ##    and return GeoDataFrame
    if macro_warp_amplitude_m < 0.0:
        raise ValueError("macro_warp_amplitude_m must be >= 0")
    if macro_warp_frequency <= 0.0:
        raise ValueError("macro_warp_frequency must be > 0")
    if macro_warp_octaves < 1:
        raise ValueError("macro_warp_octaves must be >= 1")
    if sample_spacing_m <= 0.0:
        raise ValueError("sample_spacing_m must be > 0")
    warped = spines.copy()
    if macro_warp_amplitude_m == 0.0 or warped.empty:
        return warped

    densified: list[LineString] = []
    vertex_x: list[float] = []
    vertex_y: list[float] = []
    arc_frac: list[float] = []
    slice_offsets = [0]
    for geom in warped.geometry:
        line = _as_linestring(geom)
        length_m = float(line.length)
        n_steps = max(1, math.ceil(length_m / sample_spacing_m))
        distances = np.linspace(0.0, length_m, n_steps + 1, dtype=np.float64)
        coords: list[tuple[float, float]] = []
        for distance_m in distances:
            point = line.interpolate(float(distance_m))
            coords.append((float(point.x), float(point.y)))
            vertex_x.append(float(point.x))
            vertex_y.append(float(point.y))
            arc_frac.append(
                0.0 if length_m <= 0.0 else float(distance_m) / length_m
            )
        densified.append(LineString(coords))
        slice_offsets.append(len(vertex_x))

    n_verts = len(vertex_x)
    grid_x = np.asarray(vertex_x, dtype=np.float32).reshape(1, n_verts)
    grid_y = np.asarray(vertex_y, dtype=np.float32).reshape(1, n_verts)
    dx = np.zeros(n_verts, dtype=np.float32)
    dy = np.zeros(n_verts, dtype=np.float32)
    amplitude = np.float32(1.0)
    amplitude_sum = np.float32(0.0)
    freq = np.float32(macro_warp_frequency)
    for _octave in range(macro_warp_octaves):
        noise_x = perlin_noise_2d(grid_x * freq, grid_y * freq, seed)
        noise_y = perlin_noise_2d(grid_x * freq, grid_y * freq, seed + 1)
        dx = (
            dx + amplitude * (np.float32(2.0) * noise_x.reshape(-1) - 1.0)
        ).astype(np.float32)
        dy = (
            dy + amplitude * (np.float32(2.0) * noise_y.reshape(-1) - 1.0)
        ).astype(np.float32)
        amplitude_sum = amplitude_sum + amplitude
        freq = freq * np.float32(2.0)
        amplitude = amplitude * np.float32(0.5)
    dx = (dx / amplitude_sum).astype(np.float32)
    dy = (dy / amplitude_sum).astype(np.float32)
    if pin_endpoints:
        taper = np.sin(np.pi * np.asarray(arc_frac, dtype=np.float32))
        dx = (dx * taper).astype(np.float32)
        dy = (dy * taper).astype(np.float32)

    exclusion_union: BaseGeometry | None = None
    if exclusion_mask_geoms:
        exclusion_union = unary_union(
            [
                geom
                for geom in exclusion_mask_geoms
                if geom is not None and not geom.is_empty
            ]
        )
        if exclusion_union.is_empty:
            exclusion_union = None

    def _apply_exclusion(
        base_x: float,
        base_y: float,
        disp_x: float,
        disp_y: float,
    ) -> tuple[float, float]:
        if exclusion_union is None:
            return base_x + disp_x, base_y + disp_y
        scale = 1.0
        for _retry in range(6):
            cand_x = base_x + disp_x * scale
            cand_y = base_y + disp_y * scale
            if not exclusion_union.covers(Point(cand_x, cand_y)):
                return cand_x, cand_y
            scale *= 0.5
        return base_x, base_y

    new_geoms: list[LineString] = []
    new_lengths: list[float] = []
    for spine_i, original in enumerate(densified):
        start = slice_offsets[spine_i]
        stop = slice_offsets[spine_i + 1]
        accepted: LineString | None = None
        for attempt in range(6):
            scale = 1.0 if attempt == 0 else 0.5**attempt
            if attempt > 5:
                break
            coords = []
            for vertex_i in range(start, stop):
                base_x = vertex_x[vertex_i]
                base_y = vertex_y[vertex_i]
                disp_x = (
                    float(macro_warp_amplitude_m) * float(dx[vertex_i]) * scale
                )
                disp_y = (
                    float(macro_warp_amplitude_m) * float(dy[vertex_i]) * scale
                )
                coords.append(
                    _apply_exclusion(base_x, base_y, disp_x, disp_y)
                )
            candidate = LineString(coords)
            if candidate.is_simple and not candidate.is_empty:
                accepted = candidate
                break
        if accepted is None:
            accepted = _as_linestring(warped.geometry.iloc[spine_i])
        new_geoms.append(accepted)
        new_lengths.append(float(accepted.length))

    warped = warped.copy()
    warped["geometry"] = new_geoms
    warped["length_m"] = new_lengths
    return GeoDataFrame(warped, crs=spines.crs)


def draw_mountain_spines(
    spine_input_gpkg_path: str | Path,
    spine_output_gpkg_path: str | Path,
    input_layer: str,
    output_layer: str,
    spine_epoch: int,
    seed: int,
    corridor_half_width_m: float = 250_000.0,
    attractor_spacing_m: float = 35_000.0,
    attractor_falloff_power: float = 1.5,
    attractor_perlin_frequency: float = 3.0e-6,
    attractor_perlin_floor: float = 0.25,
    influence_radius_m: float = 180_000.0,
    kill_radius_m: float = 30_000.0,
    step_length_m: float = 20_000.0,
    seed_node_spacing_m: float = 40_000.0,
    max_steps: int = 200,
    max_generations: int = 3,
    min_spur_length_m: float = 15_000.0,
    min_clearance_m: float = 4_000.0,
    direction_jitter_deg: float = 8.0,
    exclusion_mask_paths: Sequence[str | Path] | None = None,
    exclusion_mask_layers: Sequence[str | None] | None = None,
    recursion_depth: int = 4,
    roughness: float = 0.25,
    hurst: float = 0.7,
    multifractal_spread: float = 0.35,
    min_segment_length_m: float = 5_000.0,
    max_displacement_m: float = 25_000.0,
    perturb_master_spines: bool = True,
    junction_snap_tolerance_m: float = 1.0,
    macro_warp_amplitude_m: float = 0.0,
    macro_warp_frequency: float = 2.5e-6,
    macro_warp_octaves: int = 2,
    macro_warp_pin_endpoints: bool = True,
    n_workers: int = 1,
    verbose: bool = True,
) -> None:
    """
    Generate a multifractal branching mountain spine network from manual axes.

    Orchestrates the Space Colonization + Recursive Multifractal Midpoint
    Displacement workflow for a single tectonic epoch:
        1. Load and validate the manual spine axes for `spine_epoch` from
           `input_layer` in `spine_input_gpkg_path` (`_load_epoch_spines`).
        2. Optionally load and reproject vector exclusion masks (e.g., ocean
           polygons) into the spine CRS so attractors inside forbidden zones
           are discarded.
        3. If `macro_warp_amplitude_m > 0.0`, apply smooth long/medium-
           wavelength 2D Perlin macro-waviness to canonical master spines
           (`_macro_warp_master_spines`) before colonization so ruler-straight
           sutures curve organically while respecting `exclusion_mask_paths`.
        4. Grow a non-overlapping branching ridge hierarchy outward from the
           canonical master spines via Space Colonization
           (`_colonize_mountain_spines`, passing `n_workers` for parallel
           spatial-hash attractor queries), using radial distance falloff and
           low-frequency Perlin density modulation on the attractor field and
           mapping inverted Horton–Strahler order onto `generation` in
           `1..max_generations`.
        5. Node all spines at child junctions (pinning endpoints and junctions)
           and apply collision-checked recursive multifractal midpoint
           displacement (`_displace_spines_midpoint`), giving every generation
           organic multi-scale alpine curvature while preserving strict
           non-overlap and bounded displacement (`max_displacement_m`).
        6. Save the complete multi-generation `LineString` network (with
           lineage attributes `spine_id`, `parent_id`, `generation`,
           `length_m`, `spine_name`, `uplift_epoch`, `uplift_strength`) to
           `output_layer` in `spine_output_gpkg_path`. If that layer already
           exists, it is replaced.

    ARGS:
        spine_input_gpkg_path (str | Path): Path to the input GeoPackage
            containing manually drawn mountain range axes.
        spine_output_gpkg_path (str | Path): Path to the output GeoPackage
            where the generated mountain spines will be saved.
        input_layer (str): Layer name to read from `spine_input_gpkg_path`
            (caller-defined in the runner notebook).
        output_layer (str): Layer name to write into `spine_output_gpkg_path`
            (caller-defined in the runner notebook).
        spine_epoch (int): Tectonic epoch used to filter the input spines
            (`uplift_epoch == spine_epoch`).
        seed (int): Random seed for deterministic colonization and fractal
            displacement.
        corridor_half_width_m (float): Maximum distance in meters from master
            spines defining the attractor scattering belt. Defaults to
            `250_000.0`.
        attractor_spacing_m (float): Nominal spacing in meters between jittered
            attractor points (smaller = denser branching). Defaults to
            `35_000.0`.
        attractor_falloff_power (float): Exponent (`>= 0.0`) for radial
            distance thinning `(1 - d / corridor_half_width_m) ** power`;
            `0.0` disables radial decay. Defaults to `1.5`.
        attractor_perlin_frequency (float): Spatial frequency in cycles per
            meter (`> 0.0`) for low-frequency Perlin attractor clustering into
            salients and massifs. Defaults to `3.0e-6`.
        attractor_perlin_floor (float): Minimum multiplier in `[0.0, 1.0]` for
            Perlin troughs; `1.0` disables Perlin modulation. Defaults to
            `0.25`.
        influence_radius_m (float): Maximum distance in meters at which an
            attractor pulls a ridge node (`> kill_radius_m`). Defaults to
            `180_000.0`.
        kill_radius_m (float): Distance in meters within which a ridge node
            consumes nearby attractors (`>= step_length_m`). Defaults to
            `30_000.0`.
        step_length_m (float): Growth increment in meters per colonization
            tick. Defaults to `20_000.0`.
        seed_node_spacing_m (float): Arc-length spacing in meters for initial
            seed nodes along each canonical master spine. Defaults to
            `40_000.0`.
        max_steps (int): Hard cap on colonization ticks. Defaults to `200`.
        max_generations (int): Maximum derived generation depth (`>= 1`) mapped
            from inverted Strahler branch order. Defaults to `3`.
        min_spur_length_m (float): Minimum branch length in meters retained
            after colonization pruning. Defaults to `15_000.0`.
        min_clearance_m (float): Minimum separation in meters enforced between
            non-parent spines during both colonization and midpoint
            displacement. Defaults to `4_000.0`.
        direction_jitter_deg (float): Small angular noise in degrees added per
            colonization growth step. Defaults to `8.0`.
        exclusion_mask_paths (Sequence[str | Path] | None): Optional sequence
            of vector mask file paths (e.g., ocean polygons) where attractors
            are excluded so ridges stop short of coastlines. Defaults to `None`.
        exclusion_mask_layers (Sequence[str | None] | None): Optional layer
            names matching `exclusion_mask_paths` (for multi-layer
            GeoPackages). Defaults to `None`.
        recursion_depth (int): Number of recursive midpoint-subdivision levels
            (`>= 0`). Defaults to `4`.
        roughness (float): Base lateral displacement scale as a fraction of
            segment length at recursion level `0`. Defaults to `0.25`.
        hurst (float): Fractal persistence exponent in `(0.0, 1.0)`; lower =
            more jagged, higher = smoother arcs. Defaults to `0.7`.
        multifractal_spread (float): Log-normal cascade spread (`>= 0.0`) for
            spatially varying roughness (`0.0` = monofractal). Defaults to
            `0.35`.
        min_segment_length_m (float): Minimum segment length in meters below
            which midpoint subdivision stops. Defaults to `5_000.0`.
        max_displacement_m (float): Hard upper bound in meters on any single
            midpoint displacement (order of tens of kilometers). Defaults to
            `25_000.0`.
        perturb_master_spines (bool): Whether to apply midpoint displacement to
            canonical master spines (`generation == 0`) between pinned
            junctions. Defaults to `True`.
        junction_snap_tolerance_m (float): Distance tolerance in meters when
            noding child origins onto parent spines. Defaults to `1.0`.
        macro_warp_amplitude_m (float): [Planned] Maximum smooth 2D Perlin
            macro-displacement in meters applied to canonical master spines
            before colonization (`_macro_warp_master_spines`; `0.0` disables).
            Defaults to `0.0`.
        macro_warp_frequency (float): [Planned] Spatial frequency in cycles per
            meter for long/medium-wavelength (`100–400 km`) spine waviness.
            Defaults to `2.5e-6`.
        macro_warp_octaves (int): [Planned] Number of Perlin octaves for smooth
            master-spine macro-warping. Defaults to `2`.
        macro_warp_pin_endpoints (bool): [Planned] Whether to anchor canonical
            master spine endpoints with a smooth sine taper during macro-warp.
            Defaults to `True`.
        n_workers (int): Number of Numba CPU threads (`>= 1`) for spatial-hash
            attractor queries during space colonization. Defaults to `1`.
        verbose (bool): If `True`, print stage timing and spine summary metrics
            with `flush=True`. Defaults to `True`.

    RETURNS:
        None: Writes the generated multi-generation `LineString` GeoDataFrame
            to `output_layer` in `spine_output_gpkg_path`.

    RAISES:
        FileNotFoundError: If `spine_input_gpkg_path` or any path in
            `exclusion_mask_paths` does not exist.
        ValueError: If `input_layer` or `output_layer` is empty, `input_layer`
            is missing, required columns are missing, `spine_epoch` yields no
            spines, `exclusion_mask_layers` length mismatches
            `exclusion_mask_paths`, or any colonization/displacement parameter
            fails validation.

    TESTS:
        - None (visual test by the user)
    """
    if input_layer == "" or output_layer == "":
        raise ValueError("input_layer and output_layer must be non-empty")
    if exclusion_mask_paths is None:
        if exclusion_mask_layers is not None:
            raise ValueError(
                "exclusion_mask_layers requires exclusion_mask_paths"
            )
    elif (
        exclusion_mask_layers is not None
        and len(exclusion_mask_layers) != len(exclusion_mask_paths)
    ):
        raise ValueError(
            "exclusion_mask_layers length must match exclusion_mask_paths"
        )

    rng = np.random.default_rng(seed)
    spines = _load_epoch_spines(
        spine_input_gpkg_path,
        input_layer,
        spine_epoch,
    )

    exclusion_mask_geoms: list[BaseGeometry] | None = None
    if exclusion_mask_paths is not None:
        exclusion_mask_geoms = []
        for index, mask_path in enumerate(exclusion_mask_paths):
            path = Path(mask_path)
            if not path.exists():
                raise FileNotFoundError(
                    f"Exclusion mask file does not exist: {path}"
                )
            layer = (
                None
                if exclusion_mask_layers is None
                else exclusion_mask_layers[index]
            )
            mask_gdf = (
                gpd.read_file(path)
                if layer is None
                else gpd.read_file(path, layer=layer)
            )
            if "Type" in mask_gdf.columns:
                mask_gdf = mask_gdf[mask_gdf["Type"] == "ocean"]
            if spines.crs is not None and mask_gdf.crs != spines.crs:
                mask_gdf = mask_gdf.to_crs(spines.crs)
            exclusion_mask_geoms.extend(
                geom
                for geom in mask_gdf.geometry
                if geom is not None and not geom.is_empty
            )

    # --- Previous ray-branching + step-break mechanism (commented out) ---
    # for iteration in range(process_iterations):
    #     spines = _fractal_draw_spines(...)
    # spines = _break_spines(...)

    t_spines_start = time.perf_counter()
    # --- Space Colonization + Recursive Multifractal Midpoint Displacement ---
    t_warp = 0.0
    if macro_warp_amplitude_m > 0.0:
        t0 = time.perf_counter()
        spines = _macro_warp_master_spines(
            spines,
            seed,
            macro_warp_amplitude_m=macro_warp_amplitude_m,
            macro_warp_frequency=macro_warp_frequency,
            macro_warp_octaves=macro_warp_octaves,
            pin_endpoints=macro_warp_pin_endpoints,
            exclusion_mask_geoms=exclusion_mask_geoms,
        )
        t_warp = time.perf_counter() - t0
    t0 = time.perf_counter()
    spines = _colonize_mountain_spines(
        spines=spines,
        rng=rng,
        corridor_half_width_m=corridor_half_width_m,
        attractor_spacing_m=attractor_spacing_m,
        attractor_falloff_power=attractor_falloff_power,
        attractor_perlin_frequency=attractor_perlin_frequency,
        attractor_perlin_floor=attractor_perlin_floor,
        influence_radius_m=influence_radius_m,
        kill_radius_m=kill_radius_m,
        step_length_m=step_length_m,
        seed_node_spacing_m=seed_node_spacing_m,
        max_steps=max_steps,
        max_generations=max_generations,
        min_spur_length_m=min_spur_length_m,
        min_clearance_m=min_clearance_m,
        direction_jitter_deg=direction_jitter_deg,
        exclusion_mask_geoms=exclusion_mask_geoms,
        n_workers=n_workers,
    )
    t_colonize = time.perf_counter() - t0
    t0 = time.perf_counter()
    spines = _displace_spines_midpoint(
        spines=spines,
        rng=rng,
        recursion_depth=recursion_depth,
        roughness=roughness,
        hurst=hurst,
        multifractal_spread=multifractal_spread,
        min_segment_length_m=min_segment_length_m,
        max_displacement_m=max_displacement_m,
        perturb_master_spines=perturb_master_spines,
        junction_snap_tolerance_m=junction_snap_tolerance_m,
        min_clearance_m=min_clearance_m,
    )
    t_midpoint = time.perf_counter() - t0

    output_path = Path(spine_output_gpkg_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    spines.to_file(output_path, layer=output_layer, driver="GPKG")
    gen_counts = {
        int(gen): int(cnt)
        for gen, cnt in spines["generation"].value_counts().sort_index().items()
    }
    _log_sim(
        "spines",
        f"epoch={spine_epoch} total={time.perf_counter() - t_spines_start:.2f}s "
        f"(macro_warp={t_warp:.2f}s colonize={t_colonize:.2f}s "
        f"midpoint={t_midpoint:.2f}s) | n_spines={len(spines)} gens={gen_counts}",
        verbose=verbose,
    )




######################################################################################################
##### ELEVATE GEOLOGY
######################################################################################################

_UPLIFT_HALO_FACTOR = 2.0
_PEAK_JITTER_FRAC = 0.25


def _configure_numba(n_workers: int) -> None:
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    numba.set_num_threads(n_workers)


def _validate_n_workers_tile_size(
    n_workers: int,
    tile_size: int | None,
) -> None:
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    if tile_size is not None and tile_size < 1:
        raise ValueError("tile_size must be >= 1 when provided")


def _validate_geology_grid(
    grid_shape: tuple[int, int],
    geology_xy_resolution: int,
    geology_bbox: tuple[float, float, float, float],
) -> tuple[int, int]:
    if len(grid_shape) != 2:
        raise ValueError("grid_shape must be (height, width)")
    height, width = int(grid_shape[0]), int(grid_shape[1])
    if height < 1 or width < 1:
        raise ValueError("grid_shape must be positive")
    if geology_xy_resolution <= 0:
        raise ValueError("geology_xy_resolution must be positive")
    minx, miny, maxx, maxy = geology_bbox
    if maxx <= minx or maxy <= miny:
        raise ValueError("geology_bbox must have positive width and height")
    expected_width = math.ceil((maxx - minx) / geology_xy_resolution)
    expected_height = math.ceil((maxy - miny) / geology_xy_resolution)
    if height != expected_height or width != expected_width:
        raise ValueError("grid_shape does not match geology_bbox and resolution")
    return height, width


def _iter_xy_tiles(
    height: int,
    width: int,
    tile_size: int | None,
) -> list[tuple[int, int, int, int]]:
    if tile_size is None:
        return [(0, height, 0, width)]
    tiles: list[tuple[int, int, int, int]] = []
    for row0 in range(0, height, tile_size):
        row1 = min(row0 + tile_size, height)
        for col0 in range(0, width, tile_size):
            col1 = min(col0 + tile_size, width)
            tiles.append((row0, row1, col0, col1))
    return tiles


def _tile_bounds_m(
    geology_bbox: tuple[float, float, float, float],
    geology_xy_resolution: int,
    row0: int,
    row1: int,
    col0: int,
    col1: int,
) -> tuple[float, float, float, float]:
    minx, _miny, _maxx, maxy = geology_bbox
    tile_minx = minx + col0 * geology_xy_resolution
    tile_maxx = minx + col1 * geology_xy_resolution
    tile_maxy = maxy - row0 * geology_xy_resolution
    tile_miny = maxy - row1 * geology_xy_resolution
    return tile_minx, tile_miny, tile_maxx, tile_maxy


def _load_uplift_spines(
    spine_gpkg_path: str | Path,
    spine_layer_name: str,
    spine_epoch: int,
    target_crs: CRS,
) -> GeoDataFrame:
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
    if spines.crs is None or not spines.crs.is_projected:
        raise ValueError("spine CRS must be present and projected")
    if not _SPINE_LINEAGE_COLUMNS <= set(spines.columns):
        raise ValueError("spine layer is missing lineage columns")

    filtered = spines[spines["uplift_epoch"] == spine_epoch].copy()
    if filtered.empty:
        raise ValueError(f"no spines match spine_epoch={spine_epoch}")

    exploded = filtered.explode(index_parts=False).reset_index(drop=True)
    for geom in exploded.geometry:
        if geom is None or geom.is_empty or geom.geom_type != "LineString":
            raise ValueError("spine geometries must be valid LineStrings")
        if not geom.is_valid:
            raise ValueError("spine geometries must be valid LineStrings")

    if exploded.crs != target_crs:
        exploded = exploded.to_crs(target_crs)
    exploded["length_m"] = exploded.geometry.length.astype(float)
    return exploded


def _require_uplift_spine_schema(spines: GeoDataFrame) -> None:
    if spines.crs is None or not spines.crs.is_projected:
        raise ValueError("spine CRS must be present and projected")
    if not _SPINE_LINEAGE_COLUMNS <= set(spines.columns):
        raise ValueError("lineage columns are missing")
    if spines.empty:
        raise ValueError("spines must be non-empty")
    for geom in spines.geometry:
        if geom is None or geom.is_empty or geom.geom_type != "LineString":
            raise ValueError("spine geometries must be valid LineStrings")


def _normalized_chain_key(spine_name: object, spine_id: int) -> str:
    name = "" if spine_name is None else str(spine_name).strip()
    if name == "" or name.lower() == "none":
        return f"id:{spine_id}"
    return name


def _assign_spine_vergence(
    spines: GeoDataFrame,
    rng: np.random.Generator,
    vergence_column: str | None,
) -> dict[int, int]:
    if vergence_column is not None and vergence_column not in spines.columns:
        raise ValueError(f"vergence_column not found: {vergence_column}")

    parent_of = {
        int(spine_id): int(parent_id)
        for spine_id, parent_id in zip(
            spines["spine_id"].tolist(),
            spines["parent_id"].tolist(),
            strict=True,
        )
    }
    generation_of = {
        int(spine_id): int(generation)
        for spine_id, generation in zip(
            spines["spine_id"].tolist(),
            spines["generation"].tolist(),
            strict=True,
        )
    }
    vergence_of: dict[int, int] = {}
    master_rows = spines[spines["generation"] == 0].sort_values("spine_id")
    if vergence_column is None:
        chain_sign: dict[str, int] = {}
        for row in master_rows.itertuples(index=False):
            spine_id = int(row.spine_id)
            chain_key = _normalized_chain_key(row.spine_name, spine_id)
            if chain_key not in chain_sign:
                chain_sign[chain_key] = (
                    1 if float(rng.random()) < 0.5 else -1
                )
            vergence_of[spine_id] = chain_sign[chain_key]
    else:
        for row in master_rows.itertuples(index=False):
            sign = int(getattr(row, vergence_column))
            if sign not in (-1, 1):
                raise ValueError("vergence_column values must be +1 or -1")
            vergence_of[int(row.spine_id)] = sign

    def _root_master(spine_id: int) -> int:
        seen: set[int] = set()
        current = spine_id
        while generation_of.get(current, 0) != 0:
            if current in seen:
                raise ValueError("spine parent_id cycle detected")
            seen.add(current)
            parent_id = parent_of.get(current, -1)
            if parent_id < 0 or parent_id not in generation_of:
                return current
            current = parent_id
        return current

    for spine_id in sorted(generation_of):
        root_id = _root_master(spine_id)
        if root_id not in vergence_of:
            if vergence_column is None:
                vergence_of[root_id] = 1 if float(rng.random()) < 0.5 else -1
            else:
                raise ValueError("derived spine is missing a master vergence")
        vergence_of[spine_id] = vergence_of[root_id]
    return vergence_of


def _spine_unit_tangent(
    line: LineString,
    distance_m: float,
    window_m: float = _SPINE_TANGENT_WINDOW_M,
) -> tuple[float, float]:
    length_m = float(line.length)
    half_win = min(window_m, max(length_m * 0.5, 1.0e-6))
    d0 = max(0.0, min(distance_m, length_m) - half_win)
    d1 = min(length_m, d0 + 2.0 * half_win)
    if d1 <= d0:
        d1 = min(length_m, d0 + half_win)
        d0 = max(0.0, d1 - half_win)
    start = line.interpolate(d0)
    end = line.interpolate(d1)
    dx = float(end.x - start.x)
    dy = float(end.y - start.y)
    norm = math.hypot(dx, dy)
    if norm <= 0.0:
        return 1.0, 0.0
    return dx / norm, dy / norm


def _foreland_normal(
    tangent_x: float,
    tangent_y: float,
    vergence_sign: int,
) -> tuple[float, float]:
    if vergence_sign >= 0:
        return -tangent_y, tangent_x
    return tangent_y, -tangent_x


def _place_spine_peaks(
    length_m: float,
    peak_spacing_m: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    n_peaks = max(1, round(length_m / peak_spacing_m))
    slot_width = length_m / float(n_peaks) if n_peaks > 0 else length_m
    distances = np.empty(n_peaks, dtype=np.float64)
    for peak_index in range(n_peaks):
        center = (peak_index + 0.5) * slot_width
        jitter = float(rng.uniform(-_PEAK_JITTER_FRAC, _PEAK_JITTER_FRAC))
        distances[peak_index] = min(
            length_m,
            max(0.0, center + jitter * slot_width),
        )
    distances.sort()
    return distances


def _map_peak_height(
    rng: np.random.Generator,
    peak_height_range_m: tuple[float, float],
    peak_height_decay_scale: float,
    uplift_strength: float,
    generation: int,
    generation_height_decay: float,
) -> float:
    unit_height = _truncated_exponential(
        rng,
        scale=peak_height_decay_scale,
        upper=1.0,
    )
    min_m, max_m = peak_height_range_m
    base_height = min_m + unit_height * (max_m - min_m)
    return (
        base_height
        * uplift_strength
        * (generation_height_decay ** generation)
    )


def _saddle_crest_height(
    distance_m: float,
    peak_distances: NDArray[np.float64],
    peak_heights: NDArray[np.float64],
    saddle_decay_rate: float,
) -> float:
    if peak_distances.size == 0:
        return 0.0
    right_index = int(np.searchsorted(peak_distances, distance_m, side="left"))
    if right_index <= 0:
        delta = abs(distance_m - float(peak_distances[0]))
        return float(peak_heights[0]) * math.exp(-saddle_decay_rate * delta)
    if right_index >= peak_distances.size:
        last = peak_distances.size - 1
        delta = abs(distance_m - float(peak_distances[last]))
        return float(peak_heights[last]) * math.exp(-saddle_decay_rate * delta)
    left_index = right_index - 1
    left_height = float(peak_heights[left_index]) * math.exp(
        -saddle_decay_rate * abs(distance_m - float(peak_distances[left_index]))
    )
    right_height = float(peak_heights[right_index]) * math.exp(
        -saddle_decay_rate * abs(distance_m - float(peak_distances[right_index]))
    )
    return max(left_height, right_height)


def _dense_spine_distances(
    length_m: float,
    sample_spacing_m: float,
) -> NDArray[np.float64]:
    if length_m <= 0.0:
        return np.array([0.0], dtype=np.float64)
    n_steps = max(1, math.ceil(length_m / sample_spacing_m))
    distances = np.linspace(0.0, length_m, n_steps + 1, dtype=np.float64)
    return distances


def _pack_uplift_profile_samples(
    spines: GeoDataFrame,
    geology_xy_resolution: int,
    rng: np.random.Generator,
    peak_spacing_m: float,
    peak_height_range_m: tuple[float, float],
    peak_height_decay_scale: float,
    generation_height_decay: float,
    saddle_decay_rate: float,
    vergence_of: dict[int, int],
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.int32],
    NDArray[np.float32],
    int,
]:
    ordered = spines.sort_values("spine_id").reset_index(drop=True)
    spine_ids = [int(value) for value in ordered["spine_id"].tolist()]
    id_to_index = {spine_id: index for index, spine_id in enumerate(spine_ids)}
    xs: list[float] = []
    ys: list[float] = []
    crests: list[float] = []
    nxs: list[float] = []
    nys: list[float] = []
    spine_index: list[int] = []
    arcs: list[float] = []

    for row in ordered.itertuples(index=False):
        line = _as_linestring(row.geometry)
        length_m = float(line.length)
        spine_id = int(row.spine_id)
        generation = int(row.generation)
        uplift_strength = float(row.uplift_strength)
        peak_distances = _place_spine_peaks(length_m, peak_spacing_m, rng)
        peak_heights = np.array(
            [
                _map_peak_height(
                    rng,
                    peak_height_range_m,
                    peak_height_decay_scale,
                    uplift_strength,
                    generation,
                    generation_height_decay,
                )
                for _peak in peak_distances
            ],
            dtype=np.float64,
        )
        sample_distances = _dense_spine_distances(
            length_m,
            float(geology_xy_resolution),
        )
        vergence_sign = vergence_of[spine_id]
        packed_index = id_to_index[spine_id]
        for distance_m in sample_distances:
            point = line.interpolate(float(distance_m))
            tangent_x, tangent_y = _spine_unit_tangent(line, float(distance_m))
            normal_x, normal_y = _foreland_normal(
                tangent_x,
                tangent_y,
                vergence_sign,
            )
            xs.append(float(point.x))
            ys.append(float(point.y))
            crests.append(
                _saddle_crest_height(
                    float(distance_m),
                    peak_distances,
                    peak_heights,
                    saddle_decay_rate,
                )
            )
            nxs.append(normal_x)
            nys.append(normal_y)
            spine_index.append(packed_index)
            arcs.append(float(distance_m))

    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.float32),
        np.asarray(crests, dtype=np.float32),
        np.asarray(nxs, dtype=np.float32),
        np.asarray(nys, dtype=np.float32),
        np.asarray(spine_index, dtype=np.int32),
        np.asarray(arcs, dtype=np.float32),
        len(spine_ids),
    )


def _infer_master_vergence_from_field(
    spines: GeoDataFrame,
    vergence_x: NDArray[np.float32],
    vergence_y: NDArray[np.float32],
    geology_xy_resolution: int,
    geology_bbox: tuple[float, float, float, float],
) -> dict[int, int]:
    height, width = vergence_x.shape
    minx, _miny, _maxx, maxy = geology_bbox
    inferred: dict[int, int] = {}
    masters = spines[spines["generation"] == 0]
    for row in masters.itertuples(index=False):
        line = _as_linestring(row.geometry)
        mid = line.interpolate(0.5, normalized=True)
        tangent_x, tangent_y = _spine_unit_tangent(line, 0.5 * float(line.length))
        left_x, left_y = _foreland_normal(tangent_x, tangent_y, 1)
        probe = max(float(geology_xy_resolution), 1.0)
        probe_x = float(mid.x) + left_x * probe
        probe_y = float(mid.y) + left_y * probe
        col = int((probe_x - minx) / geology_xy_resolution)
        row_i = int((maxy - probe_y) / geology_xy_resolution)
        col = min(max(col, 0), width - 1)
        row_i = min(max(row_i, 0), height - 1)
        vx = float(vergence_x[row_i, col])
        vy = float(vergence_y[row_i, col])
        if vx == 0.0 and vy == 0.0:
            col = int((float(mid.x) - minx) / geology_xy_resolution)
            row_i = int((maxy - float(mid.y)) / geology_xy_resolution)
            col = min(max(col, 0), width - 1)
            row_i = min(max(row_i, 0), height - 1)
            vx = float(vergence_x[row_i, col])
            vy = float(vergence_y[row_i, col])
        left_dot = vx * left_x + vy * left_y
        inferred[int(row.spine_id)] = 1 if left_dot >= 0.0 else -1
    derived = spines[spines["generation"] != 0]
    parent_of = {
        int(spine_id): int(parent_id)
        for spine_id, parent_id in zip(
            spines["spine_id"].tolist(),
            spines["parent_id"].tolist(),
            strict=True,
        )
    }
    generation_of = {
        int(spine_id): int(generation)
        for spine_id, generation in zip(
            spines["spine_id"].tolist(),
            spines["generation"].tolist(),
            strict=True,
        )
    }
    for spine_id in (int(value) for value in derived["spine_id"].tolist()):
        current = spine_id
        seen: set[int] = set()
        while generation_of.get(current, 0) != 0:
            if current in seen:
                break
            seen.add(current)
            parent_id = parent_of.get(current, -1)
            if parent_id < 0:
                break
            current = parent_id
        inferred[spine_id] = inferred.get(current, 1)
    return inferred


def _pack_master_nappe_samples(
    spines: GeoDataFrame,
    geology_xy_resolution: int,
    rng: np.random.Generator,
    vergence_of: dict[int, int],
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
]:
    masters = spines[spines["generation"] == 0].sort_values("spine_id")
    xs: list[float] = []
    ys: list[float] = []
    nxs: list[float] = []
    nys: list[float] = []
    strengths: list[float] = []
    phases: list[float] = []
    arcs: list[float] = []
    for row in masters.itertuples(index=False):
        line = _as_linestring(row.geometry)
        phase_offset = float(rng.uniform(0.0, 2.0 * math.pi))
        uplift_strength = float(row.uplift_strength)
        vergence_sign = vergence_of[int(row.spine_id)]
        for distance_m in _dense_spine_distances(
            float(line.length),
            float(geology_xy_resolution),
        ):
            point = line.interpolate(float(distance_m))
            tangent_x, tangent_y = _spine_unit_tangent(line, float(distance_m))
            normal_x, normal_y = _foreland_normal(
                tangent_x,
                tangent_y,
                vergence_sign,
            )
            xs.append(float(point.x))
            ys.append(float(point.y))
            nxs.append(normal_x)
            nys.append(normal_y)
            strengths.append(uplift_strength)
            phases.append(phase_offset)
            arcs.append(float(distance_m))
    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.float32),
        np.asarray(nxs, dtype=np.float32),
        np.asarray(nys, dtype=np.float32),
        np.asarray(strengths, dtype=np.float32),
        np.asarray(phases, dtype=np.float32),
        np.asarray(arcs, dtype=np.float32),
    )


def _filter_samples_to_halo(
    sample_x: NDArray[np.float32],
    sample_y: NDArray[np.float32],
    tile_bounds: tuple[float, float, float, float],
    halo_m: float,
) -> NDArray[np.int32]:
    tile_minx, tile_miny, tile_maxx, tile_maxy = tile_bounds
    keep = (
        (sample_x >= np.float32(tile_minx - halo_m))
        & (sample_x <= np.float32(tile_maxx + halo_m))
        & (sample_y >= np.float32(tile_miny - halo_m))
        & (sample_y <= np.float32(tile_maxy + halo_m))
    )
    return np.nonzero(keep)[0].astype(np.int32)


def _build_sample_bins(
    sample_x: NDArray[np.float32],
    sample_y: NDArray[np.float32],
    origin_x: float,
    origin_y: float,
    bin_size_m: float,
    n_bins_x: int,
    n_bins_y: int,
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    n_bins = n_bins_x * n_bins_y
    counts = np.zeros(n_bins, dtype=np.int32)
    bin_ids = np.empty(sample_x.shape[0], dtype=np.int32)
    for index in range(sample_x.shape[0]):
        bin_x = int((float(sample_x[index]) - origin_x) / bin_size_m)
        bin_y = int((float(sample_y[index]) - origin_y) / bin_size_m)
        bin_x = min(max(bin_x, 0), n_bins_x - 1)
        bin_y = min(max(bin_y, 0), n_bins_y - 1)
        bin_id = bin_y * n_bins_x + bin_x
        bin_ids[index] = bin_id
        counts[bin_id] += 1
    offsets = np.zeros(n_bins + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(counts)
    indices = np.empty(sample_x.shape[0], dtype=np.int32)
    cursor = offsets[:-1].copy()
    for index in range(sample_x.shape[0]):
        bin_id = int(bin_ids[index])
        indices[int(cursor[bin_id])] = index
        cursor[bin_id] += 1
    return offsets, indices


def _sample_bin_layout(
    geology_bbox: tuple[float, float, float, float],
    halo_m: float,
    cutoff_m: float,
) -> tuple[float, float, float, int, int]:
    minx, miny, maxx, maxy = geology_bbox
    origin_x = minx - halo_m
    origin_y = miny - halo_m
    bin_size_m = max(cutoff_m / 8.0, 1.0)
    n_bins_x = max(1, math.ceil((maxx - minx + 2.0 * halo_m) / bin_size_m))
    n_bins_y = max(1, math.ceil((maxy - miny + 2.0 * halo_m) / bin_size_m))
    return origin_x, origin_y, bin_size_m, n_bins_x, n_bins_y


@njit()
def _smoothstep_tail(value: float, start: float, end: float) -> float:
    if value <= start:
        return 1.0
    if value >= end or end <= start:
        return 0.0
    t = (value - start) / (end - start)
    fade = t * t * (3.0 - 2.0 * t)
    return 1.0 - fade


@njit()
def _polynomial_smooth_max(a: float, b: float, k: float) -> float:
    if a <= 0.0:
        return b
    if b <= 0.0:
        return a
    k_eff = min(k, min(a, b))
    if k_eff <= 0.0:
        return max(a, b)
    h = max(k_eff - abs(a - b), 0.0) / k_eff
    return max(a, b) + h * h * k_eff * 0.25


@njit()
def _njit_smoothstep(edge0: float, edge1: float, value: float) -> float:
    if edge1 <= edge0:
        return 1.0 if value > edge0 else 0.0
    t = (value - edge0) / (edge1 - edge0)
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return t * t * (3.0 - 2.0 * t)


@njit(parallel=True)
def _smooth_max_2d(
    field_a: NDArray[np.float32],
    field_b: NDArray[np.float32],
    k: float,
    out: NDArray[np.float32],
) -> None:
    height, width = field_a.shape
    for row in prange(height):
        for col in range(width):
            out[row, col] = np.float32(
                _polynomial_smooth_max(
                    float(field_a[row, col]),
                    float(field_b[row, col]),
                    k,
                )
            )


@njit(parallel=True)
def _uplift_tile_kernel(
    row0: int,
    col0: int,
    tile_height: int,
    tile_width: int,
    minx: float,
    maxy: float,
    xy_resolution: float,
    sample_x: NDArray[np.float32],
    sample_y: NDArray[np.float32],
    sample_crest: NDArray[np.float32],
    sample_nx: NDArray[np.float32],
    sample_ny: NDArray[np.float32],
    sample_spine: NDArray[np.int32],
    sample_arc: NDArray[np.float32],
    n_spines: int,
    bin_offsets: NDArray[np.int32],
    bin_indices: NDArray[np.int32],
    bin_origin_x: float,
    bin_origin_y: float,
    bin_size_m: float,
    n_bins_x: int,
    n_bins_y: int,
    search_cutoff_m: float,
    foreland_half_width_m: float,
    hinterland_half_width_m: float,
    ridge_profile_power: float,
    smooth_k_m: float,
    domain_warp_amplitude_m: float,
    domain_warp_frequency: float,
    warp_perm_x: NDArray[np.int32],
    warp_perm_y: NDArray[np.int32],
    crumple_amplitude_frac: float,
    crumple_frequency: float,
    crumple_octaves: int,
    crumple_anisotropy: float,
    crumple_perms: NDArray[np.int32],
    uplift_out: NDArray[np.float32],
    vergence_x_out: NDArray[np.float32],
    vergence_y_out: NDArray[np.float32],
) -> None:
    n_samples = sample_x.shape[0]
    for local_row in prange(tile_height):
        best_dist = np.empty(n_spines, dtype=np.float32)
        best_idx = np.empty(n_spines, dtype=np.int32)
        row = row0 + local_row
        py = maxy - (row + 0.5) * xy_resolution
        for local_col in range(tile_width):
            col = col0 + local_col
            px = minx + (col + 0.5) * xy_resolution
            qx = px
            qy = py
            if domain_warp_amplitude_m > 0.0:
                fbm_x = _njit_fbm_2d(
                    px,
                    py,
                    warp_perm_x,
                    domain_warp_frequency,
                    2,
                    2.0,
                    0.5,
                )
                fbm_y = _njit_fbm_2d(
                    px,
                    py,
                    warp_perm_y,
                    domain_warp_frequency,
                    2,
                    2.0,
                    0.5,
                )
                qx = px + (2.0 * fbm_x - 1.0) * domain_warp_amplitude_m
                qy = py + (2.0 * fbm_y - 1.0) * domain_warp_amplitude_m
            for spine_i in range(n_spines):
                best_dist[spine_i] = 1.0e30
                best_idx[spine_i] = -1
            if n_samples > 0 and n_spines > 0:
                bin_x0 = int((qx - search_cutoff_m - bin_origin_x) / bin_size_m)
                bin_x1 = int((qx + search_cutoff_m - bin_origin_x) / bin_size_m)
                bin_y0 = int((qy - search_cutoff_m - bin_origin_y) / bin_size_m)
                bin_y1 = int((qy + search_cutoff_m - bin_origin_y) / bin_size_m)
                bin_x0 = max(bin_x0, 0)
                bin_y0 = max(bin_y0, 0)
                if bin_x1 >= n_bins_x:
                    bin_x1 = n_bins_x - 1
                if bin_y1 >= n_bins_y:
                    bin_y1 = n_bins_y - 1
                cutoff_sq = search_cutoff_m * search_cutoff_m
                for bin_y in range(bin_y0, bin_y1 + 1):
                    for bin_x in range(bin_x0, bin_x1 + 1):
                        bin_id = bin_y * n_bins_x + bin_x
                        start = bin_offsets[bin_id]
                        stop = bin_offsets[bin_id + 1]
                        for cursor in range(start, stop):
                            sample_i = bin_indices[cursor]
                            dx = qx - sample_x[sample_i]
                            dy = qy - sample_y[sample_i]
                            dist_sq = dx * dx + dy * dy
                            if dist_sq > cutoff_sq:
                                continue
                            spine_i = sample_spine[sample_i]
                            dist = math.sqrt(dist_sq)
                            if dist < best_dist[spine_i]:
                                best_dist[spine_i] = dist
                                best_idx[spine_i] = sample_i
            uplift = 0.0
            weight_x = 0.0
            weight_y = 0.0
            weight = 0.0
            has_uplift = False
            for spine_i in range(n_spines):
                sample_i = best_idx[spine_i]
                if sample_i < 0:
                    continue
                dx = qx - sample_x[sample_i]
                dy = qy - sample_y[sample_i]
                dist = float(best_dist[spine_i])
                signed_s = dx * sample_nx[sample_i] + dy * sample_ny[sample_i]
                if dist > 1.0e-6:
                    cos_side = signed_s / dist
                    if cos_side < -1.0:
                        cos_side = -1.0
                    elif cos_side > 1.0:
                        cos_side = 1.0
                else:
                    cos_side = 0.0
                half_w = hinterland_half_width_m + 0.5 * (
                    1.0 + cos_side
                ) * (foreland_half_width_m - hinterland_half_width_m)
                cutoff = 2.0 * half_w
                if dist >= cutoff:
                    continue
                tail = _smoothstep_tail(dist, 1.6 * half_w, cutoff)
                norm_d = dist / half_w
                if ridge_profile_power == 1.0:
                    decay = math.exp(-2.0 * norm_d) * tail
                elif ridge_profile_power == 2.0:
                    decay = math.exp(-2.0 * norm_d * norm_d) * tail
                else:
                    decay = math.exp(-2.0 * (norm_d ** ridge_profile_power)) * tail
                contrib = sample_crest[sample_i] * decay
                if crumple_amplitude_frac > 0.0:
                    ridge = _njit_ridged_2d(
                        float(sample_arc[sample_i]) / crumple_anisotropy,
                        signed_s,
                        crumple_perms,
                        crumple_frequency,
                        crumple_octaves,
                        2.0,
                        0.5,
                        2.0,
                    )
                    raw_mod = 1.0 + crumple_amplitude_frac * (2.0 * ridge - 1.0)
                    raw_mod = max(raw_mod, 0.0)
                    fade = dist / cutoff
                    contrib = contrib * (1.0 + (raw_mod - 1.0) * (1.0 - fade))
                if not has_uplift:
                    uplift = contrib
                    has_uplift = True
                else:
                    uplift = _polynomial_smooth_max(uplift, contrib, smooth_k_m)
                weight_x += contrib * sample_nx[sample_i]
                weight_y += contrib * sample_ny[sample_i]
                weight += contrib
            uplift_out[row, col] = np.float32(uplift)
            if weight > 0.0:
                norm = math.sqrt(weight_x * weight_x + weight_y * weight_y)
                if norm > 0.0:
                    vergence_x_out[row, col] = np.float32(weight_x / norm)
                    vergence_y_out[row, col] = np.float32(weight_y / norm)
                else:
                    vergence_x_out[row, col] = np.float32(0.0)
                    vergence_y_out[row, col] = np.float32(0.0)
            else:
                vergence_x_out[row, col] = np.float32(0.0)
                vergence_y_out[row, col] = np.float32(0.0)


@njit(parallel=True)
def _nappe_tile_kernel(
    row0: int,
    col0: int,
    tile_height: int,
    tile_width: int,
    minx: float,
    maxy: float,
    xy_resolution: float,
    sample_x: NDArray[np.float32],
    sample_y: NDArray[np.float32],
    sample_nx: NDArray[np.float32],
    sample_ny: NDArray[np.float32],
    sample_strength: NDArray[np.float32],
    sample_phase: NDArray[np.float32],
    sample_arc: NDArray[np.float32],
    bin_offsets: NDArray[np.int32],
    bin_indices: NDArray[np.int32],
    bin_origin_x: float,
    bin_origin_y: float,
    bin_size_m: float,
    n_bins_x: int,
    n_bins_y: int,
    search_cutoff_m: float,
    perlin_tile: NDArray[np.float32],
    vergence_x: NDArray[np.float32],
    vergence_y: NDArray[np.float32],
    nappe_offset_m: float,
    nappe_belt_width_m: float,
    nappe_wavelength_m: float,
    nappe_amplitude_m: float,
    nappe_shortening_m: float,
    nappe_asymmetry: float,
    nappe_perlin_warp_m: float,
    nappe_patch_frequency: float,
    nappe_patch_threshold: float,
    patch_perm: NDArray[np.int32],
    nappe_roughness_amplitude_m: float,
    nappe_roughness_frequency: float,
    nappe_roughness_anisotropy: float,
    roughness_perms: NDArray[np.int32],
    nappe_ux_out: NDArray[np.float32],
    nappe_uy_out: NDArray[np.float32],
    nappe_uz_out: NDArray[np.float32],
) -> None:
    n_samples = sample_x.shape[0]
    two_pi = 2.0 * math.pi
    for local_row in prange(tile_height):
        row = row0 + local_row
        py = maxy - (row + 0.5) * xy_resolution
        for local_col in range(tile_width):
            col = col0 + local_col
            px = minx + (col + 0.5) * xy_resolution
            nappe_ux_out[row, col] = np.float32(0.0)
            nappe_uy_out[row, col] = np.float32(0.0)
            nappe_uz_out[row, col] = np.float32(0.0)
            if n_samples == 0:
                continue
            best_dist_sq = 1.0e30
            best_i = -1
            bin_x0 = int((px - search_cutoff_m - bin_origin_x) / bin_size_m)
            bin_x1 = int((px + search_cutoff_m - bin_origin_x) / bin_size_m)
            bin_y0 = int((py - search_cutoff_m - bin_origin_y) / bin_size_m)
            bin_y1 = int((py + search_cutoff_m - bin_origin_y) / bin_size_m)
            bin_x0 = max(bin_x0, 0)
            bin_y0 = max(bin_y0, 0)
            if bin_x1 >= n_bins_x:
                bin_x1 = n_bins_x - 1
            if bin_y1 >= n_bins_y:
                bin_y1 = n_bins_y - 1
            cutoff_sq = search_cutoff_m * search_cutoff_m
            for bin_y in range(bin_y0, bin_y1 + 1):
                for bin_x in range(bin_x0, bin_x1 + 1):
                    bin_id = bin_y * n_bins_x + bin_x
                    start = bin_offsets[bin_id]
                    stop = bin_offsets[bin_id + 1]
                    for cursor in range(start, stop):
                        sample_i = bin_indices[cursor]
                        dx = px - sample_x[sample_i]
                        dy = py - sample_y[sample_i]
                        dist_sq = dx * dx + dy * dy
                        if dist_sq < best_dist_sq:
                            best_dist_sq = dist_sq
                            best_i = sample_i
            if best_i < 0 or best_dist_sq > cutoff_sq:
                continue
            euclid_d = math.sqrt(best_dist_sq)
            proj = (px - sample_x[best_i]) * sample_nx[best_i] + (
                py - sample_y[best_i]
            ) * sample_ny[best_i]
            if proj <= 0.0 or euclid_d <= 1.0e-6:
                continue
            cos_foreland = proj / euclid_d
            if cos_foreland < 0.4:
                end_t = cos_foreland / 0.4
                end_fade = end_t * end_t * (3.0 - 2.0 * end_t)
            else:
                end_fade = 1.0
            perlin = float(perlin_tile[local_row, local_col])
            d_warped = euclid_d + (2.0 * perlin - 1.0) * nappe_perlin_warp_m
            t = (d_warped - nappe_offset_m) / nappe_belt_width_m
            if t < 0.0 or t > 1.0:
                continue
            envelope = math.sin(math.pi * t)
            envelope = envelope * envelope * end_fade
            patch = 1.0
            if nappe_patch_threshold != 0.0:
                patch_val = _njit_perlin_2d(
                    px * nappe_patch_frequency,
                    py * nappe_patch_frequency,
                    patch_perm,
                )
                patch = _njit_smoothstep(
                    nappe_patch_threshold - 0.1,
                    nappe_patch_threshold + 0.1,
                    patch_val,
                )
            envelope = envelope * patch
            phase = (two_pi / nappe_wavelength_m) * (
                d_warped - nappe_offset_m
            ) + float(sample_phase[best_i])
            fold = 0.5 * (
                1.0 + math.sin(phase + nappe_asymmetry * math.sin(phase))
            )
            strength = float(sample_strength[best_i])
            uz = strength * envelope * nappe_amplitude_m * fold
            if nappe_roughness_amplitude_m > 0.0 and envelope > 0.0:
                ridge = _njit_ridged_2d(
                    float(sample_arc[best_i]) / nappe_roughness_anisotropy,
                    d_warped,
                    roughness_perms,
                    nappe_roughness_frequency,
                    2,
                    2.0,
                    0.5,
                    2.0,
                )
                uz = uz + envelope * nappe_roughness_amplitude_m * (
                    2.0 * ridge - 1.0
                )
                uz = max(uz, 0.0)
            nappe_uz_out[row, col] = np.float32(uz)
            vx = float(vergence_x[row, col])
            vy = float(vergence_y[row, col])
            if vx == 0.0 and vy == 0.0:
                vx = float(sample_nx[best_i])
                vy = float(sample_ny[best_i])
            nappe_ux_out[row, col] = np.float32(
                strength * envelope * nappe_shortening_m * vx
            )
            nappe_uy_out[row, col] = np.float32(
                strength * envelope * nappe_shortening_m * vy
            )


@njit(parallel=True)
def _advect_tile_kernel(
    geology_volume: NDArray[np.uint8],
    out_volume: NDArray[np.uint8],
    step_uplift_m: NDArray[np.float32],
    vergence_x: NDArray[np.float32],
    vergence_y: NDArray[np.float32],
    step_nappe_ux_m: NDArray[np.float32],
    step_nappe_uy_m: NDArray[np.float32],
    step_nappe_uz_m: NDArray[np.float32],
    cumulative_uplift_m: NDArray[np.float32],
    z_base_m: NDArray[np.float32],
    row0: int,
    row1: int,
    col0: int,
    col1: int,
    halo_row0: int,
    halo_col0: int,
    height: int,
    width: int,
    xy_resolution: float,
    z_resolution: float,
    thrust_ratio: float,
    decollement_elevation_m: float,
    core_pierce_threshold_m: float,
    cover_thinning_factor: float,
    cover_thinning_depth_m: float,
    rock_air: int,
    rock_metamorphic: int,
) -> None:
    n_z = geology_volume.shape[0]
    for row in prange(row0, row1):
        for col in range(col0, col1):
            du_z = float(step_uplift_m[row, col])
            du_x = du_z * thrust_ratio * float(vergence_x[row, col])
            du_y = du_z * thrust_ratio * float(vergence_y[row, col])
            cumulative = float(cumulative_uplift_m[row, col])
            for k in range(n_z):
                voxel_du_z = du_z
                voxel_du_x = du_x
                voxel_du_y = du_y
                z_m = float(z_base_m[k])
                z_interface = decollement_elevation_m + cumulative
                if (
                    cover_thinning_factor > 0.0
                    and cumulative > core_pierce_threshold_m
                    and z_m > z_interface
                ):
                    alpha_t = (z_m - z_interface) / cover_thinning_depth_m
                    alpha_t = min(max(alpha_t, 0.0), 1.0)
                    voxel_du_z = voxel_du_z * (
                        1.0 - cover_thinning_factor * alpha_t
                    )
                if z_m > decollement_elevation_m:
                    voxel_du_x += float(step_nappe_ux_m[row, col])
                    voxel_du_y += float(step_nappe_uy_m[row, col])
                    voxel_du_z += float(step_nappe_uz_m[row, col])
                k_src = round(k - voxel_du_z / z_resolution)
                y_src = round(row + voxel_du_y / xy_resolution)
                x_src = round(col - voxel_du_x / xy_resolution)
                if y_src < 0:
                    y_src = 0
                elif y_src >= height:
                    y_src = height - 1
                if x_src < 0:
                    x_src = 0
                elif x_src >= width:
                    x_src = width - 1
                if k_src < 0:
                    out_volume[k, row, col] = rock_metamorphic
                elif k_src >= n_z:
                    out_volume[k, row, col] = rock_air
                else:
                    src_row = y_src - halo_row0
                    src_col = x_src - halo_col0
                    if src_row < 0:
                        src_row = 0
                    elif src_row >= geology_volume.shape[1]:
                        src_row = geology_volume.shape[1] - 1
                    if src_col < 0:
                        src_col = 0
                    elif src_col >= geology_volume.shape[2]:
                        src_col = geology_volume.shape[2] - 1
                    out_volume[k, row, col] = geology_volume[
                        k_src,
                        src_row,
                        src_col,
                    ]


@njit(parallel=True)
def _extract_top_k_kernel(
    geology_volume: NDArray[np.uint8],
    top_k: NDArray[np.int16],
    rock_air: int,
) -> None:
    n_z, height, width = geology_volume.shape
    for row in prange(height):
        for col in range(width):
            found = -1
            for k in range(n_z - 1, -1, -1):
                if geology_volume[k, row, col] != rock_air:
                    found = k
                    break
            top_k[row, col] = np.int16(found)


@njit(parallel=True)
def _talus_mark_kernel(
    top_k: NDArray[np.int16],
    unstable: NDArray[np.uint8],
    dest_row: NDArray[np.int32],
    dest_col: NDArray[np.int32],
    max_dz_slices: int,
    row0: int,
    row1: int,
    col0: int,
    col1: int,
) -> None:
    height, width = top_k.shape
    for row in prange(row0, row1):
        for col in range(col0, col1):
            unstable[row, col] = 0
            dest_row[row, col] = -1
            dest_col[row, col] = -1
            current = int(top_k[row, col])
            if current < 0:
                continue
            lowest = current
            steep_row = -1
            steep_col = -1
            for d_row in range(-1, 2):
                for d_col in range(-1, 2):
                    if d_row == 0 and d_col == 0:
                        continue
                    n_row = row + d_row
                    n_col = col + d_col
                    if n_row < 0 or n_row >= height or n_col < 0 or n_col >= width:
                        continue
                    neighbor = int(top_k[n_row, n_col])
                    lowest = min(lowest, neighbor)
                    if neighbor < current and (
                        steep_row < 0
                        or neighbor < int(top_k[steep_row, steep_col])
                    ):
                        steep_row = n_row
                        steep_col = n_col
            if current - lowest > max_dz_slices:
                unstable[row, col] = 1
                dest_row[row, col] = steep_row
                dest_col[row, col] = steep_col


@njit()
def _talus_apply_kernel(
    geology_volume: NDArray[np.uint8],
    top_k: NDArray[np.int16],
    unstable: NDArray[np.uint8],
    dest_row: NDArray[np.int32],
    dest_col: NDArray[np.int32],
    row0: int,
    row1: int,
    col0: int,
    col1: int,
    deposit_regolith: int,
    rock_air: int,
    rock_regolith: int,
) -> None:
    n_z = geology_volume.shape[0]
    for row in range(row0, row1):
        for col in range(col0, col1):
            if unstable[row, col] == 0:
                continue
            current = int(top_k[row, col])
            if current < 0:
                continue
            geology_volume[current, row, col] = rock_air
            top_k[row, col] = np.int16(current - 1)
    if deposit_regolith == 0:
        return
    for row in range(row0, row1):
        for col in range(col0, col1):
            if unstable[row, col] == 0:
                continue
            target_row = int(dest_row[row, col])
            target_col = int(dest_col[row, col])
            if target_row < 0 or target_col < 0:
                continue
            next_k = int(top_k[target_row, target_col]) + 1
            if next_k >= n_z:
                continue
            geology_volume[next_k, target_row, target_col] = rock_regolith
            top_k[target_row, target_col] = np.int16(next_k)


def _read_geology_volume(
    geology_input_raster_path: str | Path,
    geology_xy_resolution: int,
    geology_z_resolution: int,
    geology_bbox: tuple[float, float, float, float],
) -> tuple[NDArray[np.uint8], CRS, object]:
    raster_path = Path(geology_input_raster_path)
    if not raster_path.exists():
        raise FileNotFoundError(
            f"Geology raster does not exist: {raster_path}"
        )
    if geology_xy_resolution <= 0 or geology_z_resolution <= 0:
        raise ValueError("geology resolutions must be positive")
    with rasterio.open(raster_path) as dataset:
        if dataset.crs is None:
            raise ValueError("geology raster CRS is missing")
        volume = np.asarray(dataset.read(), dtype=np.uint8)
        transform = dataset.transform
        bounds = dataset.bounds
        crs = CRS.from_user_input(dataset.crs)
    if volume.ndim != 3:
        raise ValueError("geology raster must be a multi-band 3D volume")
    expected_n_z = math.ceil(_GEOLOGY_TOTAL_HEIGHT_M / geology_z_resolution)
    if volume.shape[0] != expected_n_z:
        raise ValueError("geology raster band count mismatches z resolution")
    minx, miny, maxx, maxy = geology_bbox
    expected_width = math.ceil((maxx - minx) / geology_xy_resolution)
    expected_height = math.ceil((maxy - miny) / geology_xy_resolution)
    if volume.shape[1] != expected_height or volume.shape[2] != expected_width:
        raise ValueError("geology raster shape mismatches bbox and resolution")
    if (
        abs(float(transform.a) - float(geology_xy_resolution)) > 1.0e-6
        or abs(float(transform.e) + float(geology_xy_resolution)) > 1.0e-6
    ):
        raise ValueError("geology raster resolution mismatches metadata")
    if (
        abs(float(bounds.left) - minx) > 1.0e-3
        or abs(float(bounds.bottom) - miny) > 1.0e-3
        or abs(float(bounds.right) - maxx) > 1.0e-3
        or abs(float(bounds.top) - maxy) > 1.0e-3
    ):
        raise ValueError("geology raster bbox mismatches metadata")
    return volume, crs, transform


def _write_geology_volume(
    geology_output_raster_path: str | Path,
    geology_volume: NDArray[np.uint8],
    crs: CRS,
    transform: object,
) -> None:
    output_path = Path(geology_output_raster_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_z, height, width = geology_volume.shape
    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=n_z,
        dtype="uint8",
        crs=crs.to_wkt(),
        transform=transform,
    ) as dataset:
        dataset.write(geology_volume.astype(np.uint8))


def _build_spine_uplift_field(
    spines: GeoDataFrame,
    grid_shape: tuple[int, int],
    geology_xy_resolution: int,
    geology_bbox: tuple[float, float, float, float],
    rng: np.random.Generator,
    peak_spacing_m: float = 80_000.0,
    peak_height_range_m: tuple[float, float] = (1_500.0, 6_500.0),
    peak_height_decay_scale: float = 0.35,
    generation_height_decay: float = 0.65,
    saddle_decay_rate: float = 0.000015,
    foreland_half_width_m: float = 65_000.0,
    hinterland_half_width_m: float = 120_000.0,
    vergence_column: str | None = None,
    domain_warp_amplitude_m: float = 0.0,
    domain_warp_frequency: float = 2.5e-6,
    crumple_amplitude_frac: float = 0.0,
    crumple_frequency: float = 2.0e-5,
    crumple_octaves: int = 3,
    crumple_anisotropy: float = 3.5,
    ridge_profile_power: float = 1.0,
    n_workers: int = 1,
    tile_size: int | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """
    Build a continuous asymmetric 2D uplift field and foreland vergence vectors.

    Converts the epoch's multi-generation mountain spine network into a smooth,
    continuous 2D orogenic uplift-amplitude grid `uplift_m` and a unit foreland
    vergence vector field `(vergence_x, vergence_y)` aligned to the geology
    `(height, width)` raster. All output fields stay strictly 2D `float32` (no
    3D float coordinate arrays are ever materialized) so production 500 m grids
    remain memory-safe.

    Along each spine, mountain peaks are placed at ~`peak_spacing_m` intervals
    with heights drawn from a decaying distribution on `peak_height_range_m`
    (highest peaks rarest), scaled by both the spine's `uplift_strength` and
    `generation_height_decay ** generation` (so canonical master chains carry
    the highest peaks and outer foothill spurs remain low). Between adjacent
    peaks along a spine, crest elevation decays into cols/saddles controlled by
    `saddle_decay_rate`.

    Each canonical master chain (`generation == 0`, grouped by normalized
    `spine_name` with fallback to `spine_id` if blank when
    `vergence_column=None`) is assigned one consistent foreland vergence side
    (`+1` or `-1`, read from `vergence_column` if provided or drawn
    deterministically from `rng`) and propagated down each spine tree.
    Cross-ridge influence decays asymmetrically—tighter and steeper on the
    foreland thrust front (`foreland_half_width_m`), broader and gentler on the
    hinterland back-slope (`hinterland_half_width_m`)—and overlapping spines
    blend via smooth-maximum so intersecting ridges form coherent massifs
    rather than isolated cones.

    IMPLEMENTATION ARCHITECTURE:
        - Raster evaluation delegates to a pure-array Numba leaf kernel
          (`@njit(parallel=True)` with `prange` across `n_workers` threads)
          taking only contiguous NumPy arrays of spine profile samples and
          scalars (no GeoDataFrames or Shapely objects inside the kernel),
          enabling a clean future GPU/ROCm swap without changing callers.
        - Optional `(y, x)` spatial tiling (`tile_size`) processes chunks
          independently using a halo of `max(foreland, hinterland)` cutoff
          distance; `tile_size=None` evaluates the full grid in one pass.

    ARGS:
        spines (GeoDataFrame): Epoch mountain spine network containing lineage
            columns (`geometry`, `spine_id`, `parent_id`, `generation`,
            `uplift_strength`, `spine_name`).
        grid_shape (tuple[int, int]): Target `(height, width)` of the geology
            raster in pixels.
        geology_xy_resolution (int): Horizontal pixel size of the geology
            raster in meters.
        geology_bbox (tuple[float, float, float, float]): Geology raster extent
            `(minx, miny, maxx, maxy)` in CRS meters.
        rng (np.random.Generator): Seeded random generator for deterministic
            peak allocation, heights, and default vergence sides.
        peak_spacing_m (float): Nominal along-spine spacing in meters between
            allocated peaks. Defaults to `80_000.0`.
        peak_height_range_m (tuple[float, float]): `(min_m, max_m)` base total
            uplift range for `generation == 0` master peaks before
            `uplift_strength` scaling. Defaults to `(1_500.0, 6_500.0)`.
        peak_height_decay_scale (float): Exponential decay scale on `[0, 1]`
            controlling rarity of maximum peaks (smaller = rarer high peaks).
            Defaults to `0.35`.
        generation_height_decay (float): Multiplicative peak-height decay per
            branch generation (`decay ** generation`). Defaults to `0.65`.
        saddle_decay_rate (float): Along-spine exponential decay rate (per
            meter) lowering crest height into cols/saddles between peaks.
            Defaults to `0.000015`.
        foreland_half_width_m (float): Cross-ridge decay half-width in meters
            on the steeper foreland (thrust-front) side. Defaults to `65_000.0`.
        hinterland_half_width_m (float): Cross-ridge decay half-width in meters
            on the broader hinterland (back-slope) side. Defaults to
            `120_000.0`.
        vergence_column (str | None): Optional column name in `spines` giving
            explicit foreland side (`+1` or `-1`) per master spine. Defaults to
            `None` (one deterministic random sign per distinct normalized
            `spine_name` chain, falling back to `spine_id` when blank).
        domain_warp_amplitude_m (float): [Planned] Maximum 2D coordinate
            domain-warp displacement in meters applied before spine distance
            evaluation (`apply_domain_warp`). Defaults to `0.0`.
        domain_warp_frequency (float): [Planned] Spatial frequency in cycles
            per meter for 2D uplift-coordinate warping. Defaults to `2.5e-6`.
        crumple_amplitude_frac (float): [Planned] Fractional amplitude of
            tangent-aligned anisotropic ridged/folded flank modulation
            (`0.0` = smooth exponential ramps). Defaults to `0.0`.
        crumple_frequency (float): [Planned] Base spatial frequency in cycles
            per meter for anisotropic flank crumple folding. Defaults to
            `2.0e-5`.
        crumple_octaves (int): [Planned] Number of octaves for anisotropic
            crumple folding. Defaults to `3`.
        crumple_anisotropy (float): [Planned] Along-strike vs. cross-strike
            wavelength stretch ratio (`>= 1.0`, e.g. `3.5` creates elongated
            strike-parallel alpine folds/thrust sheets). Defaults to `3.5`.
        ridge_profile_power (float): Cross-ridge decay exponent (`> 0.0`) in
            `exp(-2 * (d / half_w) ** p)`. `1.0` produces a sharp exponential
            centerline cusp; `1.8–2.0` produces a broad flat-topped Gaussian
            welt that removes artificial 1D spine traces once eroded. Defaults
            to `1.0`.
        n_workers (int): Number of Numba CPU threads (`>= 1`) used by the leaf
            kernel. Defaults to `1`.
        tile_size (int | None): Optional `(y, x)` tile edge length in pixels
            for chunked evaluation (`None` = single full-grid pass). Defaults
            to `None`.

    RETURNS:
        tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
            `(uplift_m, vergence_x, vergence_y)` arrays of shape
            `(height, width)` giving total epoch vertical uplift in meters and
            local unit foreland-vergence direction vectors.

    RAISES:
        ValueError: If lineage columns are missing, `grid_shape` or resolution
            is non-positive, `peak_height_range_m` is invalid, `n_workers < 1`,
            `tile_size < 1` (when provided), or decay/width parameters are out
            of bounds.

    TESTS:
        - None (visual test by the user)
    """
    ## 1. Validate spines schema, grid_shape, resolution, bbox, n_workers, tile_size, and parameter bounds
    ## 2. Assign foreland vergence sign (+1 / -1) per generation == 0 master chain via
    ##    _assign_spine_vergence: from vergence_column if provided, else one deterministic sign
    ##    per distinct normalized spine_name (fallback spine_id if blank), inherited down each tree.
    ##    Convention relative to local digitization tangent (tx, ty):
    ##      +1 = left normal (-ty, tx) (90 deg CCW); -1 = right normal (ty, -tx) (90 deg CW).
    ## 3. Sample peak locations along every spine using stratified jittered slots at ~peak_spacing_m
    ##    (n_peaks = max(1, round(L / peak_spacing_m)), jitter in +/- 0.25 * slot_width, clamped to [0, L]).
    ##    Draw each peak height via _truncated_exponential(rng, scale=peak_height_decay_scale, upper=1.0),
    ##    mapped linearly onto peak_height_range_m and scaled by uplift_strength * (generation_height_decay ** generation).
    ## 4. Build dense along-spine profile samples (x, y, crest_uplift_m, unit_foreland_normal),
    ##    computing saddle height at arc distance d between flanking peaks (d_L, H_L) and (d_R, H_R) as:
    ##      H_crest(d) = max(H_L * exp(-saddle_decay_rate * |d - d_L|), H_R * exp(-saddle_decay_rate * |d - d_R|))
    ## 5. Partition (height, width) into (y, x) tiles (single tile if tile_size is None)
    ##    and filter spine samples per tile with a halo:
    ##      halo_m = 2.0 * max(foreland_half_width_m, hinterland_half_width_m) + domain_warp_amplitude_m
    ##    (expanding by domain_warp_amplitude_m guarantees warped coordinates near tile borders
    ##    never miss a spine; pack sample_arc_m alongside sample_x/y/crest/nx/ny/spine).
    ## 6. Invoke pure-array @njit(parallel=True) leaf kernel over each tile (using n_workers threads)
    ##    with private scalar @njit noise helpers (_njit_perlin_2d, _njit_fbm_2d, _njit_ridged_2d)
    ##    consuming precomputed _PERM_CACHE int32[:] permutation tables:
    ##      - If domain_warp_amplitude_m > 0: compute Perlin fBm warp (wx, wy) on-the-fly per pixel
    ##        (2 octaves, lacunarity=2.0, persistence=0.5; never materialize full-grid float32
    ##        coordinate meshes at 500 m!) and evaluate spine distances at (px + wx, py + wy)
    ##      - For each spine contribution, compute Euclidean dist d and cosine side-blend
    ##        half_w = hinterland + 0.5 * (1 + cos_side) * (foreland - hinterland); cutoff = 2.0 * half_w
    ##      - Exponential cross-ridge decay with smoothstep tail to exact 0 at cutoff:
    ##          w(d) = exp(-2.0 * d / half_w) * smoothstep_tail(d, 1.6 * half_w, cutoff)
    ##      - If crumple_amplitude_frac > 0: evaluate seamless strike-aligned _njit_ridged_2d
    ##        on-the-fly in (best_arc_m / crumple_anisotropy, signed_s) coordinates
    ##        (crumple_octaves, lacunarity=2.0, gain=0.5, sharpness=2.0) and multiply flank
    ##        uplift by (1 + crumple_amplitude_frac * (2*r - 1)) (clamped >= 0, fading to 1 at cutoff)
    ##      - Blend overlapping spine uplifts with pairwise polynomial smooth-max
    ##      - Blend vergence as the uplift-weighted sum of unit (nx, ny), normalized to unit length
    ##        ((0.0, 0.0) where total weight is 0)
    ## 7. Return (uplift_m, vergence_x, vergence_y) as 2D float32 arrays
    _validate_n_workers_tile_size(n_workers, tile_size)
    height, width = _validate_geology_grid(
        grid_shape,
        geology_xy_resolution,
        geology_bbox,
    )
    _require_uplift_spine_schema(spines)
    min_peak_m, max_peak_m = peak_height_range_m
    if min_peak_m < 0.0 or max_peak_m <= min_peak_m:
        raise ValueError("peak_height_range_m is invalid")
    if peak_spacing_m <= 0.0:
        raise ValueError("peak_spacing_m must be positive")
    if peak_height_decay_scale <= 0.0 or peak_height_decay_scale > 1.0:
        raise ValueError("peak_height_decay_scale must be in (0, 1]")
    if generation_height_decay <= 0.0 or generation_height_decay > 1.0:
        raise ValueError("generation_height_decay must be in (0, 1]")
    if saddle_decay_rate < 0.0:
        raise ValueError("saddle_decay_rate must be non-negative")
    if foreland_half_width_m <= 0.0 or hinterland_half_width_m <= 0.0:
        raise ValueError("foreland and hinterland half-widths must be positive")
    if ridge_profile_power <= 0.0:
        raise ValueError("ridge_profile_power must be positive")

    _configure_numba(n_workers)
    vergence_of = _assign_spine_vergence(spines, rng, vergence_column)
    (
        sample_x,
        sample_y,
        sample_crest,
        sample_nx,
        sample_ny,
        sample_spine,
        sample_arc,
        n_spines,
    ) = _pack_uplift_profile_samples(
        spines,
        geology_xy_resolution,
        rng,
        peak_spacing_m,
        peak_height_range_m,
        peak_height_decay_scale,
        generation_height_decay,
        saddle_decay_rate,
        vergence_of,
    )

    uplift_m = np.zeros((height, width), dtype=np.float32)
    vergence_x = np.zeros((height, width), dtype=np.float32)
    vergence_y = np.zeros((height, width), dtype=np.float32)
    if sample_x.size == 0 or n_spines == 0:
        return uplift_m, vergence_x, vergence_y

    halo_m = (
        _UPLIFT_HALO_FACTOR
        * max(foreland_half_width_m, hinterland_half_width_m)
        + domain_warp_amplitude_m
    )
    origin_x, origin_y, bin_size_m, n_bins_x, n_bins_y = _sample_bin_layout(
        geology_bbox,
        halo_m,
        halo_m,
    )
    warp_seed = int(rng.integers(0, np.iinfo(np.int32).max))
    crumple_seed = int(rng.integers(0, np.iinfo(np.int32).max))
    warp_perm_x = _permutation_table(warp_seed)
    warp_perm_y = _permutation_table(warp_seed + 1)
    crumple_perms = _stack_perm_tables(crumple_seed, max(crumple_octaves, 1))
    minx, _miny, _maxx, maxy = geology_bbox
    for row0, row1, col0, col1 in _iter_xy_tiles(height, width, tile_size):
        tile_bounds = _tile_bounds_m(
            geology_bbox,
            geology_xy_resolution,
            row0,
            row1,
            col0,
            col1,
        )
        keep = _filter_samples_to_halo(sample_x, sample_y, tile_bounds, halo_m)
        tile_x = sample_x[keep]
        tile_y = sample_y[keep]
        tile_crest = sample_crest[keep]
        tile_nx = sample_nx[keep]
        tile_ny = sample_ny[keep]
        tile_spine = sample_spine[keep]
        tile_arc = sample_arc[keep]
        if tile_x.size == 0:
            bin_offsets = np.zeros(n_bins_x * n_bins_y + 1, dtype=np.int32)
            bin_indices = np.zeros(0, dtype=np.int32)
        else:
            bin_offsets, bin_indices = _build_sample_bins(
                tile_x,
                tile_y,
                origin_x,
                origin_y,
                bin_size_m,
                n_bins_x,
                n_bins_y,
            )
        _uplift_tile_kernel(
            row0,
            col0,
            row1 - row0,
            col1 - col0,
            float(minx),
            float(maxy),
            float(geology_xy_resolution),
            tile_x,
            tile_y,
            tile_crest,
            tile_nx,
            tile_ny,
            tile_spine,
            tile_arc,
            n_spines,
            bin_offsets,
            bin_indices,
            origin_x,
            origin_y,
            bin_size_m,
            n_bins_x,
            n_bins_y,
            halo_m,
            float(foreland_half_width_m),
            float(hinterland_half_width_m),
            float(ridge_profile_power),
            _UPLIFT_SMOOTH_MAX_K_M,
            float(domain_warp_amplitude_m),
            float(domain_warp_frequency),
            warp_perm_x,
            warp_perm_y,
            float(crumple_amplitude_frac),
            float(crumple_frequency),
            int(crumple_octaves),
            float(crumple_anisotropy),
            crumple_perms,
            uplift_m,
            vergence_x,
            vergence_y,
        )
    return uplift_m, vergence_x, vergence_y


@njit(parallel=True)
def _province_tile_kernel(
    row0: int,
    col0: int,
    tile_height: int,
    tile_width: int,
    minx: float,
    maxy: float,
    xy_resolution: float,
    sample_x: NDArray[np.float32],
    sample_y: NDArray[np.float32],
    sample_strength: NDArray[np.float32],
    sample_chain: NDArray[np.int32],
    bin_offsets: NDArray[np.int32],
    bin_indices: NDArray[np.int32],
    bin_origin_x: float,
    bin_origin_y: float,
    bin_size_m: float,
    n_bins_x: int,
    n_bins_y: int,
    search_cutoff_m: float,
    province_half_width_m: float,
    province_bridge_distance_m: float,
    province_max_uplift_m: float,
    province_welt_fraction: float,
    province_warp_frequency: float,
    province_warp_amplitude_m: float,
    province_relief_frequency: float,
    province_relief_variation_frac: float,
    warp_perm_x: NDArray[np.int32],
    warp_perm_y: NDArray[np.int32],
    relief_perm: NDArray[np.int32],
    province_out: NDArray[np.float32],
) -> None:
    n_samples = sample_x.shape[0]
    for local_row in prange(tile_height):
        row = row0 + local_row
        py = maxy - (row + 0.5) * xy_resolution
        for local_col in range(tile_width):
            col = col0 + local_col
            px = minx + (col + 0.5) * xy_resolution
            xw = px
            yw = py
            if province_warp_amplitude_m > 0.0:
                fbm_x = _njit_fbm_2d(
                    px,
                    py,
                    warp_perm_x,
                    province_warp_frequency,
                    2,
                    2.0,
                    0.5,
                )
                fbm_y = _njit_fbm_2d(
                    px,
                    py,
                    warp_perm_y,
                    province_warp_frequency,
                    2,
                    2.0,
                    0.5,
                )
                xw = px + (2.0 * fbm_x - 1.0) * province_warp_amplitude_m
                yw = py + (2.0 * fbm_y - 1.0) * province_warp_amplitude_m
            d1 = 1.0e30
            d2 = 1.0e30
            c1 = -1
            c2 = -1
            s1 = 0.0
            s2 = 0.0
            dx1 = 0.0
            dy1 = 0.0
            dx2 = 0.0
            dy2 = 0.0
            if n_samples > 0:
                bin_x0 = int((xw - search_cutoff_m - bin_origin_x) / bin_size_m)
                bin_x1 = int((xw + search_cutoff_m - bin_origin_x) / bin_size_m)
                bin_y0 = int((yw - search_cutoff_m - bin_origin_y) / bin_size_m)
                bin_y1 = int((yw + search_cutoff_m - bin_origin_y) / bin_size_m)
                bin_x0 = max(bin_x0, 0)
                bin_y0 = max(bin_y0, 0)
                if bin_x1 >= n_bins_x:
                    bin_x1 = n_bins_x - 1
                if bin_y1 >= n_bins_y:
                    bin_y1 = n_bins_y - 1
                cutoff_sq = search_cutoff_m * search_cutoff_m
                for bin_y in range(bin_y0, bin_y1 + 1):
                    for bin_x in range(bin_x0, bin_x1 + 1):
                        bin_id = bin_y * n_bins_x + bin_x
                        start = bin_offsets[bin_id]
                        stop = bin_offsets[bin_id + 1]
                        for cursor in range(start, stop):
                            sample_i = bin_indices[cursor]
                            dx = xw - sample_x[sample_i]
                            dy = yw - sample_y[sample_i]
                            dist_sq = dx * dx + dy * dy
                            if dist_sq > cutoff_sq:
                                continue
                            dist = math.sqrt(dist_sq)
                            chain_id = int(sample_chain[sample_i])
                            strength = float(sample_strength[sample_i])
                            if chain_id == c1:
                                if dist < d1:
                                    d1 = dist
                                    s1 = strength
                                    dx1 = dx
                                    dy1 = dy
                            elif chain_id == c2:
                                if dist < d2:
                                    d2 = dist
                                    s2 = strength
                                    dx2 = dx
                                    dy2 = dy
                            elif dist < d1:
                                d2 = d1
                                c2 = c1
                                s2 = s1
                                dx2 = dx1
                                dy2 = dy1
                                d1 = dist
                                c1 = chain_id
                                s1 = strength
                                dx1 = dx
                                dy1 = dy
                            elif dist < d2:
                                d2 = dist
                                c2 = chain_id
                                s2 = strength
                                dx2 = dx
                                dy2 = dy
            h_welt = 0.0
            if c1 >= 0:
                w_welt = math.exp(
                    -(d1 / province_half_width_m) * (d1 / province_half_width_m)
                ) * _smoothstep_tail(
                    d1,
                    1.5 * province_half_width_m,
                    2.0 * province_half_width_m,
                )
                welt_scale = min(1.0, 0.65 + 0.15 * max(s1, 0.0))
                h_welt = (
                    province_max_uplift_m
                    * province_welt_fraction
                    * welt_scale
                    * w_welt
                )
            h_bridge = 0.0
            if c2 >= 0 and d1 > 1.0 and d2 > 1.0:
                d_sum = d1 + d2
                w_bridge = _smoothstep_tail(
                    d_sum,
                    0.55 * province_bridge_distance_m,
                    province_bridge_distance_m,
                )
                cos_between = -((dx1 * dx2 + dy1 * dy2) / (d1 * d2))
                t_between = cos_between / 0.65
                if t_between < 0.0:
                    t_between = 0.0
                elif t_between > 1.0:
                    t_between = 1.0
                between_w = t_between * t_between * (3.0 - 2.0 * t_between)
                prod = max(s1 * s2, 0.0)
                strength_scale = min(1.0, 0.6 + 0.2 * math.sqrt(prod))
                h_bridge = (
                    province_max_uplift_m
                    * strength_scale
                    * w_bridge
                    * between_w
                )
            h_base = _polynomial_smooth_max(h_welt, h_bridge, 100.0)
            h_base = min(h_base, province_max_uplift_m)
            h_out = h_base
            if h_base > 0.0:
                relief = _njit_fbm_2d(
                    xw,
                    yw,
                    relief_perm,
                    province_relief_frequency,
                    3,
                    2.0,
                    0.5,
                )
                h_out = h_base * (
                    1.0 + province_relief_variation_frac * (2.0 * relief - 1.0)
                )
            h_out = max(0.0, min(h_out, province_max_uplift_m))
            province_out[row, col] = np.float32(h_out)


def _build_tectonic_province_field(
    spines: GeoDataFrame,
    grid_shape: tuple[int, int],
    geology_xy_resolution: int,
    geology_bbox: tuple[float, float, float, float],
    rng: np.random.Generator,
    province_half_width_m: float = 220_000.0,
    province_bridge_distance_m: float = 480_000.0,
    province_max_uplift_m: float = 1_200.0,
    province_welt_fraction: float = 0.35,
    province_warp_frequency: float = 1.5e-6,
    province_warp_amplitude_m: float = 80_000.0,
    province_relief_frequency: float = 3.5e-6,
    province_relief_variation_frac: float = 0.35,
    n_workers: int = 1,
    tile_size: int | None = None,
) -> NDArray[np.float32]:
    """
    Build a resolution-independent 2D intermontane plateau and crustal-welt field.

    Produces two physically distinct broad crustal thickening components in
    domain-warped 2D coordinates `(x_w, y_w)`, evaluated per pixel inside a
    pure-array `@njit(parallel=True)` tiled kernel (identical geometry at both
    5 km dev and 500 m production resolutions; strictly 2D `float32` RAM):
        1. **Broad Orogenic Welt** (`province_half_width_m`): wide crustal root
           thickening flanking every canonical master chain (`generation == 0`),
           weighted by chain `uplift_strength` and scaled by
           `province_welt_fraction * province_max_uplift_m`.
        2. **Intermontane Plateau Bridge** (`province_bridge_distance_m`):
           merges touching/end-to-end canonical arc segments within
           `_PROVINCE_ARC_MERGE_DIST_M` (`25 km`) via union-find so colinear
           segments of one tectonic arc never self-bridge into junction domes,
           then evaluates the two closest *distinct* chains `(d_1, d_2)`. Where
           `d_1 + d_2 <= province_bridge_distance_m`, weights the bridge by an
           opposite-direction cosine factor `between_w` (smoothstep on
           `-(dx1*dx2 + dy1*dy2) / (d1*d2)` over `[0.0, 0.65]`) so elevated
           plateaus form strictly *between* converging arcs, capped strictly at
           `<= province_max_uplift_m` (e.g., Anatolia-style uplands at
           `450–700 m`, never inflated above bounding chains).

    Both components are combined via smooth-maximum and modulated by
    low-frequency `_njit_fbm_2d` (3 octaves, `lacunarity=2.0`,
    `persistence=0.5`, remapped to `[0, 1]`; `province_relief_frequency`,
    `province_relief_variation_frac`) so plateaus carry realistic rolling
    upland basins and internal hills rather than flat tabletops.

    IMPLEMENTATION ARCHITECTURE:
        - Packs master-chain sample points with integer `chain_id` (grouped by
          `spine_name`) into CSR spatial bins (`_build_sample_bins`) per tile
          with halo `max(2 * province_half_width_m, province_bridge_distance_m)
          + province_warp_amplitude_m`.
        - Pure-array `@njit(parallel=True)` leaf kernel computes on-the-fly
          Perlin domain warp `(wx, wy)`, tracks the top-2 nearest distinct
          `chain_id` distances `(d_1, d_2)` in O(1) registers per pixel, and
          evaluates plateau relief without ever allocating full-grid float
          coordinate meshes.

    ARGS:
        spines (GeoDataFrame): Epoch mountain spine network (uses
            `generation == 0` master axes, `spine_name`, and `uplift_strength`).
        grid_shape (tuple[int, int]): Target `(height, width)` of the geology
            raster in pixels.
        geology_xy_resolution (int): Horizontal pixel size in meters.
        geology_bbox (tuple[float, float, float, float]): Geology raster extent
            `(minx, miny, maxx, maxy)` in CRS meters.
        rng (np.random.Generator): Seeded random generator for deterministic
            Perlin warp and internal plateau relief seeds.
        province_half_width_m (float): Lateral Gaussian/smoothstep half-width
            in meters for the broad crustal welt flanking each chain. Defaults
            to `220_000.0`.
        province_bridge_distance_m (float): Maximum sum-of-distances `d_1 + d_2`
            in meters between two distinct chains that bridges into an elevated
            intermontane plateau. Defaults to `480_000.0`.
        province_max_uplift_m (float): Peak baseline intermontane plateau
            uplift in meters before low-frequency relief modulation. Defaults
            to `1_200.0`.
        province_welt_fraction (float): Fraction in `[0.0, 1.0]` of
            `province_max_uplift_m` applied as broad single-chain crustal welt
            where no second chain bridges. Defaults to `0.35`.
        province_warp_frequency (float): Spatial frequency in cycles per meter
            for Perlin coordinate warping of province margins. Defaults to
            `1.5e-6`.
        province_warp_amplitude_m (float): Maximum coordinate warp in meters
            applied to province margins. Defaults to `80_000.0`.
        province_relief_frequency (float): Spatial frequency in cycles per
            meter for rolling internal plateau basins and hills. Defaults to
            `3.5e-6`.
        province_relief_variation_frac (float): Fractional relief modulation in
            `[0.0, 0.8]` around the plateau baseline (`0.0` = flat plateau).
            Defaults to `0.35`.
        n_workers (int): Number of Numba CPU threads (`>= 1`). Defaults to `1`.
        tile_size (int | None): Optional `(y, x)` tile edge length in pixels
            (`None` = single full-grid pass). Defaults to `None`.

    RETURNS:
        NDArray[np.float32]: 2D `float32` array of shape `(height, width)`
            giving broad crustal welt + intermontane plateau uplift in meters,
            strictly clamped to `[0.0, province_max_uplift_m]`.
    """
    ## 1. Validate grid_shape, resolutions, bbox, n_workers, tile_size, and positive widths/amplitudes
    ## 2. Extract generation == 0 master spines; assign contiguous integer chain_id by normalized
    ##    spine_name (fallback spine_id). Sample points along each master at spacing ~max(xy_res, 15_000 m)
    ##    into contiguous float32 arrays (sample_x, sample_y, sample_strength) + int32 sample_chain_id
    ## 3. Compute halo_m = max(2.0 * province_half_width_m, province_bridge_distance_m) + province_warp_amplitude_m
    ##    and prebuild CSR bin layout via _sample_bin_layout with bin_size_m = max(province_half_width_m, 100_000 m)
    ## 4. Derive deterministic integer noise seeds (seed_wx, seed_wy, seed_relief) from rng
    ## 5. For each tile (row0, row1, col0, col1) in _iter_xy_tiles(height, width, tile_size):
    ##      - Filter master samples to tile bounds + halo_m and build tile CSR bins (_build_sample_bins)
    ##      - Launch pure-array @njit(parallel=True) _province_tile_kernel across n_workers threads:
    ##          * For each pixel (r, c) in prange:
    ##              - Compute world (px, py) and on-the-fly _njit_fbm_2d warp (wx, wy)
    ##                (2 octaves, lacunarity=2.0, persistence=0.5) -> (xw, yw)
    ##              - Scan neighbor bins within search radius; track closest distance + strength
    ##                for the TWO nearest DISTINCT chain_ids: (d1, c1, s1) and (d2, c2, s2)
    ##              - Broad welt term:
    ##                  w_welt = exp(-(d1 / province_half_width_m)^2) * smoothstep_tail(d1, 1.5*hw, 2.0*hw)
    ##                  h_welt = province_max_uplift_m * province_welt_fraction * min(s1, 1.5) * w_welt
    ##              - Intermontane bridge term (only if a second distinct chain c2 was found):
    ##                  d_sum = d1 + d2
    ##                  w_bridge = smoothstep_tail(d_sum, 0.55 * bridge_dist, bridge_dist)
    ##                  h_bridge = province_max_uplift_m * sqrt(s1 * s2) * w_bridge
    ##              - Combine h_base = _polynomial_smooth_max(h_welt, h_bridge, k=150.0)
    ##              - If h_base > 0: evaluate _njit_fbm_2d internal relief (3 octaves, lacunarity=2.0,
    ##                persistence=0.5) in [0, 1] and modulate by 1.0 + variation_frac * (2.0 * fbm - 1.0)
    ##              - Write max(0.0, h_out) to province_uplift_m[r, c]
    ## 6. Return province_uplift_m (2D float32)
    _validate_n_workers_tile_size(n_workers, tile_size)
    height, width = _validate_geology_grid(
        grid_shape,
        geology_xy_resolution,
        geology_bbox,
    )
    _require_uplift_spine_schema(spines)
    if province_half_width_m <= 0.0 or province_bridge_distance_m <= 0.0:
        raise ValueError("province widths must be positive")
    if province_max_uplift_m < 0.0:
        raise ValueError("province_max_uplift_m must be >= 0")
    if province_welt_fraction < 0.0 or province_welt_fraction > 1.0:
        raise ValueError("province_welt_fraction must be in [0.0, 1.0]")
    if province_warp_frequency <= 0.0 or province_relief_frequency <= 0.0:
        raise ValueError("province frequencies must be > 0")
    if province_warp_amplitude_m < 0.0:
        raise ValueError("province_warp_amplitude_m must be >= 0")
    if (
        province_relief_variation_frac < 0.0
        or province_relief_variation_frac > 0.8
    ):
        raise ValueError("province_relief_variation_frac must be in [0.0, 0.8]")

    _configure_numba(n_workers)
    province_uplift_m = np.zeros((height, width), dtype=np.float32)
    masters = spines[spines["generation"] == 0].sort_values("spine_id")
    if masters.empty:
        return province_uplift_m

    master_entries: list[tuple[str, LineString, float]] = []
    chain_ids: dict[str, int] = {}
    for row in masters.itertuples(index=False):
        spine_id = int(row.spine_id)
        chain_key = _normalized_chain_key(row.spine_name, spine_id)
        if chain_key not in chain_ids:
            chain_ids[chain_key] = len(chain_ids)
        master_entries.append(
            (chain_key, _as_linestring(row.geometry), float(row.uplift_strength))
        )

    # Merge touching/end-to-end segments of the same tectonic arc (< 25 km) into
    # one chain_id so colinear arc segments never self-bridge into junction domes.
    n_chains = len(chain_ids)
    chain_parent = list(range(n_chains))

    def _find_chain(cid: int) -> int:
        while chain_parent[cid] != cid:
            chain_parent[cid] = chain_parent[chain_parent[cid]]
            cid = chain_parent[cid]
        return cid

    for i in range(len(master_entries)):
        key_i, geom_i, _ = master_entries[i]
        ci = chain_ids[key_i]
        for j in range(i + 1, len(master_entries)):
            key_j, geom_j, _ = master_entries[j]
            cj = chain_ids[key_j]
            if _find_chain(ci) == _find_chain(cj):
                continue
            if float(geom_i.distance(geom_j)) < _PROVINCE_ARC_MERGE_DIST_M:
                chain_parent[_find_chain(cj)] = _find_chain(ci)

    xs: list[float] = []
    ys: list[float] = []
    strengths: list[float] = []
    chains: list[int] = []
    sample_spacing_m = max(float(geology_xy_resolution), 15_000.0)
    for chain_key, line, strength in master_entries:
        chain_id = _find_chain(chain_ids[chain_key])
        for distance_m in _dense_spine_distances(
            float(line.length),
            sample_spacing_m,
        ):
            point = line.interpolate(float(distance_m))
            xs.append(float(point.x))
            ys.append(float(point.y))
            strengths.append(strength)
            chains.append(chain_id)
    sample_x = np.asarray(xs, dtype=np.float32)
    sample_y = np.asarray(ys, dtype=np.float32)
    sample_strength = np.asarray(strengths, dtype=np.float32)
    sample_chain = np.asarray(chains, dtype=np.int32)
    if sample_x.size == 0:
        return province_uplift_m

    halo_m = (
        max(2.0 * province_half_width_m, province_bridge_distance_m)
        + province_warp_amplitude_m
    )
    minx, miny, maxx, maxy = geology_bbox
    origin_x = minx - halo_m
    origin_y = miny - halo_m
    bin_size_m = max(province_half_width_m, 100_000.0)
    n_bins_x = max(1, math.ceil((maxx - minx + 2.0 * halo_m) / bin_size_m))
    n_bins_y = max(1, math.ceil((maxy - miny + 2.0 * halo_m) / bin_size_m))
    seed_wx = int(rng.integers(0, np.iinfo(np.int32).max))
    seed_wy = int(rng.integers(0, np.iinfo(np.int32).max))
    seed_relief = int(rng.integers(0, np.iinfo(np.int32).max))
    warp_perm_x = _permutation_table(seed_wx)
    warp_perm_y = _permutation_table(seed_wy)
    relief_perm = _permutation_table(seed_relief)
    for row0, row1, col0, col1 in _iter_xy_tiles(height, width, tile_size):
        tile_bounds = _tile_bounds_m(
            geology_bbox,
            geology_xy_resolution,
            row0,
            row1,
            col0,
            col1,
        )
        keep = _filter_samples_to_halo(sample_x, sample_y, tile_bounds, halo_m)
        tile_x = sample_x[keep]
        tile_y = sample_y[keep]
        tile_strength = sample_strength[keep]
        tile_chain = sample_chain[keep]
        if tile_x.size == 0:
            bin_offsets = np.zeros(n_bins_x * n_bins_y + 1, dtype=np.int32)
            bin_indices = np.zeros(0, dtype=np.int32)
        else:
            bin_offsets, bin_indices = _build_sample_bins(
                tile_x,
                tile_y,
                origin_x,
                origin_y,
                bin_size_m,
                n_bins_x,
                n_bins_y,
            )
        _province_tile_kernel(
            row0,
            col0,
            row1 - row0,
            col1 - col0,
            float(minx),
            float(maxy),
            float(geology_xy_resolution),
            tile_x,
            tile_y,
            tile_strength,
            tile_chain,
            bin_offsets,
            bin_indices,
            origin_x,
            origin_y,
            bin_size_m,
            n_bins_x,
            n_bins_y,
            halo_m,
            float(province_half_width_m),
            float(province_bridge_distance_m),
            float(province_max_uplift_m),
            float(province_welt_fraction),
            float(province_warp_frequency),
            float(province_warp_amplitude_m),
            float(province_relief_frequency),
            float(province_relief_variation_frac),
            warp_perm_x,
            warp_perm_y,
            relief_perm,
            province_uplift_m,
        )
    return province_uplift_m


def _build_nappe_displacement_field(
    spines: GeoDataFrame,
    vergence_x: NDArray[np.float32],
    vergence_y: NDArray[np.float32],
    grid_shape: tuple[int, int],
    geology_xy_resolution: int,
    geology_bbox: tuple[float, float, float, float],
    rng: np.random.Generator,
    nappe_offset_m: float = 90_000.0,
    nappe_belt_width_m: float = 220_000.0,
    nappe_wavelength_m: float = 55_000.0,
    nappe_amplitude_m: float = 450.0,
    nappe_shortening_m: float = 15_000.0,
    nappe_asymmetry: float = 0.35,
    nappe_perlin_frequency: float = 2.5e-6,
    nappe_perlin_warp_m: float = 45_000.0,
    nappe_patch_frequency: float = 1.8e-6,
    nappe_patch_threshold: float = 0.0,
    nappe_roughness_amplitude_m: float = 0.0,
    nappe_roughness_frequency: float = 2.5e-5,
    nappe_roughness_anisotropy: float = 3.5,
    n_workers: int = 1,
    tile_size: int | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """
    Build the thin-skinned foreland fold-and-thrust (nappe) displacement field.

    Computes 2D horizontal and vertical displacement arrays
    `(nappe_ux_m, nappe_uy_m, nappe_uz_m)` applied **only above the basal
    décollement surface** (typically the `-1,000` m basement–sediment contact)
    in the foreland zone running parallel to canonical collision axes
    (`generation == 0`). All fields remain strictly 2D `float32`.

    Signed foreland distance from the master axes is warped by low-frequency 2D
    Perlin noise (`perlin_noise_2d`) so nappe fold fronts curve into organic
    salients and recesses. Within the foreland belt
    `[nappe_offset_m, nappe_offset_m + nappe_belt_width_m]`, the cover buckles
    into asymmetric parallel anticlines (`nappe_wavelength_m`,
    `nappe_asymmetry`) whose amplitude tapers smoothly to zero at both belt
    margins, coupled with lateral foreland thrust shortening
    (`nappe_shortening_m`). Because deformation occurs strictly above the
    décollement, metamorphic basement stays undeformed underneath and the
    sedimentary cover is preserved and thickened across the nappe hills.

    IMPLEMENTATION ARCHITECTURE:
        - Distance-to-master and fold evaluation delegate to a pure-array Numba
          leaf kernel (`@njit(parallel=True)` with `prange` across `n_workers`
          threads) over contiguous master-spine sample arrays and Perlin tile
          values, keeping backend code isolated from GeoDataFrame prep.
        - Supports optional `(y, x)` spatial tiling (`tile_size`) with halo
          `nappe_offset_m + nappe_belt_width_m + nappe_perlin_warp_m`.

    ARGS:
        spines (GeoDataFrame): Epoch mountain spine network (uses
            `generation == 0` master axes and their `uplift_strength`).
        vergence_x (NDArray[np.float32]): 2D unit foreland-vergence x-component
            of shape `(height, width)` from `_build_spine_uplift_field`.
        vergence_y (NDArray[np.float32]): 2D unit foreland-vergence y-component
            of shape `(height, width)` from `_build_spine_uplift_field`.
        grid_shape (tuple[int, int]): Target `(height, width)` of the geology
            raster in pixels.
        geology_xy_resolution (int): Horizontal pixel size of the geology
            raster in meters.
        geology_bbox (tuple[float, float, float, float]): Geology raster extent
            `(minx, miny, maxx, maxy)` in CRS meters.
        rng (np.random.Generator): Seeded random generator for deterministic
            Perlin phase and fold offsets.
        nappe_offset_m (float): Distance in meters into the foreland from the
            master axis where the nappe belt begins. Defaults to `90_000.0`.
        nappe_belt_width_m (float): Width in meters of the foreland fold-and-
            thrust belt. Defaults to `220_000.0`.
        nappe_wavelength_m (float): Dominant spacing in meters between parallel
            nappe anticline crests. Defaults to `55_000.0`.
        nappe_amplitude_m (float): Peak vertical fold uplift in meters of the
            nappe hills (scaled by master `uplift_strength` and envelope).
            Defaults to `450.0`.
        nappe_shortening_m (float): Maximum horizontal foreland overthrust
            displacement in meters above the décollement. Defaults to
            `15_000.0`.
        nappe_asymmetry (float): Skew factor in `[0.0, 0.8]` steepening the
            foreland-facing limb of each nappe anticline (`0.0` = symmetric
            sine wave). Defaults to `0.35`.
        nappe_perlin_frequency (float): Spatial frequency in cycles per meter
            for warping nappe fronts into curved salients/recesses. Defaults to
            `2.5e-6`.
        nappe_perlin_warp_m (float): Maximum distance warp in meters applied to
            foreland distance via Perlin noise. Defaults to `45_000.0`.
        nappe_patch_frequency (float): [Planned] Spatial frequency in cycles
            per meter for the 2D Perlin patch mask in `[0, 1]` breaking nappes
            into discrete regional fold belts (Jura/Siwaliks). Defaults to
            `1.8e-6`.
        nappe_patch_threshold (float): [Planned] Threshold in `[0.0, 1.0)`
            controlling patch activation: `0.0` disables patching (`mask = 1.0`,
            continuous belt); `> 0.0` applies `smoothstep(t - 0.1, t + 0.1, val)`.
            Defaults to `0.0`.
        nappe_roughness_amplitude_m (float): [Planned] Amplitude in meters of
            2-octave strike-aligned ridged roughness added to `nappe_uz_m` only
            (clamped `uz >= 0`; leaves horizontal `(ux, uy)` smooth). `0.0`
            disables roughness. Defaults to `0.0`.
        nappe_roughness_frequency (float): [Planned] Spatial frequency in
            cycles per meter for nappe anticline roughness. Defaults to
            `2.5e-5`.
        nappe_roughness_anisotropy (float): [Planned] Along-strike vs.
            cross-strike stretch ratio (`>= 1.0`) breaking smooth nappe waves
            into elongated Jura/Siwalik fold ridges. Defaults to `3.5`.
        n_workers (int): Number of Numba CPU threads (`>= 1`) used by the leaf
            kernel. Defaults to `1`.
        tile_size (int | None): Optional `(y, x)` tile edge length in pixels
            for chunked evaluation (`None` = single full-grid pass). Defaults
            to `None`.

    RETURNS:
        tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
            `(nappe_ux_m, nappe_uy_m, nappe_uz_m)` arrays of shape
            `(height, width)` giving total epoch horizontal and vertical nappe
            displacements in meters above the décollement.

    RAISES:
        ValueError: If shapes mismatch, resolution/widths/wavelength are
            non-positive, `nappe_amplitude_m < 0`, `nappe_shortening_m < 0`,
            `nappe_asymmetry` is outside `[0.0, 0.8]`, `n_workers < 1`, or
            `tile_size < 1` (when provided).

    TESTS:
        - None (visual test by the user)
    """
    ## 1. Validate inputs, grid_shape, vergence array shapes, n_workers, tile_size, and nappe parameters
    ## 2. Pack generation == 0 master spine samples (x, y, foreland_nx, foreland_ny, uplift_strength,
    ##    phase_offset, sample_arc_m) into contiguous float32 NumPy arrays; draw perlin_seed,
    ##    patch_seed, roughness_seed from rng and phase_offset ~ Uniform(0, 2*pi) per master spine
    ## 3. Partition (height, width) into (y, x) tiles (single tile if tile_size is None)
    ##    and evaluate perlin_noise_2d per tile on tile coordinate grids (or on-the-fly via _njit_perlin_2d)
    ## 4. Invoke pure-array @njit(parallel=True) leaf kernel (using n_workers threads) to compute:
    ##      - Euclidean foreland distance d_master(y, x), sample_arc_m, uplift_strength, phase_offset
    ##      - d_warped = d_master + (2 * perlin - 1) * nappe_perlin_warp_m
    ##      - normalized belt position t = (d_warped - nappe_offset_m) / nappe_belt_width_m
    ##      - raised-sine (Hann) belt envelope E_belt(t) = sin(pi * t)**2 for 0 <= t <= 1 (0 outside)
    ##      - patch mask P: 1.0 if nappe_patch_threshold == 0.0 else
    ##          smoothstep(t_p - 0.1, t_p + 0.1, _njit_perlin_2d(px, py, nappe_patch_frequency, patch_perm))
    ##          (where _njit_perlin_2d is mapped to [0, 1]); combined envelope E = E_belt * P
    ##      - fold phase = (2 * pi / nappe_wavelength_m) * (d_warped - nappe_offset_m) + phase_offset
    ##      - asymmetric wavy fold profile F(phase) = 0.5 * (1.0 + sin(phase + nappe_asymmetry * sin(phase)))
    ##      - uz = uplift_strength * E * nappe_amplitude_m * F
    ##      - If nappe_roughness_amplitude_m > 0.0 and E > 0.0:
    ##          r = _njit_ridged_2d(sample_arc_m / nappe_roughness_anisotropy, d_warped,
    ##                              nappe_roughness_frequency, octaves=2, lacunarity=2.0, gain=0.5, sharpness=2.0)
    ##          uz = max(0.0, uz + E * nappe_roughness_amplitude_m * (2.0 * r - 1.0))
    ##      - nappe_uz_m = uz
    ##      - nappe_ux_m = uplift_strength * E * nappe_shortening_m * vergence_x  # smooth, no roughness
    ##      - nappe_uy_m = uplift_strength * E * nappe_shortening_m * vergence_y  # smooth, no roughness
    ## 5. Return (nappe_ux_m, nappe_uy_m, nappe_uz_m) as 2D float32 arrays
    _validate_n_workers_tile_size(n_workers, tile_size)
    height, width = _validate_geology_grid(
        grid_shape,
        geology_xy_resolution,
        geology_bbox,
    )
    _require_uplift_spine_schema(spines)
    if vergence_x.shape != (height, width) or vergence_y.shape != (height, width):
        raise ValueError("vergence arrays must match grid_shape")
    if nappe_offset_m < 0.0:
        raise ValueError("nappe_offset_m must be non-negative")
    if nappe_belt_width_m <= 0.0 or nappe_wavelength_m <= 0.0:
        raise ValueError("nappe belt width and wavelength must be positive")
    if nappe_amplitude_m < 0.0 or nappe_shortening_m < 0.0:
        raise ValueError("nappe amplitude and shortening must be non-negative")
    if nappe_asymmetry < 0.0 or nappe_asymmetry > 0.8:
        raise ValueError("nappe_asymmetry must be in [0.0, 0.8]")
    if nappe_perlin_frequency < 0.0 or nappe_perlin_warp_m < 0.0:
        raise ValueError("nappe Perlin frequency and warp must be non-negative")

    _configure_numba(n_workers)
    nappe_ux_m = np.zeros((height, width), dtype=np.float32)
    nappe_uy_m = np.zeros((height, width), dtype=np.float32)
    nappe_uz_m = np.zeros((height, width), dtype=np.float32)

    master_spines = spines[spines["generation"] == 0]
    if master_spines.empty:
        return nappe_ux_m, nappe_uy_m, nappe_uz_m

    vergence_of = _infer_master_vergence_from_field(
        spines,
        vergence_x,
        vergence_y,
        geology_xy_resolution,
        geology_bbox,
    )
    (
        sample_x,
        sample_y,
        sample_nx,
        sample_ny,
        sample_strength,
        sample_phase,
        sample_arc,
    ) = _pack_master_nappe_samples(
        spines,
        geology_xy_resolution,
        rng,
        vergence_of,
    )
    perlin_seed = int(rng.integers(0, np.iinfo(np.int32).max))
    patch_seed = int(rng.integers(0, np.iinfo(np.int32).max))
    roughness_seed = int(rng.integers(0, np.iinfo(np.int32).max))
    patch_perm = _permutation_table(patch_seed)
    roughness_perms = _stack_perm_tables(roughness_seed, 2)
    if sample_x.size == 0:
        return nappe_ux_m, nappe_uy_m, nappe_uz_m

    halo_m = nappe_offset_m + nappe_belt_width_m + nappe_perlin_warp_m
    search_cutoff_m = halo_m + float(geology_xy_resolution)
    origin_x, origin_y, bin_size_m, n_bins_x, n_bins_y = _sample_bin_layout(
        geology_bbox,
        halo_m,
        search_cutoff_m,
    )
    minx, _miny, _maxx, maxy = geology_bbox
    for row0, row1, col0, col1 in _iter_xy_tiles(height, width, tile_size):
        tile_bounds = _tile_bounds_m(
            geology_bbox,
            geology_xy_resolution,
            row0,
            row1,
            col0,
            col1,
        )
        keep = _filter_samples_to_halo(
            sample_x,
            sample_y,
            tile_bounds,
            halo_m,
        )
        tile_x = sample_x[keep]
        tile_y = sample_y[keep]
        tile_nx = sample_nx[keep]
        tile_ny = sample_ny[keep]
        tile_strength = sample_strength[keep]
        tile_phase = sample_phase[keep]
        tile_arc = sample_arc[keep]
        if tile_x.size == 0:
            bin_offsets = np.zeros(n_bins_x * n_bins_y + 1, dtype=np.int32)
            bin_indices = np.zeros(0, dtype=np.int32)
        else:
            bin_offsets, bin_indices = _build_sample_bins(
                tile_x,
                tile_y,
                origin_x,
                origin_y,
                bin_size_m,
                n_bins_x,
                n_bins_y,
            )
        grid_x, grid_y = _tile_coordinate_grid(
            float(minx),
            float(maxy),
            float(geology_xy_resolution),
            row0,
            row1,
            col0,
            col1,
        )
        perlin_tile = perlin_noise_2d(
            (grid_x * np.float32(nappe_perlin_frequency)).astype(np.float32),
            (grid_y * np.float32(nappe_perlin_frequency)).astype(np.float32),
            perlin_seed,
        )
        _nappe_tile_kernel(
            row0,
            col0,
            row1 - row0,
            col1 - col0,
            float(minx),
            float(maxy),
            float(geology_xy_resolution),
            tile_x,
            tile_y,
            tile_nx,
            tile_ny,
            tile_strength,
            tile_phase,
            tile_arc,
            bin_offsets,
            bin_indices,
            origin_x,
            origin_y,
            bin_size_m,
            n_bins_x,
            n_bins_y,
            search_cutoff_m,
            perlin_tile,
            vergence_x,
            vergence_y,
            float(nappe_offset_m),
            float(nappe_belt_width_m),
            float(nappe_wavelength_m),
            float(nappe_amplitude_m),
            float(nappe_shortening_m),
            float(nappe_asymmetry),
            float(nappe_perlin_warp_m),
            float(nappe_patch_frequency),
            float(nappe_patch_threshold),
            patch_perm,
            float(nappe_roughness_amplitude_m),
            float(nappe_roughness_frequency),
            float(nappe_roughness_anisotropy),
            roughness_perms,
            nappe_ux_m,
            nappe_uy_m,
            nappe_uz_m,
        )
    return nappe_ux_m, nappe_uy_m, nappe_uz_m


def _advect_geology_step(
    geology_volume: NDArray[np.uint8],
    step_uplift_m: NDArray[np.float32],
    vergence_x: NDArray[np.float32],
    vergence_y: NDArray[np.float32],
    step_nappe_ux_m: NDArray[np.float32],
    step_nappe_uy_m: NDArray[np.float32],
    step_nappe_uz_m: NDArray[np.float32],
    geology_xy_resolution: int,
    geology_z_resolution: int,
    thrust_dip_deg: float = 35.0,
    decollement_elevation_m: float = -1_000.0,
    core_pierce_threshold_m: float = 2_500.0,
    cover_thinning_factor: float = 0.35,
    cumulative_uplift_m: NDArray[np.float32] | None = None,
    n_workers: int = 1,
    tile_size: int | None = None,
) -> NDArray[np.uint8]:
    """
    Apply one incremental 3D semi-Lagrangian backward-advection tectonic step.

    Warps the `(n_z, height, width)` `uint8` geology volume deterministically
    by tracing each output voxel `(z, y, x)` backward along the combined
    deep-seated thrust-ramp and thin-skinned nappe displacement field to sample
    its source rock code from `geology_volume`:
        - Deep-seated orogenic uplift moves voxels upward by `du_z` and
          laterally toward the foreland by `du_z / tan(thrust_dip_deg)` along
          `(vergence_x, vergence_y)`, creating dipping thrust ramps and
          asymmetric mountain cores.
        - Above `core_pierce_threshold_m` (tracked via `cumulative_uplift_m`),
          an optional vertical velocity gradient (`cover_thinning_factor`) lets
          deep metamorphic basement rise slightly faster than the brittle
          sedimentary roof, thinning and piercing the cover at high-uplift
          cores while preserving cover on low-uplift spurs.
        - Strictly above `decollement_elevation_m` (`z_m > decollement_elevation_m`),
          the thin-skinned nappe displacement `(step_nappe_ux_m, step_nappe_uy_m,
          step_nappe_uz_m)` is added so foreland sedimentary cover folds and
          overthrusts without disturbing the metamorphic basement below.

    Boundary conditions guarantee zero voids and crisp categorical rock codes:
    source coordinates with `z_src < 0` sample metamorphic basement (`2`),
    `z_src >= n_z` sample air (`0`), and horizontal indices clamp to grid
    edges.

    IMPLEMENTATION ARCHITECTURE:
        - Delegates the inner `(z, y, x)` pull-warp to a pure-array Numba leaf
          kernel (`@njit(parallel=True)` with `prange` across `y` rows on
          `n_workers` threads) taking only contiguous NumPy arrays and scalars.
        - Never materializes 3D `float32` coordinate or displacement arrays:
          all input fields are 2D `float32` and `z`-dependent terms are
          computed on the fly inside the kernel so 15 GB production volumes
          require only the input/output `uint8` buffers.
        - Supports optional `(y, x)` spatial tiling (`tile_size`) with a
          horizontal halo derived from max per-step horizontal displacement so
          500 m production runs can later stream across host RAM or split
          across multiple GPUs without rewriting the algorithm.

    ARGS:
        geology_volume (NDArray[np.uint8]): Current 3D geology array of shape
            `(n_z, height, width)`.
        step_uplift_m (NDArray[np.float32]): Vertical orogenic uplift increment
            in meters for this step, shape `(height, width)`.
        vergence_x (NDArray[np.float32]): Unit foreland-vergence x-component,
            shape `(height, width)`.
        vergence_y (NDArray[np.float32]): Unit foreland-vergence y-component,
            shape `(height, width)`.
        step_nappe_ux_m (NDArray[np.float32]): Foreland nappe x-displacement
            increment in meters (above décollement), shape `(height, width)`.
        step_nappe_uy_m (NDArray[np.float32]): Foreland nappe y-displacement
            increment in meters (above décollement), shape `(height, width)`.
        step_nappe_uz_m (NDArray[np.float32]): Foreland nappe vertical uplift
            increment in meters (above décollement), shape `(height, width)`.
        geology_xy_resolution (int): Horizontal pixel size in meters.
        geology_z_resolution (int): Vertical slice thickness in meters.
        thrust_dip_deg (float): Dip angle in `(5.0, 90.0]` degrees of the
            orogenic thrust ramp (`90.0` = purely vertical uplift, lower values
            produce stronger asymmetric foreland overhang). Defaults to `35.0`.
        decollement_elevation_m (float): Elevation in meters relative to datum
            of the basal nappe detachment surface (typically `-1_000.0`).
            Defaults to `-1_000.0`.
        core_pierce_threshold_m (float): Cumulative uplift in meters above
            which differential basement extrusion begins thinning the overlying
            cover. Defaults to `2_500.0`.
        cover_thinning_factor (float): Strength in `[0.0, 1.0)` of vertical
            cover thinning above `core_pierce_threshold_m` (`0.0` disables
            tectonic cover thinning, relying purely on erosion/talus for
            unroofing). Defaults to `0.35`.
        cumulative_uplift_m (NDArray[np.float32] | None): Optional cumulative
            orogenic uplift array of shape `(height, width)` reached so far
            across prior steps (used to trigger `core_pierce_threshold_m`).
            Defaults to `None` (uses `step_uplift_m`).
        n_workers (int): Number of Numba CPU threads (`>= 1`) used by the leaf
            kernel. Defaults to `1`.
        tile_size (int | None): Optional `(y, x)` tile edge length in pixels
            for chunked haloed advection (`None` = single full-grid pass).
            Defaults to `None`.

    RETURNS:
        NDArray[np.uint8]: Newly advected 3D geology volume of shape
            `(n_z, height, width)` with rock codes in `{0, 1, 2, 3, 4}`.

    RAISES:
        ValueError: If `geology_volume` is not 3D, 2D field shapes do not match
            `(height, width)`, resolutions are `<= 0`, `thrust_dip_deg` is
            outside `(5.0, 90.0]`, `cover_thinning_factor` is outside
            `[0.0, 1.0)`, `n_workers < 1`, or `tile_size < 1` (when provided).

    TESTS:
        - None (visual test by the user)
    """
    ## 1. Validate 3D volume shape, matching 2D field shapes, resolutions, n_workers, tile_size,
    ##    and dip/thinning bounds
    ## 2. Allocate output array out_vol = np.empty_like(geology_volume) (no 3D float32 arrays)
    ## 3. Compute thrust horizontal coupling ratio = 1.0 / tan(radians(thrust_dip_deg)),
    ##    1D slice base elevations z_m[k] = k * geology_z_resolution - _GEOLOGY_DATUM_OFFSET_M,
    ##    and tile halo_px = ceil(max_horizontal_displacement_m / geology_xy_resolution) + 1
    ## 4. Partition (height, width) into (y, x) tiles (single tile if tile_size is None)
    ## 5. For each tile (with read halo on geology_volume), invoke pure-array @njit(parallel=True)
    ##    leaf kernel (configured for n_workers threads, prange over tile rows y):
    ##      - For each output voxel (k, y, x):
    ##          - Base thrust displacement from 2D fields:
    ##              du_z = step_uplift_m[y, x]
    ##              du_x = du_z * thrust_ratio * vergence_x[y, x]
    ##              du_y = du_z * thrust_ratio * vergence_y[y, x]
    ##          - If cover_thinning_factor > 0 and cumulative_uplift[y, x] > core_pierce_threshold_m
    ##            and z_m[k] > decollement_elevation_m:
    ##              alpha = 1.0 - cover_thinning_factor * clip((z_m[k] - decollement_elevation_m) / 5_000.0, 0.0, 1.0)
    ##              du_z = du_z * alpha   # basement rises at full speed while overlying cover lags and thins
    ##          - If z_m[k] > decollement_elevation_m:
    ##              add thin-skinned nappe displacement (step_nappe_ux_m, step_nappe_uy_m, step_nappe_uz_m)
    ##          - Trace backward to source index (north-up raster: +du_x = east/+col, +du_y = north/-row):
    ##              k_src = round(k - du_z / geology_z_resolution)
    ##              y_src = clip(round(y + du_y / geology_xy_resolution), 0, height - 1)
    ##              x_src = clip(round(x - du_x / geology_xy_resolution), 0, width - 1)
    ##          - Sample with boundary conditions:
    ##              if k_src < 0: out_vol[k, y, x] = _ROCK_METAMORPHIC (2)
    ##              elif k_src >= n_z: out_vol[k, y, x] = _ROCK_AIR (0)
    ##              else: out_vol[k, y, x] = geology_volume[k_src, y_src, x_src]
    ## 6. Return out_vol
    _validate_n_workers_tile_size(n_workers, tile_size)
    if geology_volume.ndim != 3:
        raise ValueError("geology_volume must be 3D")
    _n_z, height, width = geology_volume.shape
    field_shape = (height, width)
    fields = (
        step_uplift_m,
        vergence_x,
        vergence_y,
        step_nappe_ux_m,
        step_nappe_uy_m,
        step_nappe_uz_m,
    )
    if any(field.shape != field_shape for field in fields):
        raise ValueError("2D field shapes must match geology_volume")
    if cumulative_uplift_m is None:
        cumulative = np.asarray(step_uplift_m, dtype=np.float32)
    else:
        if cumulative_uplift_m.shape != field_shape:
            raise ValueError("cumulative_uplift_m must match geology_volume")
        cumulative = np.asarray(cumulative_uplift_m, dtype=np.float32)
    if geology_xy_resolution <= 0 or geology_z_resolution <= 0:
        raise ValueError("geology resolutions must be positive")
    if thrust_dip_deg <= 5.0 or thrust_dip_deg > 90.0:
        raise ValueError("thrust_dip_deg must be in (5.0, 90.0]")
    if cover_thinning_factor < 0.0 or cover_thinning_factor >= 1.0:
        raise ValueError("cover_thinning_factor must be in [0.0, 1.0)")

    _configure_numba(n_workers)
    out_vol = np.empty_like(geology_volume)
    thrust_ratio = 1.0 / math.tan(math.radians(thrust_dip_deg))
    z_base_m = _slice_base_elevations(_n_z, geology_z_resolution)
    max_thrust_m = float(np.max(np.abs(step_uplift_m))) * thrust_ratio
    max_nappe_m = float(
        np.max(np.hypot(step_nappe_ux_m, step_nappe_uy_m))
    )
    halo_px = (
        math.ceil((max_thrust_m + max_nappe_m) / geology_xy_resolution) + 1
    )
    volume_in = np.ascontiguousarray(geology_volume, dtype=np.uint8)
    for row0, row1, col0, col1 in _iter_xy_tiles(height, width, tile_size):
        halo_row0 = max(0, row0 - halo_px)
        halo_row1 = min(height, row1 + halo_px)
        halo_col0 = max(0, col0 - halo_px)
        halo_col1 = min(width, col1 + halo_px)
        halo_volume = np.ascontiguousarray(
            volume_in[:, halo_row0:halo_row1, halo_col0:halo_col1]
        )
        _advect_tile_kernel(
            halo_volume,
            out_vol,
            np.ascontiguousarray(step_uplift_m, dtype=np.float32),
            np.ascontiguousarray(vergence_x, dtype=np.float32),
            np.ascontiguousarray(vergence_y, dtype=np.float32),
            np.ascontiguousarray(step_nappe_ux_m, dtype=np.float32),
            np.ascontiguousarray(step_nappe_uy_m, dtype=np.float32),
            np.ascontiguousarray(step_nappe_uz_m, dtype=np.float32),
            np.ascontiguousarray(cumulative, dtype=np.float32),
            np.ascontiguousarray(z_base_m, dtype=np.float32),
            row0,
            row1,
            col0,
            col1,
            halo_row0,
            halo_col0,
            height,
            width,
            float(geology_xy_resolution),
            float(geology_z_resolution),
            float(thrust_ratio),
            float(decollement_elevation_m),
            float(core_pierce_threshold_m),
            float(cover_thinning_factor),
            _COVER_THINNING_DEPTH_M,
            _ROCK_AIR,
            _ROCK_METAMORPHIC,
        )
    return np.asarray(out_vol, dtype=np.uint8)


def _apply_talus_sloughing(
    geology_volume: NDArray[np.uint8],
    geology_xy_resolution: int,
    geology_z_resolution: int,
    critical_slope_deg: float = 32.0,
    max_relaxation_passes: int = 3,
    deposit_regolith: bool = True,
    n_workers: int = 1,
    tile_size: int | None = None,
) -> NDArray[np.uint8]:
    """
    Relax over-steepened mountain flanks via critical-slope talus sloughing.

    Complements tectonic advection by stripping unstable top voxel(s) wherever
    local surface slope exceeds `critical_slope_deg` and optionally depositing
    slumped debris downslope as regolith (`4`). Steep high-uplift cores shed
    their sedimentary cap down onto adjacent foothills—reinforcing natural
    basement exposure on steep summits—while gentle low-uplift spurs and wavy
    nappes remain below the critical angle and retain their original surface
    cover intact.

    IMPLEMENTATION ARCHITECTURE:
        - Extracts a 2D `int16` surface-top index map `top_k` (never allocates
          3D float arrays) via a pure-array Numba leaf kernel (`@njit(parallel=True)`
          with `prange` on `n_workers` threads).
        - Runs deterministic double-buffered cellular relaxation sweeps in a
          pure-array leaf kernel (halo width `max_relaxation_passes` when
          `tile_size` is set) so future GPU/ROCm substitution is isolated to
          the leaf kernel.

    ARGS:
        geology_volume (NDArray[np.uint8]): 3D geology array of shape
            `(n_z, height, width)`.
        geology_xy_resolution (int): Horizontal pixel size in meters.
        geology_z_resolution (int): Vertical slice thickness in meters.
        critical_slope_deg (float): Angle of repose / critical failure slope in
            `(0.0, 90.0)` degrees above which surface voxels slough downhill.
            Defaults to `32.0`.
        max_relaxation_passes (int): Maximum cellular relaxation sweeps per
            tectonic step (`>= 0`). `0` disables sloughing. Defaults to `3`.
        deposit_regolith (bool): If `True`, slumped voxels are deposited on the
            steepest downslope neighbor as regolith (`4`); if `False`, stripped
            material is removed cleanly (mass-wasting export). Defaults to
            `True`.
        n_workers (int): Number of Numba CPU threads (`>= 1`) used by the leaf
            kernels. Defaults to `1`.
        tile_size (int | None): Optional `(y, x)` tile edge length in pixels
            for chunked haloed relaxation (`None` = single full-grid pass).
            Defaults to `None`.

    RETURNS:
        NDArray[np.uint8]: Updated 3D `uint8` geology volume of shape
            `(n_z, height, width)`.

    RAISES:
        ValueError: If `geology_volume` is not 3D, resolutions are `<= 0`,
            `critical_slope_deg` is outside `(0.0, 90.0)`,
            `max_relaxation_passes < 0`, `n_workers < 1`, or `tile_size < 1`
            (when provided).

    TESTS:
        - None (visual test by the user)
    """
    ## 1. Validate volume dimensions, resolutions, critical_slope_deg, max_relaxation_passes,
    ##    n_workers, and tile_size
    ## 2. If max_relaxation_passes == 0: return geology_volume.copy()
    ## 3. Compute max_dz_slices = floor((geology_xy_resolution * tan(radians(critical_slope_deg))) / geology_z_resolution)
    ## 4. Extract 2D int16 surface-top z-index map top_k[y, x] via pure-array @njit(parallel=True) kernel
    ##    (highest k with geology_volume[k, y, x] != 0, or -1 for all-air columns)
    ## 5. Partition into (y, x) tiles with halo = max_relaxation_passes (single tile if tile_size is None)
    ## 6. For _pass in range(max_relaxation_passes):
    ##      - Run pure-array leaf kernel (n_workers threads) to find columns (y, x) whose height
    ##        difference to their lowest 8-connected neighbor exceeds max_dz_slices
    ##      - Strip top voxel(s) (set to _ROCK_AIR = 0) and decrement top_k[y, x]
    ##      - If deposit_regolith: place _ROCK_REGOLITH (4) atop the steepest downslope neighbor
    ##        (capped below n_z) and increment its top_k
    ##      - Stop early if no column exceeded critical_slope_deg
    ## 7. Return updated geology volume
    _validate_n_workers_tile_size(n_workers, tile_size)
    if geology_volume.ndim != 3:
        raise ValueError("geology_volume must be 3D")
    if geology_xy_resolution <= 0 or geology_z_resolution <= 0:
        raise ValueError("geology resolutions must be positive")
    if critical_slope_deg <= 0.0 or critical_slope_deg >= 90.0:
        raise ValueError("critical_slope_deg must be in (0.0, 90.0)")
    if max_relaxation_passes < 0:
        raise ValueError("max_relaxation_passes must be >= 0")
    if max_relaxation_passes == 0:
        return geology_volume.copy()

    _configure_numba(n_workers)
    updated = np.ascontiguousarray(geology_volume.copy(), dtype=np.uint8)
    _n_z, height, width = updated.shape
    max_dz_slices = math.floor(
        (
            geology_xy_resolution
            * math.tan(math.radians(critical_slope_deg))
        )
        / geology_z_resolution
    )
    top_k = np.empty((height, width), dtype=np.int16)
    _extract_top_k_kernel(updated, top_k, _ROCK_AIR)
    unstable = np.zeros((height, width), dtype=np.uint8)
    dest_row = np.full((height, width), -1, dtype=np.int32)
    dest_col = np.full((height, width), -1, dtype=np.int32)
    halo = max_relaxation_passes
    for _pass in range(max_relaxation_passes):
        unstable.fill(0)
        dest_row.fill(-1)
        dest_col.fill(-1)
        for row0, row1, col0, col1 in _iter_xy_tiles(height, width, tile_size):
            mark_row0 = max(0, row0 - halo)
            mark_row1 = min(height, row1 + halo)
            mark_col0 = max(0, col0 - halo)
            mark_col1 = min(width, col1 + halo)
            _talus_mark_kernel(
                top_k,
                unstable,
                dest_row,
                dest_col,
                max_dz_slices,
                mark_row0,
                mark_row1,
                mark_col0,
                mark_col1,
            )
        if int(np.count_nonzero(unstable)) == 0:
            break
        _talus_apply_kernel(
            updated,
            top_k,
            unstable,
            dest_row,
            dest_col,
            0,
            height,
            0,
            width,
            1 if deposit_regolith else 0,
            _ROCK_AIR,
            _ROCK_REGOLITH,
        )
    return updated


######################################################################################################
##### FLUVIAL EROSION & DRAINAGE (IMPLICIT GRIDDED FLOW ACCUMULATION)
######################################################################################################

_D8_DROW = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int32)
_D8_DCOL = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int32)
_FLOOD_PERTURB_M = 1.0
_FLOOD_PERTURB_SEED = 1701
_D8_SLOPE_JITTER = 0.08
_D8_JITTER_SEED = 2903
_DEFAULT_EROSION_K: dict[int, float] = {
    0: 0.0,
    1: 2.5,
    2: 0.4,
    3: 0.8,
    4: 5.0,
}


@njit()
def _heap_less(
    elev_a: float,
    idx_a: int,
    elev_b: float,
    idx_b: int,
) -> bool:
    if elev_a < elev_b:
        return True
    if elev_a > elev_b:
        return False
    return idx_a < idx_b


@njit()
def _min_heap_push(
    heap_elev: NDArray[np.float32],
    heap_idx: NDArray[np.int32],
    size: int,
    elev: float,
    idx: int,
) -> int:
    heap_elev[size] = np.float32(elev)
    heap_idx[size] = idx
    cursor = size
    while cursor > 0:
        parent = (cursor - 1) // 2
        if not _heap_less(
            float(heap_elev[cursor]),
            int(heap_idx[cursor]),
            float(heap_elev[parent]),
            int(heap_idx[parent]),
        ):
            break
        tmp_elev = heap_elev[parent]
        tmp_idx = heap_idx[parent]
        heap_elev[parent] = heap_elev[cursor]
        heap_idx[parent] = heap_idx[cursor]
        heap_elev[cursor] = tmp_elev
        heap_idx[cursor] = tmp_idx
        cursor = parent
    return size + 1


@njit()
def _min_heap_pop(
    heap_elev: NDArray[np.float32],
    heap_idx: NDArray[np.int32],
    size: int,
) -> tuple[int, float, int]:
    out_elev = float(heap_elev[0])
    out_idx = int(heap_idx[0])
    size -= 1
    if size > 0:
        heap_elev[0] = heap_elev[size]
        heap_idx[0] = heap_idx[size]
        cursor = 0
        while True:
            left = 2 * cursor + 1
            right = left + 1
            smallest = cursor
            if left < size and _heap_less(
                float(heap_elev[left]),
                int(heap_idx[left]),
                float(heap_elev[smallest]),
                int(heap_idx[smallest]),
            ):
                smallest = left
            if right < size and _heap_less(
                float(heap_elev[right]),
                int(heap_idx[right]),
                float(heap_elev[smallest]),
                int(heap_idx[smallest]),
            ):
                smallest = right
            if smallest == cursor:
                break
            tmp_elev = heap_elev[cursor]
            tmp_idx = heap_idx[cursor]
            heap_elev[cursor] = heap_elev[smallest]
            heap_idx[cursor] = heap_idx[smallest]
            heap_elev[smallest] = tmp_elev
            heap_idx[smallest] = tmp_idx
            cursor = smallest
    return size, out_elev, out_idx


@njit()
def _priority_flood_kernel(
    surface_flat: NDArray[np.float32],
    sink_flat: NDArray[np.bool_],
    height: int,
    width: int,
    drow: NDArray[np.int32],
    dcol: NDArray[np.int32],
    z_fill: NDArray[np.float32],
    flood_dir: NDArray[np.int32],
    flood_order: NDArray[np.int32],
    heap_elev: NDArray[np.float32],
    heap_idx: NDArray[np.int32],
) -> int:
    n_cells = height * width
    closed = np.zeros(n_cells, dtype=np.uint8)
    size = 0
    order_count = 0
    for idx in range(n_cells):
        z_fill[idx] = surface_flat[idx]
        flood_dir[idx] = -1
        if sink_flat[idx]:
            closed[idx] = 1
            size = _min_heap_push(
                heap_elev,
                heap_idx,
                size,
                float(surface_flat[idx]),
                idx,
            )
    while size > 0:
        size, flood_elev, cell = _min_heap_pop(heap_elev, heap_idx, size)
        flood_order[order_count] = cell
        order_count += 1
        row = cell // width
        col = cell - row * width
        for neigh in range(8):
            n_row = row + int(drow[neigh])
            n_col = col + int(dcol[neigh])
            if n_row < 0 or n_row >= height or n_col < 0 or n_col >= width:
                continue
            n_idx = n_row * width + n_col
            if closed[n_idx] == 1:
                continue
            closed[n_idx] = 1
            neighbor_z = float(surface_flat[n_idx])
            filled = max(flood_elev, neighbor_z)
            z_fill[n_idx] = np.float32(filled)
            flood_dir[n_idx] = cell
            size = _min_heap_push(
                heap_elev,
                heap_idx,
                size,
                filled,
                n_idx,
            )
    return order_count


@njit()
def _label_depressions_kernel(
    surface_flat: NDArray[np.float32],
    z_fill: NDArray[np.float32],
    sink_flat: NDArray[np.bool_],
    height: int,
    width: int,
    drow: NDArray[np.int32],
    dcol: NDArray[np.int32],
    labels: NDArray[np.int32],
) -> int:
    n_cells = height * width
    for idx in range(n_cells):
        labels[idx] = -1
    next_label = 0
    stack = np.empty(n_cells, dtype=np.int32)
    for start in range(n_cells):
        if sink_flat[start] or labels[start] >= 0:
            continue
        if float(z_fill[start]) <= float(surface_flat[start]) + 1.0e-6:
            continue
        stack_size = 1
        stack[0] = start
        labels[start] = next_label
        while stack_size > 0:
            stack_size -= 1
            cell = int(stack[stack_size])
            row = cell // width
            col = cell - row * width
            for neigh in range(8):
                n_row = row + int(drow[neigh])
                n_col = col + int(dcol[neigh])
                if n_row < 0 or n_row >= height or n_col < 0 or n_col >= width:
                    continue
                n_idx = n_row * width + n_col
                if sink_flat[n_idx] or labels[n_idx] >= 0:
                    continue
                if float(z_fill[n_idx]) <= float(surface_flat[n_idx]) + 1.0e-6:
                    continue
                labels[n_idx] = next_label
                stack[stack_size] = n_idx
                stack_size += 1
        next_label += 1
    return next_label


@njit()
def _basin_reflood_kernel(
    surface_flat: NDArray[np.float32],
    labels: NDArray[np.int32],
    basin_label: int,
    pit_idx: int,
    height: int,
    width: int,
    drow: NDArray[np.int32],
    dcol: NDArray[np.int32],
    flood_dir: NDArray[np.int32],
    z_work_flat: NDArray[np.float32],
    heap_elev: NDArray[np.float32],
    heap_idx: NDArray[np.int32],
) -> None:
    n_cells = height * width
    closed = np.zeros(n_cells, dtype=np.uint8)
    size = 0
    closed[pit_idx] = 1
    flood_dir[pit_idx] = -1
    z_work_flat[pit_idx] = surface_flat[pit_idx]
    size = _min_heap_push(
        heap_elev,
        heap_idx,
        size,
        float(surface_flat[pit_idx]),
        pit_idx,
    )
    while size > 0:
        size, flood_elev, cell = _min_heap_pop(heap_elev, heap_idx, size)
        parent_z = float(z_work_flat[cell])
        step = max(1.0e-4, abs(parent_z) * 2.5e-7)
        row = cell // width
        col = cell - row * width
        for neigh in range(8):
            n_row = row + int(drow[neigh])
            n_col = col + int(dcol[neigh])
            if n_row < 0 or n_row >= height or n_col < 0 or n_col >= width:
                continue
            n_idx = n_row * width + n_col
            if labels[n_idx] != basin_label or closed[n_idx] == 1:
                continue
            closed[n_idx] = 1
            neighbor_z = float(surface_flat[n_idx])
            filled = max(flood_elev, neighbor_z)
            graded = max(filled, parent_z + step)
            z_work_flat[n_idx] = np.float32(graded)
            flood_dir[n_idx] = cell
            size = _min_heap_push(
                heap_elev,
                heap_idx,
                size,
                filled,
                n_idx,
            )


@njit(parallel=True)
def _d8_receivers_kernel(
    surface_m: NDArray[np.float32],
    sink_mask: NDArray[np.bool_],
    flood_dir: NDArray[np.int32],
    cell_size_m: float,
    drow: NDArray[np.int32],
    dcol: NDArray[np.int32],
    receiver_idx: NDArray[np.int32],
    receiver_dist_m: NDArray[np.float32],
) -> None:
    height, width = surface_m.shape
    diag = cell_size_m * math.sqrt(2.0)
    for row in prange(height):
        for col in range(width):
            idx = row * width + col
            if sink_mask[row, col]:
                receiver_idx[row, col] = -1
                receiver_dist_m[row, col] = np.float32(0.0)
                continue
            z_here = float(surface_m[row, col])
            best_slope = 0.0
            best_idx = -1
            best_dist = 0.0
            for neigh in range(8):
                n_row = row + int(drow[neigh])
                n_col = col + int(dcol[neigh])
                if n_row < 0 or n_row >= height or n_col < 0 or n_col >= width:
                    continue
                dist = (
                    diag
                    if drow[neigh] != 0 and dcol[neigh] != 0
                    else cell_size_m
                )
                slope = (z_here - float(surface_m[n_row, n_col])) / dist
                if slope > 0.0:
                    slope = slope * (
                        1.0
                        + _D8_SLOPE_JITTER
                        * (
                            2.0
                            * _njit_hash01(row, col, _D8_JITTER_SEED + neigh)
                            - 1.0
                        )
                    )
                n_idx = n_row * width + n_col
                if slope > best_slope or (
                    slope == best_slope
                    and best_idx >= 0
                    and n_idx < best_idx
                    and slope > 0.0
                ):
                    best_slope = slope
                    best_idx = n_idx
                    best_dist = dist
            if best_slope <= 0.0:
                parent = int(flood_dir[idx])
                if parent < 0:
                    receiver_idx[row, col] = -1
                    receiver_dist_m[row, col] = np.float32(0.0)
                else:
                    p_row = parent // width
                    p_col = parent - p_row * width
                    dist = (
                        diag
                        if p_row != row and p_col != col
                        else cell_size_m
                    )
                    receiver_idx[row, col] = parent
                    receiver_dist_m[row, col] = np.float32(dist)
            else:
                receiver_idx[row, col] = best_idx
                receiver_dist_m[row, col] = np.float32(best_dist)


@njit()
def _build_stack_order_kernel(
    receiver_flat: NDArray[np.int32],
    stack_order: NDArray[np.int32],
    level_offsets: NDArray[np.int32],
) -> int:
    n_cells = receiver_flat.shape[0]
    donor_counts = np.zeros(n_cells, dtype=np.int32)
    for idx in range(n_cells):
        receiver = int(receiver_flat[idx])
        if receiver >= 0:
            donor_counts[receiver] += 1
    donor_offsets = np.zeros(n_cells + 1, dtype=np.int32)
    running = 0
    for idx in range(n_cells):
        donor_offsets[idx] = running
        running += donor_counts[idx]
    donor_offsets[n_cells] = running
    donor_indices = np.empty(running, dtype=np.int32)
    cursor = donor_offsets[:-1].copy()
    for idx in range(n_cells):
        receiver = int(receiver_flat[idx])
        if receiver >= 0:
            donor_indices[int(cursor[receiver])] = idx
            cursor[receiver] += 1
    queue = np.empty(n_cells, dtype=np.int32)
    q_head = 0
    q_tail = 0
    for idx in range(n_cells):
        if int(receiver_flat[idx]) < 0:
            queue[q_tail] = idx
            q_tail += 1
    order_count = 0
    level_count = 0
    level_offsets[0] = 0
    visited = np.zeros(n_cells, dtype=np.uint8)
    while q_head < q_tail:
        level_end = q_tail
        while q_head < level_end:
            cell = int(queue[q_head])
            q_head += 1
            if visited[cell] == 1:
                continue
            visited[cell] = 1
            stack_order[order_count] = cell
            order_count += 1
            start = int(donor_offsets[cell])
            stop = int(donor_offsets[cell + 1])
            for donor_i in range(start, stop):
                donor = int(donor_indices[donor_i])
                if visited[donor] == 0:
                    queue[q_tail] = donor
                    q_tail += 1
        level_count += 1
        level_offsets[level_count] = order_count
    if order_count < n_cells:
        for idx in range(n_cells):
            if visited[idx] == 0:
                stack_order[order_count] = idx
                order_count += 1
        level_count += 1
        level_offsets[level_count] = order_count
    return level_count


@njit()
def _accumulate_flow_kernel(
    receiver_flat: NDArray[np.int32],
    stack_order: NDArray[np.int32],
    cell_area_m2: float,
    flow_flat: NDArray[np.float32],
) -> None:
    n_cells = receiver_flat.shape[0]
    for idx in range(n_cells):
        flow_flat[idx] = np.float32(cell_area_m2)
    for order_i in range(n_cells - 1, -1, -1):
        cell = int(stack_order[order_i])
        receiver = int(receiver_flat[cell])
        if receiver >= 0:
            flow_flat[receiver] = np.float32(
                float(flow_flat[receiver]) + float(flow_flat[cell])
            )


@njit()
def _aggregate_depressions_kernel(
    surface_flat: NDArray[np.float32],
    z_fill: NDArray[np.float32],
    labels: NDArray[np.int32],
    n_labels: int,
    width: int,
    cell_area_km2: float,
    endorheic_min_area_km2: float,
    endorheic_min_depth_m: float,
    retained: NDArray[np.uint8],
    effective_sink_mask: NDArray[np.bool_],
    basin_spill_m: NDArray[np.float32],
    retained_labels_out: NDArray[np.int32],
    retained_pits_out: NDArray[np.int32],
) -> int:
    n_cells = surface_flat.shape[0]
    counts = np.zeros(n_labels, dtype=np.int32)
    min_elev = np.full(n_labels, np.float32(1.0e30), dtype=np.float32)
    spill = np.full(n_labels, np.float32(-1.0e30), dtype=np.float32)
    pit_idx = np.full(n_labels, -1, dtype=np.int32)

    for idx in range(n_cells):
        lbl = int(labels[idx])
        if lbl < 0:
            continue
        counts[lbl] += 1
        elev = float(surface_flat[idx])
        cur_min = float(min_elev[lbl])
        cur_pit = int(pit_idx[lbl])
        if elev < cur_min or (
            elev == cur_min and (cur_pit < 0 or idx < cur_pit)
        ):
            min_elev[lbl] = np.float32(elev)
            pit_idx[lbl] = idx
        zf = float(z_fill[idx])
        if zf > float(spill[lbl]):
            spill[lbl] = np.float32(zf)

    n_retained = 0
    for lbl in range(n_labels):
        area_km2 = float(counts[lbl]) * cell_area_km2
        depth = float(spill[lbl]) - float(min_elev[lbl])
        p_idx = int(pit_idx[lbl])
        if (
            area_km2 >= endorheic_min_area_km2
            and depth >= endorheic_min_depth_m
            and p_idx >= 0
        ):
            retained[lbl] = 1
            pit_row = p_idx // width
            pit_col = p_idx - pit_row * width
            effective_sink_mask[pit_row, pit_col] = True
            retained_labels_out[n_retained] = lbl
            retained_pits_out[n_retained] = p_idx
            n_retained += 1

    if n_retained > 0:
        for idx in range(n_cells):
            lbl = int(labels[idx])
            if lbl >= 0 and retained[lbl] == 1:
                row = idx // width
                col = idx - row * width
                basin_spill_m[row, col] = spill[lbl]
    return n_retained


@njit()
def _grade_filled_pits_kernel(
    flood_order: NDArray[np.int32],
    labels: NDArray[np.int32],
    retained: NDArray[np.uint8],
    sink_flat: NDArray[np.bool_],
    flood_dir: NDArray[np.int32],
    z_fill: NDArray[np.float32],
    z_work_flat: NDArray[np.float32],
) -> None:
    n_cells = flood_order.shape[0]
    for order_i in range(n_cells):
        idx = int(flood_order[order_i])
        if sink_flat[idx]:
            continue
        label = int(labels[idx])
        if label >= 0 and retained[label] == 1:
            continue
        parent = int(flood_dir[idx])
        filled = float(z_fill[idx])
        if parent >= 0:
            parent_z = float(z_work_flat[parent])
            step = max(1.0e-4, abs(parent_z) * 2.5e-7)
            graded = parent_z + step
            filled = max(filled, graded)
        z_work_flat[idx] = np.float32(filled)


@njit()
def _reroute_filled_pits_kernel(
    labels: NDArray[np.int32],
    retained: NDArray[np.uint8],
    n_labels: int,
    height: int,
    width: int,
    drow: NDArray[np.int32],
    dcol: NDArray[np.int32],
    flood_dir: NDArray[np.int32],
    orig_flood_order: NDArray[np.int32],
    heap_elev: NDArray[np.float32],
    heap_idx: NDArray[np.int32],
) -> None:
    if n_labels <= 0:
        return
    n_cells = height * width
    # Compute Priority-Flood pop rank so we can distinguish true spill outlets
    # (whose parent was popped strictly before the basin's first entry) from
    # interior islands sticking above a depression (popped after the basin).
    rank = np.empty(n_cells, dtype=np.int32)
    for r_i in range(n_cells):
        rank[int(orig_flood_order[r_i])] = r_i
    counts = np.zeros(n_labels, dtype=np.int32)
    min_rank = np.full(n_labels, n_cells, dtype=np.int32)
    for idx in range(n_cells):
        label = int(labels[idx])
        if label >= 0 and retained[label] == 0:
            counts[label] += 1
            if int(rank[idx]) < int(min_rank[label]):
                min_rank[label] = rank[idx]
    offsets = np.zeros(n_labels + 1, dtype=np.int32)
    running = 0
    for lbl in range(n_labels):
        offsets[lbl] = running
        running += int(counts[lbl])
    offsets[n_labels] = running
    if running == 0:
        return
    pit_cells = np.empty(running, dtype=np.int32)
    cursor = offsets[:-1].copy()
    for idx in range(n_cells):
        label = int(labels[idx])
        if label < 0 or retained[label] == 1:
            continue
        pit_cells[int(cursor[label])] = idx
        cursor[label] += 1
    closed = np.zeros(n_cells, dtype=np.uint8)
    for basin_label in range(n_labels):
        if retained[basin_label] == 1:
            continue
        size = 0
        start = int(offsets[basin_label])
        stop = int(offsets[basin_label + 1])
        entry_rank = int(min_rank[basin_label])
        # Seed strictly from true spill-outlet cells whose parent was popped
        # strictly before this basin (guarantees parent never loops back
        # through an interior island into basin_label).
        for pit_i in range(start, stop):
            idx = int(pit_cells[pit_i])
            parent = int(flood_dir[idx])
            if parent < 0 or int(rank[parent]) >= entry_rank:
                continue
            closed[idx] = 1
            row = idx // width
            col = idx - row * width
            priority = _FLOOD_PERTURB_M * _njit_hash01(
                row,
                col,
                _FLOOD_PERTURB_SEED,
            )
            size = _min_heap_push(
                heap_elev,
                heap_idx,
                size,
                priority,
                idx,
            )
        while size > 0:
            size, _priority, cell = _min_heap_pop(heap_elev, heap_idx, size)
            row = cell // width
            col = cell - row * width
            for neigh in range(8):
                n_row = row + int(drow[neigh])
                n_col = col + int(dcol[neigh])
                if n_row < 0 or n_row >= height or n_col < 0 or n_col >= width:
                    continue
                n_idx = n_row * width + n_col
                if int(labels[n_idx]) != basin_label or closed[n_idx] == 1:
                    continue
                closed[n_idx] = 1
                flood_dir[n_idx] = cell
                priority = _FLOOD_PERTURB_M * _njit_hash01(
                    n_row,
                    n_col,
                    _FLOOD_PERTURB_SEED,
                )
                size = _min_heap_push(
                    heap_elev,
                    heap_idx,
                    size,
                    priority,
                    n_idx,
                )


def _compute_gridded_flow_accumulation(
    surface_m: NDArray[np.float32],
    sink_mask: NDArray[np.bool_],
    cell_size_m: float,
    endorheic_min_area_km2: float = 15_000.0,
    endorheic_min_depth_m: float = 120.0,
    n_workers: int = 1,
) -> tuple[
    NDArray[np.int32],
    NDArray[np.float32],
    NDArray[np.int32],
    NDArray[np.float32],
    NDArray[np.bool_],
    NDArray[np.float32],
]:
    """
    Compute transient 2D D8 drainage graph, Fastscape stack order, and flow accumulation.

    Implements implicit gridded drainage routing (zero vector rivers persisted;
    zero external dependencies beyond NumPy/Numba) tailored for Braun & Willett
    (2013) O(N) unconditionally stable implicit stream-power erosion on both
    5 km dev (~1M px) and 500 m production (~100M px) grids:
        1. **Fixed base-level sinks:** Uses `sink_mask` (rasterized Ocean
           polygon `z <= 0 m`) as the sole open-drainage sink set; outer raster
           borders act as closed no-outflow edges so inland rivers route to the
           Ocean (or retained endorheic basins) rather than exiting map borders.
        2. **Thresholded Barnes Priority-Flood (flat Numba min-heap):**
           Identifies closed depressions in `O(N log N)` using contiguous
           `int32`/`float32` heap arrays (zero Python objects; ~20 B/px RAM):
             - Minor pits/saddles below `endorheic_min_area_km2` or
               `endorheic_min_depth_m` are filled/breached (epsilon-carved) so
               headwaters cut through rising ridges and form rare dominant
               passes.
             - Large cut-off basins meeting both thresholds are preserved as
               internal endorheic sinks (inland seas / Anatolian-style lakes),
               recording their spill elevation `basin_spill_m` to cap sediment
               infill.
        3. **Parallel D8 receivers (`@njit(parallel=True)`):** Computes flat
           steepest-descent receiver index `receiver_idx` (`-1` at sinks) and
           exact step distance `receiver_dist_m` (`dx` cardinal, `dx * sqrt(2)`
           diagonal).
        4. **Topological Fastscape stack order & flow accumulation:** Builds
           `stack_order` from base-level sinks outward to headwaters (level-by-
           level BFS, enabling level-parallelism across `n_workers` threads on
           wide catchment levels), then sweeps reverse `stack_order` (headwater
           -> sink) to accumulate upstream contributing area `flow_acc_m2`.

    ARGS:
        surface_m (NDArray[np.float32]): Continuous 2D surface elevation grid
            in meters of shape `(height, width)`.
        sink_mask (NDArray[np.bool_]): Boolean 2D mask (`True` = fixed
            base-level sink such as ocean pixels; must contain at least one
            `True` cell; never mutated in-place).
        cell_size_m (float): Horizontal pixel spacing in meters (`> 0`).
        endorheic_min_area_km2 (float): Minimum closed-basin catchment area in
            square kilometers to retain as an internal endorheic sink. Defaults
            to `15_000.0`.
        endorheic_min_depth_m (float): Minimum spill depth in meters to retain
            a closed depression as an internal endorheic sink. Defaults to
            `120.0`.
        n_workers (int): Number of Numba CPU threads (`>= 1`) used by parallel
            receiver and level-accumulation kernels. Defaults to `1`.

    RETURNS:
        tuple[NDArray[np.int32], NDArray[np.float32], NDArray[np.int32], NDArray[np.float32], NDArray[np.bool_], NDArray[np.float32]]:
            - `receiver_idx` (`int32`, `(height, width)`): Flat index
              `r * width + c` of steepest-descent D8 receiver, or `-1` at sinks.
            - `receiver_dist_m` (`float32`, `(height, width)`): Flow-path
              distance in meters (`cell_size_m` or `sqrt(2) * cell_size_m`;
              `0.0` at sinks).
            - `stack_order` (`int32`, `(height * width,)`): Flat cell indices
              ordered from base-level sinks outward to headwaters (Fastscape
              order: iterate forward for implicit incision, backward for
              flow/sediment accumulation).
            - `flow_acc_m2` (`float32`, `(height, width)`): Upstream
              contributing drainage area in `m^2`.
            - `effective_sink_mask` (`bool`, `(height, width)`): Fixed ocean
              sinks plus retained large endorheic basin floors.
            - `basin_spill_m` (`float32`, `(height, width)`): Spill elevation
              in meters for cells inside retained endorheic basins (`NaN`
              elsewhere), used to cap basin sediment fill.
    """
    ## 1. Validate surface_m (2D float32), sink_mask shape match, cell_size_m > 0, n_workers >= 1;
    ##    configure numba threads via _configure_numba(n_workers)
    ## 2. Copy fixed_sinks = np.array(sink_mask, dtype=np.bool_, copy=True) (Ocean-only sinks;
    ##    no border pinning; validate np.any(fixed_sinks))
    ## 3. Run flat-array Numba Barnes Priority-Flood (@njit, zero Python heap/dicts):
    ##      - Maintain contiguous binary min-heap (heap_elev: float32[N], heap_idx: int32[N])
    ##        and flood_dir: int32[N] (recording the flat index of the neighbor that popped/flooded
    ##        each cell — guaranteed acyclic and strictly directed toward a sink)
    ##      - Push all fixed_sinks; flood inward recording pit_label, spill_elev, flood_dir, and z_fill
    ##      - Aggregate per-pit cell count (area_km2 = count * cell_size_m^2 / 1e6) and
    ##        max depth (spill_elev - min_elev) in one O(N) pass
    ##      - For pits meeting (area_km2 >= endorheic_min_area_km2 and depth >= endorheic_min_depth_m):
    ##          * Keep original surface_m inside basin (unfilled); mark the SINGLE lowest cell
    ##            per retained basin (deterministic tie-break: smallest flat index r * width + c)
    ##            in effective_sink_mask = True and record basin_spill_m = spill_elev for all cells
    ##            in that basin (so the entire basin drains cleanly into one pit without flat cycles)
    ##          * Re-seed a local priority flood from that single pit cell within the basin so
    ##            flood_dir inside the retained basin points acyclically toward that single pit
    ##      - For minor pits below threshold:
    ##          * Apply epsilon-graded z_fill (1e-4 m step along flood order) so rivers cleanly
    ##            breach/cross saddles and carve dominant mountain passes
    ## 4. Run @njit(parallel=True) _d8_receivers_kernel over conditioned surface:
    ##      - For each non-sink cell (r, c) in prange, select D8 neighbor maximizing
    ##        (z[r, c] - z[nr, nc]) / dist_m -> receiver_idx[r, c], receiver_dist_m[r, c]
    ##      - If a non-sink cell has max_slope <= 0.0 (flat tie): fall back to flood_dir[r, c]
    ##        and its exact cardinal/diagonal step distance (guaranteed acyclic to a sink)
    ##      - Sinks get receiver_idx = -1, receiver_dist_m = 0.0
    ## 5. Build CSR donor list (donor_offsets, donor_indices) from receiver_idx in two O(N) passes,
    ##    then run level-ordered BFS from all cells with receiver_idx == -1 -> stack_order[0..N-1]
    ##    and level_offsets (allowing @njit(parallel=True) over cells within each wide level)
    ## 6. Initialize flow_acc_m2.fill(cell_size_m ** 2) and sweep stack_order in reverse
    ##    (headwater -> sink): if r = receiver_idx[u] >= 0: flow_acc_m2[r] += flow_acc_m2[u]
    ## 7. Return (receiver_idx, receiver_dist_m, stack_order, flow_acc_m2,
    ##            effective_sink_mask, basin_spill_m)
    if surface_m.ndim != 2 or surface_m.dtype != np.float32:
        raise ValueError("surface_m must be a 2D float32 array")
    if sink_mask.shape != surface_m.shape:
        raise ValueError("sink_mask must match surface_m shape")
    if cell_size_m <= 0.0:
        raise ValueError("cell_size_m must be > 0")
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    _configure_numba(n_workers)

    height, width = surface_m.shape
    n_cells = height * width
    surface = np.ascontiguousarray(surface_m, dtype=np.float32)
    fixed_sinks = np.array(sink_mask, dtype=np.bool_, copy=True)
    if not bool(np.any(fixed_sinks)):
        raise ValueError("sink_mask must contain at least one fixed sink")

    surface_flat = surface.reshape(-1)
    sink_flat = fixed_sinks.reshape(-1)
    z_fill = np.empty(n_cells, dtype=np.float32)
    flood_dir = np.empty(n_cells, dtype=np.int32)
    flood_order = np.empty(n_cells, dtype=np.int32)
    heap_elev = np.empty(n_cells, dtype=np.float32)
    heap_idx = np.empty(n_cells, dtype=np.int32)
    _priority_flood_kernel(
        surface_flat,
        sink_flat,
        height,
        width,
        _D8_DROW,
        _D8_DCOL,
        z_fill,
        flood_dir,
        flood_order,
        heap_elev,
        heap_idx,
    )

    labels = np.empty(n_cells, dtype=np.int32)
    n_labels = _label_depressions_kernel(
        surface_flat,
        z_fill,
        sink_flat,
        height,
        width,
        _D8_DROW,
        _D8_DCOL,
        labels,
    )
    effective_sink_mask = fixed_sinks.copy()
    basin_spill_m = np.full((height, width), np.nan, dtype=np.float32)
    z_work = surface.copy()
    z_work_flat = z_work.reshape(-1)
    retained = np.zeros(max(n_labels, 1), dtype=np.uint8)
    cell_area_km2 = (cell_size_m * cell_size_m) / 1.0e6
    if n_labels > 0:
        retained_labels = np.empty(n_labels, dtype=np.int32)
        retained_pits = np.empty(n_labels, dtype=np.int32)
        n_retained = _aggregate_depressions_kernel(
            surface_flat,
            z_fill,
            labels,
            n_labels,
            width,
            float(cell_area_km2),
            float(endorheic_min_area_km2),
            float(endorheic_min_depth_m),
            retained,
            effective_sink_mask,
            basin_spill_m,
            retained_labels,
            retained_pits,
        )
        for ret_i in range(n_retained):
            _basin_reflood_kernel(
                surface_flat,
                labels,
                int(retained_labels[ret_i]),
                int(retained_pits[ret_i]),
                height,
                width,
                _D8_DROW,
                _D8_DCOL,
                flood_dir,
                z_work_flat,
                heap_elev,
                heap_idx,
            )

    level_offsets = np.empty(n_cells + 1, dtype=np.int32)
    if n_labels > 0:
        _reroute_filled_pits_kernel(
            labels,
            retained,
            n_labels,
            height,
            width,
            _D8_DROW,
            _D8_DCOL,
            flood_dir,
            flood_order,
            heap_elev,
            heap_idx,
        )
        _build_stack_order_kernel(
            flood_dir,
            flood_order,
            level_offsets,
        )
    _grade_filled_pits_kernel(
        flood_order,
        labels,
        retained,
        effective_sink_mask.reshape(-1),
        flood_dir,
        z_fill,
        z_work_flat,
    )

    receiver_idx = np.empty((height, width), dtype=np.int32)
    receiver_dist_m = np.empty((height, width), dtype=np.float32)
    _d8_receivers_kernel(
        z_work,
        effective_sink_mask,
        flood_dir,
        float(cell_size_m),
        _D8_DROW,
        _D8_DCOL,
        receiver_idx,
        receiver_dist_m,
    )
    stack_order = np.empty(n_cells, dtype=np.int32)
    _build_stack_order_kernel(
        receiver_idx.reshape(-1),
        stack_order,
        level_offsets,
    )
    flow_flat = np.empty(n_cells, dtype=np.float32)
    _accumulate_flow_kernel(
        receiver_idx.reshape(-1),
        stack_order,
        float(cell_size_m * cell_size_m),
        flow_flat,
    )
    flow_acc_m2 = flow_flat.reshape(height, width)
    return (
        receiver_idx,
        receiver_dist_m,
        stack_order,
        flow_acc_m2,
        effective_sink_mask,
        basin_spill_m,
    )


@njit(parallel=True)
def _extract_surface_rock_kernel(
    geology_volume: NDArray[np.uint8],
    top_k: NDArray[np.int16],
    surface_rock: NDArray[np.uint8],
    rock_air: int,
) -> None:
    height, width = top_k.shape
    for row in prange(height):
        for col in range(width):
            k = int(top_k[row, col])
            if k < 0:
                surface_rock[row, col] = np.uint8(rock_air)
            else:
                surface_rock[row, col] = geology_volume[k, row, col]


@njit()
def _fastscape_incision_kernel(
    z_before: NDArray[np.float32],
    z_new: NDArray[np.float32],
    receiver_flat: NDArray[np.int32],
    receiver_dist_flat: NDArray[np.float32],
    stack_order: NDArray[np.int32],
    flow_flat: NDArray[np.float32],
    rock_flat: NDArray[np.uint8],
    sink_flat: NDArray[np.bool_],
    k_lut: NDArray[np.float32],
    dt_step: float,
    erosion_m: float,
    erosion_n: float,
) -> None:
    n_cells = z_before.shape[0]
    for idx in range(n_cells):
        z_new[idx] = z_before[idx]
    for order_i in range(n_cells):
        idx = int(stack_order[order_i])
        receiver = int(receiver_flat[idx])
        if receiver < 0 or sink_flat[idx]:
            continue
        dist = float(receiver_dist_flat[idx])
        if dist <= 0.0:
            continue
        rock = int(rock_flat[idx])
        if rock < 0:
            rock = 0
        elif rock > 4:
            rock = 4
        alpha = (
            dt_step
            * float(k_lut[rock])
            * (float(flow_flat[idx]) ** erosion_m)
            / (dist ** erosion_n)
        )
        z_recv = float(z_new[receiver])
        if erosion_n == 1.0:
            z_val = (float(z_before[idx]) + alpha * z_recv) / (1.0 + alpha)
        else:
            z_val = float(z_before[idx])
            for _newton in range(4):
                dz = max(z_val - z_recv, 0.0)
                residual = z_val - float(z_before[idx]) + alpha * (dz ** erosion_n)
                if dz > 0.0:
                    deriv = 1.0 + alpha * erosion_n * (dz ** (erosion_n - 1.0))
                else:
                    deriv = 1.0
                z_val = z_val - residual / deriv
                z_val = max(z_val, z_recv)
        z_val = max(z_val, z_recv)
        z_new[idx] = np.float32(z_val)


@njit(parallel=True)
def _diffusion_sweep_kernel(
    z_in: NDArray[np.float32],
    z_out: NDArray[np.float32],
    sink_mask: NDArray[np.bool_],
    coeff: float,
    row0: int,
    row1: int,
    col0: int,
    col1: int,
) -> None:
    height, width = z_in.shape
    for row in prange(row0, row1):
        for col in range(col0, col1):
            if sink_mask[row, col]:
                z_out[row, col] = z_in[row, col]
                continue
            z_here = float(z_in[row, col])
            north = float(z_in[row - 1, col]) if row > 0 else z_here
            south = float(z_in[row + 1, col]) if row + 1 < height else z_here
            west = float(z_in[row, col - 1]) if col > 0 else z_here
            east = float(z_in[row, col + 1]) if col + 1 < width else z_here
            z_out[row, col] = np.float32(
                z_here + coeff * (north + south + west + east - 4.0 * z_here)
            )


@njit()
def _sediment_route_kernel(
    z_before: NDArray[np.float32],
    z_new: NDArray[np.float32],
    receiver_flat: NDArray[np.int32],
    receiver_dist_flat: NDArray[np.float32],
    stack_order: NDArray[np.int32],
    sink_flat: NDArray[np.bool_],
    eff_sink_flat: NDArray[np.bool_],
    basin_spill_flat: NDArray[np.float32],
    height: int,
    width: int,
    drow: NDArray[np.int32],
    dcol: NDArray[np.int32],
    slope_thresh: float,
    deposition_frac: float,
) -> None:
    n_cells = z_before.shape[0]
    sed_load = np.empty(n_cells, dtype=np.float32)
    for idx in range(n_cells):
        eroded = float(z_before[idx]) - float(z_new[idx])
        sed_load[idx] = np.float32(max(0.0, eroded))
    for order_i in range(n_cells - 1, -1, -1):
        idx = int(stack_order[order_i])
        if eff_sink_flat[idx] and not sink_flat[idx]:
            cap = float(basin_spill_flat[idx]) - float(z_new[idx])
            if cap < 0.0 or math.isnan(cap):
                cap = 0.0
            dep = min(cap, float(sed_load[idx]))
            z_new[idx] = np.float32(float(z_new[idx]) + dep)
            sed_load[idx] = np.float32(float(sed_load[idx]) - dep)
            continue
        receiver = int(receiver_flat[idx])
        if receiver < 0:
            continue
        dist = float(receiver_dist_flat[idx])
        if dist <= 0.0:
            sed_load[receiver] = np.float32(
                float(sed_load[receiver]) + float(sed_load[idx])
            )
            continue
        local_slope = (float(z_new[idx]) - float(z_new[receiver])) / dist
        local_slope = max(local_slope, 0.0)
        if local_slope < slope_thresh:
            max_fill = (
                float(z_new[receiver]) + dist * slope_thresh - float(z_new[idx])
            )
            max_fill = max(max_fill, 0.0)
            # Cap in-channel aggradation against surrounding lateral bank height
            # (+1.5 m max natural levee) so rivers fill incised valleys without
            # piling into raised ridges above flat plains.
            row = idx // width
            col = idx - row * width
            bank_sum = 0.0
            bank_cnt = 0
            for neigh in range(8):
                n_row = row + int(drow[neigh])
                n_col = col + int(dcol[neigh])
                if (
                    n_row < 0
                    or n_row >= height
                    or n_col < 0
                    or n_col >= width
                ):
                    continue
                n_idx = n_row * width + n_col
                if n_idx == receiver or sink_flat[n_idx]:
                    continue
                bank_sum += float(z_new[n_idx])
                bank_cnt += 1
            if bank_cnt > 0:
                bank_cap = (
                    (bank_sum / float(bank_cnt)) + 1.5 - float(z_new[idx])
                )
                bank_cap = max(bank_cap, 0.0)
                max_fill = min(max_fill, bank_cap)
            dep = float(sed_load[idx]) * deposition_frac
            dep = min(dep, max_fill)
            z_new[idx] = np.float32(float(z_new[idx]) + dep)
            sed_load[idx] = np.float32(float(sed_load[idx]) - dep)
        sed_load[receiver] = np.float32(
            float(sed_load[receiver]) + float(sed_load[idx])
        )


def _spread_floodplain_deposition(
    z_pre_dep: NDArray[np.float32],
    z_new: NDArray[np.float32],
    sinks: NDArray[np.bool_],
    basin_spill_m: NDArray[np.float32],
    n_passes: int = 3,
    coeff: float = 0.22,
    tile_size: int | None = None,
) -> NDArray[np.float32]:
    """Spread newly deposited alluvial sediment laterally across valley floors."""
    dep_a = np.ascontiguousarray(
        np.maximum(np.float32(0.0), z_new - z_pre_dep),
        dtype=np.float32,
    )
    dep_a[sinks] = np.float32(0.0)
    if float(np.max(dep_a)) <= 0.0 or n_passes <= 0:
        return z_new
    height, width = z_new.shape
    dep_b = np.empty_like(dep_a)
    for _pass in range(n_passes):
        for row0, row1, col0, col1 in _iter_xy_tiles(height, width, tile_size):
            _diffusion_sweep_kernel(
                dep_a,
                dep_b,
                sinks,
                float(coeff),
                row0,
                row1,
                col0,
                col1,
            )
        dep_a, dep_b = dep_b, dep_a
    dep_a[sinks] = np.float32(0.0)
    spread = (z_pre_dep + dep_a).astype(np.float32)
    in_basin = np.isfinite(basin_spill_m)
    if bool(np.any(in_basin)):
        spread[in_basin] = np.minimum(
            spread[in_basin],
            np.maximum(z_pre_dep[in_basin], basin_spill_m[in_basin]),
        )
    return np.ascontiguousarray(spread, dtype=np.float32)


@njit(parallel=True)
def _sync_geology_to_surface_kernel(
    geology_volume: NDArray[np.uint8],
    top_k: NDArray[np.int16],
    z_pre_dep: NDArray[np.float32],
    z_new: NDArray[np.float32],
    z_resolution: float,
    datum_offset_m: float,
    deposit_regolith: int,
    rock_air: int,
    rock_sedimentary: int,
    rock_regolith: int,
) -> None:
    n_z, height, width = geology_volume.shape
    for row in prange(height):
        for col in range(width):
            target = (
                round((float(z_new[row, col]) + datum_offset_m) / z_resolution)
                - 1
            )
            if target < -1:
                target = -1
            elif target > n_z - 1:
                target = n_z - 1
            current = int(top_k[row, col])
            if target < current:
                for k in range(target + 1, current + 1):
                    if 0 <= k < n_z:
                        geology_volume[k, row, col] = np.uint8(rock_air)
                top_k[row, col] = np.int16(target)
            elif target > current:
                net_dep = float(z_new[row, col]) - float(z_pre_dep[row, col])
                if deposit_regolith == 1 and net_dep > 1.0:
                    fill_rock = np.uint8(rock_regolith)
                elif current >= 0:
                    fill_rock = geology_volume[current, row, col]
                else:
                    fill_rock = np.uint8(rock_sedimentary)
                for k in range(current + 1, target + 1):
                    if 0 <= k < n_z:
                        geology_volume[k, row, col] = fill_rock
                top_k[row, col] = np.int16(target)


def _apply_fluvial_erosion_step(
    geology_volume: NDArray[np.uint8],
    surface_m: NDArray[np.float32],
    sink_mask: NDArray[np.bool_],
    geology_xy_resolution: int,
    geology_z_resolution: int,
    dt_step: float = 1.0,
    erosion_k_by_rock: Mapping[int, float] | None = None,
    erosion_m: float = 0.45,
    erosion_n: float = 1.0,
    hillslope_diffusivity_m2: float = 1.5e6,
    deposition_slope_deg: float = 0.6,
    sediment_deposition_frac: float = 0.35,
    endorheic_min_area_km2: float = 15_000.0,
    endorheic_min_depth_m: float = 120.0,
    deposit_regolith: bool = True,
    n_workers: int = 1,
    tile_size: int | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32]]:
    """
    Apply one unconditionally stable syn-tectonic fluvial erosion & diffusion step.

    Default syn-tectonic erosion operator for `elevate_geology`. Couples
    implicit gridded flow accumulation (`_compute_gridded_flow_accumulation`),
    the **Braun & Willett (2013) Fastscape implicit stream-power solver**,
    resolution-independent hillslope diffusion, and mass-conserving sediment
    flux routing (`Q_s`):
        1. **Implicit drainage:** Recompute transient `receiver_idx`,
           `receiver_dist_m`, `stack_order`, `flow_acc_m2`,
           `effective_sink_mask`, and `basin_spill_m` on `surface_m`.
        2. **Unconditionally stable stream-power incision (O(N) Fastscape):**
           Sweeps `stack_order` forward (base-level -> headwater) solving
           `z_i^{new} = z_i - dt * K(rock_i) * A_i^m * ((z_i^{new} - z_r^{new}) / L_i)^n`
           (closed-form for `n == 1`; 4-iteration Newton-Raphson for `n != 1`).
           Zero CFL time-step instability even on continental-scale rivers;
           resistant metamorphic cores (`2`) naturally unroof as soft
           sedimentary cover (`1`) and regolith (`4`) strip faster.
        3. **Resolution-independent hillslope diffusion (`@njit(parallel=True)`):**
           Evolves `dz/dt = kappa * laplacian(z)` with physical diffusivity
           `hillslope_diffusivity_m2` (`m^2 / step`), automatically substepped
           to satisfy `kappa * dt_sub / dx^2 <= 0.2` (tiled with 1-px halo),
           holding `sink_mask` fixed.
        4. **Mass-conserving sediment routing & basin infill:**
           Computes eroded rock volume per cell `dV = max(0, z_before - z_after)`,
           routes sediment load `Q_s` downstream (reverse `stack_order`), and
           deposits a fraction (`sediment_deposition_frac`) into low-slope
           valleys (`slope < deposition_slope_deg`) and 100% into retained
           endorheic basin floors (capped by `basin_spill_m`), guaranteeing no
           spurious deposition on untouched plains.
        5. **Parallel 3D geology volume sync (`@njit(parallel=True)`):**
           Independently per `(y, x)` column (zero race conditions), strips
           newly air-exposed slices above `surface_m` (`_ROCK_AIR = 0`) and
           writes `_ROCK_REGOLITH` (`4`) only when net sediment deposition
           exceeds `1.0 m` (`z_new - z_pre_dep > 1.0`); pure sub-slice tectonic
           uplift rounding extends the existing underlying bedrock instead of
           blanketing peaks in regolith.

    ARGS:
        geology_volume (NDArray[np.uint8]): 3D geology volume of shape
            `(n_z, height, width)`.
        surface_m (NDArray[np.float32]): Continuous 2D surface elevation grid
            in meters of shape `(height, width)`.
        sink_mask (NDArray[np.bool_]): Fixed base-level sink mask (`True` =
            ocean pixels `z <= 0 m` and raster edges).
        geology_xy_resolution (int): Horizontal pixel size in meters.
        geology_z_resolution (int): Vertical slice thickness in meters.
        dt_step (float): Effective tectonic/erosion time-step multiplier
            (`> 0`). Defaults to `1.0`.
        erosion_k_by_rock (Mapping[int, float] | None): Optional dimensionless
            epoch-integrated erodibility coefficients `K` (when `dt_step` sums
            to `1.0` per epoch; typical `~1.0–5.0` sedimentary / `~0.3–0.6`
            metamorphic at `m = 0.45`) keyed by rock code (`0`=air, `1`=sed,
            `2`=meta, `3`=volc, `4`=regolith). Defaults to `None`
            (`{0: 0.0, 1: 2.5, 2: 0.4, 3: 0.8, 4: 5.0}`).
        erosion_m (float): Stream-power drainage-area exponent `m` (`>= 0`).
            Defaults to `0.45`.
        erosion_n (float): Stream-power slope exponent `n` (`> 0`). Defaults
            to `1.0` (enables exact closed-form Fastscape solve).
        hillslope_diffusivity_m2 (float): Physical linear hillslope diffusivity
            `kappa` in `m^2 / step` (`>= 0`, resolution-independent across
            5 km dev and 500 m production). Defaults to `1.5e6`.
        deposition_slope_deg (float): Local downstream slope threshold in
            degrees below which routed sediment load deposits into valley
            floors. Defaults to `0.6`.
        sediment_deposition_frac (float): Fraction in `[0.0, 1.0]` of available
            sediment flux `Q_s` deposited per low-slope valley cell (capped so
            deposition never reverses slope). Defaults to `0.35`.
        endorheic_min_area_km2 (float): Minimum closed-basin area in `km^2`
            retained as an internal sink. Defaults to `15_000.0`.
        endorheic_min_depth_m (float): Minimum spill depth in meters retained
            as an internal sink. Defaults to `120.0`.
        deposit_regolith (bool): Whether to deposit routed sediment as
            regolith (`_ROCK_REGOLITH = 4`) in valleys and closed basins.
            Defaults to `True`.
        n_workers (int): Number of Numba CPU threads (`>= 1`). Defaults to `1`.
        tile_size (int | None): Optional `(y, x)` tile edge length in pixels
            for tiled diffusion and 3D column sync (`None` = single pass).
            Defaults to `None`.

    RETURNS:
        tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32]]:
            `(updated_geology_volume, updated_surface_m, flow_acc_m2)`.
    """
    ## 1. Validate inputs, configure numba threads, build float32 K_lut[0..4] from erosion_k_by_rock
    ## 2. Extract current 2D surface_rock[y, x] and top_k[y, x] via @njit(parallel=True) _extract_top_k_kernel
    ## 3. Compute transient implicit drainage:
    ##      receiver_idx, receiver_dist_m, stack_order, flow_acc_m2, eff_sinks, basin_spill_m = (
    ##          _compute_gridded_flow_accumulation(
    ##              surface_m, sink_mask, float(geology_xy_resolution),
    ##              endorheic_min_area_km2=endorheic_min_area_km2,
    ##              endorheic_min_depth_m=endorheic_min_depth_m,
    ##              n_workers=n_workers,
    ##          )
    ##      )
    ## 4. Save z_before = surface_m.copy(); run Braun & Willett (2013) Fastscape implicit incision (@njit):
    ##      - Iterate idx in stack_order (forward: base-level sinks -> headwaters):
    ##          * r = receiver_idx[idx]; if r < 0 or eff_sinks[idx]: continue
    ##          * alpha = dt_step * K_lut[surface_rock[idx]] * (flow_acc_m2[idx] ** erosion_m) / (receiver_dist_m[idx] ** erosion_n)
    ##          * If erosion_n == 1.0:
    ##                z_new[idx] = (z_before[idx] + alpha * z_new[r]) / (1.0 + alpha)
    ##            Else:
    ##                z = z_before[idx]  # initial guess >= z_new[r], converges monotonically from above
    ##                for _ in range(4):
    ##                    dz = max(0.0, z - z_new[r])
    ##                    f = z - z_before[idx] + alpha * (dz ** erosion_n)
    ##                    df = 1.0 + alpha * erosion_n * (dz ** (erosion_n - 1.0)) if dz > 0.0 else 1.0
    ##                    z = max(z_new[r], z - f / df)
    ##                z_new[idx] = z
    ##          * Clamp z_new[idx] >= z_new[r] (monotonic downstream profile)
    ## 5. Apply resolution-independent hillslope diffusion (@njit(parallel=True), tiled with 1-px halo):
    ##      - If hillslope_diffusivity_m2 > 0:
    ##          * stability_num = hillslope_diffusivity_m2 * dt_step / (geology_xy_resolution ** 2)
    ##          * n_sub = max(1, ceil(stability_num / 0.2)); c_sub = stability_num / n_sub
    ##          * Repeat n_sub double-buffered parallel 4-neighbor Laplacian sweeps, pinning sink_mask
    ## 6. If deposit_regolith: run mass-conserving sediment routing along reverse stack_order (@njit):
    ##      - sed_load_m[idx] = max(0.0, z_before[idx] - z_new[idx])  # normalized height-equivalent volume
    ##      - Iterate idx in reversed(stack_order) (headwaters -> sinks):
    ##          * If eff_sinks[idx] and not sink_mask[idx]:  # internal endorheic lake floor
    ##                dep = min(sed_load_m[idx], max(0.0, basin_spill_m[idx] - z_new[idx]))
    ##                z_new[idx] += dep; sed_load_m[idx] -= dep
    ##          * Else if r = receiver_idx[idx] >= 0:
    ##                slope_thresh = tan(radians(deposition_slope_deg))
    ##                local_slope = max(0.0, z_new[idx] - z_new[r]) / receiver_dist_m[idx]
    ##                if local_slope < slope_thresh:
    ##                    max_non_reversing_fill = max(0.0, z_new[r] + receiver_dist_m[idx] * slope_thresh - z_new[idx])
    ##                    dep = min(sed_load_m[idx] * sediment_deposition_frac, max_non_reversing_fill)
    ##                    z_new[idx] += dep; sed_load_m[idx] -= dep
    ##                sed_load_m[r] += sed_load_m[idx]
    ## 7. Sync 3D uint8 geology_volume to z_new via @njit(parallel=True) _sync_geology_to_surface_kernel
    ##    (matching _extract_geology_surface datum convention: z_min_m = -5_000.0, top face of
    ##    slice k is (k + 1) * geology_z_resolution - 5_000.0):
    ##      - For each column (y, x) in prange (fully independent, zero race conditions):
    ##          * target_k = clip(round((z_new[y, x] + 5_000.0) / geology_z_resolution) - 1, -1, n_z - 1)
    ##          * If target_k < top_k[y, x]: set geology_volume[target_k+1 : top_k+1, y, x] = _ROCK_AIR
    ##          * Elif target_k > top_k[y, x] and deposit_regolith:
    ##                set geology_volume[top_k+1 : target_k+1, y, x] = _ROCK_REGOLITH
    ## 8. Return (geology_volume, z_new, flow_acc_m2)
    _validate_n_workers_tile_size(n_workers, tile_size)
    if geology_volume.ndim != 3:
        raise ValueError("geology_volume must be 3D")
    _n_z, height, width = geology_volume.shape
    if surface_m.shape != (height, width) or sink_mask.shape != (height, width):
        raise ValueError("surface_m and sink_mask must match geology_volume")
    if geology_xy_resolution <= 0 or geology_z_resolution <= 0:
        raise ValueError("geology resolutions must be positive")
    if dt_step <= 0.0:
        raise ValueError("dt_step must be > 0")
    if erosion_m < 0.0 or erosion_n <= 0.0:
        raise ValueError("erosion exponents are invalid")
    if hillslope_diffusivity_m2 < 0.0:
        raise ValueError("hillslope_diffusivity_m2 must be >= 0")
    if sediment_deposition_frac < 0.0 or sediment_deposition_frac > 1.0:
        raise ValueError("sediment_deposition_frac must be in [0.0, 1.0]")

    _configure_numba(n_workers)
    k_lut = np.zeros(5, dtype=np.float32)
    merged_k = dict(_DEFAULT_EROSION_K)
    if erosion_k_by_rock is not None:
        for rock_code, coeff in erosion_k_by_rock.items():
            if int(rock_code) not in _VALID_ROCK_TYPES:
                raise ValueError("erosion_k_by_rock keys must be in 0..4")
            if float(coeff) < 0.0:
                raise ValueError("erosion_k_by_rock values must be >= 0")
            merged_k[int(rock_code)] = float(coeff)
    for rock_code, coeff in merged_k.items():
        k_lut[int(rock_code)] = np.float32(coeff)

    volume = np.ascontiguousarray(geology_volume, dtype=np.uint8)
    surface = np.ascontiguousarray(surface_m, dtype=np.float32)
    sinks = np.ascontiguousarray(sink_mask, dtype=np.bool_)
    top_k = np.empty((height, width), dtype=np.int16)
    surface_rock = np.empty((height, width), dtype=np.uint8)
    _extract_top_k_kernel(volume, top_k, _ROCK_AIR)
    _extract_surface_rock_kernel(volume, top_k, surface_rock, _ROCK_AIR)

    (
        receiver_idx,
        receiver_dist_m,
        stack_order,
        flow_acc_m2,
        effective_sink_mask,
        basin_spill_m,
    ) = _compute_gridded_flow_accumulation(
        surface,
        sinks,
        float(geology_xy_resolution),
        endorheic_min_area_km2=endorheic_min_area_km2,
        endorheic_min_depth_m=endorheic_min_depth_m,
        n_workers=n_workers,
    )

    z_before = surface.copy()
    z_new_flat = np.empty(height * width, dtype=np.float32)
    _fastscape_incision_kernel(
        z_before.reshape(-1),
        z_new_flat,
        receiver_idx.reshape(-1),
        receiver_dist_m.reshape(-1),
        stack_order,
        flow_acc_m2.reshape(-1),
        surface_rock.reshape(-1),
        effective_sink_mask.reshape(-1),
        k_lut,
        float(dt_step),
        float(erosion_m),
        float(erosion_n),
    )
    z_new = z_new_flat.reshape(height, width)

    if hillslope_diffusivity_m2 > 0.0:
        dx = float(geology_xy_resolution)
        stability_num = hillslope_diffusivity_m2 * dt_step / (dx * dx)
        n_sub = max(1, math.ceil(stability_num / 0.2))
        coeff = stability_num / float(n_sub)
        diffusion_sinks = sinks.copy()
        z_buf_a = z_new.copy()
        z_buf_b = np.empty_like(z_buf_a)
        for _sub in range(n_sub):
            for row0, row1, col0, col1 in _iter_xy_tiles(
                height,
                width,
                tile_size,
            ):
                _diffusion_sweep_kernel(
                    z_buf_a,
                    z_buf_b,
                    diffusion_sinks,
                    float(coeff),
                    row0,
                    row1,
                    col0,
                    col1,
                )
            z_buf_a, z_buf_b = z_buf_b, z_buf_a
        z_new = np.ascontiguousarray(z_buf_a, dtype=np.float32)

    z_pre_dep = z_new.copy()
    if deposit_regolith:
        z_new = np.ascontiguousarray(z_new, dtype=np.float32)
        _sediment_route_kernel(
            z_before.reshape(-1),
            z_new.reshape(-1),
            receiver_idx.reshape(-1),
            receiver_dist_m.reshape(-1),
            stack_order,
            sinks.reshape(-1),
            effective_sink_mask.reshape(-1),
            basin_spill_m.reshape(-1),
            height,
            width,
            _D8_DROW,
            _D8_DCOL,
            math.tan(math.radians(deposition_slope_deg)),
            float(sediment_deposition_frac),
        )
        z_new = _spread_floodplain_deposition(
            z_pre_dep,
            z_new,
            sinks,
            basin_spill_m,
            tile_size=tile_size,
        )

    z_new[sinks] = np.minimum(z_new[sinks], np.float32(0.0))
    _sync_geology_to_surface_kernel(
        volume,
        top_k,
        z_pre_dep,
        z_new,
        float(geology_z_resolution),
        float(_GEOLOGY_DATUM_OFFSET_M),
        1 if deposit_regolith else 0,
        _ROCK_AIR,
        _ROCK_SEDIMENTARY,
        _ROCK_REGOLITH,
    )
    return volume, z_new.astype(np.float32), flow_acc_m2


def _surface_from_geology_volume(
    geology_volume: NDArray[np.uint8],
    geology_z_resolution: int,
) -> NDArray[np.float32]:
    _n_z, height, width = geology_volume.shape
    top_k = np.empty((height, width), dtype=np.int16)
    _extract_top_k_kernel(
        np.ascontiguousarray(geology_volume, dtype=np.uint8),
        top_k,
        _ROCK_AIR,
    )
    surface = np.full(
        (height, width),
        -np.float32(_GEOLOGY_DATUM_OFFSET_M),
        dtype=np.float32,
    )
    occupied = top_k >= 0
    surface[occupied] = (
        (top_k[occupied].astype(np.float32) + np.float32(1.0))
        * np.float32(geology_z_resolution)
        - np.float32(_GEOLOGY_DATUM_OFFSET_M)
    )
    return surface


def _read_float32_raster(
    raster_path: str | Path,
) -> tuple[NDArray[np.float32], CRS, object]:
    path = Path(raster_path)
    if not path.exists():
        raise FileNotFoundError(f"Raster does not exist: {path}")
    with rasterio.open(path) as dataset:
        if dataset.count != 1:
            raise ValueError("surface raster must be single-band")
        if dataset.crs is None:
            raise ValueError("surface raster CRS is missing")
        band = np.asarray(dataset.read(1), dtype=np.float32)
        crs = CRS.from_user_input(dataset.crs)
        transform = dataset.transform
    if band.dtype != np.float32:
        raise ValueError("surface raster must be float32")
    return band, crs, transform


def _write_float32_raster(
    raster_path: str | Path,
    band: NDArray[np.float32],
    crs: CRS,
    transform: object,
) -> None:
    output_path = Path(raster_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    height, width = band.shape
    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs=crs.to_wkt(),
        transform=transform,
    ) as dataset:
        dataset.write(np.asarray(band, dtype=np.float32), 1)


def _resample_surface_to_geology(
    surface_path: str | Path,
    geology_crs: CRS,
    geology_transform: object,
    grid_shape: tuple[int, int],
) -> NDArray[np.float32]:
    src, src_crs, src_transform = _read_float32_raster(surface_path)
    height, width = grid_shape
    dest = np.zeros((height, width), dtype=np.float32)
    reproject(
        source=src,
        destination=dest,
        src_transform=src_transform,
        src_crs=src_crs.to_wkt(),
        dst_transform=geology_transform,
        dst_crs=geology_crs.to_wkt(),
        resampling=Resampling.average,
    )
    return dest


def _rasterize_ocean_sink_mask(
    ocean_mask_path: str | Path,
    ocean_mask_layer: str | None,
    ocean_mask_name: str | None,
    geology_crs: CRS,
    geology_transform: object,
    grid_shape: tuple[int, int],
) -> NDArray[np.bool_]:
    path = Path(ocean_mask_path)
    if not path.exists():
        raise FileNotFoundError(f"Ocean mask does not exist: {path}")
    mask_gdf = (
        gpd.read_file(path)
        if ocean_mask_layer is None
        else gpd.read_file(path, layer=ocean_mask_layer)
    )
    if mask_gdf.crs is not None and mask_gdf.crs != geology_crs:
        mask_gdf = mask_gdf.to_crs(geology_crs)
    if "Type" not in mask_gdf.columns:
        raise ValueError("ocean mask is missing column 'Type'")
    mask_gdf = mask_gdf[mask_gdf["Type"] == "ocean"]
    shapes = [
        (geom, 1)
        for geom in mask_gdf.geometry
        if geom is not None and not geom.is_empty
    ]
    height, width = grid_shape
    if not shapes:
        return np.zeros((height, width), dtype=np.bool_)
    burned = rasterize(
        shapes,
        out_shape=(height, width),
        transform=geology_transform,
        fill=0,
        dtype="uint8",
    )
    return np.asarray(burned, dtype=np.uint8) > 0


@njit(parallel=True)
def _pull_warp_surface_kernel(
    surface_m: NDArray[np.float32],
    du_x: NDArray[np.float32],
    du_y: NDArray[np.float32],
    du_z: NDArray[np.float32],
    xy_resolution: float,
    out: NDArray[np.float32],
) -> None:
    height, width = surface_m.shape
    for row in prange(height):
        for col in range(width):
            x_src = float(col) - float(du_x[row, col]) / xy_resolution
            y_src = float(row) + float(du_y[row, col]) / xy_resolution
            if x_src < 0.0:
                x_src = 0.0
            elif x_src > float(width - 1):
                x_src = float(width - 1)
            if y_src < 0.0:
                y_src = 0.0
            elif y_src > float(height - 1):
                y_src = float(height - 1)
            x0 = math.floor(x_src)
            y0 = math.floor(y_src)
            x1 = x0 + 1 if x0 + 1 < width else x0
            y1 = y0 + 1 if y0 + 1 < height else y0
            tx = x_src - float(x0)
            ty = y_src - float(y0)
            z00 = float(surface_m[y0, x0])
            z10 = float(surface_m[y0, x1])
            z01 = float(surface_m[y1, x0])
            z11 = float(surface_m[y1, x1])
            z0 = z00 + tx * (z10 - z00)
            z1 = z01 + tx * (z11 - z01)
            out[row, col] = np.float32(z0 + ty * (z1 - z0) + float(du_z[row, col]))


def elevate_geology(
    geology_input_raster_path: str | Path,
    geology_output_raster_path: str | Path,
    spine_gpkg_path: str | Path,
    spine_layer_name: str,
    spine_epoch: int,
    geology_xy_resolution: int,
    geology_z_resolution: int,
    geology_bbox: tuple[float, float, float, float],
    seed: int,
    n_steps: int = 8,
    peak_spacing_m: float = 80_000.0,
    peak_height_range_m: tuple[float, float] = (1_500.0, 6_500.0),
    peak_height_decay_scale: float = 0.35,
    generation_height_decay: float = 0.65,
    saddle_decay_rate: float = 0.000015,
    foreland_half_width_m: float = 65_000.0,
    hinterland_half_width_m: float = 120_000.0,
    vergence_column: str | None = None,
    domain_warp_amplitude_m: float = 0.0,
    domain_warp_frequency: float = 2.5e-6,
    crumple_amplitude_frac: float = 0.0,
    crumple_frequency: float = 2.0e-5,
    crumple_octaves: int = 3,
    crumple_anisotropy: float = 3.5,
    ridge_profile_power: float = 1.0,
    thrust_dip_deg: float = 35.0,
    decollement_elevation_m: float = -1_000.0,
    core_pierce_threshold_m: float = 2_500.0,
    cover_thinning_factor: float = 0.35,
    nappe_offset_m: float = 90_000.0,
    nappe_belt_width_m: float = 220_000.0,
    nappe_wavelength_m: float = 55_000.0,
    nappe_amplitude_m: float = 450.0,
    nappe_shortening_m: float = 15_000.0,
    nappe_asymmetry: float = 0.35,
    nappe_perlin_frequency: float = 2.5e-6,
    nappe_perlin_warp_m: float = 45_000.0,
    nappe_patch_frequency: float = 1.8e-6,
    nappe_patch_threshold: float = 0.0,
    nappe_roughness_amplitude_m: float = 0.0,
    nappe_roughness_frequency: float = 2.5e-5,
    nappe_roughness_anisotropy: float = 3.5,
    critical_slope_deg: float = 32.0,
    talus_relaxation_passes: int = 3,
    deposit_regolith: bool = True,
    erosion_step_fn: Callable[[NDArray[np.uint8], int, int], NDArray[np.uint8]]
    | None = None,
    enable_province_field: bool = False,
    province_half_width_m: float = 220_000.0,
    province_bridge_distance_m: float = 480_000.0,
    province_max_uplift_m: float = 1_200.0,
    province_welt_fraction: float = 0.35,
    province_warp_frequency: float = 1.5e-6,
    province_warp_amplitude_m: float = 80_000.0,
    province_relief_frequency: float = 3.5e-6,
    province_relief_variation_frac: float = 0.35,
    input_surface_raster_path: str | Path | None = None,
    ocean_mask_path: str | Path | None = None,
    ocean_mask_layer: str | None = None,
    ocean_mask_name: str | None = None,
    output_surface_raster_path: str | Path | None = None,
    enable_fluvial_erosion: bool = False,
    erosion_k_by_rock: Mapping[int, float] | None = None,
    erosion_m: float = 0.45,
    erosion_n: float = 1.0,
    hillslope_diffusivity_m2: float = 1.5e6,
    deposition_slope_deg: float = 0.6,
    sediment_deposition_frac: float = 0.35,
    endorheic_min_area_km2: float = 15_000.0,
    endorheic_min_depth_m: float = 120.0,
    n_post_erosion_steps: int = 0,
    output_flow_acc_raster_path: str | Path | None = None,
    n_workers: int = 1,
    tile_size: int | None = None,
    verbose: bool = True,
) -> None:
    """
    Elevate the 3D geology volume for one orogenic epoch with nappes and erosion hooks.

    Orchestrates incremental 3D kinematic tectonic uplift and thin-skinned
    foreland nappe folding over `n_steps` increments so prospective erosion
    processes can run interleaved with uplift:
        1. Read the input 3D `uint8` geology GeoTIFF and the epoch's mountain
           spine network (`spine_layer_name`, filtered to `spine_epoch`).
        2. Build the continuous asymmetric 2D orogenic uplift field and
           foreland vergence vectors (`_build_spine_uplift_field`, with optional
           2D coordinate domain warping and strike-aligned anisotropic flank
           crumpling), optionally blended via `_smooth_max_2d` with the
           intermontane plateau / crustal-welt field
           (`_build_tectonic_province_field` when `enable_province_field=True`).
        3. Build the 2D thin-skinned foreland nappe displacement field active
           above `decollement_elevation_m` (`_build_nappe_displacement_field`,
           with optional patch masking and anisotropic `uz` crest roughness).
        4. Initialize the continuous 2D `float32` `surface_m` elevation grid
           (from `input_surface_raster_path` resampled by area-average, or from
           the input geology volume) and fixed-coastline `sink_mask` (from
           `ocean_mask_path` filtered by `"Type" == "ocean"`, pinned at
           `z <= 0.0`).
        5. Divide total epoch displacements across `n_steps` increments (with
           sub-slice remainder tracking so small increments do not vanish under
           integer z-slice rounding) and iterate:
               a. Refresh continuous `surface_m` via north-up bilinear pull-warp
                  by `(inc_thrust_ux + inc_nappe_ux, inc_thrust_uy + inc_nappe_uy)`
                  plus `inc_uz + inc_nappe_uz` (clamping `sink_mask` `<= 0.0`).
               b. Apply one 3D backward-advection step (`_advect_geology_step`).
               c. If `enable_fluvial_erosion=True`, run built-in implicit D8
                  Fastscape fluvial erosion + hillslope diffusion + sediment
                  deposition (`_apply_fluvial_erosion_step`), updating both
                  `surface_m` and `geology_volume`.
               d. Apply lightweight critical-slope talus sloughing
                  (`_apply_talus_sloughing`), propagating `top_k` slice deltas
                  back into `surface_m`.
               e. If `erosion_step_fn` is provided, invoke
                  `erosion_step_fn(geology_volume, step_index, n_steps)` and
                  propagate `top_k` slice deltas back into `surface_m`.
        6. Write the updated 3D `uint8` geology GeoTIFF (preserving CRS and
           transform) to `geology_output_raster_path`, and optionally write
           continuous `surface_m` (`output_surface_raster_path`) and final-step
           `flow_acc_m2` (`output_flow_acc_raster_path`).

    EXECUTION & SCALING ARCHITECTURE:
        - Uses pure-array Numba `@njit(parallel=True)` leaf kernels running
          across `n_workers` CPU threads (e.g., `6` on a laptop, up to `30` on
          a workstation), keeping kernel boundaries clean for any future
          ROCm/GPU swap.
        - Keeps all displacement/uplift fields strictly 2D `float32` (never
          allocates 3D float arrays) so 500 m (~15 GB `uint8`) production grids
          stay memory-safe.
        - Supports optional `(y, x)` spatial tiling with halo (`tile_size`;
          `None` = single pass on downscaled dev grids, or e.g. `1024`–`2048`
          for 15 GB production / multi-GPU runs).

    ARGS:
        geology_input_raster_path (str | Path): Path to the input 3D `uint8`
            geology GeoTIFF raster.
        geology_output_raster_path (str | Path): Path where the uplifted 3D
            `uint8` geology GeoTIFF raster will be saved.
        spine_gpkg_path (str | Path): Path to the GeoPackage containing the
            generated multi-generation mountain spines.
        spine_layer_name (str): Layer name inside `spine_gpkg_path` to read.
        spine_epoch (int): Tectonic epoch filter (`uplift_epoch == spine_epoch`).
        geology_xy_resolution (int): Horizontal pixel size in meters.
        geology_z_resolution (int): Vertical slice thickness in meters.
        geology_bbox (tuple[float, float, float, float]): Geology raster extent
            `(minx, miny, maxx, maxy)` in CRS meters.
        seed (int): Random seed for deterministic peak heights, vergence
            defaults, and nappe Perlin warping.
        n_steps (int): Number of incremental uplift steps (`>= 1`) over which
            the epoch's total displacement is applied and interleaved with
            talus/erosion. Defaults to `8`.
        peak_spacing_m (float): Nominal along-spine spacing in meters between
            peaks. Defaults to `80_000.0`.
        peak_height_range_m (tuple[float, float]): `(min_m, max_m)` base master
            peak uplift range before `uplift_strength` scaling. Defaults to
            `(1_500.0, 6_500.0)`.
        peak_height_decay_scale (float): Exponential decay scale on `[0, 1]`
            controlling rarity of maximum peaks. Defaults to `0.35`.
        generation_height_decay (float): Multiplicative peak-height decay per
            branch generation. Defaults to `0.65`.
        saddle_decay_rate (float): Along-spine exponential decay rate (per
            meter) forming cols/saddles between peaks. Defaults to `0.000015`.
        foreland_half_width_m (float): Cross-ridge decay half-width in meters
            on the steeper foreland side. Defaults to `65_000.0`.
        hinterland_half_width_m (float): Cross-ridge decay half-width in meters
            on the broader hinterland side. Defaults to `120_000.0`.
        vergence_column (str | None): Optional column in the spine layer giving
            explicit foreland side (`+1` / `-1`) per master spine. Defaults to
            `None`.
        domain_warp_amplitude_m (float): [Planned] Maximum 2D coordinate warp
            in meters forwarded to `_build_spine_uplift_field`. Defaults to
            `0.0`.
        domain_warp_frequency (float): [Planned] Spatial frequency (cycles/m)
            for uplift coordinate warping. Defaults to `2.5e-6`.
        crumple_amplitude_frac (float): [Planned] Fractional amplitude of
            anisotropic strike-aligned flank crumpling. Defaults to `0.0`.
        crumple_frequency (float): [Planned] Base spatial frequency (cycles/m)
            for flank crumpling. Defaults to `2.0e-5`.
        crumple_octaves (int): [Planned] Octave count for flank crumpling.
            Defaults to `3`.
        crumple_anisotropy (float): [Planned] Along-strike vs. cross-strike
            wavelength stretch ratio for flank crumpling. Defaults to `3.5`.
        ridge_profile_power (float): Cross-ridge decay exponent (`> 0.0`)
            forwarded to `_build_spine_uplift_field` (`1.0` = sharp cusp,
            `1.8–2.0` = broad Gaussian welt). Defaults to `1.0`.
        thrust_dip_deg (float): Dip angle in `(5.0, 90.0]` degrees of the
            orogenic thrust ramp. Defaults to `35.0`.
        decollement_elevation_m (float): Elevation in meters relative to datum
            of the basal nappe detachment plane. Defaults to `-1_000.0`.
        core_pierce_threshold_m (float): Cumulative uplift in meters above
            which tectonic cover thinning begins. Defaults to `2_500.0`.
        cover_thinning_factor (float): Vertical cover-thinning strength in
            `[0.0, 1.0)` above `core_pierce_threshold_m`. Defaults to `0.35`.
        nappe_offset_m (float): Foreland offset in meters from master axes
            where the nappe belt begins. Defaults to `90_000.0`.
        nappe_belt_width_m (float): Width in meters of the foreland nappe belt.
            Defaults to `220_000.0`.
        nappe_wavelength_m (float): Dominant spacing in meters between parallel
            nappe anticline crests. Defaults to `55_000.0`.
        nappe_amplitude_m (float): Peak vertical fold amplitude in meters of
            the foreland nappes. Defaults to `450.0`.
        nappe_shortening_m (float): Horizontal foreland overthrust shortening in
            meters above the décollement. Defaults to `15_000.0`.
        nappe_asymmetry (float): Foreland fold skew in `[0.0, 0.8]`. Defaults
            to `0.35`.
        nappe_perlin_frequency (float): Spatial frequency in cycles per meter
            warping nappe fronts into salients/recesses. Defaults to `2.5e-6`.
        nappe_perlin_warp_m (float): Maximum foreland distance warp in meters.
            Defaults to `45_000.0`.
        nappe_patch_frequency (float): [Planned] Patch-mask frequency
            (cycles/m) breaking nappes into discrete regional belts. Defaults
            to `1.8e-6`.
        nappe_patch_threshold (float): [Planned] Patch-mask activation
            threshold. Defaults to `0.0`.
        nappe_roughness_amplitude_m (float): [Planned] Anisotropic fold
            roughness amplitude in meters along nappe crests. Defaults to `0.0`.
        nappe_roughness_frequency (float): [Planned] Spatial frequency
            (cycles/m) for nappe crest roughness. Defaults to `2.5e-5`.
        nappe_roughness_anisotropy (float): [Planned] Along-strike vs.
            cross-strike stretch ratio for nappe roughness. Defaults to `3.5`.
        critical_slope_deg (float): Angle of repose in `(0.0, 90.0)` degrees
            triggering talus sloughing. Defaults to `32.0`.
        talus_relaxation_passes (int): Number of talus relaxation sweeps per
            step (`0` disables sloughing). Defaults to `3`.
        deposit_regolith (bool): Whether sloughed cover deposits downslope as
            regolith (`4`). Defaults to `True`.
        erosion_step_fn (Callable[[NDArray[np.uint8], int, int], NDArray[np.uint8]] | None):
            Optional hook `(geology_volume, step_index, n_steps) ->
            geology_volume` called after each tectonic step to interleave
            prospective fluvial or glacial erosion with uplift. Defaults to
            `None`.
        enable_province_field (bool): [Planned] Whether to add
            `_build_tectonic_province_field` broad crustal welt + intermontane
            plateau uplift (e.g., Anatolia-style uplands between converging
            chains). Defaults to `False`.
        province_half_width_m (float): [Planned] Broad single-chain welt
            half-width in meters. Defaults to `220_000.0`.
        province_bridge_distance_m (float): [Planned] Maximum `d_1 + d_2`
            inter-chain capture distance in meters bridged into a plateau.
            Defaults to `480_000.0`.
        province_max_uplift_m (float): [Planned] Peak baseline plateau uplift
            in meters. Defaults to `1_200.0`.
        province_welt_fraction (float): [Planned] Single-chain welt fraction of
            `province_max_uplift_m`. Defaults to `0.35`.
        province_warp_frequency (float): [Planned] Perlin warp frequency
            (cycles/m) on province boundaries. Defaults to `1.5e-6`.
        province_warp_amplitude_m (float): [Planned] Perlin warp amplitude in
            meters on province boundaries. Defaults to `80_000.0`.
        province_relief_frequency (float): [Planned] Spatial frequency
            (cycles/m) for rolling internal plateau relief. Defaults to
            `3.5e-6`.
        province_relief_variation_frac (float): [Planned] Fractional relief
            modulation inside plateaus. Defaults to `0.35`.
        input_surface_raster_path (str | Path | None): [Planned] Optional
            continuous initial surface elevation GeoTIFF (e.g., `ocean_floor.tif`
            for Epoch 1, resampled by area-average onto the geology grid, or
            prior epoch `surface_m`) so drainage & cut-off basins inherit real
            sub-100 m continental relief from Step 0. Defaults to `None`
            (extracts from `geology_input_raster_path`).
        ocean_mask_path (str | Path | None): [Planned] Optional vector path
            containing the Ocean polygon sink (`z <= 0 m`) for implicit gridded
            drainage. Defaults to `None`.
        ocean_mask_layer (str | None): [Planned] Optional layer name inside
            `ocean_mask_path`. Defaults to `None`.
        ocean_mask_name (str | None): [Planned] Unused. Ocean features are
            selected from `ocean_mask_layer` where column `"Type" == "ocean"`
            (e.g., `water_bodies`). Ocean polygon cells stay permanently
            pinned at `z <= 0.0` (fixed coastline). Defaults to `None`.
        output_surface_raster_path (str | Path | None): [Planned] Optional path
            to write the continuous `float32` `surface_m` raster for
            `update_topography` (eliminates 100 m voxel terracing). Defaults to
            `None`.
        enable_fluvial_erosion (bool): [Planned] Whether to invoke the built-in
            `_apply_fluvial_erosion_step` (implicit gridded flow accumulation +
            Fastscape stream power) on `surface_m` & `geology_volume` at each
            step. Runs before any custom `erosion_step_fn` hook. Defaults to
            `False`.
        erosion_k_by_rock (Mapping[int, float] | None): [Planned] Erodibility
            coefficients `K` keyed by rock code. Defaults to `None`.
        erosion_m (float): [Planned] Stream-power drainage-area exponent `m`.
            Defaults to `0.45`.
        erosion_n (float): [Planned] Stream-power slope exponent `n`. Defaults
            to `1.0`.
        hillslope_diffusivity_m2 (float): [Planned] Physical hillslope
            diffusivity `kappa` in `m^2 / step` (resolution-independent).
            Defaults to `1.5e6`.
        deposition_slope_deg (float): [Planned] Slope threshold in degrees for
            valley/basin regolith deposition. Defaults to `0.6`.
        sediment_deposition_frac (float): [Planned] Fraction of routed sediment
            flux `Q_s` deposited per low-slope valley cell. Defaults to `0.35`.
        endorheic_min_area_km2 (float): [Planned] Minimum closed-basin area in
            `km^2` preserved as an internal sink. Defaults to `15_000.0`.
        endorheic_min_depth_m (float): [Planned] Minimum spill depth in meters
            preserved as an internal sink. Defaults to `120.0`.
        n_post_erosion_steps (int): Number of post-uplift fluvial + talus
            relaxation steps (`>= 0`, zero uplift) run after `n_steps` when
            `enable_fluvial_erosion=True` to deeply dissect broad welts into
            crumpled alpine divides and unroof metamorphic cores. Defaults to
            `0`.
        output_flow_acc_raster_path (str | Path | None): [Planned] Optional
            diagnostic path to write final-step `flow_acc_m2` raster for visual
            overlay in `visualize_topography`. Defaults to `None`.
        n_workers (int): Number of Numba CPU threads (`>= 1`) passed to all
            leaf kernels (e.g., `6` on laptop, up to `30` in production).
            Defaults to `1`.
        tile_size (int | None): Optional `(y, x)` tile edge length in pixels
            for chunked haloed execution (`None` = single pass). Defaults to
            `None`.

    RETURNS:
        None: Saves the updated 3D `uint8` geology GeoTIFF to
            `geology_output_raster_path`.

    RAISES:
        FileNotFoundError: If `geology_input_raster_path` or `spine_gpkg_path`
            does not exist.
        ValueError: If `n_steps < 1`, `n_workers < 1`, `tile_size < 1` (when
            provided), `spine_layer_name` is missing or empty, the geology
            raster metadata mismatches `geology_xy_resolution` /
            `geology_bbox`, or any uplift/nappe/sloughing parameter fails
            validation.

    TESTS:
        - None (visual test by the user)
    """
    ## 1. Validate paths, n_steps >= 1, n_workers >= 1, tile_size, and wrapper arguments;
    ##    configure numba.set_num_threads(n_workers) and initialize rng = np.random.default_rng(seed)
    ## 2. Read 3D uint8 geology_volume (n_z, height, width), crs, and transform via rasterio
    ## 3. Load and epoch-filter spine network from spine_gpkg_path (layer=spine_layer_name, uplift_epoch==spine_epoch),
    ##    reprojecting to the geology CRS if needed
    ## 4. Build total epoch 2D float32 displacement fields (never 3D float arrays):
    ##      uplift_m, vergence_x, vergence_y = _build_spine_uplift_field(..., domain_warp_*, crumple_*, n_workers=n_workers, tile_size=tile_size)
    ##      If enable_province_field:
    ##          province_m = _build_tectonic_province_field(..., n_workers=n_workers, tile_size=tile_size)
    ##          uplift_m = _smooth_max_2d(uplift_m, province_m, k=150.0)  # @njit(parallel=True) 2D wrapper
    ##      nappe_ux_m, nappe_uy_m, nappe_uz_m = _build_nappe_displacement_field(..., nappe_patch_*, nappe_roughness_*, n_workers=n_workers, tile_size=tile_size)
    ## 4b. Initialize continuous 2D float32 surface_m and fixed boolean sink_mask (when erosion or output_surface enabled):
    ##      - If input_surface_raster_path is provided: reproject (Resampling.average) onto geology grid -> surface_m
    ##        else: extract surface_m from geology_volume top-most non-air slice ((top_k + 1) * z_res - 5000)
    ##      - If ocean_mask_path is provided: filter layer by column "Type" == "ocean",
    ##        rasterize onto geology grid -> ocean_polygon_mask; sink_mask = ocean_polygon_mask
    ##        else: sink_mask = (surface_m <= 0.0)
    ##      - Fixed coastline policy: ocean sink_mask cells remain permanently pinned at min(surface_m, 0.0)
    ## 5. Initialize cumulative_uplift_m and 2D float32 sub-slice residual accumulators:
    ##      inc_uz = uplift_m / n_steps
    ##      cot_dip = 0.0 if thrust_dip_deg == 90.0 else 1.0 / tan(radians(thrust_dip_deg))
    ##      inc_thrust_ux = inc_uz * cot_dip * vergence_x
    ##      inc_thrust_uy = inc_uz * cot_dip * vergence_y
    ##      inc_nappe = (nappe_ux_m / n_steps, nappe_uy_m / n_steps, nappe_uz_m / n_steps)
    ##      rem_uz, rem_nappe_ux, rem_nappe_uy, rem_nappe_uz = zeros((height, width), float32)
    ## 6. For step_index in range(n_steps):
    ##      - Accumulate residuals: rem_uz += inc_uz; rem_nappe_* += inc_nappe_*
    ##      - Refresh continuous surface_m for advection: bilinear pull-warp surface_m with
    ##        north-up sign rule (x_src = x - du_x / xy_res, y_src = y + du_y / xy_res, where
    ##        du_x = inc_thrust_ux + inc_nappe_ux, du_y = inc_thrust_uy + inc_nappe_uy), then
    ##        add inc_uz + inc_nappe_uz; enforce fixed coastline:
    ##        surface_m[sink_mask] = np.minimum(surface_m[sink_mask], 0.0)
    ##      - Snap applied voxel displacements to integer multiples; subtract from residuals
    ##      - cumulative_uplift_m += step_uplift
    ##      - geology_volume = _advect_geology_step(...)
    ##      - If enable_fluvial_erosion:
    ##            geology_volume, surface_m, flow_acc_m2 = _apply_fluvial_erosion_step(
    ##                geology_volume, surface_m, sink_mask,
    ##                geology_xy_resolution, geology_z_resolution,
    ##                dt_step=1.0 / n_steps, ..., n_workers=n_workers, tile_size=tile_size,
    ##            )
    ##      - Record top_k_before; run geology_volume = _apply_talus_sloughing(...)
    ##        and apply delta (top_k_after - top_k_before) * geology_z_resolution to surface_m
    ##      - If erosion_step_fn is not None:
    ##            record top_k_before; geology_volume = erosion_step_fn(geology_volume, step_index, n_steps)
    ##            and apply delta (top_k_after - top_k_before) * geology_z_resolution to surface_m
    ## 7. Ensure output directory exists and write geology_volume (uint8 GeoTIFF) to geology_output_raster_path;
    ##    if output_surface_raster_path is provided: write continuous float32 surface_m GeoTIFF;
    ##    if output_flow_acc_raster_path is provided and flow_acc_m2 was computed: write float32 flow_acc_m2 GeoTIFF
    geology_input_path = Path(geology_input_raster_path)
    spine_path = Path(spine_gpkg_path)
    if not geology_input_path.exists():
        raise FileNotFoundError(
            f"Geology raster does not exist: {geology_input_path}"
        )
    if not spine_path.exists():
        raise FileNotFoundError(f"Spine GeoPackage does not exist: {spine_path}")
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    if n_post_erosion_steps < 0:
        raise ValueError("n_post_erosion_steps must be >= 0")
    _validate_n_workers_tile_size(n_workers, tile_size)
    if spine_layer_name == "":
        raise ValueError("spine_layer_name must be non-empty")
    if geology_xy_resolution <= 0 or geology_z_resolution <= 0:
        raise ValueError("geology resolutions must be positive")

    t_elev_start = time.perf_counter()
    _configure_numba(n_workers)
    rng = np.random.default_rng(seed)
    geology_volume, geology_crs, geology_transform = _read_geology_volume(
        geology_input_path,
        geology_xy_resolution,
        geology_z_resolution,
        geology_bbox,
    )
    spines = _load_uplift_spines(
        spine_path,
        spine_layer_name,
        spine_epoch,
        geology_crs,
    )
    grid_shape = (int(geology_volume.shape[1]), int(geology_volume.shape[2]))
    _log_sim(
        "elevate",
        f"epoch={spine_epoch} grid={grid_shape} n_steps={n_steps} "
        f"n_workers={n_workers} province={enable_province_field} "
        f"fluvial={enable_fluvial_erosion} warp={domain_warp_amplitude_m:.0f}m "
        f"crumple={crumple_amplitude_frac:.2f}",
        verbose=verbose,
    )
    t0 = time.perf_counter()
    uplift_m, vergence_x, vergence_y = _build_spine_uplift_field(
        spines,
        grid_shape,
        geology_xy_resolution,
        geology_bbox,
        rng,
        peak_spacing_m=peak_spacing_m,
        peak_height_range_m=peak_height_range_m,
        peak_height_decay_scale=peak_height_decay_scale,
        generation_height_decay=generation_height_decay,
        saddle_decay_rate=saddle_decay_rate,
        foreland_half_width_m=foreland_half_width_m,
        hinterland_half_width_m=hinterland_half_width_m,
        vergence_column=vergence_column,
        domain_warp_amplitude_m=domain_warp_amplitude_m,
        domain_warp_frequency=domain_warp_frequency,
        crumple_amplitude_frac=crumple_amplitude_frac,
        crumple_frequency=crumple_frequency,
        crumple_octaves=crumple_octaves,
        crumple_anisotropy=crumple_anisotropy,
        ridge_profile_power=ridge_profile_power,
        n_workers=n_workers,
        tile_size=tile_size,
    )
    _log_sim(
        "elevate:uplift",
        f"t={time.perf_counter() - t0:.2f}s | p99={float(np.percentile(uplift_m, 99)):.0f}m "
        f"max={float(np.max(uplift_m)):.0f}m "
        f"nonzero={100.0 * float(np.mean(uplift_m > 0.0)):.1f}%",
        verbose=verbose,
    )
    if enable_province_field:
        t0 = time.perf_counter()
        province_m = _build_tectonic_province_field(
            spines,
            grid_shape,
            geology_xy_resolution,
            geology_bbox,
            rng,
            province_half_width_m=province_half_width_m,
            province_bridge_distance_m=province_bridge_distance_m,
            province_max_uplift_m=province_max_uplift_m,
            province_welt_fraction=province_welt_fraction,
            province_warp_frequency=province_warp_frequency,
            province_warp_amplitude_m=province_warp_amplitude_m,
            province_relief_frequency=province_relief_frequency,
            province_relief_variation_frac=province_relief_variation_frac,
            n_workers=n_workers,
            tile_size=tile_size,
        )
        blended = np.empty_like(uplift_m)
        _smooth_max_2d(uplift_m, province_m, 150.0, blended)
        uplift_m = blended
        _log_sim(
            "elevate:province",
            f"t={time.perf_counter() - t0:.2f}s | p99={float(np.percentile(province_m, 99)):.0f}m "
            f"max={float(np.max(province_m)):.0f}m "
            f"nonzero={100.0 * float(np.mean(province_m > 0.0)):.1f}%",
            verbose=verbose,
        )
    t0 = time.perf_counter()
    nappe_ux_m, nappe_uy_m, nappe_uz_m = _build_nappe_displacement_field(
        spines,
        vergence_x,
        vergence_y,
        grid_shape,
        geology_xy_resolution,
        geology_bbox,
        rng,
        nappe_offset_m=nappe_offset_m,
        nappe_belt_width_m=nappe_belt_width_m,
        nappe_wavelength_m=nappe_wavelength_m,
        nappe_amplitude_m=nappe_amplitude_m,
        nappe_shortening_m=nappe_shortening_m,
        nappe_asymmetry=nappe_asymmetry,
        nappe_perlin_frequency=nappe_perlin_frequency,
        nappe_perlin_warp_m=nappe_perlin_warp_m,
        nappe_patch_frequency=nappe_patch_frequency,
        nappe_patch_threshold=nappe_patch_threshold,
        nappe_roughness_amplitude_m=nappe_roughness_amplitude_m,
        nappe_roughness_frequency=nappe_roughness_frequency,
        nappe_roughness_anisotropy=nappe_roughness_anisotropy,
        n_workers=n_workers,
        tile_size=tile_size,
    )
    _log_sim(
        "elevate:nappe",
        f"t={time.perf_counter() - t0:.2f}s | max_uz={float(np.max(nappe_uz_m)):.0f}m "
        f"nonzero={100.0 * float(np.mean(nappe_uz_m > 0.0)):.1f}%",
        verbose=verbose,
    )

    t0 = time.perf_counter()
    height, width = grid_shape
    if input_surface_raster_path is not None:
        surface_m = _resample_surface_to_geology(
            input_surface_raster_path,
            geology_crs,
            geology_transform,
            grid_shape,
        )
    else:
        surface_m = _surface_from_geology_volume(
            geology_volume,
            geology_z_resolution,
        )
    if ocean_mask_path is not None:
        sink_mask = _rasterize_ocean_sink_mask(
            ocean_mask_path,
            ocean_mask_layer,
            ocean_mask_name,
            geology_crs,
            geology_transform,
            grid_shape,
        )
    else:
        sink_mask = surface_m <= np.float32(0.0)
    surface_m = np.ascontiguousarray(surface_m, dtype=np.float32)
    surface_m[sink_mask] = np.minimum(surface_m[sink_mask], np.float32(0.0))
    _log_sim(
        "elevate:init",
        f"t={time.perf_counter() - t0:.2f}s | surface=[{float(np.min(surface_m)):.0f}, "
        f"{float(np.median(surface_m)):.0f}, {float(np.max(surface_m)):.0f}]m "
        f"sink_px={int(np.count_nonzero(sink_mask))}",
        verbose=verbose,
    )

    inc_uz = (uplift_m / np.float32(n_steps)).astype(np.float32)
    cot_dip = (
        0.0
        if thrust_dip_deg == 90.0
        else 1.0 / math.tan(math.radians(thrust_dip_deg))
    )
    inc_thrust_ux = (
        inc_uz * np.float32(cot_dip) * vergence_x
    ).astype(np.float32)
    inc_thrust_uy = (
        inc_uz * np.float32(cot_dip) * vergence_y
    ).astype(np.float32)
    inc_nappe_ux = (nappe_ux_m / np.float32(n_steps)).astype(np.float32)
    inc_nappe_uy = (nappe_uy_m / np.float32(n_steps)).astype(np.float32)
    inc_nappe_uz = (nappe_uz_m / np.float32(n_steps)).astype(np.float32)
    rem_uz = np.zeros((height, width), dtype=np.float32)
    rem_nappe_ux = np.zeros((height, width), dtype=np.float32)
    rem_nappe_uy = np.zeros((height, width), dtype=np.float32)
    rem_nappe_uz = np.zeros((height, width), dtype=np.float32)
    cumulative_uplift_m = np.zeros((height, width), dtype=np.float32)
    z_res = np.float32(geology_z_resolution)
    xy_res = np.float32(geology_xy_resolution)
    flow_acc_m2: NDArray[np.float32] | None = None

    for step_index in range(n_steps):
        t_step = time.perf_counter()
        rem_uz = (rem_uz + inc_uz).astype(np.float32)
        rem_nappe_ux = (rem_nappe_ux + inc_nappe_ux).astype(np.float32)
        rem_nappe_uy = (rem_nappe_uy + inc_nappe_uy).astype(np.float32)
        rem_nappe_uz = (rem_nappe_uz + inc_nappe_uz).astype(np.float32)
        warped_surface = np.empty_like(surface_m)
        _pull_warp_surface_kernel(
            surface_m,
            (inc_thrust_ux + inc_nappe_ux).astype(np.float32),
            (inc_thrust_uy + inc_nappe_uy).astype(np.float32),
            (inc_uz + inc_nappe_uz).astype(np.float32),
            float(geology_xy_resolution),
            warped_surface,
        )
        surface_m = warped_surface
        surface_m[sink_mask] = np.minimum(surface_m[sink_mask], np.float32(0.0))
        step_uplift = (
            np.rint(rem_uz / z_res).astype(np.float32) * z_res
        )
        step_nappe_uz = (
            np.rint(rem_nappe_uz / z_res).astype(np.float32) * z_res
        )
        step_nappe_ux = (
            np.rint(rem_nappe_ux / xy_res).astype(np.float32) * xy_res
        )
        step_nappe_uy = (
            np.rint(rem_nappe_uy / xy_res).astype(np.float32) * xy_res
        )
        rem_uz = (rem_uz - step_uplift).astype(np.float32)
        rem_nappe_ux = (rem_nappe_ux - step_nappe_ux).astype(np.float32)
        rem_nappe_uy = (rem_nappe_uy - step_nappe_uy).astype(np.float32)
        rem_nappe_uz = (rem_nappe_uz - step_nappe_uz).astype(np.float32)
        cumulative_uplift_m = (cumulative_uplift_m + step_uplift).astype(
            np.float32
        )
        t_adv0 = time.perf_counter()
        geology_volume = _advect_geology_step(
            geology_volume,
            step_uplift,
            vergence_x,
            vergence_y,
            step_nappe_ux,
            step_nappe_uy,
            step_nappe_uz,
            geology_xy_resolution,
            geology_z_resolution,
            thrust_dip_deg=thrust_dip_deg,
            decollement_elevation_m=decollement_elevation_m,
            core_pierce_threshold_m=core_pierce_threshold_m,
            cover_thinning_factor=cover_thinning_factor,
            cumulative_uplift_m=cumulative_uplift_m,
            n_workers=n_workers,
            tile_size=tile_size,
        )
        t_adv = time.perf_counter() - t_adv0
        t_fluv = 0.0
        erode_max = 0.0
        dep_max = 0.0
        if enable_fluvial_erosion:
            t_f0 = time.perf_counter()
            z_pre_fluv = surface_m.copy()
            geology_volume, surface_m, flow_acc_m2 = _apply_fluvial_erosion_step(
                geology_volume,
                surface_m,
                sink_mask,
                geology_xy_resolution,
                geology_z_resolution,
                dt_step=1.0 / float(n_steps),
                erosion_k_by_rock=erosion_k_by_rock,
                erosion_m=erosion_m,
                erosion_n=erosion_n,
                hillslope_diffusivity_m2=hillslope_diffusivity_m2,
                deposition_slope_deg=deposition_slope_deg,
                sediment_deposition_frac=sediment_deposition_frac,
                endorheic_min_area_km2=endorheic_min_area_km2,
                endorheic_min_depth_m=endorheic_min_depth_m,
                deposit_regolith=deposit_regolith,
                n_workers=n_workers,
                tile_size=tile_size,
            )
            surface_m[sink_mask] = np.minimum(
                surface_m[sink_mask],
                np.float32(0.0),
            )
            dz_fluv = surface_m - z_pre_fluv
            erode_max = float(max(0.0, -float(np.min(dz_fluv))))
            dep_max = float(max(0.0, float(np.max(dz_fluv))))
            t_fluv = time.perf_counter() - t_f0
        t_tal0 = time.perf_counter()
        top_k_before = np.empty((height, width), dtype=np.int16)
        _extract_top_k_kernel(
            np.ascontiguousarray(geology_volume, dtype=np.uint8),
            top_k_before,
            _ROCK_AIR,
        )
        geology_volume = _apply_talus_sloughing(
            geology_volume,
            geology_xy_resolution,
            geology_z_resolution,
            critical_slope_deg=critical_slope_deg,
            max_relaxation_passes=talus_relaxation_passes,
            deposit_regolith=deposit_regolith,
            n_workers=n_workers,
            tile_size=tile_size,
        )
        top_k_after = np.empty((height, width), dtype=np.int16)
        _extract_top_k_kernel(
            np.ascontiguousarray(geology_volume, dtype=np.uint8),
            top_k_after,
            _ROCK_AIR,
        )
        surface_m = (
            surface_m
            + (top_k_after.astype(np.float32) - top_k_before.astype(np.float32))
            * z_res
        ).astype(np.float32)
        t_tal = time.perf_counter() - t_tal0
        if erosion_step_fn is not None:
            _extract_top_k_kernel(
                np.ascontiguousarray(geology_volume, dtype=np.uint8),
                top_k_before,
                _ROCK_AIR,
            )
            geology_volume = erosion_step_fn(
                geology_volume,
                step_index,
                n_steps,
            )
            _extract_top_k_kernel(
                np.ascontiguousarray(geology_volume, dtype=np.uint8),
                top_k_after,
                _ROCK_AIR,
            )
            surface_m = (
                surface_m
                + (
                    top_k_after.astype(np.float32)
                    - top_k_before.astype(np.float32)
                )
                * z_res
            ).astype(np.float32)
        surface_m[sink_mask] = np.minimum(surface_m[sink_mask], np.float32(0.0))
        surf_rock = np.empty((height, width), dtype=np.uint8)
        _extract_surface_rock_kernel(
            np.ascontiguousarray(geology_volume, dtype=np.uint8),
            top_k_after,
            surf_rock,
            _ROCK_AIR,
        )
        n_sed = int(np.count_nonzero(surf_rock == _ROCK_SEDIMENTARY))
        n_meta = int(np.count_nonzero(surf_rock == _ROCK_METAMORPHIC))
        n_reg = int(np.count_nonzero(surf_rock == _ROCK_REGOLITH))
        p50, p99, zmax = np.percentile(surface_m, [50, 99, 100])
        _log_sim(
            f"elevate:step {step_index + 1:02d}/{n_steps:02d}",
            f"t={time.perf_counter() - t_step:.2f}s "
            f"(adv={t_adv:.2f}s fluv={t_fluv:.2f}s tal={t_tal:.2f}s) | "
            f"erode_max={erode_max:.0f}m dep_max={dep_max:.0f}m | "
            f"z p50={p50:.0f} p99={p99:.0f} max={zmax:.0f}m | "
            f"rock(sed/meta/reg)={n_sed}/{n_meta}/{n_reg}",
            verbose=verbose,
        )

    if enable_fluvial_erosion and n_post_erosion_steps > 0:
        for post_i in range(n_post_erosion_steps):
            t_post = time.perf_counter()
            z_pre_fluv = surface_m.copy()
            geology_volume, surface_m, flow_acc_m2 = _apply_fluvial_erosion_step(
                geology_volume,
                surface_m,
                sink_mask,
                geology_xy_resolution,
                geology_z_resolution,
                dt_step=1.0 / float(n_steps),
                erosion_k_by_rock=erosion_k_by_rock,
                erosion_m=erosion_m,
                erosion_n=erosion_n,
                hillslope_diffusivity_m2=hillslope_diffusivity_m2,
                deposition_slope_deg=deposition_slope_deg,
                sediment_deposition_frac=sediment_deposition_frac,
                endorheic_min_area_km2=endorheic_min_area_km2,
                endorheic_min_depth_m=endorheic_min_depth_m,
                deposit_regolith=deposit_regolith,
                n_workers=n_workers,
                tile_size=tile_size,
            )
            surface_m[sink_mask] = np.minimum(
                surface_m[sink_mask],
                np.float32(0.0),
            )
            dz_fluv = surface_m - z_pre_fluv
            erode_max = float(max(0.0, -float(np.min(dz_fluv))))
            dep_max = float(max(0.0, float(np.max(dz_fluv))))
            top_k_before = np.empty((height, width), dtype=np.int16)
            _extract_top_k_kernel(
                np.ascontiguousarray(geology_volume, dtype=np.uint8),
                top_k_before,
                _ROCK_AIR,
            )
            geology_volume = _apply_talus_sloughing(
                geology_volume,
                geology_xy_resolution,
                geology_z_resolution,
                critical_slope_deg=critical_slope_deg,
                max_relaxation_passes=talus_relaxation_passes,
                deposit_regolith=deposit_regolith,
                n_workers=n_workers,
                tile_size=tile_size,
            )
            top_k_after = np.empty((height, width), dtype=np.int16)
            _extract_top_k_kernel(
                np.ascontiguousarray(geology_volume, dtype=np.uint8),
                top_k_after,
                _ROCK_AIR,
            )
            surface_m = (
                surface_m
                + (
                    top_k_after.astype(np.float32)
                    - top_k_before.astype(np.float32)
                )
                * z_res
            ).astype(np.float32)
            surface_m[sink_mask] = np.minimum(
                surface_m[sink_mask],
                np.float32(0.0),
            )
            surf_rock = np.empty((height, width), dtype=np.uint8)
            _extract_surface_rock_kernel(
                np.ascontiguousarray(geology_volume, dtype=np.uint8),
                top_k_after,
                surf_rock,
                _ROCK_AIR,
            )
            n_sed = int(np.count_nonzero(surf_rock == _ROCK_SEDIMENTARY))
            n_meta = int(np.count_nonzero(surf_rock == _ROCK_METAMORPHIC))
            n_reg = int(np.count_nonzero(surf_rock == _ROCK_REGOLITH))
            p50, p99, zmax = np.percentile(surface_m, [50, 99, 100])
            _log_sim(
                f"elevate:post {post_i + 1:02d}/{n_post_erosion_steps:02d}",
                f"t={time.perf_counter() - t_post:.2f}s | "
                f"erode_max={erode_max:.0f}m dep_max={dep_max:.0f}m | "
                f"z p50={p50:.0f} p99={p99:.0f} max={zmax:.0f}m | "
                f"rock(sed/meta/reg)={n_sed}/{n_meta}/{n_reg}",
                verbose=verbose,
            )

    t_w0 = time.perf_counter()
    _write_geology_volume(
        geology_output_raster_path,
        geology_volume,
        geology_crs,
        geology_transform,
    )
    if output_surface_raster_path is not None:
        _write_float32_raster(
            output_surface_raster_path,
            surface_m,
            geology_crs,
            geology_transform,
        )
    if output_flow_acc_raster_path is not None and flow_acc_m2 is not None:
        _write_float32_raster(
            output_flow_acc_raster_path,
            flow_acc_m2,
            geology_crs,
            geology_transform,
        )
    _log_sim(
        "elevate:done",
        f"write={time.perf_counter() - t_w0:.2f}s "
        f"total={time.perf_counter() - t_elev_start:.2f}s",
        verbose=verbose,
    )


######################################################################################################
##### UPDATE TOPOGRAPHY
######################################################################################################

_TOPO_RESAMPLING_METHODS = frozenset({"bilinear", "cubic", "lanczos"})
_TOPO_RESAMPLING_ENUM = {
    "bilinear": Resampling.bilinear,
    "cubic": Resampling.cubic,
    "lanczos": Resampling.lanczos,
}
_DEFAULT_ROCK_ROUGHNESS_WEIGHTS: dict[int, float] = {
    _ROCK_AIR: 0.0,
    _ROCK_SEDIMENTARY: 0.45,
    _ROCK_METAMORPHIC: 1.0,
    _ROCK_VOLCANIC: 0.85,
    _ROCK_REGOLITH: 0.20,
}
_DEFAULT_TOPO_FLUVIAL_K: dict[int, float] = {
    _ROCK_AIR: 0.0,
    _ROCK_SEDIMENTARY: 0.8,
    _ROCK_METAMORPHIC: 0.18,
    _ROCK_VOLCANIC: 0.35,
    _ROCK_REGOLITH: 1.5,
}


def _north_up_square_pixels(transform: object) -> bool:
    affine = cast(rasterio.Affine, transform)
    return (
        float(affine.a) > 0.0
        and float(affine.e) == -float(affine.a)
        and float(affine.b) == 0.0
        and float(affine.d) == 0.0
    )


def _coarse_local_minmax(
    values: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    padded = np.pad(values, 1, mode="edge")
    windows = [
        padded[0:-2, 0:-2],
        padded[0:-2, 1:-1],
        padded[0:-2, 2:],
        padded[1:-1, 0:-2],
        padded[1:-1, 1:-1],
        padded[1:-1, 2:],
        padded[2:, 0:-2],
        padded[2:, 1:-1],
        padded[2:, 2:],
    ]
    stacked = np.stack(windows, axis=0)
    local_min = np.min(stacked, axis=0).astype(np.float32)
    local_max = np.max(stacked, axis=0).astype(np.float32)
    return local_min, local_max


def _extract_geology_surface(
    geology_raster_path: str | Path,
    geology_z_resolution: int,
) -> tuple[NDArray[np.float32], NDArray[np.uint8], CRS, object, int]:
    """
    Extract 2D surface elevation and surface rock type from a 3D geology GeoTIFF.

    Scans the multi-band `uint8` geology raster top-down (from the highest band
    `n_z` down to band `1`) one band at a time so peak memory stays strictly 2D
    even on 15 GB production rasters (never loads the full 3D volume or
    allocates a 3D boolean mask).

    For each `(y, x)` column, `top_k` is the highest 0-based z-slice index
    where the rock code is non-air (`!= 0`):
        - Occupied column (`top_k >= 0`):
              surface_elevation_m[y, x] = (top_k + 1) * geology_z_resolution
                                          - _GEOLOGY_DATUM_OFFSET_M
              surface_rock[y, x] = rock_code_at_top_k
        - All-air column (no non-air voxel):
              surface_elevation_m[y, x] = -float(_GEOLOGY_DATUM_OFFSET_M)
              surface_rock[y, x] = 0 (_ROCK_AIR)

    Using the top face `(top_k + 1) * z_res - datum_offset` consistently on
    both baseline and updated geology rasters cancels constant vertical offsets
    in `delta = updated - baseline`.

    ARGS:
        geology_raster_path (str | Path): Path to a multi-band `uint8` 3D
            geology GeoTIFF raster (bands ordered bottom-to-top, band 1 =
            `-5,000` m below datum).
        geology_z_resolution (int): Vertical slice thickness in meters (`> 0`).

    RETURNS:
        tuple[NDArray[np.float32], NDArray[np.uint8], CRS, object, int]:
            `(surface_elevation_m, surface_rock, crs, transform, band_count)`
            where `surface_elevation_m` and `surface_rock` have shape
            `(height, width)`.

    RAISES:
        FileNotFoundError: If `geology_raster_path` does not exist.
        ValueError: If `geology_z_resolution <= 0`, the raster has zero bands,
            or the raster CRS is missing.

    TESTS:
        - None (visual test by the user)
    """
    ## 1. Validate geology_raster_path exists and geology_z_resolution > 0
    ## 2. Open geology_raster_path with rasterio:
    ##      - Validate dataset.count >= 1 and dataset.crs is not None
    ##      - Extract height, width, band_count = dataset.count, crs = CRS.from_user_input(dataset.crs),
    ##        transform = dataset.transform
    ##      - Initialize top_k = np.full((height, width), -1, dtype=np.int16)
    ##      - Initialize surface_rock = np.zeros((height, width), dtype=np.uint8)
    ##      - Scan bands top-down: for band_idx in range(band_count, 0, -1):
    ##          - band = dataset.read(band_idx)   # 2D uint8 (memory-safe at 500 m)
    ##          - newly_hit = (top_k < 0) & (band != _ROCK_AIR)
    ##          - top_k[newly_hit] = band_idx - 1
    ##          - surface_rock[newly_hit] = band[newly_hit]
    ##          - If np.all(top_k >= 0): break early
    ## 3. Compute surface_elevation_m (float32):
    ##      - Where top_k >= 0: (top_k.astype(float32) + 1.0) * geology_z_resolution - _GEOLOGY_DATUM_OFFSET_M
    ##      - Where top_k < 0: -float(_GEOLOGY_DATUM_OFFSET_M)
    ## 4. Return (surface_elevation_m, surface_rock, crs, transform, band_count)
    raster_path = Path(geology_raster_path)
    if not raster_path.exists():
        raise FileNotFoundError(f"Geology raster does not exist: {raster_path}")
    if geology_z_resolution <= 0:
        raise ValueError("geology_z_resolution must be > 0")

    with rasterio.open(raster_path) as dataset:
        if dataset.count < 1:
            raise ValueError("geology raster has zero bands")
        if dataset.crs is None:
            raise ValueError("geology raster CRS is missing")
        height = int(dataset.height)
        width = int(dataset.width)
        band_count = int(dataset.count)
        crs = CRS.from_user_input(dataset.crs)
        transform = dataset.transform
        top_k = np.full((height, width), -1, dtype=np.int16)
        surface_rock = np.zeros((height, width), dtype=np.uint8)
        for band_idx in range(band_count, 0, -1):
            band = np.asarray(dataset.read(band_idx), dtype=np.uint8)
            newly_hit = (top_k < 0) & (band != _ROCK_AIR)
            top_k[newly_hit] = np.int16(band_idx - 1)
            surface_rock[newly_hit] = band[newly_hit]
            if bool(np.all(top_k >= 0)):
                break

    surface_elevation_m = np.full(
        (height, width),
        -np.float32(_GEOLOGY_DATUM_OFFSET_M),
        dtype=np.float32,
    )
    occupied = top_k >= 0
    surface_elevation_m[occupied] = (
        (top_k[occupied].astype(np.float32) + np.float32(1.0))
        * np.float32(geology_z_resolution)
        - np.float32(_GEOLOGY_DATUM_OFFSET_M)
    )
    return surface_elevation_m, surface_rock, crs, transform, band_count


def _upsample_geology_delta(
    delta_coarse_m: NDArray[np.float32],
    surface_rock_coarse: NDArray[np.uint8],
    src_crs: CRS,
    src_transform: object,
    dst_shape: tuple[int, int],
    dst_crs: CRS,
    dst_transform: object,
    resampling_method: Literal["bilinear", "cubic", "lanczos"] = "cubic",
    clamp_overshoot: bool = True,
) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
    """
    Upsample the coarse geology elevation delta and surface rock map to the topography grid.

    Reprojects `delta_coarse_m` (`updated_elev - baseline_elev`) onto the
    higher-resolution topography grid `(dst_height, dst_width)` using
    `rasterio.warp.reproject` with `resampling_method`, and reprojects
    `surface_rock_coarse` using `Resampling.nearest` so categorical rock codes
    stay exact integers in `{0, 1, 2, 3, 4}`. Destination arrays are
    zero-initialized, so topography pixels outside the geology footprint keep
    reproject fill `delta = 0.0` and rock `0`; those pixels leave the base
    topography unchanged.

    When `clamp_overshoot=True` (recommended for `"cubic"` and `"lanczos"`),
    prevents Gibbs ringing and fake negative moats around uplifted ranges
    without introducing blocky edges:
        1. Compute the 3x3 local neighborhood minimum (`coarse_local_min`) and
           maximum (`coarse_local_max`) of `delta_coarse_m` on the coarse grid
           (edge-padded via `np.pad(..., mode="edge")` and sliding 3x3 slices,
           requiring no external dependencies).
        2. Reproject both `coarse_local_min` and `coarse_local_max` to
           `dst_shape` with `Resampling.nearest`.
        3. Clip `delta_upsampled = np.clip(delta_upsampled, local_min_up,
           local_max_up)`.

    This guarantees:
        - Everywhere the coarse 3x3 neighborhood is `0` (untouched ocean floor
          / lowlands), `delta_upsampled` is bit-for-bit `0.0`.
        - Purely positive uplift never rings below `0.0`, while genuine
          negative erosion deltas (`< 0.0`) are preserved intact.

    ARGS:
        delta_coarse_m (NDArray[np.float32]): 2D coarse elevation change
            `updated_elev_m - baseline_elev_m` in meters.
        surface_rock_coarse (NDArray[np.uint8]): 2D coarse surface rock codes
            matching `delta_coarse_m.shape`.
        src_crs (CRS): CRS of the coarse geology grid.
        src_transform (object): Affine transform of the coarse geology grid.
        dst_shape (tuple[int, int]): Target `(height, width)` of the topography
            grid.
        dst_crs (CRS): CRS of the target topography grid.
        dst_transform (object): Affine transform of the target topography grid.
        resampling_method (Literal["bilinear", "cubic", "lanczos"]):
            Interpolation kernel used to upsample `delta_coarse_m`. Defaults to
            `"cubic"`.
        clamp_overshoot (bool): Whether to clamp `delta_upsampled` to the
            nearest-upsampled 3x3 coarse local `[min, max]` bracket. Defaults
            to `True`.

    RETURNS:
        tuple[NDArray[np.float32], NDArray[np.uint8]]:
            `(delta_upsampled_m, surface_rock_upsampled)` arrays of shape
            `dst_shape`.

    RAISES:
        ValueError: If input arrays are not 2D, shapes mismatch, `dst_shape`
            has non-positive dimensions, or `resampling_method` is invalid.

    TESTS:
        - None (visual test by the user)
    """
    ## 1. Validate 2D shapes match, dst_shape dimensions > 0, and resampling_method in _TOPO_RESAMPLING_METHODS
    ## 2. Map resampling_method -> rasterio.warp.Resampling (bilinear / cubic / lanczos)
    ## 3. Allocate delta_upsampled = np.zeros(dst_shape, dtype=np.float32) and reproject delta_coarse_m
    ##    with src_nodata=None, dst_nodata=None, resampling=resampling_enum.
    ##    Pixels outside the geology footprint keep the zero fill (delta = 0.0).
    ## 4. If clamp_overshoot:
    ##      - Pad delta_coarse_m by 1 px (mode="edge") and compute 3x3 window min & max
    ##        (coarse_local_min, coarse_local_max) via vectorized 9-offset NumPy slicing
    ##      - Reproject coarse_local_min and coarse_local_max to dst_shape with Resampling.nearest
    ##      - delta_upsampled = np.clip(delta_upsampled, local_min_up, local_max_up).astype(np.float32)
    ## 5. Allocate surface_rock_upsampled = np.zeros(dst_shape, dtype=np.uint8) and reproject
    ##    surface_rock_coarse to dst_shape with Resampling.nearest.
    ##    Pixels outside the geology footprint keep the zero fill (rock = 0).
    ## 6. Return (delta_upsampled, surface_rock_upsampled)
    if delta_coarse_m.ndim != 2 or surface_rock_coarse.ndim != 2:
        raise ValueError("delta and surface rock arrays must be 2D")
    if delta_coarse_m.shape != surface_rock_coarse.shape:
        raise ValueError("delta and surface rock shapes must match")
    if len(dst_shape) != 2 or dst_shape[0] <= 0 or dst_shape[1] <= 0:
        raise ValueError("dst_shape dimensions must be positive")
    if resampling_method not in _TOPO_RESAMPLING_METHODS:
        raise ValueError(f"invalid resampling_method: {resampling_method}")

    resampling_enum = _TOPO_RESAMPLING_ENUM[resampling_method]
    delta_upsampled = np.zeros(dst_shape, dtype=np.float32)
    reproject(
        source=np.asarray(delta_coarse_m, dtype=np.float32),
        destination=delta_upsampled,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        src_nodata=None,
        dst_nodata=None,
        resampling=resampling_enum,
    )
    if clamp_overshoot:
        coarse_local_min, coarse_local_max = _coarse_local_minmax(
            np.asarray(delta_coarse_m, dtype=np.float32)
        )
        local_min_up = np.zeros(dst_shape, dtype=np.float32)
        local_max_up = np.zeros(dst_shape, dtype=np.float32)
        reproject(
            source=coarse_local_min,
            destination=local_min_up,
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            src_nodata=None,
            dst_nodata=None,
            resampling=Resampling.nearest,
        )
        reproject(
            source=coarse_local_max,
            destination=local_max_up,
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            src_nodata=None,
            dst_nodata=None,
            resampling=Resampling.nearest,
        )
        delta_upsampled = np.clip(
            delta_upsampled,
            local_min_up,
            local_max_up,
        ).astype(np.float32)

    surface_rock_upsampled = np.zeros(dst_shape, dtype=np.uint8)
    reproject(
        source=np.asarray(surface_rock_coarse, dtype=np.uint8),
        destination=surface_rock_upsampled,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        src_nodata=None,
        dst_nodata=None,
        resampling=Resampling.nearest,
    )
    return delta_upsampled, surface_rock_upsampled


def _synthesize_rock_micro_relief(
    delta_upsampled_m: NDArray[np.float32],
    surface_rock_upsampled: NDArray[np.uint8],
    topo_transform: object,
    seed: int,
    amplitude_m: float = 180.0,
    gate_delta_m: float = 250.0,
    frequency: float = 4.0e-5,
    octaves: int = 4,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    sharpness: float = 2.0,
    rock_roughness_weights: Mapping[int, float] | None = None,
    n_workers: int = 1,
    tile_size: int = 512,
) -> NDArray[np.float32]:
    """
    Synthesize high-frequency, rock-weighted micro-relief gated by geology change.

    Adds fine sub-geology-pixel alpine cragginess exclusively where the geology
    changed (`|delta_upsampled_m| > 0`), preserving 100% of untouched ocean
    floor detail (`micro_relief == 0.0` wherever `delta_upsampled_m == 0.0`).

    Formula per pixel `(y, x)`:
        gate(y, x) = _smoothstep(0.0, gate_delta_m, abs(delta_upsampled_m[y, x]))
        w_rock(y, x) = roughness_lut[surface_rock_upsampled[y, x]]
        ridged(y, x) = ridged_multifractal(
            grid_x, grid_y, seed,
            frequency=frequency, octaves=octaves,
            lacunarity=lacunarity, gain=gain, sharpness=sharpness,
        )
        micro_relief(y, x) = amplitude_m * gate * w_rock * (2.0 * ridged - 1.0)

    Because `ridged_multifractal` is analytically bounded on `[0.0, 1.0]` and
    coordinate-pure, `(2.0 * ridged - 1.0)` is centered on `[-1.0, 1.0]` so
    mean mountain elevation does not drift systematically upward, and tiled
    evaluation via `_tile_coordinate_grid` + `ThreadPoolExecutor(n_workers)` is
    bit-for-bit tile-invariant and memory-safe.

    Default rock roughness weights (`_DEFAULT_ROCK_ROUGHNESS_WEIGHTS`):
        - `0` (Air): `0.0`
        - `1` (Sedimentary): `0.45` (softer rolling hills & nappes)
        - `2` (Metamorphic): `1.0` (craggy exposed crystalline cores)
        - `3` (Volcanic): `0.85` (sharp volcanic terrain)
        - `4` (Regolith): `0.20` (smooth talus aprons)

    ARGS:
        delta_upsampled_m (NDArray[np.float32]): 2D upsampled elevation change
            in meters on the topography grid.
        surface_rock_upsampled (NDArray[np.uint8]): 2D upsampled surface rock
            codes matching `delta_upsampled_m.shape`.
        topo_transform (object): North-up affine transform of the target
            topography grid (`minx = transform.c`, `maxy = transform.f`,
            `resolution = transform.a`). North-up square pixels are checked
            with exact equality: `transform.a > 0`, `transform.e == -transform.a`,
            `transform.b == 0`, and `transform.d == 0`.
        seed (int): Random seed for deterministic `ridged_multifractal` noise.
        amplitude_m (float): Maximum vertical micro-relief half-amplitude in
            meters (`>= 0.0`). `0.0` disables micro-relief and returns zeros.
            Defaults to `180.0`.
        gate_delta_m (float): Elevation change threshold in meters (`> 0.0`) at
            which the smoothstep gate reaches full amplitude `1.0`. Defaults to
            `250.0`.
        frequency (float): Base spatial frequency in cycles per meter (`> 0.0`)
            for `ridged_multifractal` (default `4.0e-5` ≈ 25 km wavelength).
            Defaults to `4.0e-5`.
        octaves (int): Number of ridged multifractal octaves (`>= 1`). Defaults
            to `4`.
        lacunarity (float): Frequency multiplier per octave (`> 0.0`). Defaults
            to `2.0`.
        gain (float): Feedback crest weight per octave (`> 0.0`). Defaults to
            `0.5`.
        sharpness (float): Ridge crest sharpness exponent (`> 0.0`). Defaults
            to `2.0`.
        rock_roughness_weights (Mapping[int, float] | None): Optional mapping
            from rock code (`0`–`4`) to non-negative roughness multiplier.
            Missing codes default to `_DEFAULT_ROCK_ROUGHNESS_WEIGHTS`.
            Defaults to `None`.
        n_workers (int): Worker threads (`>= 1`) for tiled `ThreadPoolExecutor`
            evaluation (`1` = sequential). Defaults to `1`.
        tile_size (int): Tile edge length in pixels (`>= 1`). Defaults to
            `512`.

    RETURNS:
        NDArray[np.float32]: Signed 2D micro-relief adjustment in meters of
            shape `delta_upsampled_m.shape` (exact `0.0` where
            `delta_upsampled_m == 0.0` or `amplitude_m == 0.0`).

    RAISES:
        ValueError: If array shapes mismatch or are not 2D, `amplitude_m < 0`,
            `gate_delta_m <= 0`, noise/tiling parameters are invalid,
            `topo_transform` is not north-up square pixels under the exact
            test `a > 0`, `e == -a`, `b == 0`, `d == 0`, or
            `rock_roughness_weights` has unknown rock codes or negative values.

    TESTS:
        - None (visual test by the user)
    """
    ## 1. Validate 2D shapes match, amplitude_m >= 0, gate_delta_m > 0, frequency > 0,
    ##    octaves >= 1, lacunarity > 0, gain > 0, sharpness > 0, n_workers >= 1, tile_size >= 1
    ## 2. Validate topo_transform is north-up with square pixels using exact equality:
    ##    a > 0, e == -a, b == 0, d == 0
    ## 3. Build 5-element float32 lookup table roughness_lut from _DEFAULT_ROCK_ROUGHNESS_WEIGHTS
    ##    merged with rock_roughness_weights (validate keys in _VALID_ROCK_TYPES and values >= 0.0)
    ## 4. If amplitude_m == 0.0: return np.zeros(delta_upsampled_m.shape, dtype=np.float32)
    ## 5. Partition (height, width) into tile_size x tile_size tiles (clipped at raster edges)
    ## 6. For each tile (row0, row1, col0, col1) — skipping tiles where all abs(delta) == 0.0:
    ##      - grid_x, grid_y = _tile_coordinate_grid(minx, maxy, resolution, row0, row1, col0, col1)
    ##      - ridged = ridged_multifractal(grid_x, grid_y, seed, frequency=frequency, octaves=octaves,
    ##                                     lacunarity=lacunarity, gain=gain, sharpness=sharpness)
    ##      - gate = _smoothstep(0.0, gate_delta_m, np.abs(delta_tile))
    ##      - w_rock = roughness_lut[np.clip(rock_tile, 0, 4)]
    ##      - tile_relief = np.float32(amplitude_m) * gate * w_rock * (np.float32(2.0) * ridged - np.float32(1.0))
    ## 7. Execute tiles sequentially (n_workers == 1) or via ThreadPoolExecutor(max_workers=n_workers),
    ##    stitch into relief (float32), and return relief
    if delta_upsampled_m.ndim != 2 or surface_rock_upsampled.ndim != 2:
        raise ValueError("delta and surface rock arrays must be 2D")
    if delta_upsampled_m.shape != surface_rock_upsampled.shape:
        raise ValueError("delta and surface rock shapes must match")
    if amplitude_m < 0.0:
        raise ValueError("amplitude_m must be >= 0")
    if gate_delta_m <= 0.0:
        raise ValueError("gate_delta_m must be > 0")
    if frequency <= 0.0:
        raise ValueError("frequency must be > 0")
    if octaves < 1:
        raise ValueError("octaves must be >= 1")
    if lacunarity <= 0.0:
        raise ValueError("lacunarity must be > 0")
    if gain <= 0.0:
        raise ValueError("gain must be > 0")
    if sharpness <= 0.0:
        raise ValueError("sharpness must be > 0")
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    if tile_size < 1:
        raise ValueError("tile_size must be >= 1")
    if not _north_up_square_pixels(topo_transform):
        raise ValueError("topo_transform must be north-up square pixels")

    roughness_lut = np.zeros(5, dtype=np.float32)
    merged_weights = dict(_DEFAULT_ROCK_ROUGHNESS_WEIGHTS)
    if rock_roughness_weights is not None:
        for rock_code, weight in rock_roughness_weights.items():
            if int(rock_code) not in _VALID_ROCK_TYPES:
                raise ValueError(f"unknown rock code: {rock_code}")
            if float(weight) < 0.0:
                raise ValueError("rock roughness weights must be non-negative")
            merged_weights[int(rock_code)] = float(weight)
    for rock_code, weight in merged_weights.items():
        roughness_lut[int(rock_code)] = np.float32(weight)

    relief = np.zeros(delta_upsampled_m.shape, dtype=np.float32)
    if amplitude_m == 0.0:
        return relief

    affine = cast(rasterio.Affine, topo_transform)
    minx = float(affine.c)
    maxy = float(affine.f)
    resolution = float(affine.a)
    height, width = delta_upsampled_m.shape
    tiles = _iter_xy_tiles(height, width, tile_size)

    def _evaluate_tile(
        tile: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int, NDArray[np.float32]]:
        row0, row1, col0, col1 = tile
        delta_tile = np.asarray(
            delta_upsampled_m[row0:row1, col0:col1],
            dtype=np.float32,
        )
        if bool(np.all(np.abs(delta_tile) == np.float32(0.0))):
            return (
                row0,
                row1,
                col0,
                col1,
                np.zeros(delta_tile.shape, dtype=np.float32),
            )
        rock_tile = np.asarray(
            surface_rock_upsampled[row0:row1, col0:col1],
            dtype=np.uint8,
        )
        grid_x, grid_y = _tile_coordinate_grid(
            minx,
            maxy,
            resolution,
            row0,
            row1,
            col0,
            col1,
        )
        ridged = ridged_multifractal(
            grid_x,
            grid_y,
            seed,
            frequency=frequency,
            octaves=octaves,
            lacunarity=lacunarity,
            gain=gain,
            sharpness=sharpness,
        )
        gate = _smoothstep(0.0, gate_delta_m, np.abs(delta_tile))
        w_rock = roughness_lut[np.clip(rock_tile, 0, 4)]
        tile_relief = (
            np.float32(amplitude_m)
            * gate
            * w_rock
            * (np.float32(2.0) * ridged - np.float32(1.0))
        ).astype(np.float32)
        tile_relief[delta_tile == np.float32(0.0)] = np.float32(0.0)
        return row0, row1, col0, col1, tile_relief

    if n_workers == 1:
        tile_results = [_evaluate_tile(tile) for tile in tiles]
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            tile_results = list(executor.map(_evaluate_tile, tiles))

    for row0, row1, col0, col1, tile_relief in tile_results:
        relief[row0:row1, col0:col1] = tile_relief
    return relief


def _apply_topography_fluvial_dissection(
    combined_m: NDArray[np.float32],
    delta_up_m: NDArray[np.float32],
    rock_up: NDArray[np.uint8],
    nodata_mask: NDArray[np.bool_] | None,
    cell_size_m: float,
    fluvial_erosion_steps: int,
    fluvial_erosion_k_by_rock: Mapping[int, float] | None,
    fluvial_erosion_m: float,
    fluvial_erosion_n: float,
    fluvial_diffusivity_m2: float,
    n_workers: int,
    tile_size: int,
    verbose: bool,
) -> NDArray[np.float32]:
    if fluvial_erosion_steps <= 0:
        return combined_m
    active = np.abs(delta_up_m) > np.float32(25.0)
    if nodata_mask is not None:
        active = active & ~nodata_mask
    if not bool(np.any(active)):
        return combined_m

    height, width = combined_m.shape
    ys, xs = np.nonzero(active)
    margin = 40
    r0 = max(0, int(ys.min()) - margin)
    r1 = min(height, int(ys.max()) + 1 + margin)
    c0 = max(0, int(xs.min()) - margin)
    c1 = min(width, int(xs.max()) + 1 + margin)

    k_lut = np.zeros(5, dtype=np.float32)
    merged_k = dict(_DEFAULT_TOPO_FLUVIAL_K)
    if fluvial_erosion_k_by_rock is not None:
        for rock_code, coeff in fluvial_erosion_k_by_rock.items():
            if int(rock_code) not in _VALID_ROCK_TYPES:
                raise ValueError("fluvial_erosion_k_by_rock keys must be in 0..4")
            if float(coeff) < 0.0:
                raise ValueError("fluvial_erosion_k_by_rock values must be >= 0")
            merged_k[int(rock_code)] = float(coeff)
    for rock_code, coeff in merged_k.items():
        k_lut[int(rock_code)] = np.float32(coeff)

    _configure_numba(n_workers)
    z_crop = np.ascontiguousarray(combined_m[r0:r1, c0:c1], dtype=np.float32)
    z_orig = z_crop.copy()
    rock_crop = np.ascontiguousarray(rock_up[r0:r1, c0:c1], dtype=np.uint8)
    delta_crop = delta_up_m[r0:r1, c0:c1]
    sink_crop = (np.abs(delta_crop) <= np.float32(25.0)) | (
        z_crop <= np.float32(0.0)
    )
    if nodata_mask is not None:
        sink_crop = sink_crop | nodata_mask[r0:r1, c0:c1]
    if r0 > 0:
        sink_crop[0, :] = True
    if r1 < height:
        sink_crop[-1, :] = True
    if c0 > 0:
        sink_crop[:, 0] = True
    if c1 < width:
        sink_crop[:, -1] = True
    sink_crop = np.ascontiguousarray(sink_crop, dtype=np.bool_)
    if not bool(np.any(sink_crop)):
        return combined_m

    dt_step = 1.0 / float(fluvial_erosion_steps)
    crop_h, crop_w = z_crop.shape
    t0 = time.perf_counter()
    for step_i in range(fluvial_erosion_steps):
        t_s = time.perf_counter()
        (
            receiver_idx,
            receiver_dist_m,
            stack_order,
            flow_acc_m2,
            effective_sink_mask,
            _basin_spill_m,
        ) = _compute_gridded_flow_accumulation(
            z_crop,
            sink_crop,
            cell_size_m,
            endorheic_min_area_km2=5_000.0,
            endorheic_min_depth_m=80.0,
            n_workers=n_workers,
        )
        z_before = z_crop.copy()
        z_new_flat = np.empty(crop_h * crop_w, dtype=np.float32)
        _fastscape_incision_kernel(
            z_before.reshape(-1),
            z_new_flat,
            receiver_idx.reshape(-1),
            receiver_dist_m.reshape(-1),
            stack_order,
            flow_acc_m2.reshape(-1),
            rock_crop.reshape(-1),
            effective_sink_mask.reshape(-1),
            k_lut,
            dt_step,
            float(fluvial_erosion_m),
            float(fluvial_erosion_n),
        )
        z_crop = z_new_flat.reshape(crop_h, crop_w)
        if fluvial_diffusivity_m2 > 0.0:
            stability_num = (
                fluvial_diffusivity_m2 * dt_step / (cell_size_m * cell_size_m)
            )
            n_sub = max(1, math.ceil(stability_num / 0.2))
            coeff = stability_num / float(n_sub)
            z_a = z_crop.copy()
            z_b = np.empty_like(z_a)
            for _sub in range(n_sub):
                for tr0, tr1, tc0, tc1 in _iter_xy_tiles(
                    crop_h,
                    crop_w,
                    tile_size,
                ):
                    _diffusion_sweep_kernel(
                        z_a,
                        z_b,
                        sink_crop,
                        float(coeff),
                        tr0,
                        tr1,
                        tc0,
                        tc1,
                    )
                z_a, z_b = z_b, z_a
            z_crop = np.ascontiguousarray(z_a, dtype=np.float32)
        z_crop[sink_crop] = z_orig[sink_crop]
        erode_step = float(max(0.0, float(np.max(z_before - z_crop))))
        _log_sim(
            f"topo:fluvial {step_i + 1:02d}/{fluvial_erosion_steps:02d}",
            f"t={time.perf_counter() - t_s:.2f}s crop=({crop_h}x{crop_w}) "
            f"erode_max={erode_step:.0f}m max_z={float(np.max(z_crop)):.0f}m",
            verbose=verbose,
        )

    out = combined_m.copy()
    out[r0:r1, c0:c1] = z_crop
    _log_sim(
        "topo:fluvial",
        f"total={time.perf_counter() - t0:.2f}s "
        f"net_max_incision={float(np.max(z_orig - z_crop)):.0f}m",
        verbose=verbose,
    )
    return out


def update_topography(
    base_topography_raster_path: str | Path,
    baseline_geology_raster_path: str | Path,
    updated_geology_raster_path: str | Path,
    output_topography_raster_path: str | Path,
    geology_z_resolution: int,
    seed: int,
    resampling_method: Literal["bilinear", "cubic", "lanczos"] = "cubic",
    clamp_overshoot: bool = True,
    micro_relief_amplitude_m: float = 180.0,
    micro_relief_gate_delta_m: float = 250.0,
    micro_relief_frequency: float = 4.0e-5,
    micro_relief_octaves: int = 4,
    micro_relief_lacunarity: float = 2.0,
    micro_relief_gain: float = 0.5,
    micro_relief_sharpness: float = 2.0,
    rock_roughness_weights: Mapping[int, float] | None = None,
    baseline_surface_raster_path: str | Path | None = None,
    updated_surface_raster_path: str | Path | None = None,
    clamp_micro_relief_to_base: bool = False,
    fluvial_erosion_steps: int = 0,
    fluvial_erosion_k_by_rock: Mapping[int, float] | None = None,
    fluvial_erosion_m: float = 0.45,
    fluvial_erosion_n: float = 1.0,
    fluvial_diffusivity_m2: float = 4.0e4,
    n_workers: int = 1,
    tile_size: int = 512,
    verbose: bool = True,
) -> None:
    """
    Back-extract topography from an updated 3D geology raster and fuse with base topography.

    Combines delta-reconstruction (Approach 1) with optional rock-weighted
    micro-relief synthesis (Approach 2) so that:
        - Untouched regions (`updated_geology == baseline_geology`) preserve
          100% of the fine-resolution `base_topography_raster_path` detail
          (e.g., `ocean_floor.tif` or a previous epoch's topography) with zero
          blurring, zero seams, and zero `100 m` vertical quantization steps.
        - Uplifted or eroded regions receive smooth, overshoot-clamped elevation
          changes `delta = updated_surface - baseline_surface` upsampled from
          the geology grid, plus optional high-frequency `ridged_multifractal`
          micro-relief gated by `|delta|` and weighted by surface rock type
          (craggy on exposed metamorphic/volcanic cores, softer on sedimentary
          foothills/nappes, smooth on regolith aprons).

    Multi-epoch compatible: pass `(ocean_floor.tif, base_geology.tif,
    geology_epoch_1.tif)` for Epoch 1, and `(topography_epoch_1.tif,
    geology_epoch_1.tif, geology_epoch_2.tif)` for Epoch 2.

    WORKFLOW:
        1. Extract 2D baseline surface elevation from
           `baseline_geology_raster_path` and updated surface elevation +
           surface rock type from `updated_geology_raster_path`
           (`_extract_geology_surface`), verifying identical shape, band count,
           CRS, and affine transform between the two geology rasters.
           CRS match uses `pyproj.CRS` equality; transform match uses
           rasterio `Affine` equality.
        2. Read `base_topography_raster_path` (`int16` band 1, CRS, transform,
           optional `nodata` mask). The topography transform must be north-up
           square pixels under the exact test `a > 0`, `e == -a`, `b == 0`,
           `d == 0`.
        3. Compute `delta_coarse_m = updated_elev_m - baseline_elev_m` and
           upsample both `delta_coarse_m` (with optional 3x3 local-bracket
           overshoot clamping) and `surface_rock` onto the topography grid
           (`_upsample_geology_delta`). Topography pixels outside the geology
           footprint keep reproject fill `delta = 0.0` and rock `0`, so the
           base topography there stays unchanged.
        4. Synthesize gated rock-weighted micro-relief
           (`_synthesize_rock_micro_relief`; skipped/zero when
           `micro_relief_amplitude_m == 0.0`).
        5. Combine `combined = base_topo.astype(float32) + delta_upsampled +
           micro_relief`, clip to `int16` range `[-32768.0, 32767.0]`, round
           with `np.rint`, cast to `int16` (preserving any original `nodata`
           pixels untouched), and write single-band `int16` GeoTIFF to
           `output_topography_raster_path`.

    ARGS:
        base_topography_raster_path (str | Path): Path to the high-resolution
            `int16` base topography GeoTIFF (e.g., `ocean_floor.tif` or prior
            epoch topography).
        baseline_geology_raster_path (str | Path): Path to the 3D `uint8`
            geology GeoTIFF corresponding to `base_topography_raster_path`
            before the epoch's uplift/erosion.
        updated_geology_raster_path (str | Path): Path to the 3D `uint8`
            geology GeoTIFF after the epoch's uplift/erosion.
        output_topography_raster_path (str | Path): Output path for the updated
            high-resolution `int16` topography GeoTIFF.
        geology_z_resolution (int): Vertical slice thickness of the geology
            rasters in meters (`> 0`).
        seed (int): Random seed for deterministic micro-relief noise synthesis.
        resampling_method (Literal["bilinear", "cubic", "lanczos"]):
            Interpolation kernel used to upsample the coarse geology elevation
            delta onto the topography grid. Defaults to `"cubic"`.
        clamp_overshoot (bool): Whether to clamp upsampled delta values to the
            local 3x3 coarse `[min, max]` bracket to prevent ringing/moats.
            Defaults to `True`.
        micro_relief_amplitude_m (float): Peak vertical half-amplitude in
            meters of rock-weighted micro-relief (`0.0` = pure delta
            reconstruction, Approach 1 only). Defaults to `180.0`.
        micro_relief_gate_delta_m (float): `|delta|` threshold in meters at
            which the micro-relief smoothstep gate reaches `1.0`. Defaults to
            `250.0`.
        micro_relief_frequency (float): Base spatial frequency in cycles per
            meter for `ridged_multifractal` micro-relief. Defaults to `4.0e-5`.
        micro_relief_octaves (int): Number of octaves for micro-relief noise.
            Defaults to `4`.
        micro_relief_lacunarity (float): Frequency multiplier per micro-relief
            octave. Defaults to `2.0`.
        micro_relief_gain (float): Feedback crest weight per micro-relief
            octave. Defaults to `0.5`.
        micro_relief_sharpness (float): Crest sharpness exponent for
            micro-relief ridges. Defaults to `2.0`.
        rock_roughness_weights (Mapping[int, float] | None): Optional overrides
            for per-rock roughness multipliers (`0`–`4`). Defaults to `None`
            (`_DEFAULT_ROCK_ROUGHNESS_WEIGHTS`).
        baseline_surface_raster_path (str | Path | None): Optional continuous
            baseline surface GeoTIFF (e.g., `1 km` `int16` `ocean_floor.tif`
            or prior epoch `float32` `surface_m`). Automatically resampled by
            area-average onto the geology grid via
            `_resample_surface_to_geology` to bypass `100 m` voxel
            Z-quantization. Must be provided together with
            `updated_surface_raster_path`. Defaults to `None`.
        updated_surface_raster_path (str | Path | None): Optional continuous
            updated surface GeoTIFF from `elevate_geology`, resampled by
            area-average onto the geology grid to eliminate concentric terrace
            rings. Must be provided together with
            `baseline_surface_raster_path`. Defaults to `None`.
        clamp_micro_relief_to_base (bool): When `True`, clamps
            `micro_relief_m = np.maximum(micro_relief_m, -0.5 * delta_up_m)` on
            uplifted pixels (`delta_up_m > 0.0`), strictly guaranteeing
            `combined >= base_topography` with zero foothill moats. Defaults to
            `False`.
        fluvial_erosion_steps (int): Optional number of Fastscape D8 fluvial
            micro-dissection + hillslope diffusion steps (`>= 0`) run directly
            on the cropped uplifted bounding box (`|delta_up_m| > 25 m`) of the
            fine-resolution DEM after micro-relief synthesis (pinning coastal
            lowlands with `|delta_up_m| <= 25 m` and `z <= 0` bit-identical).
            Resolves `3–12 km` crumpled alpine arêtes and tributary gorges
            below the coarse geology grid Nyquist limit. Defaults to `0`
            (disabled).
        fluvial_erosion_k_by_rock (Mapping[int, float] | None): Optional
            per-rock erodibility `K` (`0`–`4`) for fine-resolution fluvial
            micro-dissection. Defaults to `None` (`{0: 0.0, 1: 0.8, 2: 0.18,
            3: 0.35, 4: 1.5}`).
        fluvial_erosion_m (float): Stream-power drainage-area exponent `m` for
            fine-resolution fluvial dissection. Defaults to `0.45`.
        fluvial_erosion_n (float): Stream-power slope exponent `n` for
            fine-resolution fluvial dissection. Defaults to `1.0`.
        fluvial_diffusivity_m2 (float): Physical linear hillslope diffusivity
            (`m^2 / step`) smoothing sharp grid ridges during fine-resolution
            fluvial dissection. Defaults to `4.0e4`.
        n_workers (int): Worker threads (`>= 1`) for tiled micro-relief
            evaluation. Defaults to `1`.
        tile_size (int): Tile edge length in pixels (`>= 1`) for tiled
            micro-relief evaluation. Defaults to `512`.
        verbose (bool): If `True`, print timing and topography percentile
            summary with `flush=True`. Defaults to `True`.

    RETURNS:
        None: Writes the updated single-band `int16` GeoTIFF to
            `output_topography_raster_path`, preserving the base topography's
            extent, resolution, CRS, transform, and `nodata`.

    RAISES:
        FileNotFoundError: If any of the three input raster paths does not
            exist.
        ValueError: If `baseline_geology_raster_path` and
            `updated_geology_raster_path` differ in shape, band count, CRS, or
            transform (`pyproj.CRS` equality and rasterio `Affine` equality);
            if `base_topography_raster_path` lacks a CRS or a north-up
            square-pixel transform (`a > 0`, `e == -a`, `b == 0`, `d == 0`);
            or if any upsampling/micro-relief parameter fails validation.

    TESTS:
        - None (visual test by the user)
    """
    ## 1. Validate all three input paths exist and geology_z_resolution > 0
    ## 2. Extract baseline and updated coarse geology surfaces (top-down band scan, 2D peak RAM):
    ##      - If only one of baseline_surface_raster_path / updated_surface_raster_path is provided:
    ##          raise ValueError("baseline_surface_raster_path and updated_surface_raster_path must both be set or both be None")
    ##      - If both are provided:
    ##          * Validate both surface files exist (else FileNotFoundError), are single-band float32
    ##          * Read continuous float32 base_elev_m and upd_elev_m (plus their CRS and transforms)
    ##          * Scan updated_geology_raster_path only for upd_rock, upd_crs, upd_transform
    ##          * Verify both surface rasters match updated_geology_raster_path in (height, width),
    ##            pyproj.CRS equality, and rasterio Affine equality (else raise ValueError)
    ##      - Else (legacy voxel path):
    ##          base_elev_m, _base_rock, base_crs, base_transform, base_bands = _extract_geology_surface(
    ##              baseline_geology_raster_path, geology_z_resolution
    ##          )
    ##          upd_elev_m, upd_rock, upd_crs, upd_transform, upd_bands = _extract_geology_surface(
    ##              updated_geology_raster_path, geology_z_resolution
    ##          )
    ## 3. Verify baseline and updated geology match in shape, band count, CRS, and affine transform
    ##    (CRS via pyproj.CRS equality; transform via rasterio Affine equality; else raise ValueError)
    ## 4. Read base_topography_raster_path (band 1, height, width, crs, transform, nodata):
    ##      - Validate topo CRS is present and transform is north-up square pixels
    ##        using exact equality: a > 0, e == -a, b == 0, d == 0
    ##      - Record nodata_mask = (base_topo == nodata) if nodata is not None else None
    ## 5. Compute delta_coarse_m = (upd_elev_m - base_elev_m).astype(np.float32)
    ## 6. Upsample delta and surface rock to topography grid:
    ##      delta_up_m, rock_up = _upsample_geology_delta(
    ##          delta_coarse_m, upd_rock, upd_crs, upd_transform,
    ##          (topo_height, topo_width), topo_crs, topo_transform,
    ##          resampling_method=resampling_method,
    ##          clamp_overshoot=clamp_overshoot,
    ##      )
    ## 7. Synthesize gated rock-weighted micro-relief:
    ##      micro_relief_m = _synthesize_rock_micro_relief(
    ##          delta_up_m, rock_up, topo_transform, seed,
    ##          amplitude_m=micro_relief_amplitude_m,
    ##          gate_delta_m=micro_relief_gate_delta_m,
    ##          frequency=micro_relief_frequency,
    ##          octaves=micro_relief_octaves,
    ##          lacunarity=micro_relief_lacunarity,
    ##          gain=micro_relief_gain,
    ##          sharpness=micro_relief_sharpness,
    ##          rock_roughness_weights=rock_roughness_weights,
    ##          n_workers=n_workers,
    ##          tile_size=tile_size,
    ##      )
    ## 8. Fuse and quantize to int16:
    ##      - If clamp_micro_relief_to_base:
    ##          where delta_up_m > 0.0: micro_relief_m = np.maximum(micro_relief_m, -0.5 * delta_up_m)
    ##          (guarantees uplifted foothills never carve sub-sea-level moats below base_topography)
    ##      combined = base_topo.astype(np.float32) + delta_up_m + micro_relief_m
    ##      out_raster = np.rint(np.clip(combined, -32768.0, 32767.0)).astype(np.int16)
    ##      If nodata_mask is not None: out_raster[nodata_mask] = nodata
    ## 9. Ensure output directory exists and write single-band int16 GeoTIFF to
    ##    output_topography_raster_path preserving topo CRS, transform, and nodata
    base_topo_path = Path(base_topography_raster_path)
    baseline_geology_path = Path(baseline_geology_raster_path)
    updated_geology_path = Path(updated_geology_raster_path)
    if not base_topo_path.exists():
        raise FileNotFoundError(
            f"Base topography raster does not exist: {base_topo_path}"
        )
    if not baseline_geology_path.exists():
        raise FileNotFoundError(
            f"Baseline geology raster does not exist: {baseline_geology_path}"
        )
    if not updated_geology_path.exists():
        raise FileNotFoundError(
            f"Updated geology raster does not exist: {updated_geology_path}"
        )
    if geology_z_resolution <= 0:
        raise ValueError("geology_z_resolution must be > 0")
    if fluvial_erosion_steps < 0:
        raise ValueError("fluvial_erosion_steps must be >= 0")
    if fluvial_erosion_m < 0.0 or fluvial_erosion_n <= 0.0:
        raise ValueError("fluvial erosion exponents are invalid")
    if fluvial_diffusivity_m2 < 0.0:
        raise ValueError("fluvial_diffusivity_m2 must be >= 0")

    if (baseline_surface_raster_path is None) != (
        updated_surface_raster_path is None
    ):
        raise ValueError(
            "baseline_surface_raster_path and updated_surface_raster_path "
            "must both be set or both be None"
        )

    if (
        baseline_surface_raster_path is not None
        and updated_surface_raster_path is not None
    ):
        (
            _upd_voxel_elev,
            upd_rock,
            upd_crs,
            upd_transform,
            upd_bands,
        ) = _extract_geology_surface(
            updated_geology_path,
            geology_z_resolution,
        )
        with rasterio.open(baseline_geology_path) as baseline_ds:
            if baseline_ds.crs is None:
                raise ValueError("geology raster CRS is missing")
            base_crs = CRS.from_user_input(baseline_ds.crs)
            base_transform = baseline_ds.transform
            base_bands = int(baseline_ds.count)
            base_shape = (int(baseline_ds.height), int(baseline_ds.width))
        if (
            base_shape != upd_rock.shape
            or base_bands != upd_bands
            or base_crs != upd_crs
            or base_transform != upd_transform
        ):
            raise ValueError(
                "baseline and updated geology rasters must match in shape, "
                "band count, CRS, and transform"
            )
        geology_shape = (int(upd_rock.shape[0]), int(upd_rock.shape[1]))
        base_elev_m = _resample_surface_to_geology(
            baseline_surface_raster_path,
            upd_crs,
            upd_transform,
            geology_shape,
        )
        upd_elev_m = _resample_surface_to_geology(
            updated_surface_raster_path,
            upd_crs,
            upd_transform,
            geology_shape,
        )
        if (
            base_elev_m.shape != geology_shape
            or upd_elev_m.shape != geology_shape
            or base_elev_m.dtype != np.float32
            or upd_elev_m.dtype != np.float32
        ):
            raise ValueError(
                "surface rasters must match updated geology shape, CRS, "
                "and transform"
            )
    else:
        (
            base_elev_m,
            _base_rock,
            base_crs,
            base_transform,
            base_bands,
        ) = _extract_geology_surface(
            baseline_geology_path,
            geology_z_resolution,
        )
        (
            upd_elev_m,
            upd_rock,
            upd_crs,
            upd_transform,
            upd_bands,
        ) = _extract_geology_surface(
            updated_geology_path,
            geology_z_resolution,
        )
        if (
            base_elev_m.shape != upd_elev_m.shape
            or base_bands != upd_bands
            or base_crs != upd_crs
            or base_transform != upd_transform
        ):
            raise ValueError(
                "baseline and updated geology rasters must match in shape, "
                "band count, CRS, and transform"
            )

    with rasterio.open(base_topo_path) as dataset:
        if dataset.crs is None:
            raise ValueError("base topography CRS is missing")
        if not _north_up_square_pixels(dataset.transform):
            raise ValueError(
                "base topography transform must be north-up square pixels"
            )
        base_topo = np.asarray(dataset.read(1))
        topo_height = int(dataset.height)
        topo_width = int(dataset.width)
        topo_crs = CRS.from_user_input(dataset.crs)
        topo_transform = dataset.transform
        nodata = dataset.nodata
    nodata_mask = None if nodata is None else base_topo == nodata

    t_topo_start = time.perf_counter()
    delta_mode = (
        "continuous"
        if baseline_surface_raster_path is not None
        else "voxel"
    )
    delta_coarse_m = (upd_elev_m - base_elev_m).astype(np.float32)
    t_up0 = time.perf_counter()
    delta_up_m, rock_up = _upsample_geology_delta(
        delta_coarse_m,
        upd_rock,
        upd_crs,
        upd_transform,
        (topo_height, topo_width),
        topo_crs,
        topo_transform,
        resampling_method=resampling_method,
        clamp_overshoot=clamp_overshoot,
    )
    t_up = time.perf_counter() - t_up0
    t_mr0 = time.perf_counter()
    micro_relief_m = _synthesize_rock_micro_relief(
        delta_up_m,
        rock_up,
        topo_transform,
        seed,
        amplitude_m=micro_relief_amplitude_m,
        gate_delta_m=micro_relief_gate_delta_m,
        frequency=micro_relief_frequency,
        octaves=micro_relief_octaves,
        lacunarity=micro_relief_lacunarity,
        gain=micro_relief_gain,
        sharpness=micro_relief_sharpness,
        rock_roughness_weights=rock_roughness_weights,
        n_workers=n_workers,
        tile_size=tile_size,
    )
    t_mr = time.perf_counter() - t_mr0
    if clamp_micro_relief_to_base:
        uplifted = delta_up_m > np.float32(0.0)
        micro_relief_m = micro_relief_m.copy()
        micro_relief_m[uplifted] = np.maximum(
            micro_relief_m[uplifted],
            np.float32(-0.5) * delta_up_m[uplifted],
        )
    combined = (
        base_topo.astype(np.float32) + delta_up_m + micro_relief_m
    ).astype(np.float32)
    t_fluv0 = time.perf_counter()
    if fluvial_erosion_steps > 0:
        combined = _apply_topography_fluvial_dissection(
            combined,
            delta_up_m,
            rock_up,
            nodata_mask,
            float(cast(rasterio.Affine, topo_transform).a),
            fluvial_erosion_steps=fluvial_erosion_steps,
            fluvial_erosion_k_by_rock=fluvial_erosion_k_by_rock,
            fluvial_erosion_m=fluvial_erosion_m,
            fluvial_erosion_n=fluvial_erosion_n,
            fluvial_diffusivity_m2=fluvial_diffusivity_m2,
            n_workers=n_workers,
            tile_size=tile_size,
            verbose=verbose,
        )
    t_fluv = time.perf_counter() - t_fluv0
    out_raster = np.rint(np.clip(combined, -32768.0, 32767.0)).astype(np.int16)
    if nodata_mask is not None:
        out_raster[nodata_mask] = np.int16(nodata)

    t_wr0 = time.perf_counter()
    output_path = Path(output_topography_raster_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_kwargs: dict[str, object] = {
        "driver": "GTiff",
        "height": topo_height,
        "width": topo_width,
        "count": 1,
        "dtype": "int16",
        "crs": topo_crs.to_wkt(),
        "transform": topo_transform,
    }
    if nodata is not None:
        write_kwargs["nodata"] = nodata
    with rasterio.open(output_path, "w", **write_kwargs) as dataset:
        dataset.write(out_raster, 1)
    t_wr = time.perf_counter() - t_wr0
    valid = (
        out_raster[~nodata_mask]
        if nodata_mask is not None
        else out_raster.reshape(-1)
    )
    q = np.percentile(valid, [0, 50, 90, 99, 100])
    _log_sim(
        "topo:done",
        f"mode={delta_mode} total={time.perf_counter() - t_topo_start:.2f}s "
        f"(upsample={t_up:.2f}s micro_relief={t_mr:.2f}s fluvial={t_fluv:.2f}s "
        f"write={t_wr:.2f}s) | "
        f"min={q[0]:.0f} p50={q[1]:.0f} p90={q[2]:.0f} p99={q[3]:.0f} max={q[4]:.0f}m",
        verbose=verbose,
    )



##################################################################################################################
##### VOLCANISM
###################################################################################################################

_VALID_PROVINCE_TYPES = frozenset(
    {"hotspot", "localized_extension", "post_collisional"}
)
_VALID_EDIFICE_PROFILES = frozenset(
    {"shield", "cinder", "maar", "stratovolcano"}
)
_GEOLOGY_FLOOR_ELEV_M = -5_000.0
_EDT_INF = 1.0e20


def _inverted_smoothstep(
    edge_high: float,
    edge_low: float,
    values: NDArray[np.float32],
) -> NDArray[np.float32]:
    return (
        np.float32(1.0) - _smoothstep(edge_low, edge_high, values)
    ).astype(np.float32)


@njit()
def _edt_1d_squared(
    cost: NDArray[np.float64],
    dist: NDArray[np.float64],
    sites: NDArray[np.int32],
    bounds: NDArray[np.float64],
) -> None:
    n = cost.shape[0]
    k = 0
    sites[0] = 0
    bounds[0] = -_EDT_INF
    bounds[1] = _EDT_INF
    for q in range(1, n):
        while True:
            site = sites[k]
            split = (
                (cost[q] + float(q * q)) - (cost[site] + float(site * site))
            ) / (2.0 * float(q - site))
            if split > bounds[k]:
                break
            k -= 1
        k += 1
        sites[k] = q
        bounds[k] = split
        bounds[k + 1] = _EDT_INF
    k = 0
    for q in range(n):
        while bounds[k + 1] < float(q):
            k += 1
        site = sites[k]
        delta = float(q - site)
        dist[q] = delta * delta + cost[site]


@njit()
def _squared_edt_2d(
    features: NDArray[np.bool_],
) -> NDArray[np.float64]:
    height, width = features.shape
    grid = np.empty((height, width), dtype=np.float64)
    for row in range(height):
        for col in range(width):
            grid[row, col] = 0.0 if features[row, col] else _EDT_INF
    tmp = np.empty((height, width), dtype=np.float64)
    col_cost = np.empty(height, dtype=np.float64)
    col_dist = np.empty(height, dtype=np.float64)
    col_sites = np.empty(height, dtype=np.int32)
    col_bounds = np.empty(height + 1, dtype=np.float64)
    for col in range(width):
        for row in range(height):
            col_cost[row] = grid[row, col]
        _edt_1d_squared(col_cost, col_dist, col_sites, col_bounds)
        for row in range(height):
            tmp[row, col] = col_dist[row]
    row_cost = np.empty(width, dtype=np.float64)
    row_dist = np.empty(width, dtype=np.float64)
    row_sites = np.empty(width, dtype=np.int32)
    row_bounds = np.empty(width + 1, dtype=np.float64)
    out = np.empty((height, width), dtype=np.float64)
    for row in range(height):
        for col in range(width):
            row_cost[col] = tmp[row, col]
        _edt_1d_squared(row_cost, row_dist, row_sites, row_bounds)
        for col in range(width):
            out[row, col] = row_dist[col]
    return out


def _distance_to_false_px(
    inside_mask: NDArray[np.bool_],
) -> NDArray[np.float32]:
    padded = np.pad(inside_mask, 1, constant_values=False)
    squared = _squared_edt_2d(np.logical_not(padded))
    dist = np.sqrt(squared[1:-1, 1:-1]).astype(np.float32)
    dist[~inside_mask] = np.float32(0.0)
    return dist


def _linestring_parts(geom: BaseGeometry) -> list[LineString]:
    if geom.is_empty:
        return []
    if geom.geom_type == "LineString" and isinstance(geom, LineString):
        return [geom]
    if geom.geom_type in {"MultiLineString", "GeometryCollection"}:
        parts: list[LineString] = []
        for part in geom.geoms:
            parts.extend(_linestring_parts(part))
        return parts
    return []


@njit()
def _spread_lava_flow_kernel(
    surf_crop: NDArray[np.float32],
    lava_added: NDArray[np.float32],
    vents_r: NDArray[np.int32],
    vents_c: NDArray[np.int32],
    max_distance_m: float,
    max_thickness_m: float,
    budget_per_vent: float,
    cell_size_m: float,
    cooling_slope_drop_m_per_km: float,
) -> None:
    height, width = surf_crop.shape
    n_cells = height * width
    heap_elev = np.empty(n_cells, dtype=np.float32)
    heap_idx = np.empty(n_cells, dtype=np.int32)
    visited = np.zeros(n_cells, dtype=np.uint8)
    cell_area_m2 = cell_size_m * cell_size_m
    n_vents = vents_r.shape[0]
    for vent_i in range(n_vents):
        vr = int(vents_r[vent_i])
        vc = int(vents_c[vent_i])
        if vr < 0 or vr >= height or vc < 0 or vc >= width:
            continue
        visited[:] = 0
        remaining_vol = budget_per_vent
        start_idx = vr * width + vc
        size = _min_heap_push(
            heap_elev,
            heap_idx,
            0,
            float(surf_crop[vr, vc]),
            start_idx,
        )
        visited[start_idx] = 1
        vent_elev = float(surf_crop[vr, vc])
        while size > 0 and remaining_vol > 0.0:
            size, _elev, idx = _min_heap_pop(heap_elev, heap_idx, size)
            row = idx // width
            col = idx - row * width
            dist_m = math.hypot(float(row - vr), float(col - vc)) * cell_size_m
            if dist_m > max_distance_m:
                continue
            if float(surf_crop[row, col]) <= 0.0:
                continue
            max_elev_here = vent_elev - cooling_slope_drop_m_per_km * (
                dist_m / 1000.0
            )
            cap_t = max_thickness_m * max(0.0, 1.0 - dist_m / max_distance_m)
            if dist_m > 0.0:
                cool_cap = max(0.0, max_elev_here - float(surf_crop[row, col]))
                cap_t = min(cap_t, cool_cap)
            add_t = min(
                max(0.0, cap_t - float(lava_added[row, col])),
                remaining_vol / cell_area_m2,
            )
            lava_added[row, col] = np.float32(
                float(lava_added[row, col]) + add_t
            )
            remaining_vol -= add_t * cell_area_m2
            here_elev = float(surf_crop[row, col]) + float(
                lava_added[row, col]
            )
            for d_row in (-1, 0, 1):
                for d_col in (-1, 0, 1):
                    if d_row == 0 and d_col == 0:
                        continue
                    n_row = row + d_row
                    n_col = col + d_col
                    if (
                        n_row < 0
                        or n_row >= height
                        or n_col < 0
                        or n_col >= width
                    ):
                        continue
                    n_dist = (
                        math.hypot(float(n_row - vr), float(n_col - vc))
                        * cell_size_m
                    )
                    if n_dist > max_distance_m:
                        continue
                    n_idx = n_row * width + n_col
                    if visited[n_idx] != 0:
                        continue
                    if float(surf_crop[n_row, n_col]) < here_elev:
                        visited[n_idx] = 1
                        size = _min_heap_push(
                            heap_elev,
                            heap_idx,
                            size,
                            float(surf_crop[n_row, n_col]),
                            n_idx,
                        )


def _load_magmatic_epoch(
    magmatic_province_gpkg: str | Path,
    magmatic_province_layer: str,
    volc_epoch: int,
) -> GeoDataFrame:
    """
    Load and validate magmatic province polygons for a single volcanic epoch.

    ARGS:
        magmatic_province_gpkg (str | Path): Path to the input GeoPackage
            containing magmatic province polygons.
        magmatic_province_layer (str): Layer name inside
            `magmatic_province_gpkg` (e.g., `"magmatic_provinces"`).
        volc_epoch (int): Target volcanic epoch to filter on (`volc_epoch ==`
            column value).

    RETURNS:
        GeoDataFrame: Filtered `GeoDataFrame` (reset 0-based index) containing
            only valid `Polygon` / `MultiPolygon` rows for `volc_epoch`. May be
            empty if no provinces belong to `volc_epoch`.

    RAISES:
        FileNotFoundError: If `magmatic_province_gpkg` does not exist.
        ValueError: If the layer lacks a CRS; if required columns
            (`"province_name"`, `"province_type"`, `"volc_epoch"`,
            `"intensity"`, `"geometry"`) are missing; if any row for
            `volc_epoch` has an unknown `province_type`, a non-positive
            `intensity`, or a null / non-polygonal geometry.
    """
    gpkg_path = Path(magmatic_province_gpkg)
    if not gpkg_path.exists():
        raise FileNotFoundError(
            f"Magmatic province GeoPackage does not exist: {gpkg_path}"
        )
    epoch_gdf = gpd.read_file(gpkg_path, layer=magmatic_province_layer)
    if epoch_gdf.crs is None:
        raise ValueError("magmatic province layer CRS is missing")
    required = {
        "province_name",
        "province_type",
        "volc_epoch",
        "intensity",
        "geometry",
    }
    if not required <= set(epoch_gdf.columns):
        raise ValueError("magmatic province layer is missing required columns")
    epoch_gdf = epoch_gdf.loc[
        epoch_gdf["volc_epoch"] == volc_epoch
    ].reset_index(drop=True)
    for row in epoch_gdf.itertuples(index=False):
        geom = row.geometry
        if (
            geom is None
            or geom.is_empty
            or geom.geom_type not in {"Polygon", "MultiPolygon"}
        ):
            raise ValueError(
                "magmatic province geometry must be a Polygon or MultiPolygon"
            )
        ptype = str(row.province_type).strip()
        if ptype not in _VALID_PROVINCE_TYPES:
            raise ValueError(f"Unknown province_type: {ptype}")
        try:
            intensity = float(row.intensity)
        except (TypeError, ValueError) as exc:
            raise ValueError("province intensity must be a positive finite number") from exc
        if not math.isfinite(intensity) or intensity <= 0.0:
            raise ValueError("province intensity must be a positive finite number")
    return epoch_gdf


def _crop_province_window(
    province_geom: BaseGeometry,
    transform: rasterio.Affine,
    grid_shape: tuple[int, int],
    margin_m: float,
) -> tuple[
    int,
    int,
    int,
    int,
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.bool_],
    NDArray[np.float32],
]:
    """
    Crop the geology grid around a province polygon and build its interior weight field.

    Computes a padded bounding-box slice `(r0, r1, c0, c1)`, world-meter
    coordinate grids `(grid_x, grid_y)` via `_tile_coordinate_grid`, a
    rasterized polygon mask `inside_mask`, and a smooth normalized interior /
    medial-axis distance weight `interior_weight` in `[0.0, 1.0]` using an
    exact pure-Numba/NumPy 2-pass 1D squared Euclidean distance transform
    (no external `scipy` dependency).

    ARGS:
        province_geom (BaseGeometry): Province `Polygon` or `MultiPolygon` in
            the geology raster CRS (meters).
        transform (rasterio.Affine): North-up square-pixel affine transform of
            the geology grid.
        grid_shape (tuple[int, int]): Full `(height, width)` of the geology
            grid in pixels.
        margin_m (float): Non-negative horizontal padding in meters added
            around `province_geom.bounds` so downhill lava flows can spill
            beyond the polygon edge.

    RETURNS:
        tuple[int, int, int, int, NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_], NDArray[np.float32]]:
            `(r0, r1, c0, c1, grid_x, grid_y, inside_mask, interior_weight)`
            where `grid_x`, `grid_y`, `inside_mask`, and `interior_weight` all
            have shape `(r1 - r0, c1 - c0)`. `interior_weight` is `0.0` outside
            `inside_mask` and rises smoothly via `_smoothstep(0.0, 1.0, norm_d)`
            to `1.0` at the deepest interior / medial axis.

    RAISES:
        ValueError: If `margin_m < 0.0`, `transform` is not north-up square
            pixels, or the province does not overlap `grid_shape`.
    """
    if margin_m < 0.0:
        raise ValueError("margin_m must be >= 0.0")
    if not _north_up_square_pixels(transform):
        raise ValueError("transform must be north-up square pixels")
    cell_size_m = float(transform.a)
    height, width = grid_shape
    minx, miny, maxx, maxy = province_geom.bounds
    c0 = max(
        0,
        math.floor((minx - margin_m - float(transform.c)) / cell_size_m),
    )
    c1 = min(
        width,
        math.ceil((maxx + margin_m - float(transform.c)) / cell_size_m),
    )
    r0 = max(
        0,
        math.floor((float(transform.f) - (maxy + margin_m)) / cell_size_m),
    )
    r1 = min(
        height,
        math.ceil((float(transform.f) - (miny - margin_m)) / cell_size_m),
    )
    if r0 >= r1 or c0 >= c1:
        raise ValueError("province geometry falls outside geology grid")
    grid_x, grid_y = _tile_coordinate_grid(
        float(transform.c),
        float(transform.f),
        cell_size_m,
        r0,
        r1,
        c0,
        c1,
    )
    crop_transform = transform * rasterio.Affine.translation(c0, r0)
    inside_mask = (
        rasterize(
            [(province_geom, 1)],
            out_shape=(r1 - r0, c1 - c0),
            transform=crop_transform,
            fill=0,
            all_touched=True,
            dtype="uint8",
        )
        == 1
    )
    dist_m = _distance_to_false_px(inside_mask) * np.float32(cell_size_m)
    scale = max(float(dist_m.max()), cell_size_m)
    norm_d = (dist_m / np.float32(scale)).astype(np.float32)
    interior_weight = _smoothstep(0.0, 1.0, norm_d)
    interior_weight = np.where(
        inside_mask, interior_weight, np.float32(0.0)
    ).astype(np.float32)
    return r0, r1, c0, c1, grid_x, grid_y, inside_mask, interior_weight


def _apply_thermal_dome_crop(
    vol_crop: NDArray[np.uint8],
    surf_crop: NDArray[np.float32],
    dome_height_m: NDArray[np.float32],
    geology_z_resolution: int,
    fill_rock: int = _ROCK_METAMORPHIC,
) -> None:
    """
    Vertically arch host rock columns and continuous surface upward over a thermal plume.

    Shifts existing stratigraphic columns upward by `dome_height_m` (filling
    the bottom gap with `fill_rock`) and adds `dome_height_m` to `surf_crop` in
    place so overlying sedimentary and metamorphic strata visibly dome over the
    rising magmatic body.

    ARGS:
        vol_crop (NDArray[np.uint8]): Mutable cropped 3D `(n_z, h, w)` geology
            array updated in-place.
        surf_crop (NDArray[np.float32]): Mutable cropped 2D `(h, w)` continuous
            surface elevation in meters updated in-place.
        dome_height_m (NDArray[np.float32]): Non-negative 2D `(h, w)` thermal
            uplift field in meters (cells with `<= 0.0` are untouched).
        geology_z_resolution (int): Vertical voxel thickness in meters (`> 0`).
        fill_rock (int): Rock code (`1`–`4`) written into bottom slices exposed
            by upward column shift. Defaults to `_ROCK_METAMORPHIC` (`2`).
    """
    if vol_crop.ndim != 3:
        raise ValueError("vol_crop must be a 3D array")
    if (
        surf_crop.shape != dome_height_m.shape
        or surf_crop.shape != vol_crop.shape[1:]
    ):
        raise ValueError("dome crop arrays must share the same 2D shape")
    if geology_z_resolution <= 0:
        raise ValueError("geology_z_resolution must be > 0")
    n_z = int(vol_crop.shape[0])
    height, width = surf_crop.shape
    z_res = float(geology_z_resolution)
    for row in range(height):
        for col in range(width):
            dh = float(dome_height_m[row, col])
            if dh <= 0.0:
                continue
            surf_crop[row, col] = np.float32(float(surf_crop[row, col]) + dh)
            dk = round(dh / z_res)
            if dk > 0:
                for k in range(n_z - 1, -1, -1):
                    if k >= dk:
                        vol_crop[k, row, col] = vol_crop[k - dk, row, col]
                    else:
                        vol_crop[k, row, col] = np.uint8(fill_rock)
            top_k = (
                math.floor(
                    (float(surf_crop[row, col]) - _GEOLOGY_FLOOR_ELEV_M) / z_res
                )
                - 1
            )
            top_k = min(max(top_k, -1), n_z - 1)
            if top_k + 1 < n_z:
                vol_crop[top_k + 1 :, row, col] = _ROCK_AIR


def _emplace_subsurface_intrusion_crop(
    vol_crop: NDArray[np.uint8],
    surf_crop: NDArray[np.float32],
    roof_elev_m: NDArray[np.float32],
    base_elev_m: float | NDArray[np.float32],
    geology_z_resolution: int,
    mask: NDArray[np.bool_] | None = None,
) -> None:
    """
    Emplace subsurface volcanic/magmatic rock (`_ROCK_VOLCANIC = 3`) inside a cropped volume.

    Overwrites host voxels with `_ROCK_VOLCANIC` (`3`) strictly between
    `base_elev_m` and `min(roof_elev_m, surf_crop)` without altering
    `surf_crop`. One shared routine handles hotspot magma lenses,
    post-collisional batholiths, extensional dike walls, and patchy mid-depth
    sills.

    ARGS:
        vol_crop (NDArray[np.uint8]): Mutable cropped 3D `(n_z, h, w)` geology
            array updated in-place.
        surf_crop (NDArray[np.float32]): Read-only cropped 2D `(h, w)`
            continuous surface elevation in meters (caps intrusion roof so no
            air voxels are filled).
        roof_elev_m (NDArray[np.float32]): 2D `(h, w)` target roof elevation in
            meters (relative to datum `0 m`).
        base_elev_m (float | NDArray[np.float32]): Scalar or 2D `(h, w)` base
            elevation in meters (e.g., `_GEOLOGY_FLOOR_ELEV_M = -5000.0` for
            batholiths/lenses/dikes, or a 2D sill floor for perched sills).
        geology_z_resolution (int): Vertical voxel thickness in meters (`> 0`).
        mask (NDArray[np.bool_] | None): Optional 2D `(h, w)` boolean mask
            restricting emplacement to `True` cells. Defaults to `None` (all
            cells in crop).
    """
    if vol_crop.ndim != 3:
        raise ValueError("vol_crop must be a 3D array")
    if roof_elev_m.shape != vol_crop.shape[1:] or surf_crop.shape != vol_crop.shape[1:]:
        raise ValueError("intrusion crop arrays must share the same 2D shape")
    if geology_z_resolution <= 0:
        raise ValueError("geology_z_resolution must be > 0")
    if mask is not None and mask.shape != vol_crop.shape[1:]:
        raise ValueError("mask must match the crop shape")
    if isinstance(base_elev_m, np.ndarray):
        if base_elev_m.shape != vol_crop.shape[1:]:
            raise ValueError("base_elev_m array must match the crop shape")
        base_grid = np.asarray(base_elev_m, dtype=np.float32)
    else:
        base_grid = np.full(
            vol_crop.shape[1:],
            np.float32(base_elev_m),
            dtype=np.float32,
        )
    n_z = int(vol_crop.shape[0])
    height, width = surf_crop.shape
    z_res = float(geology_z_resolution)
    for row in range(height):
        for col in range(width):
            if mask is not None and not bool(mask[row, col]):
                continue
            max_solid_k = (
                math.floor(
                    (float(surf_crop[row, col]) - _GEOLOGY_FLOOR_ELEV_M) / z_res
                )
                - 1
            )
            max_solid_k = min(max(max_solid_k, -1), n_z - 1)
            if max_solid_k < 0:
                continue
            eff_roof = min(float(roof_elev_m[row, col]), float(surf_crop[row, col]))
            eff_base = float(base_grid[row, col])
            if eff_roof <= eff_base:
                continue
            k0 = math.floor((eff_base - _GEOLOGY_FLOOR_ELEV_M) / z_res)
            k0 = min(max(k0, 0), max_solid_k + 1)
            k1 = math.ceil((eff_roof - _GEOLOGY_FLOOR_ELEV_M) / z_res)
            k1 = min(max(k1, 0), max_solid_k + 1)
            if k1 > k0:
                vol_crop[k0:k1, row, col] = _ROCK_VOLCANIC


def _select_volcanic_vents(
    score_field: NDArray[np.float32],
    inside_mask: NDArray[np.bool_],
    count: int,
    min_spacing_m: float,
    cell_size_m: float,
    seed: int,
    jitter_frac: float = 0.08,
) -> list[tuple[int, int]]:
    """
    Select deterministic, well-spaced volcanic vent `(row, col)` cells inside a province.

    Ranks candidate cells inside `inside_mask` by `score_field` (plus small
    seeded tie-breaking jitter) and greedily accepts up to `count` vents
    separated by at least `min_spacing_m`.

    ARGS:
        score_field (NDArray[np.float32]): 2D `(h, w)` non-negative weakpoint
            or core-height score array.
        inside_mask (NDArray[np.bool_]): 2D `(h, w)` boolean polygon interior
            mask restricting eligible vent cells.
        count (int): Maximum number of vents to select (`>= 0`).
        min_spacing_m (float): Minimum Euclidean center-to-center distance in
            meters between any two accepted vents (`>= 0.0`).
        cell_size_m (float): Horizontal cell resolution in meters (`> 0.0`).
        seed (int): Deterministic RNG seed for tie-breaking jitter.
        jitter_frac (float): Fractional tie-breaking jitter amplitude relative
            to the in-mask score span (`>= 0.0`). Defaults to `0.08`.

    RETURNS:
        list[tuple[int, int]]: Selected crop-local `(row, col)` vent indices
            ordered from highest to lowest score (length `0..count`).
    """
    if count < 0:
        raise ValueError("count must be >= 0")
    if min_spacing_m < 0.0:
        raise ValueError("min_spacing_m must be >= 0.0")
    if cell_size_m <= 0.0:
        raise ValueError("cell_size_m must be > 0.0")
    if jitter_frac < 0.0:
        raise ValueError("jitter_frac must be >= 0.0")
    if count == 0 or not bool(np.any(inside_mask)):
        return []
    candidates = inside_mask & (score_field > np.float32(0.0))
    if not bool(np.any(candidates)):
        candidates = inside_mask
    rows, cols = np.nonzero(candidates)
    scores = score_field[rows, cols].astype(np.float64)
    rng = np.random.default_rng(seed)
    span = max(float(scores.max() - scores.min()), 1e-6)
    perturbed = scores + rng.uniform(0.0, jitter_frac * span, size=scores.shape)
    order = np.argsort(-perturbed, kind="mergesort")
    vents_rc: list[tuple[int, int]] = []
    min_spacing_sq = min_spacing_m * min_spacing_m
    cell_sq = cell_size_m * cell_size_m
    for index in order:
        row = int(rows[index])
        col = int(cols[index])
        far_enough = True
        for vent_row, vent_col in vents_rc:
            dist_sq = (
                (row - vent_row) ** 2 + (col - vent_col) ** 2
            ) * cell_sq
            if dist_sq < min_spacing_sq:
                far_enough = False
                break
        if far_enough:
            vents_rc.append((row, col))
        if len(vents_rc) == count:
            break
    return vents_rc


def _punch_feeder_conduits_crop(
    vol_crop: NDArray[np.uint8],
    surf_crop: NDArray[np.float32],
    vents_rc: Sequence[tuple[int, int]],
    conduit_radius_m: float,
    base_elev_m: float,
    cell_size_m: float,
    geology_z_resolution: int,
    flare_factor: float = 1.5,
) -> None:
    """
    Punch vertical or slightly flared magmatic feeder pipes (`_ROCK_VOLCANIC = 3`) to the surface.

    Connects deep magma bodies at `base_elev_m` up to `surf_crop` at each vent
    `(row, col)` in `vents_rc`, guaranteeing at least the center vent column is
    always punched even when `conduit_radius_m < cell_size_m`.

    ARGS:
        vol_crop (NDArray[np.uint8]): Mutable cropped 3D `(n_z, h, w)` geology
            array updated in-place.
        surf_crop (NDArray[np.float32]): Read-only cropped 2D `(h, w)`
            continuous surface elevation in meters.
        vents_rc (Sequence[tuple[int, int]]): Crop-local `(row, col)` vent
            locations.
        conduit_radius_m (float): Base conduit radius at `base_elev_m` in
            meters (`> 0.0`).
        base_elev_m (float): Starting floor elevation of the feeder pipe in
            meters (typically `_GEOLOGY_FLOOR_ELEV_M = -5000.0`).
        cell_size_m (float): Horizontal cell resolution in meters (`> 0.0`).
        geology_z_resolution (int): Vertical voxel thickness in meters (`> 0`).
        flare_factor (float): Multiplier widening the conduit linearly toward
            the surface (`>= 1.0`). Defaults to `1.5`.
    """
    if conduit_radius_m <= 0.0:
        raise ValueError("conduit_radius_m must be > 0.0")
    if cell_size_m <= 0.0:
        raise ValueError("cell_size_m must be > 0.0")
    if geology_z_resolution <= 0:
        raise ValueError("geology_z_resolution must be > 0")
    if flare_factor < 1.0:
        raise ValueError("flare_factor must be >= 1.0")
    n_z = int(vol_crop.shape[0])
    height, width = surf_crop.shape
    z_res = float(geology_z_resolution)
    k0 = math.floor((base_elev_m - _GEOLOGY_FLOOR_ELEV_M) / z_res)
    k0 = min(max(k0, 0), n_z - 1)
    for vent_row, vent_col in vents_rc:
        if (
            vent_row < 0
            or vent_row >= height
            or vent_col < 0
            or vent_col >= width
        ):
            continue
        k1 = (
            math.floor(
                (float(surf_crop[vent_row, vent_col]) - _GEOLOGY_FLOOR_ELEV_M)
                / z_res
            )
            - 1
        )
        k1 = min(max(k1, -1), n_z - 1)
        if k1 < k0:
            continue
        span = max(k1 - k0, 1)
        for k in range(k0, k1 + 1):
            t = float(k - k0) / float(span)
            radius_px = max(
                0.5,
                (conduit_radius_m * (1.0 + (flare_factor - 1.0) * t))
                / cell_size_m,
            )
            reach = math.ceil(radius_px)
            for row in range(vent_row - reach, vent_row + reach + 1):
                if row < 0 or row >= height:
                    continue
                for col in range(vent_col - reach, vent_col + reach + 1):
                    if col < 0 or col >= width:
                        continue
                    if math.hypot(row - vent_row, col - vent_col) > radius_px:
                        continue
                    if int(vol_crop[k, row, col]) == _ROCK_AIR:
                        continue
                    vol_crop[k, row, col] = _ROCK_VOLCANIC


def _build_volcanic_edifice_crop(
    surf_crop: NDArray[np.float32],
    grid_x: NDArray[np.float32],
    grid_y: NDArray[np.float32],
    vent_xy: tuple[float, float],
    height_m: float,
    radius_m: float,
    profile: Literal["shield", "cinder", "maar", "stratovolcano"],
    seed: int,
    caldera_depth_m: float = 0.0,
    caldera_radius_frac: float = 0.18,
    rib_strength: float = 0.0,
) -> None:
    """
    Add a volcanic surface edifice (or excavate a maar crater) onto `surf_crop` in-place.

    SUPPORTED PROFILES:
        - `"shield"`: Broad, convex-top Hawaiian shield
          `dh = height_m * (1 - u^2)^1.5`, with optional summit caldera
          depression `-caldera_depth_m * (1 - (u / caldera_radius_frac)^2)` for
          `u < caldera_radius_frac`.
        - `"cinder"`: Compact, steep truncated cinder cone
          `dh = height_m * (1 - u)^1.2` with a shallow `0.08 * height_m` summit
          dimple for `u < 0.15`.
        - `"maar"`: Excavated phreatomagmatic crater
          `-height_m * (1 - (u / 0.45)^2)` for `u < 0.45` surrounded by a low
          volcanic ejecta ring `+0.35 * height_m * sin(pi * (u - 0.45) / 0.55)^2`
          for `0.45 <= u < 1.0`.
        - `"stratovolcano"`: Steep concave composite cone
          `dh = height_m * (1 - u)^1.85` modulated by seamless angular Perlin
          radial ribs `1 + rib_strength * (2 * p_radial - 1) * sin(pi * u)`.

    ARGS:
        surf_crop (NDArray[np.float32]): Mutable cropped 2D `(h, w)` continuous
            surface elevation in meters updated in-place.
        grid_x (NDArray[np.float32]): 2D `(h, w)` world x-coordinates (meters).
        grid_y (NDArray[np.float32]): 2D `(h, w)` world y-coordinates (meters).
        vent_xy (tuple[float, float]): World `(x, y)` coordinates of the vent
            center in meters.
        height_m (float): Positive relief scale in meters (peak height for
            cones/shields; crater excavation depth for `"maar"`).
        radius_m (float): Outer footprint radius of the edifice in meters
            (`> 0.0`).
        profile (Literal["shield", "cinder", "maar", "stratovolcano"]):
            Morphological profile to synthesize.
        seed (int): Deterministic RNG seed used for angular Perlin ribbing on
            `"stratovolcano"`.
        caldera_depth_m (float): Optional summit caldera depression depth in
            meters (used when `profile == "shield"`). Defaults to `0.0`.
        caldera_radius_frac (float): Caldera radius as a fraction of `radius_m`
            in `(0.0, 1.0)`. Defaults to `0.18`.
        rib_strength (float): Fractional radial-gully modulation amplitude in
            `[0.0, 0.6]` for `"stratovolcano"`. Defaults to `0.0`.
    """
    if profile not in _VALID_EDIFICE_PROFILES:
        raise ValueError(f"Unknown edifice profile: {profile}")
    if height_m < 0.0:
        raise ValueError("height_m must be >= 0.0")
    if radius_m <= 0.0:
        raise ValueError("radius_m must be > 0.0")
    if caldera_depth_m < 0.0:
        raise ValueError("caldera_depth_m must be >= 0.0")
    if not 0.0 < caldera_radius_frac < 1.0:
        raise ValueError("caldera_radius_frac must be in (0.0, 1.0)")
    if rib_strength < 0.0 or rib_strength > 0.6:
        raise ValueError("rib_strength must be in [0.0, 0.6]")
    if height_m == 0.0:
        return
    dx = grid_x - np.float32(vent_xy[0])
    dy = grid_y - np.float32(vent_xy[1])
    u = (np.hypot(dx, dy) / np.float32(radius_m)).astype(np.float32)
    active = u < np.float32(1.0)
    dh = np.zeros(surf_crop.shape, dtype=np.float32)
    u_act = u[active]
    if profile == "shield":
        values = height_m * np.power(1.0 - np.square(u_act), 1.5)
        if caldera_depth_m > 0.0:
            in_caldera = u_act < np.float32(caldera_radius_frac)
            bowl = caldera_depth_m * (
                1.0 - np.square(u_act / np.float32(caldera_radius_frac))
            )
            values = np.where(in_caldera, values - bowl, values)
        dh[active] = values.astype(np.float32)
    elif profile == "cinder":
        values = height_m * np.power(1.0 - u_act, 1.2)
        in_dimple = u_act < np.float32(0.15)
        dimple = 0.08 * height_m * (1.0 - np.square(u_act / np.float32(0.15)))
        values = np.where(in_dimple, values - dimple, values)
        dh[active] = values.astype(np.float32)
    elif profile == "maar":
        crater = u_act < np.float32(0.45)
        crater_dh = -height_m * (
            1.0 - np.square(u_act / np.float32(0.45))
        )
        ring_dh = (
            0.35
            * height_m
            * np.square(
                np.sin(np.pi * (u_act - np.float32(0.45)) / np.float32(0.55))
            )
        )
        dh[active] = np.where(crater, crater_dh, ring_dh).astype(np.float32)
    else:
        values = height_m * np.power(1.0 - u_act, 1.85)
        if rib_strength > 0.0:
            theta = np.arctan2(dy, dx).astype(np.float32)
            radial = perlin_noise_2d(
                (np.float32(2.5) * np.cos(theta)).astype(np.float32),
                (np.float32(2.5) * np.sin(theta)).astype(np.float32),
                seed,
            )
            modulation = 1.0 + rib_strength * (2.0 * radial - 1.0) * np.sin(
                np.pi * u
            )
            values = values * modulation[active]
        dh[active] = values.astype(np.float32)
    surf_crop[active] = (surf_crop[active] + dh[active]).astype(np.float32)


def _spread_lava_flow_crop(
    surf_crop: NDArray[np.float32],
    vents_rc: Sequence[tuple[int, int]],
    max_distance_m: float,
    max_thickness_m: float,
    volume_budget_m3: float,
    cell_size_m: float,
    cooling_slope_drop_m_per_km: float = 1.5,
) -> None:
    """
    Spread finite-volume lava sheets downhill from vents across `surf_crop` in-place.

    Uses a deterministic downhill priority-queue spill (D8 8-neighbor
    connectivity, quenching at sea level `z <= 0 m` and bounded by
    `max_distance_m` and `volume_budget_m3`) so fluid basalt ponds naturally in
    low valleys and gullies rather than spreading uniformly uphill. Shared
    across all three province types: long flood basalts (`hotspot`), short
    gully lobes (`localized_extension`), and optional steep flank aprons
    (`post_collisional`).

    ARGS:
        surf_crop (NDArray[np.float32]): Mutable cropped 2D `(h, w)` continuous
            surface elevation in meters updated in-place.
        vents_rc (Sequence[tuple[int, int]]): Crop-local `(row, col)` source
            vent locations.
        max_distance_m (float): Maximum Euclidean runout distance from a vent
            in meters (`>= 0.0`; `0.0` disables flow).
        max_thickness_m (float): Maximum lava sheet thickness near the vent in
            meters (`>= 0.0`; tapers linearly to `0.0` at `max_distance_m`).
        volume_budget_m3 (float): Total erupted lava volume in cubic meters
            split evenly across `vents_rc` (`>= 0.0`).
        cell_size_m (float): Horizontal cell resolution in meters (`> 0.0`).
        cooling_slope_drop_m_per_km (float): Minimum downslope elevation drop
            per km required to keep lava mobile (`>= 0.0`). Defaults to `1.5`.
    """
    if (
        max_distance_m < 0.0
        or max_thickness_m < 0.0
        or volume_budget_m3 < 0.0
        or cooling_slope_drop_m_per_km < 0.0
    ):
        raise ValueError("lava-flow parameters must be non-negative")
    if cell_size_m <= 0.0:
        raise ValueError("cell_size_m must be > 0.0")
    if (
        not vents_rc
        or max_distance_m <= 0.0
        or max_thickness_m <= 0.0
        or volume_budget_m3 <= 0.0
    ):
        return
    lava_added = np.zeros_like(surf_crop, dtype=np.float32)
    vents_r = np.asarray([vent[0] for vent in vents_rc], dtype=np.int32)
    vents_c = np.asarray([vent[1] for vent in vents_rc], dtype=np.int32)
    _spread_lava_flow_kernel(
        np.ascontiguousarray(surf_crop, dtype=np.float32),
        lava_added,
        vents_r,
        vents_c,
        float(max_distance_m),
        float(max_thickness_m),
        float(volume_budget_m3) / float(len(vents_rc)),
        float(cell_size_m),
        float(cooling_slope_drop_m_per_km),
    )
    surf_crop += lava_added


def _sync_volcanic_surface_crop(
    vol_crop: NDArray[np.uint8],
    surf_before_m: NDArray[np.float32],
    surf_after_m: NDArray[np.float32],
    geology_z_resolution: int,
    min_change_m: float = 1.0,
) -> None:
    """
    Sync cropped 3D geology voxels to updated continuous volcanic surface elevation.

    Only updates columns whose elevation changed by more than `min_change_m`
    (preventing `100 m` quantization artifacts on untouched terrain):
        - Raised columns (`top_k_after > top_k_before`, cones/shields/flows):
          fills newly added solid slices with `_ROCK_VOLCANIC` (`3`).
        - Excavated columns (`top_k_after < top_k_before`, calderas/maars):
          clears excavated slices to `_ROCK_AIR` (`0`).

    ARGS:
        vol_crop (NDArray[np.uint8]): Mutable cropped 3D `(n_z, h, w)` geology
            array updated in-place.
        surf_before_m (NDArray[np.float32]): Cropped 2D `(h, w)` surface
            elevation in meters prior to volcanic edifice/flow emplacement.
        surf_after_m (NDArray[np.float32]): Cropped 2D `(h, w)` surface
            elevation in meters after volcanic emplacement.
        geology_z_resolution (int): Vertical voxel thickness in meters (`> 0`).
        min_change_m (float): Minimum `|surf_after_m - surf_before_m|` in
            meters required to trigger a voxel column update. Defaults to `1.0`.
    """
    if vol_crop.ndim != 3:
        raise ValueError("vol_crop must be a 3D array")
    if (
        surf_before_m.shape != vol_crop.shape[1:]
        or surf_after_m.shape != vol_crop.shape[1:]
    ):
        raise ValueError("surface crops must match the geology crop shape")
    if geology_z_resolution <= 0:
        raise ValueError("geology_z_resolution must be > 0")
    n_z = int(vol_crop.shape[0])
    top_k_before = np.empty(surf_before_m.shape, dtype=np.int16)
    _extract_top_k_kernel(
        np.ascontiguousarray(vol_crop, dtype=np.uint8),
        top_k_before,
        _ROCK_AIR,
    )
    height, width = surf_before_m.shape
    z_res = float(geology_z_resolution)
    for row in range(height):
        for col in range(width):
            if abs(
                float(surf_after_m[row, col]) - float(surf_before_m[row, col])
            ) <= min_change_m:
                continue
            top_k_after = (
                math.floor(
                    (float(surf_after_m[row, col]) - _GEOLOGY_FLOOR_ELEV_M)
                    / z_res
                )
                - 1
            )
            top_k_after = min(max(top_k_after, -1), n_z - 1)
            prev_k = int(top_k_before[row, col])
            if top_k_after > prev_k:
                vol_crop[prev_k + 1 : top_k_after + 1, row, col] = _ROCK_VOLCANIC
            elif top_k_after < prev_k:
                vol_crop[top_k_after + 1 : prev_k + 1, row, col] = _ROCK_AIR


def _run_hotspot(
    geology_volume: NDArray[np.uint8],
    surface_m: NDArray[np.float32],
    province_geom: BaseGeometry,
    intensity: float,
    transform: rasterio.Affine,
    geology_z_resolution: int,
    seed: int,
    dome_height_m: float = 350.0,
    shield_height_m: float = 900.0,
    shield_radius_m: float = 80_000.0,
    caldera_depth_m: float = 220.0,
    flow_distance_m: float = 140_000.0,
    flow_thickness_m: float = 180.0,
) -> None:
    """
    Emplace a mantle-plume hotspot province (broad dome, shield/caldera, and downhill flood basalts).

    GEOLOGICAL PROCESS:
        A deep thermal plume gently swells the crust across a broad, rounded or
        elliptical province, emplacing a wide dome-shaped subsurface magma lens
        (`volc = 3`). Magma breaks to the surface through one dominant central
        vent (plus optional secondary flank vents) to build a broad, low-angle
        shield volcano—optionally with a collapsed summit caldera—and spills
        fluid basalt sheets downhill into surrounding valleys and basins.

    EXPECTED OUTCOME:
        - Immediate topography: broad, gently rising crustal swell topped by a
          wide low-angle shield edifice (and optional summit depression), with
          smooth, flat-topped basalt tongues filling adjacent low ground.
        - Subsurface cross-sections (`datum` / `-500 m`): wide circular or
          elliptical magmatic core (`3`) framed by gently arched host strata.
        - After future erosion: thin basalt flows resist incision and invert
          into flat-topped mesas/plateaus; the deep magma lens unroofs into a
          broad resistant crystalline massif.

    ARGS:
        geology_volume (NDArray[np.uint8]): Mutable 3D `(n_z, height, width)`
            geology array updated in-place within the province crop.
        surface_m (NDArray[np.float32]): Mutable 2D `(height, width)`
            continuous surface elevation in meters updated in-place.
        province_geom (BaseGeometry): Polygon / MultiPolygon footprint of the
            hotspot province in the geology raster CRS (meters).
        intensity (float): Positive magnitude multiplier scaling thermal dome
            height, shield relief, magma-lens roof height, and flood-basalt
            reach.
        transform (rasterio.Affine): North-up affine transform of the geology
            grid.
        geology_z_resolution (int): Vertical voxel thickness in meters.
        seed (int): Deterministic RNG seed for Perlin warping and vent layout.
        dome_height_m (float): Baseline thermal dome uplift at `intensity=1.0`
            in meters. Defaults to `350.0`.
        shield_height_m (float): Baseline primary shield peak height at
            `intensity=1.0` in meters. Defaults to `900.0`.
        shield_radius_m (float): Primary shield outer radius in meters.
            Defaults to `80_000.0`.
        caldera_depth_m (float): Summit caldera depression depth in meters
            (`0.0` disables caldera). Defaults to `220.0`.
        flow_distance_m (float): Baseline downhill flood-basalt runout distance
            in meters (scaled by `sqrt(intensity)`). Defaults to `140_000.0`.
        flow_thickness_m (float): Baseline flood-basalt sheet thickness in
            meters (scaled by `intensity`). Defaults to `180.0`.
    """
    cell_size_m = float(transform.a)
    eff_flow_dist = flow_distance_m * math.sqrt(intensity)
    r0, r1, c0, c1, grid_x, grid_y, inside_mask, interior_w = (
        _crop_province_window(
            province_geom,
            transform,
            (int(surface_m.shape[0]), int(surface_m.shape[1])),
            margin_m=eff_flow_dist,
        )
    )
    vol_crop = geology_volume[:, r0:r1, c0:c1]
    surf_crop = surface_m[r0:r1, c0:c1]
    wx, wy = apply_domain_warp(
        grid_x,
        grid_y,
        seed,
        frequency=5.0e-6,
        warp_strength=40_000.0,
    )
    core_w = (
        interior_w
        * (
            np.float32(0.65)
            + np.float32(0.35)
            * perlin_noise_2d(wx * np.float32(6.0e-6), wy * np.float32(6.0e-6), seed + 10)
        )
    ).astype(np.float32)
    _apply_thermal_dome_crop(
        vol_crop,
        surf_crop,
        dome_height_m=(dome_height_m * intensity * core_w).astype(np.float32),
        geology_z_resolution=geology_z_resolution,
    )
    surf_before_edifice = surf_crop.copy()
    lens_roof_m = (
        surf_crop
        - (
            np.float32(1_800.0)
            - np.float32(1_500.0) * core_w * np.float32(min(intensity, 1.5))
        )
    ).astype(np.float32)
    _emplace_subsurface_intrusion_crop(
        vol_crop,
        surf_crop,
        roof_elev_m=lens_roof_m,
        base_elev_m=_GEOLOGY_FLOOR_ELEV_M,
        geology_z_resolution=geology_z_resolution,
        mask=inside_mask,
    )
    n_vents = min(3, max(1, round(1.0 + 0.5 * math.sqrt(intensity))))
    vents_rc = _select_volcanic_vents(
        core_w,
        inside_mask,
        count=n_vents,
        min_spacing_m=0.6 * shield_radius_m,
        cell_size_m=cell_size_m,
        seed=seed + 20,
    )
    _punch_feeder_conduits_crop(
        vol_crop,
        surf_crop,
        vents_rc,
        conduit_radius_m=0.12 * shield_radius_m,
        base_elev_m=_GEOLOGY_FLOOR_ELEV_M,
        cell_size_m=cell_size_m,
        geology_z_resolution=geology_z_resolution,
    )
    for idx, (vr, vc) in enumerate(vents_rc):
        scale = 1.0 if idx == 0 else 0.55
        _build_volcanic_edifice_crop(
            surf_crop,
            grid_x,
            grid_y,
            vent_xy=(float(grid_x[vr, vc]), float(grid_y[vr, vc])),
            height_m=shield_height_m * intensity * scale,
            radius_m=shield_radius_m * (1.0 if idx == 0 else 0.65),
            profile="shield",
            seed=seed + 30 + idx,
            caldera_depth_m=caldera_depth_m * intensity if idx == 0 else 0.0,
        )
    volume_budget_m3 = (
        math.pi
        * (0.5 * eff_flow_dist) ** 2
        * (flow_thickness_m * intensity)
        * 0.35
    )
    _spread_lava_flow_crop(
        surf_crop,
        vents_rc,
        max_distance_m=eff_flow_dist,
        max_thickness_m=flow_thickness_m * intensity,
        volume_budget_m3=volume_budget_m3,
        cell_size_m=cell_size_m,
    )
    _sync_volcanic_surface_crop(
        vol_crop,
        surf_before_edifice,
        surf_crop,
        geology_z_resolution,
    )


def _run_localized_extension(
    geology_volume: NDArray[np.uint8],
    surface_m: NDArray[np.float32],
    province_geom: BaseGeometry,
    intensity: float,
    transform: rasterio.Affine,
    geology_z_resolution: int,
    seed: int,
    fracture_frequency: float = 1.5e-5,
    cone_height_m: float = 350.0,
    cone_radius_m: float = 18_000.0,
    maar_prob: float = 0.2,
    flow_distance_m: float = 35_000.0,
    flow_thickness_m: float = 90.0,
) -> None:
    """
    Emplace an intraplate extensional volcanic field (dike/sill web, cinder cones, maars, short flows).

    GEOLOGICAL PROCESS:
        Localized crustal stretching or strike-slip pull-apart fractures older
        continental crust across an irregular or rounded province (analogous to
        the Massif Central or Eifel). Magma injects upward along a polygonal
        fracture network as medium-depth dikes and patchy sills (`volc = 3`),
        breaking to the surface at fracture nodes and intersections as clusters
        of modest cinder cones, occasional cratered maars, and short downhill
        lava lobes without strong regional doming.

    EXPECTED OUTCOME:
        - Immediate topography: uneven, bumpy volcanic field dotted with
          clustered modest cones, occasional shallow maar craters, and short
          patchy lava tongues draped over lightly disturbed host terrain.
        - Subsurface cross-sections (`datum` / `-500 m`): braided, web-like
          dike walls and patchy horizontal sill lenses (`3`) cutting cleanly
          through surrounding sedimentary/metamorphic rock.
        - After future erosion: loose cones wear down first, leaving resistant
          linear dike ridges, volcanic plugs/necks, and small capped hills
          standing proud above eroded plains.

    ARGS:
        geology_volume (NDArray[np.uint8]): Mutable 3D `(n_z, height, width)`
            geology array updated in-place within the province crop.
        surface_m (NDArray[np.float32]): Mutable 2D `(height, width)`
            continuous surface elevation in meters updated in-place.
        province_geom (BaseGeometry): Polygon / MultiPolygon footprint of the
            extensional field in the geology raster CRS (meters).
        intensity (float): Positive magnitude multiplier scaling dike density,
            vent count, cone height, and short lava lobe reach.
        transform (rasterio.Affine): North-up affine transform of the geology
            grid.
        geology_z_resolution (int): Vertical voxel thickness in meters.
        seed (int): Deterministic RNG seed for Worley/Perlin fracture patterns
            and vent sampling.
        fracture_frequency (float): Spatial frequency (cycles/m) of the Worley
            extensional fracture network. Defaults to `1.5e-5`.
        cone_height_m (float): Baseline cinder-cone height (and maar excavation
            scale) in meters at `intensity=1.0`. Defaults to `350.0`.
        cone_radius_m (float): Baseline cinder/maar radius in meters. Defaults
            to `18_000.0`.
        maar_prob (float): Fraction of sampled vents in `[0.0, 1.0]` formed as
            excavated maar craters instead of cinder cones. Defaults to `0.2`.
        flow_distance_m (float): Baseline short lava lobe runout distance in
            meters. Defaults to `35_000.0`.
        flow_thickness_m (float): Baseline short lava lobe thickness in meters.
            Defaults to `90.0`.
    """
    cell_size_m = float(transform.a)
    eff_flow_dist = flow_distance_m * math.sqrt(intensity)
    r0, r1, c0, c1, grid_x, grid_y, inside_mask, edge_taper = (
        _crop_province_window(
            province_geom,
            transform,
            (int(surface_m.shape[0]), int(surface_m.shape[1])),
            margin_m=eff_flow_dist,
        )
    )
    vol_crop = geology_volume[:, r0:r1, c0:c1]
    surf_crop = surface_m[r0:r1, c0:c1]
    surf_before = surf_crop.copy()
    wx, wy = apply_domain_warp(
        grid_x,
        grid_y,
        seed,
        frequency=8.0e-6,
        warp_strength=25_000.0,
    )
    fracture_edges = worley_noise_2d(
        wx * np.float32(fracture_frequency),
        wy * np.float32(fracture_frequency),
        seed + 1,
        distance_mode="f2_minus_f1",
    )
    fracture_nodes = worley_noise_2d(
        wx * np.float32(fracture_frequency),
        wy * np.float32(fracture_frequency),
        seed + 1,
        distance_mode="f1",
    )
    dike_score = (
        _inverted_smoothstep(0.18, 0.0, fracture_edges) * edge_taper
    ).astype(np.float32)
    node_score = (
        (np.float32(1.0) - np.clip(fracture_nodes, 0.0, 1.0)) * np.float32(0.5)
        + dike_score * np.float32(0.5)
    ).astype(np.float32)
    dike_roof_m = (
        surf_crop
        - (
            np.float32(1_600.0)
            - np.float32(1_500.0) * dike_score * np.float32(min(intensity, 1.5))
        )
    ).astype(np.float32)
    _emplace_subsurface_intrusion_crop(
        vol_crop,
        surf_crop,
        roof_elev_m=dike_roof_m,
        base_elev_m=_GEOLOGY_FLOOR_ELEV_M,
        geology_z_resolution=geology_z_resolution,
        mask=inside_mask & (dike_score > np.float32(0.25)),
    )
    sill_patch = (
        perlin_noise_2d(
            wx * np.float32(1.2e-5),
            wy * np.float32(1.2e-5),
            seed + 2,
        )
        * edge_taper
    ).astype(np.float32)
    sill_base_m = (surf_crop - np.float32(1_100.0)).astype(np.float32)
    sill_top_m = (surf_crop - np.float32(750.0)).astype(np.float32)
    _emplace_subsurface_intrusion_crop(
        vol_crop,
        surf_crop,
        roof_elev_m=sill_top_m,
        base_elev_m=sill_base_m,
        geology_z_resolution=geology_z_resolution,
        mask=inside_mask & (sill_patch > np.float32(0.45)),
    )
    area_km2 = float(province_geom.area) / 1.0e6
    n_vents = max(
        2,
        min(25, round((area_km2 / 8_000.0) * math.sqrt(intensity))),
    )
    vents_rc = _select_volcanic_vents(
        node_score,
        inside_mask,
        count=n_vents,
        min_spacing_m=1.25 * cone_radius_m,
        cell_size_m=cell_size_m,
        seed=seed + 20,
    )
    _punch_feeder_conduits_crop(
        vol_crop,
        surf_crop,
        vents_rc,
        conduit_radius_m=0.2 * cone_radius_m,
        base_elev_m=_GEOLOGY_FLOOR_ELEV_M,
        cell_size_m=cell_size_m,
        geology_z_resolution=geology_z_resolution,
        flare_factor=1.2,
    )
    rng = np.random.default_rng(seed + 30)
    non_maar_vents: list[tuple[int, int]] = []
    for idx, (vr, vc) in enumerate(vents_rc):
        is_maar = float(rng.random()) < maar_prob
        h_scale = float(rng.uniform(0.6, 1.2))
        r_scale = float(rng.uniform(0.75, 1.2))
        _build_volcanic_edifice_crop(
            surf_crop,
            grid_x,
            grid_y,
            vent_xy=(float(grid_x[vr, vc]), float(grid_y[vr, vc])),
            height_m=(
                cone_height_m * 0.45
                if is_maar
                else cone_height_m * intensity * h_scale
            ),
            radius_m=cone_radius_m * r_scale,
            profile="maar" if is_maar else "cinder",
            seed=seed + 40 + idx,
        )
        if not is_maar:
            non_maar_vents.append((vr, vc))
    top_vents_rc = non_maar_vents[: max(1, len(non_maar_vents) // 3)]
    volume_budget_m3 = (
        len(top_vents_rc)
        * math.pi
        * (0.45 * eff_flow_dist) ** 2
        * (flow_thickness_m * intensity)
        * 0.25
    )
    _spread_lava_flow_crop(
        surf_crop,
        top_vents_rc,
        max_distance_m=eff_flow_dist,
        max_thickness_m=flow_thickness_m * intensity,
        volume_budget_m3=volume_budget_m3,
        cell_size_m=cell_size_m,
    )
    _sync_volcanic_surface_crop(
        vol_crop,
        surf_before,
        surf_crop,
        geology_z_resolution,
    )


def _apply_spine_weakpoint_bias(
    weakpoint_score: NDArray[np.float32],
    spines_gdf: GeoDataFrame,
    province_geom: BaseGeometry,
    transform: rasterio.Affine,
    crop_window: tuple[int, int, int, int],
    cell_size_m: float,
) -> NDArray[np.float32]:
    working = spines_gdf
    if "generation" in working.columns:
        working = working.loc[working["generation"] <= 1]
    clipped_lines: list[LineString] = []
    for geom in working.geometry:
        if geom is None or geom.is_empty:
            continue
        if geom.geom_type not in {"LineString", "MultiLineString"}:
            continue
        clipped_lines.extend(
            _linestring_parts(geom.intersection(province_geom))
        )
    if not clipped_lines:
        return weakpoint_score
    r0, r1, c0, c1 = crop_window
    crop_transform = transform * rasterio.Affine.translation(c0, r0)
    out_shape = (r1 - r0, c1 - c0)
    spine_bias = np.zeros(out_shape, dtype=np.float32)
    line_mask = (
        rasterize(
            [(line, 1) for line in clipped_lines],
            out_shape=out_shape,
            transform=crop_transform,
            fill=0,
            all_touched=True,
            dtype="uint8",
        )
        == 1
    )
    spine_bias[line_mask] = np.float32(0.25)
    junction_geoms: list[BaseGeometry] = []
    for i, line_i in enumerate(clipped_lines):
        for line_j in clipped_lines[i + 1 :]:
            for point in _collect_points(line_i.intersection(line_j)):
                if province_geom.intersects(point):
                    junction_geoms.append(point.buffer(1.0 * cell_size_m))
    if junction_geoms:
        junction_mask = (
            rasterize(
                [(geom, 1) for geom in junction_geoms],
                out_shape=out_shape,
                transform=crop_transform,
                fill=0,
                all_touched=True,
                dtype="uint8",
            )
            == 1
        )
        spine_bias[junction_mask] = np.float32(0.50)
    return (weakpoint_score * (np.float32(1.0) + spine_bias)).astype(np.float32)


def _run_post_collisional(
    geology_volume: NDArray[np.uint8],
    surface_m: NDArray[np.float32],
    province_geom: BaseGeometry,
    intensity: float,
    transform: rasterio.Affine,
    geology_z_resolution: int,
    seed: int,
    spines_gdf: GeoDataFrame | None = None,
    batholith_depth_m: float = 400.0,
    arch_height_m: float = 180.0,
    cone_height_m: float = 1_400.0,
    cone_radius_m: float = 28_000.0,
    min_vent_spacing_m: float = 90_000.0,
    breakout_threshold: float = 0.5,
) -> None:
    """
    Emplace a post-collisional mountain magmatic belt (deep batholith + sparse tall stratovolcanoes).

    GEOLOGICAL PROCESS:
        Slab breakoff or lithospheric delamination beneath an existing
        continental collision belt injects buoyant magma along a narrow,
        elongated province sitting atop or beside a mountain range (analogous
        to Eastern Anatolia, the Caucasus, or Iran). Most magma stalls at depth
        as an elongated, undulating granitic/magmatic batholith (`volc = 3`),
        while sparse, widely spaced conduits break through at structural
        weakpoints to build towering, isolated stratovolcanoes perched on the
        high range or adjacent intermontane plateau.

    EXPECTED OUTCOME:
        - Immediate topography: a few prominent, widely spaced conical peaks
          (Ararat / Elbrus style) rising dramatically above the surrounding
          mountain belt, while most of the province surface remains intact
          sedimentary or metamorphic mountain rock.
        - Subsurface cross-sections (`datum` / `-500 m`): a continuous,
          undulating ribbon of magmatic batholith (`3`) running beneath the
          range, connected by narrow vertical pipes to the surface cones.
        - After future uplift & erosion: stratovolcanoes weather into jagged
          volcanic spires, and the buried batholith unroofs into a resistant,
          craggy crystalline core along the mountain backbone.

    ARGS:
        geology_volume (NDArray[np.uint8]): Mutable 3D `(n_z, height, width)`
            geology array updated in-place within the province crop.
        surface_m (NDArray[np.float32]): Mutable 2D `(height, width)`
            continuous surface elevation in meters updated in-place.
        province_geom (BaseGeometry): Narrow, elongated Polygon / MultiPolygon
            footprint following the mountain belt in the geology CRS (meters).
        intensity (float): Positive magnitude multiplier scaling batholith roof
            height, vent count, and stratovolcano edifice height. Values below
            `breakout_threshold` emplace a purely buried batholith with no
            surface cones.
        transform (rasterio.Affine): North-up affine transform of the geology
            grid.
        geology_z_resolution (int): Vertical voxel thickness in meters.
        seed (int): Deterministic RNG seed for batholith undulation, weakpoint
            selection, and radial stratovolcano ribbing.
        spines_gdf (GeoDataFrame | None): Optional mountain spine layer (same
            CRS) used to multiplicatively bias sparse conduit breakouts toward
            major spine corridors (`generation <= 1` clipped to `province_geom`,
            `×1.25`) and their interior junctions (`1 * cell_size_m` buffer,
            `×1.50`). Defaults to `None`.
        batholith_depth_m (float): Minimum burial depth below `surface_m` of
            the batholith roof peak at `intensity=1.0` in meters. Defaults to
            `400.0`.
        arch_height_m (float): Subtle thermal arching uplift over the batholith
            medial axis in meters. Defaults to `180.0`.
        cone_height_m (float): Baseline towering stratovolcano height in meters
            at `intensity=1.0`. Defaults to `1_400.0`.
        cone_radius_m (float): Baseline stratovolcano base radius in meters.
            Defaults to `28_000.0`.
        min_vent_spacing_m (float): Minimum separation in meters between
            isolated stratovolcanoes. Defaults to `90_000.0`.
        breakout_threshold (float): Minimum `intensity` required for surface
            stratovolcano breakouts; below this threshold only the buried
            batholith is emplaced. Defaults to `0.5`.
    """
    cell_size_m = float(transform.a)
    apron_margin_m = 1.5 * cone_radius_m
    r0, r1, c0, c1, grid_x, grid_y, inside_mask, medial_w = (
        _crop_province_window(
            province_geom,
            transform,
            (int(surface_m.shape[0]), int(surface_m.shape[1])),
            margin_m=apron_margin_m,
        )
    )
    vol_crop = geology_volume[:, r0:r1, c0:c1]
    surf_crop = surface_m[r0:r1, c0:c1]
    wx, wy = apply_domain_warp(
        grid_x,
        grid_y,
        seed,
        frequency=5.0e-6,
        warp_strength=30_000.0,
    )
    roof_undulation = ridged_multifractal(
        wx,
        wy,
        seed + 1,
        frequency=1.0e-5,
        octaves=3,
    )
    depth_to_roof = batholith_depth_m + (
        1.0 - medial_w * (0.6 + 0.4 * roof_undulation)
    ) * 1_600.0
    batholith_roof_m = (surf_crop - depth_to_roof).astype(np.float32)
    _apply_thermal_dome_crop(
        vol_crop,
        surf_crop,
        dome_height_m=(
            arch_height_m * min(intensity, 1.5) * medial_w
        ).astype(np.float32),
        geology_z_resolution=geology_z_resolution,
    )
    surf_before_edifice = surf_crop.copy()
    _emplace_subsurface_intrusion_crop(
        vol_crop,
        surf_crop,
        roof_elev_m=batholith_roof_m,
        base_elev_m=_GEOLOGY_FLOOR_ELEV_M,
        geology_z_resolution=geology_z_resolution,
        mask=inside_mask,
    )
    if intensity < breakout_threshold:
        return
    weakpoint_score = (
        medial_w
        * (np.float32(0.5) + np.float32(0.5) * roof_undulation)
        * perlin_noise_2d(
            wx * np.float32(8.0e-6),
            wy * np.float32(8.0e-6),
            seed + 2,
        )
    ).astype(np.float32)
    if spines_gdf is not None and not spines_gdf.empty:
        weakpoint_score = _apply_spine_weakpoint_bias(
            weakpoint_score,
            spines_gdf,
            province_geom,
            transform,
            (r0, r1, c0, c1),
            cell_size_m,
        )
    approx_length_m = max(float(province_geom.length) * 0.5, min_vent_spacing_m)
    n_vents = max(
        1,
        min(
            6,
            round(
                (approx_length_m / (1.8 * min_vent_spacing_m))
                * math.sqrt(intensity)
            ),
        ),
    )
    vents_rc = _select_volcanic_vents(
        weakpoint_score,
        inside_mask,
        count=n_vents,
        min_spacing_m=min_vent_spacing_m,
        cell_size_m=cell_size_m,
        seed=seed + 20,
    )
    _punch_feeder_conduits_crop(
        vol_crop,
        surf_crop,
        vents_rc,
        conduit_radius_m=0.18 * cone_radius_m,
        base_elev_m=_GEOLOGY_FLOOR_ELEV_M,
        cell_size_m=cell_size_m,
        geology_z_resolution=geology_z_resolution,
        flare_factor=1.3,
    )
    rng = np.random.default_rng(seed + 30)
    for idx, (vr, vc) in enumerate(vents_rc):
        h_scale = float(rng.uniform(0.75, 1.15))
        _build_volcanic_edifice_crop(
            surf_crop,
            grid_x,
            grid_y,
            vent_xy=(float(grid_x[vr, vc]), float(grid_y[vr, vc])),
            height_m=cone_height_m * intensity * h_scale,
            radius_m=cone_radius_m * float(rng.uniform(0.85, 1.15)),
            profile="stratovolcano",
            seed=seed + 40 + idx,
            rib_strength=0.22,
        )
    apron_dist_m = 1.15 * cone_radius_m
    apron_vol_m3 = (
        len(vents_rc)
        * math.pi
        * (0.5 * apron_dist_m) ** 2
        * (120.0 * intensity)
        * 0.2
    )
    _spread_lava_flow_crop(
        surf_crop,
        vents_rc,
        max_distance_m=apron_dist_m,
        max_thickness_m=120.0 * intensity,
        volume_budget_m3=apron_vol_m3,
        cell_size_m=cell_size_m,
        cooling_slope_drop_m_per_km=4.0,
    )
    _sync_volcanic_surface_crop(
        vol_crop,
        surf_before_edifice,
        surf_crop,
        geology_z_resolution,
    )


def _infer_geology_grid(
    geology_raster_path: str | Path,
) -> tuple[int, tuple[float, float, float, float]]:
    raster_path = Path(geology_raster_path)
    if not raster_path.exists():
        raise FileNotFoundError(f"Geology raster does not exist: {raster_path}")
    with rasterio.open(raster_path) as dataset:
        xy_resolution = round(abs(float(dataset.transform.a)))
        bounds = dataset.bounds
        bbox = (
            float(bounds.left),
            float(bounds.bottom),
            float(bounds.right),
            float(bounds.top),
        )
    return xy_resolution, bbox


def run_volcanoes(
    magmatic_province_gpkg: str | Path,
    magmatic_province_layer: str,
    volc_epoch: int,
    input_geology_raster_path: str | Path,
    output_geology_raster_path: str | Path,
    geology_z_resolution: int,
    seed: int,
    input_surface_raster_path: str | Path | None = None,
    output_surface_raster_path: str | Path | None = None,
    spines_gpkg_path: str | Path | None = None,
    spines_layer: str | None = None,
    intensity_scale: float = 1.0,
    hotspot_dome_height_m: float = 350.0,
    hotspot_shield_height_m: float = 900.0,
    hotspot_shield_radius_m: float = 80_000.0,
    hotspot_caldera_depth_m: float = 220.0,
    hotspot_flow_distance_m: float = 140_000.0,
    hotspot_flow_thickness_m: float = 180.0,
    extension_fracture_frequency: float = 1.5e-5,
    extension_cone_height_m: float = 350.0,
    extension_cone_radius_m: float = 18_000.0,
    extension_maar_prob: float = 0.2,
    extension_flow_distance_m: float = 35_000.0,
    extension_flow_thickness_m: float = 90.0,
    post_collisional_batholith_depth_m: float = 400.0,
    post_collisional_arch_height_m: float = 180.0,
    post_collisional_cone_height_m: float = 1_400.0,
    post_collisional_cone_radius_m: float = 28_000.0,
    post_collisional_min_vent_spacing_m: float = 90_000.0,
    post_collisional_breakout_threshold: float = 0.5,
    n_workers: int = 1,
    verbose: bool = True,
) -> None:
    """
    Orchestrate one volcanic epoch across all magmatic provinces on the 3D geology volume.

    Loads manually defined magmatic province polygons for `volc_epoch`, cross-
    checks CRS alignment against the input geology raster, dispatches each
    province to its type-specific generator (`_run_hotspot`,
    `_run_localized_extension`, or `_run_post_collisional`), and writes the
    updated 3D `uint8` geology raster and optional continuous `float32` surface
    elevation raster to disk. Operates strictly in geology space; high-
    resolution DEM updates remain the domain of `update_topography()`.

    REQUIREMENTS FOR `update_topography()` COMPATIBILITY:
        1. Continuous `float32` surface tracking: accepts an optional
           `input_surface_raster_path` and writes `output_surface_raster_path`
           (single-band `float32` matching the geology grid, mirroring
           `elevate_geology`). Passing `(surface_before, surface_after)` to
           `update_topography` avoids `100 m` voxel Z-quantization terraces on
           smooth domes, shields, and thin lava flows.
        2. Preserve geology grid identity: writes the output 3D geology raster
           with the exact `(n_z, height, width)`, `uint8` dtype, `CRS`, and
           `Affine` transform of `input_geology_raster_path`, using rock code
           `3` (`_ROCK_VOLCANIC`) for emplaced volcanic/magmatic material.

    SCALE & DOWNSTREAM USAGE NOTES:
        - At `5 km` dev resolution, broad domes, shields, and large
          stratovolcanoes (`20–60 km` base) upsample cleanly via cubic
          interpolation; tiny `< 5 km` cinder cones smooth into low hummocks
          until production resolutions (`500 m`–`1 km`).
        - When calling `update_topography()` immediately after fresh volcanism,
          set `fluvial_erosion_steps=0` (and optionally lower
          `micro_relief_amplitude_m`) if fresh cones and basalt sheets should
          remain undissected prior to an erosion epoch.

    ARGS:
        magmatic_province_gpkg (str | Path): Path to the input GeoPackage
            containing magmatic province polygons.
        magmatic_province_layer (str): Layer name inside
            `magmatic_province_gpkg` (e.g., `"magmatic_provinces"`).
        volc_epoch (int): Volcanic epoch to simulate (filters `volc_epoch`
            column).
        input_geology_raster_path (str | Path): Path to the input 3D `uint8`
            geology GeoTIFF.
        output_geology_raster_path (str | Path): Destination path for the
            updated 3D `uint8` geology GeoTIFF.
        geology_z_resolution (int): Vertical slice thickness of the geology
            raster in meters (`> 0`).
        seed (int): Base RNG seed for deterministic volcanism (each province
            receives a unique deterministic offset derived from `seed` and its
            row index).
        input_surface_raster_path (str | Path | None): Optional continuous
            surface elevation GeoTIFF prior to this volcanic epoch (e.g.,
            `surface_epoch_1.tif` from `elevate_geology`). Resampled to the
            geology grid if needed; when `None`, initialized from
            `input_geology_raster_path` via `_surface_from_geology_volume`.
            Defaults to `None`.
        output_surface_raster_path (str | Path | None): Optional destination
            path for the updated single-band `float32` continuous surface
            GeoTIFF on the geology grid. Defaults to `None`.
        spines_gpkg_path (str | Path | None): Optional GeoPackage containing
            mountain spines used to multiplicatively bias `post_collisional`
            vent breakouts toward clipped major spine corridors (`×1.25`) and
            their interior junctions (`×1.50`). Must be paired with
            `spines_layer`. Defaults to `None`.
        spines_layer (str | None): Layer name inside `spines_gpkg_path`.
            Defaults to `None`.
        intensity_scale (float): Global positive multiplier applied to each
            province's `intensity` attribute (`effective = intensity *
            intensity_scale`). Defaults to `1.0`.
        hotspot_dome_height_m (float): Baseline hotspot thermal dome height in
            meters. Defaults to `350.0`.
        hotspot_shield_height_m (float): Baseline hotspot primary shield height
            in meters. Defaults to `900.0`.
        hotspot_shield_radius_m (float): Hotspot primary shield outer radius in
            meters. Defaults to `80_000.0`.
        hotspot_caldera_depth_m (float): Hotspot summit caldera depression
            depth in meters. Defaults to `220.0`.
        hotspot_flow_distance_m (float): Baseline hotspot flood-basalt runout
            distance in meters. Defaults to `140_000.0`.
        hotspot_flow_thickness_m (float): Baseline hotspot flood-basalt sheet
            thickness in meters. Defaults to `180.0`.
        extension_fracture_frequency (float): Spatial frequency (cycles/m) of
            Worley fracture walls in `localized_extension` provinces. Defaults
            to `1.5e-5`.
        extension_cone_height_m (float): Baseline cinder-cone height / maar
            scale in meters. Defaults to `350.0`.
        extension_cone_radius_m (float): Baseline cinder/maar radius in meters.
            Defaults to `18_000.0`.
        extension_maar_prob (float): Probability in `[0.0, 1.0]` that an
            extensional vent forms a maar crater instead of a cinder cone.
            Defaults to `0.2`.
        extension_flow_distance_m (float): Baseline short lava lobe runout
            distance in meters. Defaults to `35_000.0`.
        extension_flow_thickness_m (float): Baseline short lava lobe thickness
            in meters. Defaults to `90.0`.
        post_collisional_batholith_depth_m (float): Minimum burial depth of the
            batholith roof peak below surface in meters. Defaults to `400.0`.
        post_collisional_arch_height_m (float): Subtle thermal arching uplift
            over the batholith axis in meters. Defaults to `180.0`.
        post_collisional_cone_height_m (float): Baseline stratovolcano height
            in meters. Defaults to `1_400.0`.
        post_collisional_cone_radius_m (float): Baseline stratovolcano base
            radius in meters. Defaults to `28_000.0`.
        post_collisional_min_vent_spacing_m (float): Minimum separation between
            isolated stratovolcanoes in meters. Defaults to `90_000.0`.
        post_collisional_breakout_threshold (float): Minimum effective
            intensity required for surface stratovolcano breakouts. Defaults to
            `0.5`.
        n_workers (int): Numba worker thread count (`>= 1`). Defaults to `1`.
        verbose (bool): If `True`, log per-province progress and timing via
            `_log_sim(..., flush=True)`. Defaults to `True`.

    RETURNS:
        None: Writes updated 3D `uint8` geology GeoTIFF to
            `output_geology_raster_path` and, when provided, updated single-band
            `float32` continuous surface GeoTIFF to `output_surface_raster_path`.

    RAISES:
        FileNotFoundError: If `magmatic_province_gpkg`,
            `input_geology_raster_path`, or any provided optional input raster
            or spine file does not exist.
        ValueError: If CRS values are missing or do not match (via
            `cross_check_crs`); if geology grid validation fails; if
            `geology_z_resolution <= 0`, `intensity_scale <= 0`, `n_workers < 1`,
            or any province row fails schema / `province_type` validation; or if
            only one of `spines_gpkg_path` / `spines_layer` is supplied.

    TESTS:
        - Unit tests for `_load_magmatic_epoch`, `_crop_province_window`,
          `_apply_thermal_dome_crop`, `_emplace_subsurface_intrusion_crop`,
          `_select_volcanic_vents`, `_punch_feeder_conduits_crop`,
          `_build_volcanic_edifice_crop`, `_spread_lava_flow_crop`, and
          `_sync_volcanic_surface_crop`
        - Visual end-to-end validation via the dev runner notebook
    """
    if geology_z_resolution <= 0:
        raise ValueError("geology_z_resolution must be > 0")
    if intensity_scale <= 0.0:
        raise ValueError("intensity_scale must be > 0.0")
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    spines_path_set = spines_gpkg_path is not None
    spines_layer_set = spines_layer is not None
    if spines_path_set != spines_layer_set:
        raise ValueError(
            "spines_gpkg_path and spines_layer must be supplied together"
        )
    _configure_numba(n_workers)
    t_start = time.perf_counter()
    provinces_gdf = _load_magmatic_epoch(
        magmatic_province_gpkg,
        magmatic_province_layer,
        volc_epoch,
    )
    geology_xy_resolution, geology_bbox = _infer_geology_grid(
        input_geology_raster_path
    )
    geology_volume, geology_crs, geology_transform = _read_geology_volume(
        input_geology_raster_path,
        geology_xy_resolution,
        geology_z_resolution,
        geology_bbox,
    )
    geology_volume = np.ascontiguousarray(geology_volume, dtype=np.uint8)
    height = int(geology_volume.shape[1])
    width = int(geology_volume.shape[2])
    _validate_geology_grid((height, width), geology_xy_resolution, geology_bbox)
    if not _north_up_square_pixels(geology_transform):
        raise ValueError("geology raster must use north-up square pixels")
    affine = cast(rasterio.Affine, geology_transform)
    if provinces_gdf.crs is None or not bool(
        cross_check_crs(  # type: ignore[no-untyped-call]
            provinces_gdf.crs,
            geology_crs,
        )
    ):
        raise ValueError("CRS values are missing or do not match")
    spines_gdf: GeoDataFrame | None = None
    if spines_gpkg_path is not None and spines_layer is not None:
        spine_path = Path(spines_gpkg_path)
        if not spine_path.exists():
            raise FileNotFoundError(
                f"Spine GeoPackage does not exist: {spine_path}"
            )
        spines_gdf = gpd.read_file(spine_path, layer=spines_layer)
        if spines_gdf.crs is None or not bool(
            cross_check_crs(  # type: ignore[no-untyped-call]
                spines_gdf.crs,
                geology_crs,
            )
        ):
            raise ValueError("CRS values are missing or do not match")
    if input_surface_raster_path is not None:
        surface_path = Path(input_surface_raster_path)
        if not surface_path.exists():
            raise FileNotFoundError(
                f"Raster does not exist: {surface_path}"
            )
        surface_m = _resample_surface_to_geology(
            input_surface_raster_path,
            geology_crs,
            geology_transform,
            (height, width),
        )
    else:
        surface_m = _surface_from_geology_volume(
            geology_volume,
            geology_z_resolution,
        )
    for idx, row in provinces_gdf.iterrows():
        eff_intensity = float(row["intensity"]) * intensity_scale
        prov_seed = int(seed) + 1009 * (int(idx) + 1)
        ptype = str(row["province_type"]).strip()
        _log_sim(
            "volc:province",
            (
                f"{int(idx) + 1}/{len(provinces_gdf)} {row['province_name']} "
                f"({ptype}, intensity={eff_intensity:.2f})"
            ),
            verbose=verbose,
        )
        if ptype == "hotspot":
            _run_hotspot(
                geology_volume,
                surface_m,
                row.geometry,
                eff_intensity,
                affine,
                geology_z_resolution,
                prov_seed,
                dome_height_m=hotspot_dome_height_m,
                shield_height_m=hotspot_shield_height_m,
                shield_radius_m=hotspot_shield_radius_m,
                caldera_depth_m=hotspot_caldera_depth_m,
                flow_distance_m=hotspot_flow_distance_m,
                flow_thickness_m=hotspot_flow_thickness_m,
            )
        elif ptype == "localized_extension":
            _run_localized_extension(
                geology_volume,
                surface_m,
                row.geometry,
                eff_intensity,
                affine,
                geology_z_resolution,
                prov_seed,
                fracture_frequency=extension_fracture_frequency,
                cone_height_m=extension_cone_height_m,
                cone_radius_m=extension_cone_radius_m,
                maar_prob=extension_maar_prob,
                flow_distance_m=extension_flow_distance_m,
                flow_thickness_m=extension_flow_thickness_m,
            )
        elif ptype == "post_collisional":
            _run_post_collisional(
                geology_volume,
                surface_m,
                row.geometry,
                eff_intensity,
                affine,
                geology_z_resolution,
                prov_seed,
                spines_gdf=spines_gdf,
                batholith_depth_m=post_collisional_batholith_depth_m,
                arch_height_m=post_collisional_arch_height_m,
                cone_height_m=post_collisional_cone_height_m,
                cone_radius_m=post_collisional_cone_radius_m,
                min_vent_spacing_m=post_collisional_min_vent_spacing_m,
                breakout_threshold=post_collisional_breakout_threshold,
            )
        else:
            raise ValueError(f"Unknown province_type: {ptype}")
    _write_geology_volume(
        output_geology_raster_path,
        geology_volume,
        geology_crs,
        geology_transform,
    )
    if output_surface_raster_path is not None:
        _write_float32_raster(
            output_surface_raster_path,
            surface_m,
            geology_crs,
            geology_transform,
        )
    n_volcanic = int(np.count_nonzero(geology_volume == _ROCK_VOLCANIC))
    elapsed = time.perf_counter() - t_start
    _log_sim(
        "volc:done",
        f"elapsed={elapsed:.2f}s volcanic_voxels={n_volcanic}",
        verbose=verbose,
    )



#####################################################################################
### EROSION EPOCHS
#####################################################################################

_VALID_CLIMATE_MODES = frozenset({"uniform", "perlin", "orographic"})
_DEFAULT_EROSION_EPOCH_K: dict[int, float] = {
    _ROCK_AIR: 0.0,
    _ROCK_SEDIMENTARY: 4.0,
    _ROCK_METAMORPHIC: 0.65,
    _ROCK_VOLCANIC: 1.2,
    _ROCK_REGOLITH: 9.6,
}

# Erosion helpers ------------------------------------------------------------------


def _sample_wind_azimuth(
    wind_direction: tuple[float, float],
    rng: np.random.Generator,
) -> float:
    """
    Sample a meteorological wind azimuth (degrees in `[0.0, 360.0)`) from an inclusive compass arc.

    Uses the meteorological "wind blowing FROM" convention (`0°/360° = N`,
    `90° = E`, `180° = S`, `270° = W`). Supports fixed angles (`min == max`),
    full-circle random (`(0.0, 360.0)`), standard intervals (`min < max`, e.g.,
    `(300.0, 330.0)` for north-westerlies), and wrap-around intervals across
    due north (`min > max`, e.g., `(340.0, 20.0)` for northerlies).

    ARGS:
        wind_direction (tuple[float, float]): `(min_deg, max_deg)` compass
            bounds in `[0.0, 360.0]`.
        rng (np.random.Generator): Seeded NumPy random generator.

    RETURNS:
        float: Sampled wind azimuth in `[0.0, 360.0)`.

    RAISES:
        ValueError: If `wind_direction` is not a 2-tuple of finite angles in
            `[0.0, 360.0]`.
    """
    ## 1. Validate len(wind_direction) == 2 and both values are finite in [0.0, 360.0].
    ## 2. min_deg, max_deg = float(wind_direction[0]), float(wind_direction[1]).
    ## 3. If min_deg == max_deg:
    ##      return min_deg % 360.0
    ## 4. If (min_deg == 0.0 and max_deg == 360.0) or (max_deg - min_deg >= 360.0):
    ##      return float(rng.uniform(0.0, 360.0)) % 360.0
    ## 5. If min_deg < max_deg:
    ##      return float(rng.uniform(min_deg, max_deg)) % 360.0
    ## 6. Wrap-around arc (min_deg > max_deg, crossing 360°/0°):
    ##      span = (360.0 - min_deg) + max_deg
    ##      return (min_deg + float(rng.uniform(0.0, span))) % 360.0
    if len(wind_direction) != 2:
        raise ValueError("wind_direction must be a 2-tuple of finite angles")
    min_deg = float(wind_direction[0])
    max_deg = float(wind_direction[1])
    if (
        not math.isfinite(min_deg)
        or not math.isfinite(max_deg)
        or min_deg < 0.0
        or min_deg > 360.0
        or max_deg < 0.0
        or max_deg > 360.0
    ):
        raise ValueError("wind_direction angles must be finite and in [0.0, 360.0]")
    if min_deg == max_deg:
        return min_deg % 360.0
    if (min_deg == 0.0 and max_deg == 360.0) or (max_deg - min_deg >= 360.0):
        return float(rng.uniform(0.0, 360.0)) % 360.0
    if min_deg < max_deg:
        return float(rng.uniform(min_deg, max_deg)) % 360.0
    span = (360.0 - min_deg) + max_deg
    return (min_deg + float(rng.uniform(0.0, span))) % 360.0


@njit()
def _orographic_advection_kernel(
    surface_m: NDArray[np.float32],
    sink_mask: NDArray[np.bool_],
    wind_azimuth_deg: float,
    cell_size_m: float,
    orographic_precip_scale: float,
    background_drying_per_km: float = 0.00025,
    recharge_rate_over_water: float = 0.35,
) -> NDArray[np.float32]:
    """
    Compute raw 2D orographic precipitation via a single upwind-to-downwind moisture sweep.

    Pure-array Numba `@njit` leaf kernel (no Python objects inside the sweep)
    implementing lightweight semi-Lagrangian moisture transport and upwind
    orographic condensation:
        - **North-up coordinate convention:** `row` increases southward (`-y`),
          `col` increases eastward (`+x`). Air blowing *from* meteorological
          azimuth `theta = radians(wind_azimuth_deg)` travels *toward*
          `drow = +cos(theta)`, `dcol = -sin(theta)` (e.g., `270°` west wind
          moves east: `drow = 0, dcol = +1`; `315°` NW wind moves SE:
          `drow = +0.707, dcol = +0.707`).
        - **Upwind traversal & weights:** Sweeps `row` in `+1` (`0..H-1`) if
          `drow >= 0` else `-1` (`H-1..0`), and `col` in `+1` if `dcol >= 0`
          else `-1`. Interpolates upwind moisture `m_up` and elevation `z_up`
          from the two upwind cardinal neighbors with weights
          `w_r = |drow| / (|drow| + |dcol|)` and
          `w_c = |dcol| / (|drow| + |dcol|)`, and effective travel step
          `ds_m = cell_size_m / (|drow| + |dcol|)`.
        - **Moisture recharge over water:** On ocean/sink cells (`sink_mask` or
          `surface_m <= 0.0`), moisture recharges toward saturation:
          `M[r, c] = min(1.0, m_up + recharge_rate_over_water * (1.0 - m_up))`
          and `precip_raw[r, c] = 0.4 * M[r, c]`. Inflow raster boundaries enter
          at `m_up = 1.0`, `z_up = max(0.0, surface_m[r, c])`.
        - **Resolution-independent land condensation & rain shadow:** On land,
          upwind ascent `dz = max(0.0, surface_m[r, c] - z_up)` and upwind
          slope `slope_up = dz / ds_m` drive:
            * `precip_raw[r, c] = m_up * (0.4 + 20.0 * slope_up)`
            * `M[r, c] = max(0.05, m_up * exp(-orographic_precip_scale * dz - background_drying_per_km * (ds_m / 1000.0)))`
          Windward mountain flanks receive enhanced rainfall (`2–4×` flat
          coast) while depleting `M` so leeward flanks and continental
          interiors sit in dry rain shadows (`M -> 0.05–0.25`).

    ARGS:
        surface_m (NDArray[np.float32]): 2D `(height, width)` continuous
            surface elevation in meters.
        sink_mask (NDArray[np.bool_]): 2D `(height, width)` base-level ocean
            sink mask (`True` = moisture-recharging open water; does NOT
            include inland outer borders).
        wind_azimuth_deg (float): Meteorological azimuth (degrees, blowing
            *from*) in `[0.0, 360.0)`.
        cell_size_m (float): Horizontal cell spacing in meters (`> 0.0`).
        orographic_precip_scale (float): Upwind ascent rainout coefficient in
            `1 / m` (`>= 0.0`; `0.0008` depletes ~55% of moisture across a
            `1,000 m` barrier).
        background_drying_per_km (float): Continental background moisture
            decay rate per km (`>= 0.0`). Defaults to `0.00025`.
        recharge_rate_over_water (float): Per-cell fractional recharge toward
            `M = 1.0` over ocean/water cells in `(0.0, 1.0]`. Defaults to
            `0.35`.

    RETURNS:
        NDArray[np.float32]: Unnormalized positive 2D `(height, width)` raw
            precipitation rate array.
    """
    ## 1. Compute theta = math.radians(wind_azimuth_deg), drow = math.cos(theta), dcol = -math.sin(theta).
    ## 2. norm = abs(drow) + abs(dcol); w_r = abs(drow) / norm; w_c = abs(dcol) / norm;
    ##    ds_m = cell_size_m / norm; ds_km = ds_m / 1000.0.
    ## 3. Determine traversal order:
    ##      row_step = 1 if drow >= 0.0 else -1 (start 0 -> height-1, else height-1 -> 0)
    ##      col_step = 1 if dcol >= 0.0 else -1 (start 0 -> width-1, else width-1 -> 0)
    ## 4. Allocate moisture = np.ones((height, width), dtype=np.float32) and
    ##    precip_raw = np.empty((height, width), dtype=np.float32).
    ## 5. Sweep (r, c) in upwind -> downwind order (single @njit pass, ~10 ms on 960x1040):
    ##      - Look up upwind neighbors (r - row_step, c) and (r, c - col_step);
    ##        out-of-bounds neighbor defaults to moisture=1.0, elev=max(0.0, surface_m[r, c]).
    ##      - m_up = w_r * m_row + w_c * m_col; z_up = w_r * z_row + w_c * z_col.
    ##      - If sink_mask[r, c] or surface_m[r, c] <= 0.0:
    ##          m_here = min(1.0, m_up + recharge_rate_over_water * (1.0 - m_up))
    ##          moisture[r, c] = m_here
    ##          precip_raw[r, c] = 0.4 * m_here
    ##      - Else:
    ##          dz = max(0.0, float(surface_m[r, c]) - z_up)
    ##          slope_up = dz / ds_m
    ##          precip_raw[r, c] = m_up * (0.4 + 20.0 * slope_up)
    ##          decay = math.exp(-(orographic_precip_scale * dz + background_drying_per_km * ds_km))
    ##          moisture[r, c] = max(0.05, m_up * decay)
    ## 6. Return precip_raw.
    height, width = surface_m.shape
    theta = math.radians(wind_azimuth_deg)
    drow = math.cos(theta)
    dcol = -math.sin(theta)
    norm = abs(drow) + abs(dcol)
    if norm <= 0.0:
        norm = 1.0
    w_r = abs(drow) / norm
    w_c = abs(dcol) / norm
    ds_m = cell_size_m / norm
    ds_km = ds_m / 1000.0
    row_step = 1 if drow >= 0.0 else -1
    col_step = 1 if dcol >= 0.0 else -1
    row_start = 0 if row_step > 0 else height - 1
    row_stop = height if row_step > 0 else -1
    col_start = 0 if col_step > 0 else width - 1
    col_stop = width if col_step > 0 else -1

    moisture = np.ones((height, width), dtype=np.float32)
    precip_raw = np.empty((height, width), dtype=np.float32)
    for row in range(row_start, row_stop, row_step):
        prev_row = row - row_step
        for col in range(col_start, col_stop, col_step):
            prev_col = col - col_step
            z_here = float(surface_m[row, col])
            if 0 <= prev_row < height:
                m_row = float(moisture[prev_row, col])
                z_row = float(surface_m[prev_row, col])
            else:
                m_row = 1.0
                z_row = max(0.0, z_here)
            if 0 <= prev_col < width:
                m_col = float(moisture[row, prev_col])
                z_col = float(surface_m[row, prev_col])
            else:
                m_col = 1.0
                z_col = max(0.0, z_here)
            m_up = w_r * m_row + w_c * m_col
            z_up = w_r * z_row + w_c * z_col
            if sink_mask[row, col] or z_here <= 0.0:
                m_here = min(
                    1.0,
                    m_up + recharge_rate_over_water * (1.0 - m_up),
                )
                moisture[row, col] = np.float32(m_here)
                precip_raw[row, col] = np.float32(0.4 * m_here)
            else:
                dz = max(0.0, z_here - z_up)
                slope_up = dz / ds_m
                precip_raw[row, col] = np.float32(
                    m_up * (0.4 + 20.0 * slope_up)
                )
                decay = math.exp(
                    -(
                        orographic_precip_scale * dz
                        + background_drying_per_km * ds_km
                    )
                )
                moisture[row, col] = np.float32(max(0.05, m_up * decay))
    return precip_raw


def _set_erosion_climate(
    surface_m: NDArray[np.float32],
    sink_mask: NDArray[np.bool_],
    transform: rasterio.Affine,
    wind_azimuth_deg: float,
    climate_mode: Literal["uniform", "perlin", "orographic"],
    precip_factor_range: tuple[float, float],
    orographic_precip_scale: float,
    perlin_amplitude: float,
    perlin_frequency: float,
    seed: int,
) -> NDArray[np.float32]:
    """
    Generate a normalized 2D precipitation multiplier field for one erosion step.

    Produces a positive `float32` grid `precip_factor` (mean `≈ 1.0` over land
    cells `~sink_mask`, clamped to `precip_factor_range`) that weights local
    runoff and downstream river discharge inside `_make_erosion_step`:
        - `"uniform"`: All `1.0` (spatially uniform rainfall).
        - `"perlin"`: Low-frequency 2D Perlin erosion provinces
          `1.0 + perlin_amplitude * (2 * p - 1)` using extant `perlin_noise_2d`
          and `_tile_coordinate_grid`.
        - `"orographic"`: Lightweight upwind→downwind moisture advection via
          `_orographic_advection_kernel`, modulated by optional Perlin
          storm-track variance (`±perlin_amplitude`).

    ARGS:
        surface_m (NDArray[np.float32]): 2D `(height, width)` continuous
            surface elevation in meters.
        sink_mask (NDArray[np.bool_]): 2D `(height, width)` base-level ocean
            sink mask (does NOT include inland outer borders).
        transform (rasterio.Affine): North-up square-pixel affine transform of
            the geology grid.
        wind_azimuth_deg (float): Meteorological azimuth (degrees, blowing
            *from*) for `"orographic"` mode.
        climate_mode (Literal["uniform", "perlin", "orographic"]): Climate
            precipitation model to evaluate.
        precip_factor_range (tuple[float, float]): `(p_min, p_max)` clamp
            bounds with `0.0 < p_min <= p_max`.
        orographic_precip_scale (float): Upwind ascent rainout coefficient
            (`>= 0.0`) passed to `_orographic_advection_kernel`.
        perlin_amplitude (float): Fractional Perlin modulation amplitude in
            `[0.0, 0.8]` (applied in `"perlin"` and `"orographic"` modes).
        perlin_frequency (float): Spatial frequency (cycles/m) of the climate
            Perlin field (`> 0.0` when `perlin_amplitude > 0.0`).
        seed (int): Deterministic RNG seed for Perlin storm-track variance.

    RETURNS:
        NDArray[np.float32]: 2D `(height, width)` precipitation multiplier
            clamped to `[p_min, p_max]` (land mean `≈ 1.0` prior to clamping).

    RAISES:
        ValueError: If `climate_mode` is unsupported, `precip_factor_range` is
            invalid, `perlin_amplitude` is outside `[0.0, 0.8]`, or `transform`
            is not north-up square pixels.
    """
    ## 1. Validate climate_mode in _VALID_CLIMATE_MODES, _north_up_square_pixels(transform),
    ##    0.0 < p_min <= p_max, orographic_precip_scale >= 0.0, 0.0 <= perlin_amplitude <= 0.8.
    ## 2. If climate_mode == "uniform":
    ##      return np.ones(surface_m.shape, dtype=np.float32)
    ## 3. Build world coordinate grid (gx, gy) via extant _tile_coordinate_grid(
    ##        transform.c, transform.f, float(transform.a), 0, height, 0, width
    ##    ) when perlin_amplitude > 0.0 or climate_mode == "perlin".
    ## 4. Evaluate raw precipitation field:
    ##      - If climate_mode == "perlin":
    ##          p = perlin_noise_2d(gx * perlin_frequency, gy * perlin_frequency, seed)
    ##          raw = 1.0 + perlin_amplitude * (2.0 * p - 1.0)
    ##      - Elif climate_mode == "orographic":
    ##          raw = _orographic_advection_kernel(
    ##              surface_m, sink_mask, wind_azimuth_deg,
    ##              cell_size_m=float(transform.a),
    ##              orographic_precip_scale=orographic_precip_scale,
    ##          )
    ##          if perlin_amplitude > 0.0:
    ##              p = perlin_noise_2d(gx * perlin_frequency, gy * perlin_frequency, seed)
    ##              raw = raw * (1.0 + perlin_amplitude * (2.0 * p - 1.0))
    ##      if np.any(land):
    ##          land_mean = float(np.mean(raw[land]))
    ##          if land_mean > 1e-6: raw = raw / land_mean
    ## 6. Clamp to precip_factor_range:
    ##      return np.clip(raw, p_min, p_max).astype(np.float32)
    if climate_mode not in _VALID_CLIMATE_MODES:
        raise ValueError("climate_mode is unsupported")
    if not _north_up_square_pixels(transform):
        raise ValueError("transform must use north-up square pixels")
    p_min = float(precip_factor_range[0])
    p_max = float(precip_factor_range[1])
    if not (0.0 < p_min <= p_max):
        raise ValueError("precip_factor_range is invalid")
    if orographic_precip_scale < 0.0:
        raise ValueError("orographic_precip_scale must be >= 0.0")
    if perlin_amplitude < 0.0 or perlin_amplitude > 0.8:
        raise ValueError("perlin_amplitude must be in [0.0, 0.8]")
    if climate_mode == "uniform":
        return np.ones(surface_m.shape, dtype=np.float32)

    height, width = surface_m.shape
    affine = cast(rasterio.Affine, transform)
    gx: NDArray[np.float32] | None = None
    gy: NDArray[np.float32] | None = None
    if perlin_amplitude > 0.0 or climate_mode == "perlin":
        gx, gy = _tile_coordinate_grid(
            float(affine.c),
            float(affine.f),
            float(affine.a),
            0,
            height,
            0,
            width,
        )
    if climate_mode == "perlin":
        if gx is None or gy is None:
            raise ValueError("perlin climate grid was not built")
        noise = perlin_noise_2d(
            (gx * np.float32(perlin_frequency)).astype(np.float32),
            (gy * np.float32(perlin_frequency)).astype(np.float32),
            seed,
        )
        raw = np.asarray(
            1.0 + perlin_amplitude * (2.0 * noise - 1.0),
            dtype=np.float32,
        )
    else:
        raw = _orographic_advection_kernel(
            surface_m,
            sink_mask,
            wind_azimuth_deg,
            cell_size_m=float(affine.a),
            orographic_precip_scale=orographic_precip_scale,
        )
        if perlin_amplitude > 0.0:
            if gx is None or gy is None:
                raise ValueError("perlin climate grid was not built")
            noise = perlin_noise_2d(
                (gx * np.float32(perlin_frequency)).astype(np.float32),
                (gy * np.float32(perlin_frequency)).astype(np.float32),
                seed,
            )
            raw = np.asarray(
                raw * (1.0 + perlin_amplitude * (2.0 * noise - 1.0)),
                dtype=np.float32,
            )
    raw = np.asarray(raw, dtype=np.float32)
    land = ~sink_mask
    if np.any(land):
        land_mean = float(np.mean(raw[land]))
        if land_mean > 1e-6:
            raw = (raw / np.float32(land_mean)).astype(np.float32)
    return np.clip(raw, p_min, p_max).astype(np.float32)


@njit()
def _accumulate_weighted_flow_kernel(
    receiver_flat: NDArray[np.int32],
    stack_order: NDArray[np.int32],
    cell_area_m2: float,
    precip_flat: NDArray[np.float32],
    flow_flat: NDArray[np.float32],
) -> None:
    """
    Accumulate precipitation-weighted upstream discharge `Q` along D8 `stack_order`.

    Pure-array Numba `@njit` leaf mirroring extant `_accumulate_flow_kernel`,
    except each cell contributes `cell_area_m2 * precip_flat[idx]` instead of
    uniform `cell_area_m2`. Wet windward catchments therefore generate higher
    discharge right from the ridge crest down to trunk rivers, while rain-
    shadow leeward catchments carry reduced discharge and incise more slowly.

    ARGS:
        receiver_flat (NDArray[np.int32]): Flat 1D D8 receiver indices (`-1` at
            sinks) from `_compute_gridded_flow_accumulation`.
        stack_order (NDArray[np.int32]): Base-level -> headwater topological
            cell order from `_compute_gridded_flow_accumulation`.
        cell_area_m2 (float): Area of a single geology cell in `m^2` (`> 0.0`).
        precip_flat (NDArray[np.float32]): Flat 1D positive precipitation
            multiplier array matching `receiver_flat.shape`.
        flow_flat (NDArray[np.float32]): Mutable flat 1D output buffer filled
            in-place with precipitation-weighted discharge (`m^2` equivalent).
    """
    ## 1. Initialize flow_flat[idx] = np.float32(cell_area_m2 * float(precip_flat[idx]))
    ##    for idx in range(n_cells).
    ## 2. Sweep reverse stack_order (headwater -> base-level):
    ##      for order_i in range(n_cells - 1, -1, -1):
    ##          cell = int(stack_order[order_i])
    ##          receiver = int(receiver_flat[cell])
    ##          if receiver >= 0:
    ##              flow_flat[receiver] = np.float32(float(flow_flat[receiver]) + float(flow_flat[cell]))
    n_cells = int(receiver_flat.shape[0])
    for idx in range(n_cells):
        flow_flat[idx] = np.float32(cell_area_m2 * float(precip_flat[idx]))
    for order_i in range(n_cells - 1, -1, -1):
        cell = int(stack_order[order_i])
        receiver = int(receiver_flat[cell])
        if receiver >= 0:
            flow_flat[receiver] = np.float32(
                float(flow_flat[receiver]) + float(flow_flat[cell])
            )


def _build_spatial_k_multiplier(
    grid_shape: tuple[int, int],
    transform: rasterio.Affine,
    amplitude: float,
    frequency: float,
    seed: int,
) -> NDArray[np.float32] | None:
    """
    Build a persistent 2D spatial bed-erodibility (`K`) multiplier field.

    Simulates lateral bedrock hardness variation (e.g., resistant limestone or
    sandstone strata vs. softer shale patches) using 2-octave Perlin noise
    remapped to `[1.0 - amplitude, 1.0 + amplitude]`. Evaluated once per
    erosion epoch so hard outcrops stay spatially anchored across all steps,
    forcing rivers to curve organically and sculpting low rolling hills.

    ARGS:
        grid_shape (tuple[int, int]): `(height, width)` of the geology grid.
        transform (rasterio.Affine): North-up square-pixel affine transform of
            the geology grid.
        amplitude (float): Fractional spatial `K` variation in `[0.0, 0.8]`
            (`0.0` disables heterogeneity and returns `None`).
        frequency (float): Base spatial frequency in cycles per meter (`> 0.0`
            when `amplitude > 0.0`; e.g., `1.5e-5` ≈ `65 km` wavelength).
        seed (int): Deterministic RNG seed for the Perlin strata field.

    RETURNS:
        NDArray[np.float32] | None: 2D `(height, width)` positive multiplier
            field in `[1.0 - amplitude, 1.0 + amplitude]`, or `None` when
            `amplitude == 0.0`.

    RAISES:
        ValueError: If `amplitude` is outside `[0.0, 0.8]`, `frequency <= 0.0`
            when `amplitude > 0.0`, or `transform` is not north-up square
            pixels.
    """
    if not math.isfinite(amplitude) or amplitude < 0.0 or amplitude > 0.8:
        raise ValueError("k_heterogeneity_amplitude must be in [0.0, 0.8]")
    if amplitude == 0.0:
        return None
    if not math.isfinite(frequency) or frequency <= 0.0:
        raise ValueError("k_heterogeneity_frequency must be > 0.0")
    if not _north_up_square_pixels(transform):
        raise ValueError("transform must use north-up square pixels")
    height, width = grid_shape
    gx, gy = _tile_coordinate_grid(
        float(transform.c),
        float(transform.f),
        float(transform.a),
        0,
        height,
        0,
        width,
    )
    f1 = np.float32(frequency)
    f2 = np.float32(2.0 * frequency)
    p1 = perlin_noise_2d(gx * f1, gy * f1, seed)
    p2 = perlin_noise_2d(gx * f2, gy * f2, seed + 1)
    blended = (p1 + np.float32(0.5) * p2) / np.float32(1.5)
    mult = np.float32(1.0) + np.float32(amplitude) * (
        np.float32(2.0) * blended - np.float32(1.0)
    )
    return np.ascontiguousarray(
        np.clip(mult, 1.0 - amplitude, 1.0 + amplitude),
        dtype=np.float32,
    )


@njit()
def _fastscape_incision_spatial_k_kernel(
    z_before: NDArray[np.float32],
    z_new: NDArray[np.float32],
    receiver_flat: NDArray[np.int32],
    receiver_dist_flat: NDArray[np.float32],
    stack_order: NDArray[np.int32],
    flow_flat: NDArray[np.float32],
    rock_flat: NDArray[np.uint8],
    sink_flat: NDArray[np.bool_],
    k_lut: NDArray[np.float32],
    k_mult_flat: NDArray[np.float32],
    dt_step: float,
    erosion_m: float,
    erosion_n: float,
) -> None:
    """
    Fastscape O(N) implicit stream-power incision with per-cell spatial `K` heterogeneity.

    Identical to extant `_fastscape_incision_kernel`, multiplying each cell's
    rock-class erodibility `k_lut[rock]` by `k_mult_flat[idx]`.
    """
    n_cells = z_before.shape[0]
    for idx in range(n_cells):
        z_new[idx] = z_before[idx]
    for order_i in range(n_cells):
        idx = int(stack_order[order_i])
        receiver = int(receiver_flat[idx])
        if receiver < 0 or sink_flat[idx]:
            continue
        dist = float(receiver_dist_flat[idx])
        if dist <= 0.0:
            continue
        rock = int(rock_flat[idx])
        if rock < 0:
            rock = 0
        elif rock > 4:
            rock = 4
        alpha = (
            dt_step
            * float(k_lut[rock])
            * float(k_mult_flat[idx])
            * (float(flow_flat[idx]) ** erosion_m)
            / (dist ** erosion_n)
        )
        z_recv = float(z_new[receiver])
        if erosion_n == 1.0:
            z_val = (float(z_before[idx]) + alpha * z_recv) / (1.0 + alpha)
        else:
            z_val = float(z_before[idx])
            for _newton in range(4):
                dz = max(z_val - z_recv, 0.0)
                residual = z_val - float(z_before[idx]) + alpha * (dz ** erosion_n)
                if dz > 0.0:
                    deriv = 1.0 + alpha * erosion_n * (dz ** (erosion_n - 1.0))
                else:
                    deriv = 1.0
                z_val = z_val - residual / deriv
                z_val = max(z_val, z_recv)
        z_val = max(z_val, z_recv)
        z_new[idx] = np.float32(z_val)


def _make_erosion_step(
    geology_volume: NDArray[np.uint8],
    surface_m: NDArray[np.float32],
    sink_mask: NDArray[np.bool_],
    precip_factor: NDArray[np.float32],
    geology_xy_resolution: int,
    geology_z_resolution: int,
    dt_step: float,
    erosion_k_by_rock: Mapping[int, float],
    erosion_m: float = 0.45,
    erosion_n: float = 1.0,
    hillslope_diffusivity_m2: float = 2.0e6,
    deposition_slope_deg: float = 0.6,
    sediment_deposition_frac: float = 0.35,
    endorheic_min_area_km2: float = 15_000.0,
    endorheic_min_depth_m: float = 120.0,
    critical_slope_deg: float = 10.0,
    talus_relaxation_passes: int = 1,
    deposit_regolith: bool = True,
    k_spatial_mult: NDArray[np.float32] | None = None,
    n_workers: int = 1,
    tile_size: int | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32]]:
    """
    Execute one climate-weighted fluvial, diffusion, deposition, and talus erosion step.

    Composes extant battle-tested leaf kernels with zero algorithm duplication:
        1. **Transient drainage graph:** Reuses extant
           `_compute_gridded_flow_accumulation` for Priority-Flood pit filling,
           endorheic basin retention, D8 receivers, and Fastscape `stack_order`.
        2. **Precipitation-weighted discharge:** Calls
           `_accumulate_weighted_flow_kernel` with `precip_factor` so wet
           windward catchments drive faster incision than rain-shadow basins.
        3. **Substrate-controlled Fastscape incision:** Extracts `top_k` and
           `surface_rock` via extant `_extract_top_k_kernel` /
           `_extract_surface_rock_kernel`, then calls extant
           `_fastscape_incision_kernel` using `erosion_k_by_rock`
           (`regolith > sedimentary >> volcanic > metamorphic`).
        4. **Hillslope diffusion & mass-conserving regolith deposition:**
           Reuses extant `_diffusion_sweep_kernel` (substepped for stability
           with `hillslope_diffusivity_m2 * dt_step`) and extant
           `_sediment_route_kernel` (depositing into low-slope valleys and
           retained endorheic basins).
        5. **3D geology sync & optional talus relaxation:** Reuses extant
           `_sync_geology_to_surface_kernel` (`z_new - z_pre_dep > 1.0 m`
           regolith-only write rule) and optional extant
           `_apply_talus_sloughing`, updating `surface_m` by the talus voxel
           delta while keeping `sink_mask` pinned.

    ARGS:
        geology_volume (NDArray[np.uint8]): 3D `(n_z, height, width)` geology
            volume (updated in-place during fluvial sync).
        surface_m (NDArray[np.float32]): 2D `(height, width)` continuous
            surface elevation in meters.
        sink_mask (NDArray[np.bool_]): 2D `(height, width)` fixed base-level
            ocean sink mask (sole fixed drainage and diffusion sink; inland
            outer raster borders evolve freely under zero-flux boundaries).
        precip_factor (NDArray[np.float32]): 2D `(height, width)` positive
            climate precipitation multiplier from `_set_erosion_climate`.
        geology_xy_resolution (int): Horizontal cell size in meters (`> 0`).
        geology_z_resolution (int): Vertical slice thickness in meters (`> 0`).
        dt_step (float): Effective erosion time-step multiplier (`> 0.0`).
        erosion_k_by_rock (Mapping[int, float]): Complete per-rock erodibility
            coefficients keyed by rock code (`0`–`4`).
        erosion_m (float): Stream-power discharge exponent `m` (`>= 0.0`).
            Defaults to `0.45`.
        erosion_n (float): Stream-power slope exponent `n` (`> 0.0`). Defaults
            to `1.0`.
        hillslope_diffusivity_m2 (float): Baseline physical hillslope
            diffusivity (`m^2 / unit-epoch`, multiplied by `dt_step`). Defaults
            to `2.0e6`.
        deposition_slope_deg (float): Slope threshold (deg) below which routed
            sediment deposits in valleys. Defaults to `0.6`.
        sediment_deposition_frac (float): Fraction in `[0.0, 1.0]` of sediment
            load deposited per low-slope cell. Defaults to `0.35`.
        endorheic_min_area_km2 (float): Minimum area (`km^2`) for retaining a
            closed endorheic basin. Defaults to `15_000.0`.
        endorheic_min_depth_m (float): Minimum depth (`m`) for retaining an
            endorheic basin. Defaults to `120.0`.
        critical_slope_deg (float): Regional slope threshold (deg) for talus
            sloughing. Defaults to `10.0`.
        talus_relaxation_passes (int): Talus relaxation sweeps (`>= 0`; `0`
            disables talus). Defaults to `1`.
        deposit_regolith (bool): Whether fluvial/talus deposition writes
            `_ROCK_REGOLITH` (`4`). Defaults to `True`.
        k_spatial_mult (NDArray[np.float32] | None): Optional 2D `(height,
            width)` non-negative spatial erodibility multiplier field from
            `_build_spatial_k_multiplier`. When provided, invokes
            `_fastscape_incision_spatial_k_kernel` so harder rock patches
            deflect channels and form natural rolling hills. Defaults to
            `None`.
        n_workers (int): Numba worker thread count (`>= 1`). Defaults to `1`.
        tile_size (int | None): Optional `(y, x)` tile edge length in pixels.
            Defaults to `None`.

    RETURNS:
        tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32]]:
            `(geology_volume, updated_surface_m, flow_acc_m2)` where
            `flow_acc_m2` is the precipitation-weighted discharge grid (`m^2`
            equivalent).
    """
    ## 1. Validate shapes (geology_volume.shape[1:] == surface_m.shape == sink_mask.shape == precip_factor.shape),
    ##    dt_step > 0.0, erosion_m >= 0.0, erosion_n > 0.0, hillslope_diffusivity_m2 >= 0.0,
    ##    build 5-element float32 k_lut from erosion_k_by_rock, and configure Numba.
    ## 2. Compute D8 drainage graph via extant _compute_gridded_flow_accumulation(
    ##        surface_m, sink_mask, float(geology_xy_resolution),
    ##        endorheic_min_area_km2=endorheic_min_area_km2,
    ##        endorheic_min_depth_m=endorheic_min_depth_m,
    ##        n_workers=n_workers,
    ##    ) -> (receiver_idx, receiver_dist_m, stack_order, flow_acc_m2, effective_sink_mask, basin_spill_m).
    ## 3. Replace uniform flow_acc_m2 with precipitation-weighted discharge via
    ##    _accumulate_weighted_flow_kernel(
    ##        receiver_idx.reshape(-1), stack_order,
    ##        float(geology_xy_resolution) ** 2, precip_factor.reshape(-1), flow_acc_m2.reshape(-1)
    ##    ).
    ## 4. Extract top_k and surface_rock via extant _extract_top_k_kernel + _extract_surface_rock_kernel.
    ## 5. Run Braun & Willett stream-power incision via extant _fastscape_incision_kernel(
    ##        z_before.reshape(-1), z_new_flat, receiver_idx.reshape(-1), receiver_dist_m.reshape(-1),
    ##        stack_order, flow_acc_m2.reshape(-1), surface_rock.reshape(-1),
    ##        effective_sink_mask.reshape(-1), k_lut, dt_step, erosion_m, erosion_n
    ##    ).
    ## 6. Run substepped tiled hillslope diffusion via extant _diffusion_sweep_kernel
    ##    (pins only sink_mask; inland outer borders evolve under zero-flux Neumann edges;
    ##    stability_num = hillslope_diffusivity_m2 * dt_step / dx^2 <= 0.2 per substep).
    ## 7. Record z_pre_dep = z_diffused.copy(); if deposit_regolith is True, route eroded sediment
    ##    and deposit into low-slope valleys & retained endorheic basins via extant
    ##    _sediment_route_kernel -> z_final (if deposit_regolith is False, skip sediment routing
    ##    for pure detachment-limited erosion so surface_m and geology_volume stay in sync).
    ## 8. Pin ocean sinks: z_final[sink_mask] = surface_m[sink_mask].
    ## 9. Sync 3D geology_volume in-place via extant _sync_geology_to_surface_kernel
    ##    (strips air above z_final; writes _ROCK_REGOLITH = 4 only where z_final - z_pre_dep > 1.0 m
    ##    and deposit_regolith is True).
    ## 10. If talus_relaxation_passes > 0:
    ##      - Extract top_k_before via _extract_top_k_kernel
    ##      - Run geology_volume = _apply_talus_sloughing(...)
    ##      - Extract top_k_after via _extract_top_k_kernel
    ##      - Apply talus voxel delta (top_k_after - top_k_before) * geology_z_resolution to z_final
    ##        on non-sink cells (~sink_mask).
    ## 11. Return (geology_volume, z_final, flow_acc_m2).
    _validate_n_workers_tile_size(n_workers, tile_size)
    if geology_volume.ndim != 3:
        raise ValueError("geology_volume must be 3D")
    _n_z, height, width = geology_volume.shape
    if (
        surface_m.shape != (height, width)
        or sink_mask.shape != (height, width)
        or precip_factor.shape != (height, width)
    ):
        raise ValueError(
            "surface_m, sink_mask, and precip_factor must match geology_volume"
        )
    if k_spatial_mult is not None:
        if k_spatial_mult.shape != (height, width):
            raise ValueError("k_spatial_mult must match geology_volume")
        if not bool(np.all(np.isfinite(k_spatial_mult))) or bool(
            np.any(k_spatial_mult < 0.0)
        ):
            raise ValueError("k_spatial_mult values must be finite and >= 0.0")
    if geology_xy_resolution <= 0 or geology_z_resolution <= 0:
        raise ValueError("geology resolutions must be positive")
    if dt_step <= 0.0:
        raise ValueError("dt_step must be > 0")
    if erosion_m < 0.0 or erosion_n <= 0.0:
        raise ValueError("erosion exponents are invalid")
    if hillslope_diffusivity_m2 < 0.0:
        raise ValueError("hillslope_diffusivity_m2 must be >= 0")
    if sediment_deposition_frac < 0.0 or sediment_deposition_frac > 1.0:
        raise ValueError("sediment_deposition_frac must be in [0.0, 1.0]")

    _configure_numba(n_workers)
    k_lut = np.zeros(5, dtype=np.float32)
    for rock_code in range(5):
        if rock_code not in erosion_k_by_rock:
            raise ValueError("erosion_k_by_rock must include rock codes 0..4")
        coeff = float(erosion_k_by_rock[rock_code])
        if coeff < 0.0:
            raise ValueError("erosion_k_by_rock values must be >= 0")
        k_lut[rock_code] = np.float32(coeff)

    volume = np.ascontiguousarray(geology_volume, dtype=np.uint8)
    surface = np.ascontiguousarray(surface_m, dtype=np.float32)
    sinks = np.ascontiguousarray(sink_mask, dtype=np.bool_)
    precip = np.ascontiguousarray(precip_factor, dtype=np.float32)
    (
        receiver_idx,
        receiver_dist_m,
        stack_order,
        flow_acc_m2,
        effective_sink_mask,
        basin_spill_m,
    ) = _compute_gridded_flow_accumulation(
        surface,
        sinks,
        float(geology_xy_resolution),
        endorheic_min_area_km2=endorheic_min_area_km2,
        endorheic_min_depth_m=endorheic_min_depth_m,
        n_workers=n_workers,
    )
    _accumulate_weighted_flow_kernel(
        receiver_idx.reshape(-1),
        stack_order,
        float(geology_xy_resolution) ** 2,
        precip.reshape(-1),
        flow_acc_m2.reshape(-1),
    )

    top_k = np.empty((height, width), dtype=np.int16)
    surface_rock = np.empty((height, width), dtype=np.uint8)
    _extract_top_k_kernel(volume, top_k, _ROCK_AIR)
    _extract_surface_rock_kernel(volume, top_k, surface_rock, _ROCK_AIR)

    z_before = surface.copy()
    z_new_flat = np.empty(height * width, dtype=np.float32)
    if k_spatial_mult is not None:
        k_mult_contig = np.ascontiguousarray(k_spatial_mult, dtype=np.float32)
        _fastscape_incision_spatial_k_kernel(
            z_before.reshape(-1),
            z_new_flat,
            receiver_idx.reshape(-1),
            receiver_dist_m.reshape(-1),
            stack_order,
            flow_acc_m2.reshape(-1),
            surface_rock.reshape(-1),
            effective_sink_mask.reshape(-1),
            k_lut,
            k_mult_contig.reshape(-1),
            float(dt_step),
            float(erosion_m),
            float(erosion_n),
        )
    else:
        _fastscape_incision_kernel(
            z_before.reshape(-1),
            z_new_flat,
            receiver_idx.reshape(-1),
            receiver_dist_m.reshape(-1),
            stack_order,
            flow_acc_m2.reshape(-1),
            surface_rock.reshape(-1),
            effective_sink_mask.reshape(-1),
            k_lut,
            float(dt_step),
            float(erosion_m),
            float(erosion_n),
        )
    z_new = z_new_flat.reshape(height, width)

    if hillslope_diffusivity_m2 > 0.0:
        dx = float(geology_xy_resolution)
        stability_num = hillslope_diffusivity_m2 * dt_step / (dx * dx)
        n_sub = max(1, math.ceil(stability_num / 0.2))
        coeff = stability_num / float(n_sub)
        diffusion_sinks = sinks.copy()
        z_buf_a = z_new.copy()
        z_buf_b = np.empty_like(z_buf_a)
        for _sub in range(n_sub):
            for row0, row1, col0, col1 in _iter_xy_tiles(
                height,
                width,
                tile_size,
            ):
                _diffusion_sweep_kernel(
                    z_buf_a,
                    z_buf_b,
                    diffusion_sinks,
                    float(coeff),
                    row0,
                    row1,
                    col0,
                    col1,
                )
            z_buf_a, z_buf_b = z_buf_b, z_buf_a
        z_new = np.ascontiguousarray(z_buf_a, dtype=np.float32)

    z_pre_dep = z_new.copy()
    if deposit_regolith:
        z_new = np.ascontiguousarray(z_new, dtype=np.float32)
        _sediment_route_kernel(
            z_before.reshape(-1),
            z_new.reshape(-1),
            receiver_idx.reshape(-1),
            receiver_dist_m.reshape(-1),
            stack_order,
            sinks.reshape(-1),
            effective_sink_mask.reshape(-1),
            basin_spill_m.reshape(-1),
            height,
            width,
            _D8_DROW,
            _D8_DCOL,
            math.tan(math.radians(deposition_slope_deg)),
            float(sediment_deposition_frac),
        )
        z_new = _spread_floodplain_deposition(
            z_pre_dep,
            z_new,
            sinks,
            basin_spill_m,
            tile_size=tile_size,
        )

    z_final = np.ascontiguousarray(z_new, dtype=np.float32)
    z_final[sinks] = surface[sinks]
    _sync_geology_to_surface_kernel(
        volume,
        top_k,
        z_pre_dep,
        z_final,
        float(geology_z_resolution),
        float(_GEOLOGY_DATUM_OFFSET_M),
        1 if deposit_regolith else 0,
        _ROCK_AIR,
        _ROCK_SEDIMENTARY,
        _ROCK_REGOLITH,
    )

    if talus_relaxation_passes > 0:
        top_k_before = np.empty((height, width), dtype=np.int16)
        _extract_top_k_kernel(volume, top_k_before, _ROCK_AIR)
        volume = _apply_talus_sloughing(
            volume,
            geology_xy_resolution,
            geology_z_resolution,
            critical_slope_deg=critical_slope_deg,
            max_relaxation_passes=talus_relaxation_passes,
            deposit_regolith=deposit_regolith,
            n_workers=n_workers,
            tile_size=tile_size,
        )
        top_k_after = np.empty((height, width), dtype=np.int16)
        _extract_top_k_kernel(volume, top_k_after, _ROCK_AIR)
        talus_delta = (
            top_k_after.astype(np.float32) - top_k_before.astype(np.float32)
        ) * np.float32(geology_z_resolution)
        land = ~sinks
        z_final[land] = z_final[land] + talus_delta[land]

    if volume is not geology_volume:
        geology_volume[...] = volume
        volume = geology_volume
    return volume, z_final.astype(np.float32), flow_acc_m2.astype(np.float32)


@njit(parallel=True)
def _compress_regolith_kernel(
    geology_volume: NDArray[np.uint8],
    top_k: NDArray[np.int16],
    min_burial_slices: int,
    row0: int,
    row1: int,
    col0: int,
    col1: int,
    rock_regolith: int,
    rock_sedimentary: int,
) -> int:
    """
    Parallel column-wise burial compaction kernel converting deep regolith (`4`) to sedimentary (`1`).

    Pure-array Numba `@njit(parallel=True)` leaf. For each column `(row, col)`
    in `[row0, row1) × [col0, col1)`, any regolith voxel at slice index
    `k <= top_k[row, col] - min_burial_slices` is overwritten with
    `rock_sedimentary` in-place, leaving shallow active surface regolith
    (`top_k - min_burial_slices + 1 .. top_k`) unconsolidated and mobile.

    ARGS:
        geology_volume (NDArray[np.uint8]): Mutable 3D `(n_z, height, width)`
            geology volume updated in-place.
        top_k (NDArray[np.int16]): 2D `(height, width)` highest solid slice
            index per column (`-1` for all-air columns).
        min_burial_slices (int): Minimum number of overlying solid slices
            required to lithify regolith (`>= 1`; e.g., `2` for `200 m` at
            `100 m` z-res).
        row0 (int): Inclusive tile start row.
        row1 (int): Exclusive tile end row.
        col0 (int): Inclusive tile start column.
        col1 (int): Exclusive tile end column.
        rock_regolith (int): Source rock code (`_ROCK_REGOLITH = 4`).
        rock_sedimentary (int): Target lithified rock code
            (`_ROCK_SEDIMENTARY = 1`).

    RETURNS:
        int: Count of voxels converted from regolith to sedimentary rock within
            the tile.
    """
    ## 1. Initialize converted = 0 (Numba prange reduction over rows in [row0, row1)).
    ## 2. For row in prange(row0, row1):
    ##      for col in range(col0, col1):
    ##          max_buried_k = int(top_k[row, col]) - min_burial_slices
    ##          if max_buried_k < 0: continue
    ##          for k in range(0, max_buried_k + 1):
    ##              if geology_volume[k, row, col] == rock_regolith:
    ##                  geology_volume[k, row, col] = rock_sedimentary
    ##                  converted += 1
    ## 3. Return converted.
    converted = 0
    for row in prange(row0, row1):
        for col in range(col0, col1):
            max_buried_k = int(top_k[row, col]) - min_burial_slices
            if max_buried_k < 0:
                continue
            for k in range(max_buried_k + 1):
                if geology_volume[k, row, col] == rock_regolith:
                    geology_volume[k, row, col] = rock_sedimentary
                    converted += 1
    return converted


def _compress_regolith(
    geology_volume: NDArray[np.uint8],
    surface_m: NDArray[np.float32],
    geology_z_resolution: int,
    burial_depth_m: float = 200.0,
    n_workers: int = 1,
    tile_size: int | None = None,
) -> int:
    """
    Lithify buried regolith (`4`) at or below `burial_depth_m` into sedimentary rock (`1`).

    Stateless burial-depth compaction pass operating in-place on
    `geology_volume` (no extra 3D age array; `< 10 ms` on `960×1040×150`).
    Computes `min_burial_slices = max(1, ceil(burial_depth_m /
    geology_z_resolution))` so shallow regolith aprons (`0..burial_depth_m`)
    remain unconsolidated (`4`) while thick foreland and intermontane basin
    fills compact into new sedimentary strata (`1`) ready for subsequent
    orogenic epochs.

    ARGS:
        geology_volume (NDArray[np.uint8]): Mutable 3D `(n_z, height, width)`
            geology volume updated in-place.
        surface_m (NDArray[np.float32]): 2D `(height, width)` continuous
            surface elevation in meters (validated for shape consistency with
            `geology_volume`).
        geology_z_resolution (int): Vertical voxel thickness in meters (`> 0`).
        burial_depth_m (float): Minimum overburden depth in meters (`> 0.0`)
            required to convert regolith (`4`) to sedimentary rock (`1`).
            Defaults to `200.0`.
        n_workers (int): Numba worker thread count (`>= 1`). Defaults to `1`.
        tile_size (int | None): Optional `(y, x)` tile edge length in pixels.
            Defaults to `None`.

    RETURNS:
        int: Total number of regolith voxels converted to sedimentary rock.

    RAISES:
        ValueError: If `geology_volume.ndim != 3`, `surface_m.shape !=
            geology_volume.shape[1:]`, `geology_z_resolution <= 0`, or
            `burial_depth_m <= 0.0`.
    """
    ## 1. Validate geology_volume.ndim == 3, surface_m.shape == geology_volume.shape[1:],
    ##    geology_z_resolution > 0, burial_depth_m > 0.0, and configure Numba via _configure_numba(n_workers).
    ## 2. Extract top_k (int16, shape (height, width)) via extant _extract_top_k_kernel(geology_volume, top_k, _ROCK_AIR).
    ## 3. Compute min_burial_slices = max(1, int(math.ceil(burial_depth_m / geology_z_resolution))).
    ## 4. Accumulate total_converted = 0 across extant _iter_xy_tiles(height, width, tile_size):
    ##      total_converted += _compress_regolith_kernel(
    ##          geology_volume, top_k, min_burial_slices,
    ##          row0, row1, col0, col1, _ROCK_REGOLITH, _ROCK_SEDIMENTARY
    ##      )
    ## 5. Return total_converted.
    if geology_volume.ndim != 3:
        raise ValueError("geology_volume.ndim must be 3")
    if surface_m.shape != geology_volume.shape[1:]:
        raise ValueError("surface_m.shape must match geology_volume")
    if geology_z_resolution <= 0:
        raise ValueError("geology_z_resolution must be > 0")
    if burial_depth_m <= 0.0:
        raise ValueError("burial_depth_m must be > 0.0")
    _validate_n_workers_tile_size(n_workers, tile_size)
    _configure_numba(n_workers)
    _n_z, height, width = geology_volume.shape
    volume = np.ascontiguousarray(geology_volume, dtype=np.uint8)
    top_k = np.empty((height, width), dtype=np.int16)
    _extract_top_k_kernel(volume, top_k, _ROCK_AIR)
    min_burial_slices = max(
        1,
        math.ceil(burial_depth_m / float(geology_z_resolution)),
    )
    total_converted = 0
    for row0, row1, col0, col1 in _iter_xy_tiles(height, width, tile_size):
        total_converted += int(
            _compress_regolith_kernel(
                volume,
                top_k,
                min_burial_slices,
                row0,
                row1,
                col0,
                col1,
                _ROCK_REGOLITH,
                _ROCK_SEDIMENTARY,
            )
        )
    if volume is not geology_volume:
        geology_volume[...] = volume
    return total_converted


# End Erosion helpers --------------------------------------------------------------


def run_erosion_epoch(
    input_geology_raster_path: str | Path,
    output_geology_raster_path: str | Path,
    geology_z_resolution: int,
    n_steps: int,
    step_intensity: float,
    seed: int,
    wind_direction: tuple[float, float] = (0.0, 360.0),
    wind_vary_per_step: bool = True,
    input_surface_raster_path: str | Path | None = None,
    output_surface_raster_path: str | Path | None = None,
    output_flow_acc_raster_path: str | Path | None = None,
    output_precip_raster_path: str | Path | None = None,
    ocean_mask_gpkg: str | Path | None = None,
    ocean_mask_layer: str | None = None,
    ocean_mask_name: str = "Ocean",
    climate_mode: Literal["uniform", "perlin", "orographic"] = "orographic",
    precip_raster_path: str | Path | None = None,
    precip_factor_range: tuple[float, float] = (0.25, 2.5),
    orographic_precip_scale: float = 0.0008,
    climate_perlin_amplitude: float = 0.20,
    climate_perlin_frequency: float = 2.0e-6,
    base_dt_per_step: float = 0.1,
    erosion_k_by_rock: Mapping[int, float] | None = None,
    erosion_m: float = 0.45,
    erosion_n: float = 1.0,
    hillslope_diffusivity_m2: float = 2.0e6,
    deposition_slope_deg: float = 0.6,
    sediment_deposition_frac: float = 0.35,
    endorheic_min_area_km2: float = 15_000.0,
    endorheic_min_depth_m: float = 120.0,
    critical_slope_deg: float = 10.0,
    talus_relaxation_passes: int = 1,
    deposit_regolith: bool = True,
    regolith_burial_depth_m: float = 200.0,
    compress_each_step: bool = True,
    k_heterogeneity_amplitude: float = 0.35,
    k_heterogeneity_frequency: float = 1.5e-5,
    n_workers: int = 1,
    tile_size: int | None = None,
    verbose: bool = True,
) -> None:
    """
    Orchestrate one quiescent (zero-uplift) erosion epoch on the 3D geology volume.

    Simulates climatic precipitation asymmetry (lightweight orographic
    moisture-advection with windward enhancement and leeward rain shadows, or
    optional Perlin / uniform / external raster climate), substrate-controlled
    fluvial incision and hillslope diffusion, sediment routing and regolith
    deposition, talus sloughing, and burial lithification of deep regolith
    (`>= regolith_burial_depth_m`) back into sedimentary rock (`4 -> 1`).

    Operates strictly in geology space; high-resolution DEM updates remain the
    domain of `update_topography()`.

    REQUIREMENTS FOR `update_topography()` COMPATIBILITY:
        1. Continuous `float32` surface tracking: accepts an optional
           `input_surface_raster_path` (e.g., `surface_volc_epoch_1.tif` or
           `surface_epoch_1.tif`) and writes `output_surface_raster_path`
           (single-band `float32` matching the geology grid). Passing
           `(surface_before, surface_after)` to `update_topography()` avoids
           `100 m` voxel Z-quantization terraces on smoothly eroded valleys,
           pediments, and basin fills.
        2. Preserve geology grid identity: writes the output 3D geology raster
           with the exact `(n_z, height, width)`, `uint8` dtype, `CRS`, and
           `Affine` transform of `input_geology_raster_path`.
        3. Base-level ocean pinning: accepts optional `ocean_mask_gpkg` /
           `ocean_mask_layer` / `ocean_mask_name` so ocean cells (`z <= 0 m`)
           and raster edges remain fixed base-level sinks throughout erosion.
        4. Downstream `update_topography()` usage note: erosion produces
           negative elevation deltas (`updated_surface < baseline_surface`), so
           call `update_topography()` with `clamp_micro_relief_to_base=False`
           and optional light `fluvial_erosion_steps` (`0–2`).

    PARALLELIZATION & HARDWARE ARCHITECTURE (NUMBA CPU vs. GPU):
        - **Recommended backend: Numba `@njit(parallel=True)` on CPU**
          (not GPU/CuPy).
        - Core fluvial kernels are graph-sequential 2D algorithms
          (Priority-Flood min-heap, Fastscape DAG `stack_order` sweep,
          downstream sediment routing) that achieve poor GPU occupancy and
          would incur heavy PCIe transfer overhead on a `15 GB` production
          (`500 m`) 3D volume.
        - All embarrassingly parallel steps — hillslope diffusion sweeps,
          3D voxel surface sync, talus relaxation, and regolith burial
          compaction — operate column-wise in-place on contiguous `float32` /
          `uint8` arrays with zero full-volume copies (except talus), scaling
          cleanly across `6` laptop threads (`~0.6–0.7 s/step` at `5 km`) up
          to `30` production CPU threads at `500 m` resolution.
        - Optional `tile_size` bounds per-tile diffusion/compaction working
          memory while keeping all leaf kernels pure-array Numba for future
          portability.

    SUBSTRATE RESISTANCE DEFAULTS (`_DEFAULT_EROSION_EPOCH_K`, sed = 1.0×):
        - `4` (Regolith): `9.6` (`2.40×` sed — mobile until buried `>= 200 m`)
        - `1` (Sedimentary): `4.0` (`1.00×` baseline)
        - `3` (Volcanic / Magmatic): `1.2` (`0.30×` sed — resistant necks/mesas)
        - `2` (Metamorphic): `0.65` (`0.16×` sed — persistent crystalline cores)
        - `0` (Air): `0.0`

    ARGS:
        input_geology_raster_path (str | Path): Path to the input 3D `uint8`
            geology GeoTIFF.
        output_geology_raster_path (str | Path): Destination path for the
            eroded 3D `uint8` geology GeoTIFF.
        geology_z_resolution (int): Vertical slice thickness of the geology
            raster in meters (`> 0`).
        n_steps (int): Number of erosion sub-steps (`>= 0`; when `0`, skips the
            erosion loop entirely and runs only the regolith burial compaction
            pass before writing outputs). Controls temporal resolution of divide
            migration, unroofing, and drainage reorganization.
        step_intensity (float): Normalized erosion intensity per step in
            `[0.0, 1.0]`. Scales effective time step
            `dt_step = step_intensity * base_dt_per_step` and hillslope
            diffusivity linearly (when `0.0`, skips the erosion loop and runs
            only the regolith burial compaction pass).
        seed (int): Deterministic RNG seed for wind direction sampling and
            climate Perlin storm-track variance.
        wind_direction (tuple[float, float]): Meteorological azimuth range
            `(min_deg, max_deg)` in `[0.0, 360.0]` specifying the compass
            direction wind blows *from* (`0°/360°=N`, `90°=E`, `180°=S`,
            `270°=W`). Examples: `(0.0, 360.0)` = full random; `(300.0, 330.0)`
            = north-westerlies; `(270.0, 270.0)` = fixed due-west;
            `(340.0, 20.0)` = wrap-around northerlies. Defaults to
            `(0.0, 360.0)`.
        wind_vary_per_step (bool): If `True`, draw a fresh wind azimuth within
            `wind_direction` each step; if `False`, draw once per epoch.
            Defaults to `True`.
        input_surface_raster_path (str | Path | None): Optional continuous
            surface elevation GeoTIFF prior to erosion. Resampled onto the
            geology grid if needed; when `None`, initialized from
            `input_geology_raster_path` via `_surface_from_geology_volume`.
            Defaults to `None`.
        output_surface_raster_path (str | Path | None): Optional destination
            path for the eroded single-band `float32` continuous surface
            GeoTIFF on the geology grid. Defaults to `None`.
        output_flow_acc_raster_path (str | Path | None): Optional destination
            path for the final step's single-band `float32` precipitation-
            weighted flow accumulation raster (m^2 equivalent) for
            `visualize_topography()` overlays. Defaults to `None`.
        output_precip_raster_path (str | Path | None): Optional destination path
            for the epoch-mean single-band `float32` `precip_factor` raster
            (for climate/rain-shadow diagnostics; written only when at least one
            erosion step executes). Defaults to `None`.
        ocean_mask_gpkg (str | Path | None): Optional GeoPackage containing the
            ocean polygon used to pin base-level sinks (`_rasterize_ocean_sink_mask`).
            Must be paired with `ocean_mask_layer`. Defaults to `None`.
        ocean_mask_layer (str | None): Layer name inside `ocean_mask_gpkg`.
            Defaults to `None`.
        ocean_mask_name (str): Retained for signature parity with
            `elevate_geology`; `_rasterize_ocean_sink_mask` filters ocean
            polygons strictly by `Type == "ocean"`. Defaults to `"Ocean"`.
        climate_mode (Literal["uniform", "perlin", "orographic"]): Local
            precipitation variation model when `precip_raster_path` is `None`.
            Defaults to `"orographic"`.
        precip_raster_path (str | Path | None): Optional external precipitation
            factor GeoTIFF overriding `climate_mode`. Resampled onto the
            geology grid via extant `_resample_surface_to_geology`
            (`Resampling.average`, `float32`), validated finite and
            non-negative, and clamped to `precip_factor_range` without
            re-normalizing land mean (preserving external climate model
            magnitude). Defaults to `None`.
        precip_factor_range (tuple[float, float]): `(min_factor, max_factor)`
            clamp bounds for normalized precipitation multiplier (`0 < min <=
            max`). Defaults to `(0.25, 2.5)`.
        orographic_precip_scale (float): Upwind slope condensation coefficient
            (`>= 0.0`) controlling windward rainfall enhancement and leeward
            moisture depletion in `"orographic"` mode. Defaults to `0.0008`.
        climate_perlin_amplitude (float): Fractional low-frequency Perlin
            storm-track perturbation (`[0.0, 0.8]`) multiplying the orographic
            field (or driving `"perlin"` mode). Defaults to `0.20`.
        climate_perlin_frequency (float): Spatial frequency (cycles/m) of the
            climate Perlin perturbation. Defaults to `2.0e-6`.
        base_dt_per_step (float): Effective epoch-time increment (`> 0.0`) at
            `step_intensity == 1.0` (`10` steps at `intensity=1.0` equals one
            unit erosion epoch). Defaults to `0.1`.
        erosion_k_by_rock (Mapping[int, float] | None): Optional per-rock
            erodibility overrides keyed by rock code (`0`–`4`). Missing keys
            default to `_DEFAULT_EROSION_EPOCH_K`. Defaults to `None`.
        erosion_m (float): Stream-power drainage-area exponent `m` (`>= 0.0`).
            Defaults to `0.45`.
        erosion_n (float): Stream-power slope exponent `n` (`> 0.0`; `1.0` =
            closed-form Fastscape). Defaults to `1.0`.
        hillslope_diffusivity_m2 (float): Baseline physical hillslope
            diffusivity (`m^2 / unit-epoch`, scaled by `dt_step`). Defaults to
            `2.0e6`.
        deposition_slope_deg (float): Slope threshold (deg) below which routed
            sediment deposits in valleys. Defaults to `0.6`.
        sediment_deposition_frac (float): Fraction in `[0.0, 1.0]` of sediment
            load deposited per low-slope cell. Defaults to `0.35`.
        endorheic_min_area_km2 (float): Minimum area (`km^2`) for retaining a
            closed endorheic basin instead of breaching. Defaults to `15_000.0`.
        endorheic_min_depth_m (float): Minimum depth (`m`) for retaining an
            endorheic basin. Defaults to `120.0`.
        critical_slope_deg (float): Regional slope threshold (deg) triggering
            talus sloughing. Defaults to `10.0`.
        talus_relaxation_passes (int): Number of talus relaxation sweeps per
            step (`>= 0`; `0` disables talus). Defaults to `1`.
        deposit_regolith (bool): Whether fluvial/talus deposition writes
            `_ROCK_REGOLITH` (`4`). Defaults to `True`.
        regolith_burial_depth_m (float): Burial depth below current surface in
            meters (`> 0.0`) at which regolith (`4`) compacts/lithifies into
            sedimentary rock (`1`). Defaults to `200.0`.
        compress_each_step (bool): If `True`, compact deeply buried regolith
            (`>= regolith_burial_depth_m`) at the end of every executed erosion
            step (preventing re-incision of buried basin fills as loose
            regolith); if `False`, compact once after the loop. Regolith
            compaction always runs at least once per call, even when `n_steps
            == 0` or `step_intensity == 0.0`. Defaults to `True`.
        k_heterogeneity_amplitude (float): Fractional spatial bed-erodibility
            variation in `[0.0, 0.8]` (`0.0` disables spatial `K` variation).
            Evaluated once per epoch via `_build_spatial_k_multiplier` so
            resistant/soft strata patches stay anchored across steps, deflecting
            lowland rivers around harder outcrops. Defaults to `0.35`.
        k_heterogeneity_frequency (float): Base spatial frequency (cycles/m)
            for the 2-octave Perlin spatial `K` strata field (`> 0.0` when
            `k_heterogeneity_amplitude > 0.0`; `1.5e-5` ≈ `65 km` wavelength).
            Defaults to `1.5e-5`.
        n_workers (int): Numba CPU worker threads (`>= 1`). Defaults to `1`.
        tile_size (int | None): Optional `(y, x)` tile edge length in pixels
            for memory-bounded diffusion/compaction sweeps (`None` = single
            full-grid pass, matching `_iter_xy_tiles` and `elevate_geology`).
            Defaults to `None`.
        verbose (bool): If `True`, print per-step erosion, climate, and
            lithification diagnostics via `_log_sim(..., flush=True)`. Defaults
            to `True`.

    RETURNS:
        None: Writes the eroded 3D `uint8` geology GeoTIFF to
            `output_geology_raster_path`, and optional `float32` rasters to
            `output_surface_raster_path`, `output_flow_acc_raster_path`, and
            `output_precip_raster_path`.

    RAISES:
        FileNotFoundError: If `input_geology_raster_path` or any provided
            optional input raster / ocean mask GeoPackage does not exist.
        ValueError: If `geology_z_resolution <= 0`, `n_steps < 0`,
            `step_intensity` is outside `[0.0, 1.0]`, `wind_direction` bounds
            are outside `[0.0, 360.0]`, `climate_mode` is invalid,
            `precip_factor_range` is invalid, `regolith_burial_depth_m <= 0`,
            `n_workers < 1`, ocean mask args are unpaired, or CRS / grid
            validation fails.

    TESTS:
        - Unit tests for `_sample_wind_azimuth` (including wrap-around),
          `_set_erosion_climate` (windward > leeward rain shadow, ocean
          moisture recharge), `_build_spatial_k_multiplier` (bounds, disabled
          mode, validation), `_make_erosion_step` (differential rock resistance
          `4 > 1 > 3 > 2`, precipitation-weighted incision, spatial `K`
          differential incision, `deposit_regolith=False` parity),
          `_compress_regolith` (burial depth `>= 200 m` converts `4 -> 1` while
          keeping `0..200 m` mobile as `4`), and `run_erosion_epoch` (external
          `precip_raster_path` clamp-only override, `n_steps == 0` /
          `step_intensity == 0.0` compaction without loop entry).
        - Visual end-to-end validation via the dev runner notebook.
    """
    ## 1. Validate arguments:
    ##      - geology_z_resolution > 0, n_steps >= 0, 0.0 <= step_intensity <= 1.0,
    ##        base_dt_per_step > 0.0, regolith_burial_depth_m > 0.0, n_workers >= 1
    ##      - wind_direction is a 2-tuple of finite angles in [0.0, 360.0]
    ##      - climate_mode in _VALID_CLIMATE_MODES
    ##      - precip_factor_range = (p_min, p_max) with 0.0 < p_min <= p_max
    ##      - ocean_mask_gpkg and ocean_mask_layer must be provided together (or both None)
    ##      - Call _configure_numba(n_workers) and validate tile_size via _validate_n_workers_tile_size
    ## 2. Read 3D geology volume in-place (avoid duplicate full-volume copies):
    ##      geology_xy_resolution, geology_bbox = _infer_geology_grid(input_geology_raster_path)
    ##      geology_volume, geology_crs, geology_transform = _read_geology_volume(
    ##          input_geology_raster_path, geology_xy_resolution, geology_z_resolution, geology_bbox
    ##      )
    ##      _validate_geology_grid((height, width), geology_xy_resolution, geology_bbox)
    ## 3. Initialize continuous float32 surface_m:
    ##      - If input_surface_raster_path is not None:
    ##          surface_m = _resample_surface_to_geology(
    ##              input_surface_raster_path, geology_crs, geology_transform, (height, width)
    ##          )
    ##      - Else:
    ##          surface_m = _surface_from_geology_volume(geology_volume, geology_z_resolution)
    ## 4. Build fixed base-level ocean sink_mask (bool, shape (height, width)) — mirroring elevate_geology:
    ##      - If ocean_mask_gpkg is not None:
    ##          * Validate Path(ocean_mask_gpkg).exists() (else FileNotFoundError)
    ##          * Read ocean mask CRS and verify via cross_check_crs(mask_crs, geology_crs) (else raise ValueError)
    ##          * sink_mask = _rasterize_ocean_sink_mask(
    ##                ocean_mask_gpkg, ocean_mask_layer, ocean_mask_name,
    ##                geology_crs, geology_transform, (height, width)
    ##            )  # selects Type == "ocean"; does NOT add 1-cell outer border
    ##      - Else:
    ##          * sink_mask = surface_m <= np.float32(0.0)
    ##      - Note: 1-cell outer border is NOT added to sink_mask (Ocean is the sole fixed sink;
    ##        inland outer map borders act as closed no-outflow boundaries for flow, diffusion,
    ##        and climate moisture).
    ## 5. Resolve per-rock erodibility LUT (merge _DEFAULT_EROSION_EPOCH_K with erosion_k_by_rock)
    ##    and optional static external precip_override:
    ##      - If precip_raster_path is not None:
    ##          * Validate Path(precip_raster_path).exists() (else FileNotFoundError)
    ##          * Resample via extant _resample_surface_to_geology(
    ##                precip_raster_path, geology_crs, geology_transform, (height, width)
    ##            )  # Resampling.average, float32
    ##          * Validate all values finite and >= 0.0 (else raise ValueError)
    ##          * Clamp only (NO land-mean re-normalization):
    ##            precip_override = np.clip(precip_raw, p_min, p_max).astype(np.float32)
    ## 6. Initialize RNG = np.random.default_rng(seed), flow_acc_m2 = None,
    ##    precip_accum = None, steps_executed = 0, did_compress = False.
    ## 7. Effective step scaling: dt_step = step_intensity * base_dt_per_step.
    ##    Guard loop entry: ONLY enter the erosion loop when n_steps > 0 and step_intensity > 0.0
    ##    (if n_steps == 0 or step_intensity == 0.0, skip loop completely so no climate/fluvial
    ##    steps run and no divide-by-zero occurs on epoch-mean precip):
    ##    If n_steps > 0 and step_intensity > 0.0:
    ##      epoch_wind_deg = _sample_wind_azimuth(wind_direction, rng)
    ##      if output_precip_raster_path is not None:
    ##          precip_accum = np.zeros((height, width), dtype=np.float32)
    ##      For step_i in range(n_steps):
    ##        a. Wind azimuth for this step:
    ##             step_wind_deg = _sample_wind_azimuth(wind_direction, rng) if wind_vary_per_step else epoch_wind_deg
    ##        b. Compute 2D precipitation multiplier precip_factor (float32, shape (height, width)):
    ##             precip_factor = precip_override if precip_override is not None else _set_erosion_climate(
    ##                 surface_m, sink_mask, geology_transform,
    ##                 wind_azimuth_deg=step_wind_deg, climate_mode=climate_mode,
    ##                 precip_factor_range=precip_factor_range,
    ##                 orographic_precip_scale=orographic_precip_scale,
    ##                 perlin_amplitude=climate_perlin_amplitude,
    ##                 perlin_frequency=climate_perlin_frequency,
    ##                 seed=seed + 1009 * (step_i + 1),
    ##             )
    ##             if precip_accum is not None: precip_accum += precip_factor
    ##        c. Execute one climate-weighted fluvial + diffusion + talus erosion step (mutating in-place):
    ##             geology_volume, surface_m, flow_acc_m2 = _make_erosion_step(
    ##                 geology_volume, surface_m, sink_mask, precip_factor,
    ##                 geology_xy_resolution, geology_z_resolution,
    ##                 dt_step=dt_step, erosion_k_by_rock=merged_k,
    ##                 erosion_m=erosion_m, erosion_n=erosion_n,
    ##                 hillslope_diffusivity_m2=hillslope_diffusivity_m2,
    ##                 deposition_slope_deg=deposition_slope_deg,
    ##                 sediment_deposition_frac=sediment_deposition_frac,
    ##                 endorheic_min_area_km2=endorheic_min_area_km2,
    ##                 endorheic_min_depth_m=endorheic_min_depth_m,
    ##                 critical_slope_deg=critical_slope_deg,
    ##                 talus_relaxation_passes=talus_relaxation_passes,
    ##                 deposit_regolith=deposit_regolith,
    ##                 n_workers=n_workers, tile_size=tile_size,
    ##             )
    ##        d. steps_executed += 1
    ##        e. If compress_each_step:
    ##             n_lithified = _compress_regolith(
    ##                 geology_volume, surface_m, geology_z_resolution,
    ##                 burial_depth_m=regolith_burial_depth_m,
    ##                 n_workers=n_workers, tile_size=tile_size,
    ##             )
    ##             did_compress = True
    ##        f. Log per-step timing, wind_deg, mean/max precip, max incision, max_z, and n_lithified
    ##           via extant _log_sim("erode:step", ..., verbose=verbose).
    ##    Always ensure regolith burial compaction runs at least once (covers compress_each_step=False
    ##    as well as n_steps == 0 or step_intensity == 0.0):
    ##    If not did_compress:
    ##      n_lithified = _compress_regolith(
    ##          geology_volume, surface_m, geology_z_resolution,
    ##          burial_depth_m=regolith_burial_depth_m,
    ##          n_workers=n_workers, tile_size=tile_size,
    ##      )
    ## 8. Write outputs to disk (preserving exact grid identity, CRS, transform):
    ##      - _write_geology_volume(output_geology_raster_path, geology_volume, geology_crs, geology_transform)
    ##      - If output_surface_raster_path is not None:
    ##          _write_float32_raster(output_surface_raster_path, surface_m, geology_crs, geology_transform)
    ##      - If output_flow_acc_raster_path is not None and flow_acc_m2 is not None:
    ##          _write_float32_raster(output_flow_acc_raster_path, flow_acc_m2, geology_crs, geology_transform)
    ##      - If output_precip_raster_path is not None and precip_accum is not None and steps_executed > 0:
    ##          _write_float32_raster(output_precip_raster_path, precip_accum / float(steps_executed), geology_crs, geology_transform)
    ## 9. Log final summary (elapsed time, rock-type counts, max_z) via _log_sim("erode:done", ..., verbose=verbose)
    ##    and drop temporary 2D working buffers.
    t_start = time.perf_counter()
    if geology_z_resolution <= 0:
        raise ValueError("geology_z_resolution must be > 0")
    if n_steps < 0:
        raise ValueError("n_steps must be >= 0")
    if step_intensity < 0.0 or step_intensity > 1.0:
        raise ValueError("step_intensity must be in [0.0, 1.0]")
    if base_dt_per_step <= 0.0:
        raise ValueError("base_dt_per_step must be > 0.0")
    if regolith_burial_depth_m <= 0.0:
        raise ValueError("regolith_burial_depth_m must be > 0.0")
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    if len(wind_direction) != 2:
        raise ValueError("wind_direction must be a 2-tuple of finite angles")
    wind_min = float(wind_direction[0])
    wind_max = float(wind_direction[1])
    if (
        not math.isfinite(wind_min)
        or not math.isfinite(wind_max)
        or wind_min < 0.0
        or wind_min > 360.0
        or wind_max < 0.0
        or wind_max > 360.0
    ):
        raise ValueError("wind_direction angles must be finite and in [0.0, 360.0]")
    if climate_mode not in _VALID_CLIMATE_MODES:
        raise ValueError("climate_mode is invalid")
    p_min = float(precip_factor_range[0])
    p_max = float(precip_factor_range[1])
    if not (0.0 < p_min <= p_max):
        raise ValueError("precip_factor_range is invalid")
    if (
        not math.isfinite(k_heterogeneity_amplitude)
        or k_heterogeneity_amplitude < 0.0
        or k_heterogeneity_amplitude > 0.8
    ):
        raise ValueError("k_heterogeneity_amplitude must be in [0.0, 0.8]")
    if k_heterogeneity_amplitude > 0.0 and (
        not math.isfinite(k_heterogeneity_frequency)
        or k_heterogeneity_frequency <= 0.0
    ):
        raise ValueError("k_heterogeneity_frequency must be > 0.0")
    if (ocean_mask_gpkg is None) != (ocean_mask_layer is None):
        raise ValueError("ocean mask args must be paired")
    _configure_numba(n_workers)
    _validate_n_workers_tile_size(n_workers, tile_size)

    geology_xy_resolution, geology_bbox = _infer_geology_grid(
        input_geology_raster_path
    )
    geology_volume, geology_crs, geology_transform = _read_geology_volume(
        input_geology_raster_path,
        geology_xy_resolution,
        geology_z_resolution,
        geology_bbox,
    )
    geology_volume = np.ascontiguousarray(geology_volume, dtype=np.uint8)
    height = int(geology_volume.shape[1])
    width = int(geology_volume.shape[2])
    _validate_geology_grid((height, width), geology_xy_resolution, geology_bbox)
    if not _north_up_square_pixels(geology_transform):
        raise ValueError("geology raster must use north-up square pixels")
    geology_affine = cast(rasterio.Affine, geology_transform)

    if input_surface_raster_path is not None:
        surface_path = Path(input_surface_raster_path)
        if not surface_path.exists():
            raise FileNotFoundError(f"Raster does not exist: {surface_path}")
        surface_m = _resample_surface_to_geology(
            input_surface_raster_path,
            geology_crs,
            geology_transform,
            (height, width),
        )
    else:
        surface_m = _surface_from_geology_volume(
            geology_volume,
            geology_z_resolution,
        )
    surface_m = np.ascontiguousarray(surface_m, dtype=np.float32)

    if ocean_mask_gpkg is not None:
        mask_path = Path(ocean_mask_gpkg)
        if not mask_path.exists():
            raise FileNotFoundError(
                f"Ocean mask does not exist: {mask_path}"
            )
        mask_gdf = gpd.read_file(mask_path, layer=ocean_mask_layer)
        if mask_gdf.crs is None or not bool(
            cross_check_crs(  # type: ignore[no-untyped-call]
                mask_gdf.crs,
                geology_crs,
            )
        ):
            raise ValueError("CRS values are missing or do not match")
        sink_mask = _rasterize_ocean_sink_mask(
            ocean_mask_gpkg,
            ocean_mask_layer,
            ocean_mask_name,
            geology_crs,
            geology_transform,
            (height, width),
        )
    else:
        sink_mask = surface_m <= np.float32(0.0)
    sink_mask = np.ascontiguousarray(sink_mask, dtype=np.bool_)

    merged_k = dict(_DEFAULT_EROSION_EPOCH_K)
    if erosion_k_by_rock is not None:
        for rock_code, coeff in erosion_k_by_rock.items():
            if int(rock_code) not in _VALID_ROCK_TYPES:
                raise ValueError("erosion_k_by_rock keys must be in 0..4")
            if float(coeff) < 0.0:
                raise ValueError("erosion_k_by_rock values must be >= 0")
            merged_k[int(rock_code)] = float(coeff)

    precip_override: NDArray[np.float32] | None = None
    if precip_raster_path is not None:
        precip_path = Path(precip_raster_path)
        if not precip_path.exists():
            raise FileNotFoundError(f"Raster does not exist: {precip_path}")
        precip_raw = _resample_surface_to_geology(
            precip_raster_path,
            geology_crs,
            geology_transform,
            (height, width),
        )
        if not bool(np.all(np.isfinite(precip_raw))) or bool(
            np.any(precip_raw < 0.0)
        ):
            raise ValueError("precip raster values must be finite and >= 0.0")
        precip_override = np.clip(precip_raw, p_min, p_max).astype(np.float32)

    k_spatial_mult = _build_spatial_k_multiplier(
        (height, width),
        geology_affine,
        amplitude=k_heterogeneity_amplitude,
        frequency=k_heterogeneity_frequency,
        seed=seed + 7919,
    )

    rng = np.random.default_rng(seed)
    flow_acc_m2: NDArray[np.float32] | None = None
    precip_accum: NDArray[np.float32] | None = None
    steps_executed = 0
    did_compress = False
    n_lithified = 0
    dt_step = step_intensity * base_dt_per_step

    if n_steps > 0 and step_intensity > 0.0:
        epoch_wind_deg = _sample_wind_azimuth(wind_direction, rng)
        if output_precip_raster_path is not None:
            precip_accum = np.zeros((height, width), dtype=np.float32)
        for step_i in range(n_steps):
            t_step = time.perf_counter()
            surface_before = surface_m.copy()
            if wind_vary_per_step:
                step_wind_deg = _sample_wind_azimuth(wind_direction, rng)
            else:
                step_wind_deg = epoch_wind_deg
            if precip_override is not None:
                precip_factor = precip_override
            else:
                precip_factor = _set_erosion_climate(
                    surface_m,
                    sink_mask,
                    geology_affine,
                    wind_azimuth_deg=step_wind_deg,
                    climate_mode=climate_mode,
                    precip_factor_range=precip_factor_range,
                    orographic_precip_scale=orographic_precip_scale,
                    perlin_amplitude=climate_perlin_amplitude,
                    perlin_frequency=climate_perlin_frequency,
                    seed=seed + 1009 * (step_i + 1),
                )
            if precip_accum is not None:
                precip_accum += precip_factor
            geology_volume, surface_m, flow_acc_m2 = _make_erosion_step(
                geology_volume,
                surface_m,
                sink_mask,
                precip_factor,
                geology_xy_resolution,
                geology_z_resolution,
                dt_step=dt_step,
                erosion_k_by_rock=merged_k,
                erosion_m=erosion_m,
                erosion_n=erosion_n,
                hillslope_diffusivity_m2=hillslope_diffusivity_m2,
                deposition_slope_deg=deposition_slope_deg,
                sediment_deposition_frac=sediment_deposition_frac,
                endorheic_min_area_km2=endorheic_min_area_km2,
                endorheic_min_depth_m=endorheic_min_depth_m,
                critical_slope_deg=critical_slope_deg,
                talus_relaxation_passes=talus_relaxation_passes,
                deposit_regolith=deposit_regolith,
                k_spatial_mult=k_spatial_mult,
                n_workers=n_workers,
                tile_size=tile_size,
            )
            steps_executed += 1
            if compress_each_step:
                n_lithified = _compress_regolith(
                    geology_volume,
                    surface_m,
                    geology_z_resolution,
                    burial_depth_m=regolith_burial_depth_m,
                    n_workers=n_workers,
                    tile_size=tile_size,
                )
                did_compress = True
            max_incision = float(np.max(surface_before - surface_m))
            _log_sim(
                "erode:step",
                (
                    f"{step_i + 1:02d}/{n_steps:02d} "
                    f"t={time.perf_counter() - t_step:.2f}s "
                    f"wind={step_wind_deg:.1f} "
                    f"precip_mean={float(np.mean(precip_factor)):.3f} "
                    f"precip_max={float(np.max(precip_factor)):.3f} "
                    f"incise_max={max_incision:.1f}m "
                    f"max_z={float(np.max(surface_m)):.0f}m "
                    f"lithified={n_lithified}"
                ),
                verbose=verbose,
            )

    if not did_compress:
        n_lithified = _compress_regolith(
            geology_volume,
            surface_m,
            geology_z_resolution,
            burial_depth_m=regolith_burial_depth_m,
            n_workers=n_workers,
            tile_size=tile_size,
        )

    _write_geology_volume(
        output_geology_raster_path,
        geology_volume,
        geology_crs,
        geology_transform,
    )
    if output_surface_raster_path is not None:
        _write_float32_raster(
            output_surface_raster_path,
            surface_m,
            geology_crs,
            geology_transform,
        )
    if output_flow_acc_raster_path is not None and flow_acc_m2 is not None:
        _write_float32_raster(
            output_flow_acc_raster_path,
            flow_acc_m2,
            geology_crs,
            geology_transform,
        )
    if (
        output_precip_raster_path is not None
        and precip_accum is not None
        and steps_executed > 0
    ):
        _write_float32_raster(
            output_precip_raster_path,
            (precip_accum / np.float32(steps_executed)).astype(np.float32),
            geology_crs,
            geology_transform,
        )

    rock_counts = [
        int(np.count_nonzero(geology_volume == rock_code))
        for rock_code in range(5)
    ]
    _log_sim(
        "erode:done",
        (
            f"t={time.perf_counter() - t_start:.2f}s "
            f"steps={steps_executed} lithified={n_lithified} "
            f"max_z={float(np.max(surface_m)):.0f}m "
            f"rocks={rock_counts}"
        ),
        verbose=verbose,
    )


#####################################################################################
### GLACIATION (CONTINENTAL ICE SHEETS)
#####################################################################################

_VALID_FLOW_NOISE_MODES = frozenset({"perlin", "ridged", "worley_f1"})
_DEFAULT_GLACIAL_SCOUR_ERODIBILITY: dict[int, float] = {
    _ROCK_AIR: 0.0,
    _ROCK_SEDIMENTARY: 1.0,
    _ROCK_METAMORPHIC: 0.20,
    _ROCK_VOLCANIC: 0.30,
    _ROCK_REGOLITH: 2.2,
}

# Glaciation helpers ---------------------------------------------------------------


def _load_glacial_epoch(
    glacial_province_gpkg: str | Path,
    glacial_province_layer: str,
    glaciation_epoch: int,
    epoch_column: str = "glaciation_epoch",
) -> GeoDataFrame:
    """
    Load and validate ice-sheet extent polygons for a single glaciation epoch.

    Expects the minimal manual GeoPackage schema (`epoch_column` and
    `geometry`; GeoPackage `fid` is auto-managed and not required as a
    DataFrame column). Returns all valid `Polygon` / `MultiPolygon` features
    matching `glaciation_epoch` (may be empty if no ice sheet covers that
    epoch).

    ARGS:
        glacial_province_gpkg (str | Path): Path to the input GeoPackage
            containing glacial extent polygons.
        glacial_province_layer (str): Layer name inside
            `glacial_province_gpkg` (e.g., `"20261226_glacial_province"`).
        glaciation_epoch (int): Target glaciation epoch integer to filter on.
        epoch_column (str): Column name holding the integer glaciation epoch.
            Defaults to `"glaciation_epoch"`.

    RETURNS:
        GeoDataFrame: Filtered `GeoDataFrame` (reset 0-based index) containing
            only valid non-empty `Polygon` / `MultiPolygon` rows for
            `glaciation_epoch`.

    RAISES:
        FileNotFoundError: If `glacial_province_gpkg` does not exist.
        ValueError: If the layer lacks a CRS; if `epoch_column` or `"geometry"`
            is missing; or if any filtered row has a null, empty, or
            non-polygonal geometry.
    """
    ## 1. Validate Path(glacial_province_gpkg).exists() (else FileNotFoundError).
    ## 2. Read gdf = gpd.read_file(glacial_province_gpkg, layer=glacial_province_layer).
    ## 3. Validate gdf.crs is not None (else raise ValueError).
    ## 4. Validate epoch_column and "geometry" are in gdf.columns (else raise ValueError).
    ## 5. Filter epoch_gdf = gdf.loc[gdf[epoch_column] == glaciation_epoch].reset_index(drop=True).
    ## 6. Validate each row's geometry is not None, not empty, and geom_type in {"Polygon", "MultiPolygon"}.
    ## 7. Return epoch_gdf.
    gpkg_path = Path(glacial_province_gpkg)
    if not gpkg_path.exists():
        raise FileNotFoundError(
            f"Glacial province GeoPackage does not exist: {gpkg_path}"
        )
    epoch_gdf = gpd.read_file(gpkg_path, layer=glacial_province_layer)
    if epoch_gdf.crs is None:
        raise ValueError("glacial province layer CRS is missing")
    if epoch_column not in epoch_gdf.columns or "geometry" not in epoch_gdf.columns:
        raise ValueError("glacial province layer is missing required columns")
    epoch_gdf = epoch_gdf.loc[
        epoch_gdf[epoch_column] == glaciation_epoch
    ].reset_index(drop=True)
    for geom in epoch_gdf.geometry:
        if (
            geom is None
            or geom.is_empty
            or geom.geom_type not in {"Polygon", "MultiPolygon"}
        ):
            raise ValueError(
                "glacial province geometry must be a Polygon or MultiPolygon"
            )
    return epoch_gdf


def _build_ice_flow_field(
    surf_crop: NDArray[np.float32],
    inside_mask: NDArray[np.bool_],
    dist_in_m: NDArray[np.float32],
    grid_x: NDArray[np.float32],
    grid_y: NDArray[np.float32],
    advance_deg: float,
    cell_size_m: float,
    margin_spread_weight: float,
    topo_steer_weight: float,
    seed: int,
    n_domes: int = 3,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """
    Build a smooth 2D unit ice-flow vector field `(vx, vy)` inside the cropped ice sheet.

    Blends four directional components in world `(East +x, North +y)` space:
        1. **User general advance direction (`advance_deg`):** Compass bearing
           ice advances *toward* (`0°/360°=N`, `90°=E`, `180°=S`, `270°=W`),
           giving `adv_x = sin(radians(advance_deg))`,
           `adv_y = cos(radians(advance_deg))`.
        2. **Automatic multi-dome radial flow (`n_domes`):** Deterministically
           places `n_domes` interior dome centers across the upstream ice
           divide (`d_norm >= 0.48`), constructs a smooth LogSumExp Gaussian
           ice-surface potential `H(x, y)`, and blends its outward downhill
           gradient `(-dH/dx, -dH/dy)` so lobes fan radially from multiple
           accumulation centers and converge along interlobate seams.
        3. **Radial margin-outward spreading:** Negative central-difference
           gradient of `dist_in_m` (north-up row indexing), weighted near the
           ice margin by `margin_w = _inverted_smoothstep(0.35, 0.0, d_norm)`.
        4. **Topographic steering + gentle Perlin deflection:** Downhill unit
           gradient of lightly smoothed `surf_crop` (4 sweeps of 5-point
           smoothing with `mode="edge"` replicate padding) gated by
           `min(1.0, slope / 0.03)`, followed by a signed `±15°` low-frequency
           Perlin angular rotation.

    ARGS:
        surf_crop (NDArray[np.float32]): Cropped 2D `(h, w)` surface elevation
            in meters.
        inside_mask (NDArray[np.bool_]): Cropped 2D `(h, w)` boolean ice-sheet
            mask.
        dist_in_m (NDArray[np.float32]): Cropped 2D `(h, w)` Euclidean distance
            inward from the ice margin in meters (`0.0` outside).
        grid_x (NDArray[np.float32]): Cropped 2D `(h, w)` world x-coordinates.
        grid_y (NDArray[np.float32]): Cropped 2D `(h, w)` world y-coordinates.
        advance_deg (float): General compass bearing ice flows *toward* in
            `[0.0, 360.0]`.
        cell_size_m (float): Horizontal cell spacing in meters (`> 0.0`).
        margin_spread_weight (float): Weight (`>= 0.0`) of outward margin-normal
            spreading near the snout.
        topo_steer_weight (float): Weight (`>= 0.0`) of downhill valley steering.
        seed (int): Deterministic RNG seed for dome jitter and angular Perlin
            deflection.
        n_domes (int): Number of interior ice-sheet accumulation domes (`>= 1`)
            driving radial multi-lobe flow fanning. Defaults to `3`.

    RETURNS:
        tuple[NDArray[np.float32], NDArray[np.float32]]: Unit-length `(vx, vy)`
            flow components of shape `(h, w)` in world `(East, North)` space.
    """
    ## 1. Validate shapes, cell_size_m > 0.0, advance_deg finite, weights >= 0.0.
    ## 2. Compute adv_x = math.sin(math.radians(advance_deg)), adv_y = math.cos(math.radians(advance_deg)).
    ## 3. Compute d_norm = dist_in_m / max(float(np.max(dist_in_m)), cell_size_m) and
    ##    margin_w = _inverted_smoothstep(0.35, 0.0, d_norm) masked by inside_mask.
    ## 4. Compute central-difference outward normal (-d_dx, -d_dy) of dist_in_m (north-up:
    ##    d_dy = -np.gradient(dist_in_m, cell_size_m, axis=0), d_dx = np.gradient(dist_in_m, cell_size_m, axis=1));
    ##    normalize where hypot > 1e-6 -> (out_x, out_y).
    ## 5. Smooth surf_crop with 4 passes of 5-point averaging using np.pad(z, 1, mode="edge")
    ##    replicate padding at crop borders: (center + N + S + E + W) / 5.0; compute downhill
    ##    gradient (-dz_dx, -dz_dy) with north-up sign rule, slope = hypot(dz_dx, dz_dy),
    ##    gate = np.minimum(1.0, slope / 0.03), and unit steer vector (steer_x, steer_y).
    ## 6. Blend:
    ##      vx_raw = adv_x + margin_spread_weight * margin_w * out_x + topo_steer_weight * gate * steer_x
    ##      vy_raw = adv_y + margin_spread_weight * margin_w * out_y + topo_steer_weight * gate * steer_y
    ## 7. Apply signed +-15 deg Perlin rotation:
    ##      p = perlin_noise_2d(grid_x * 2.5e-6, grid_y * 2.5e-6, seed)
    ##      angle_rad = np.radians((2.0 * p - 1.0) * 15.0)
    ##      vx_rot = vx_raw * np.cos(angle_rad) - vy_raw * np.sin(angle_rad)
    ##      vy_rot = vx_raw * np.sin(angle_rad) + vy_raw * np.cos(angle_rad)
    ## 8. Normalize (vx_rot, vy_rot) to unit length (fallback to (adv_x, adv_y) where norm < 1e-6) and return.
    shape = surf_crop.shape
    if (
        inside_mask.shape != shape
        or dist_in_m.shape != shape
        or grid_x.shape != shape
        or grid_y.shape != shape
    ):
        raise ValueError("ice-flow inputs must share the same 2D shape")
    if cell_size_m <= 0.0:
        raise ValueError("cell_size_m must be > 0.0")
    if not math.isfinite(advance_deg):
        raise ValueError("advance_deg must be finite")
    if margin_spread_weight < 0.0 or topo_steer_weight < 0.0:
        raise ValueError("ice-flow weights must be >= 0.0")
    if n_domes < 1:
        raise ValueError("n_domes must be >= 1")

    adv_x = math.sin(math.radians(advance_deg))
    adv_y = math.cos(math.radians(advance_deg))
    dist_scale = max(float(np.max(dist_in_m)), float(cell_size_m))
    d_norm = (dist_in_m / np.float32(dist_scale)).astype(np.float32)
    margin_w = _inverted_smoothstep(0.35, 0.0, d_norm)
    margin_w = np.where(inside_mask, margin_w, np.float32(0.0)).astype(np.float32)

    # Multi-dome radial flow potential along the upstream interior ice divide.
    dome_x = np.zeros(shape, dtype=np.float32)
    dome_y = np.zeros(shape, dtype=np.float32)
    if bool(np.any(inside_mask)):
        rng_domes = np.random.default_rng(seed + 71)
        gx_f = np.asarray(grid_x, dtype=np.float32)
        gy_f = np.asarray(grid_y, dtype=np.float32)
        deep_mask = inside_mask & (d_norm >= np.float32(0.48))
        cand_mask = deep_mask if bool(np.any(deep_mask)) else inside_mask
        cand_x = gx_f[cand_mask]
        cand_y = gy_f[cand_mask]
        # Cross-advance and along-advance coordinates of interior candidates
        s_cross = (-cand_x * np.float32(adv_y) + cand_y * np.float32(adv_x)).astype(
            np.float32
        )
        s_along = (cand_x * np.float32(adv_x) + cand_y * np.float32(adv_y)).astype(
            np.float32
        )
        cross_min = float(np.min(s_cross))
        cross_max = float(np.max(s_cross))
        cross_span = max(cross_max - cross_min, float(cell_size_m))
        sigma_base = max(
            0.42 * cross_span / float(n_domes),
            3.0 * float(cell_size_m),
        )
        # Smooth-max (LogSumExp) of Gaussian ice domes -> radial flow + interlobate seams
        tau = np.float32(0.18)
        dome_pot = np.full(shape, np.float32(-1.0e9), dtype=np.float32)
        dome_stack: list[NDArray[np.float32]] = []
        for idx in range(n_domes):
            frac = (float(idx) + 0.5) / float(n_domes)
            jitter = float(rng_domes.uniform(-0.12, 0.12)) / float(n_domes)
            target_cross = cross_min + np.clip(frac + jitter, 0.08, 0.92) * cross_span
            # Prefer upstream accumulation half (smaller s_along = further up-flow)
            slot_half = 0.55 * cross_span / float(n_domes)
            in_slot = np.abs(s_cross - np.float32(target_cross)) <= np.float32(
                max(slot_half, float(cell_size_m))
            )
            slot_idx = np.flatnonzero(in_slot)
            if slot_idx.size == 0:
                chosen = int(np.argmin(np.abs(s_cross - np.float32(target_cross))))
            else:
                # Pick upstream quantile (20–45%) inside slot for natural southward push
                q_up = float(rng_domes.uniform(0.20, 0.45))
                target_along = float(np.quantile(s_along[slot_idx], q_up))
                slot_score = np.abs(
                    s_along[slot_idx] - np.float32(target_along)
                ) + np.float32(0.35) * np.abs(
                    s_cross[slot_idx] - np.float32(target_cross)
                )
                chosen = int(slot_idx[int(np.argmin(slot_score))])
            cx_k = np.float32(cand_x[chosen])
            cy_k = np.float32(cand_y[chosen])
            amp_k = np.float32(rng_domes.uniform(0.88, 1.12))
            sig_k = np.float32(sigma_base * float(rng_domes.uniform(0.88, 1.15)))
            dist2 = (gx_f - cx_k) ** 2 + (gy_f - cy_k) ** 2
            h_k = (
                amp_k * np.exp(-dist2 / (np.float32(2.0) * sig_k * sig_k))
            ).astype(np.float32)
            dome_stack.append(h_k)
        max_h = np.maximum.reduce(dome_stack)
        exp_sum = np.zeros(shape, dtype=np.float32)
        for h_k in dome_stack:
            exp_sum += np.exp((h_k - max_h) / tau).astype(np.float32)
        dome_pot = (max_h + tau * np.log(np.maximum(exp_sum, np.float32(1.0e-12)))).astype(
            np.float32
        )
        dh_dx = np.gradient(dome_pot, cell_size_m, axis=1)
        dh_dy = -np.gradient(dome_pot, cell_size_m, axis=0)
        dome_vx = (-dh_dx).astype(np.float32)
        dome_vy = (-dh_dy).astype(np.float32)
        dome_norm = np.hypot(dome_vx, dome_vy).astype(np.float32)
        dome_ok = dome_norm > np.float32(1.0e-8)
        dome_x = np.divide(
            dome_vx,
            dome_norm,
            out=np.zeros_like(dome_vx),
            where=dome_ok,
        ).astype(np.float32)
        dome_y = np.divide(
            dome_vy,
            dome_norm,
            out=np.zeros_like(dome_vy),
            where=dome_ok,
        ).astype(np.float32)

    d_dx = np.gradient(dist_in_m, cell_size_m, axis=1)
    d_dy = -np.gradient(dist_in_m, cell_size_m, axis=0)
    out_x = (-d_dx).astype(np.float32)
    out_y = (-d_dy).astype(np.float32)
    out_norm = np.hypot(out_x, out_y).astype(np.float32)
    out_ok = out_norm > np.float32(1.0e-6)
    out_x = np.divide(
        out_x,
        out_norm,
        out=np.zeros_like(out_x),
        where=out_ok,
    ).astype(np.float32)
    out_y = np.divide(
        out_y,
        out_norm,
        out=np.zeros_like(out_y),
        where=out_ok,
    ).astype(np.float32)

    smoothed = np.asarray(surf_crop, dtype=np.float32).copy()
    for _pass in range(4):
        padded = np.pad(smoothed, 1, mode="edge")
        smoothed = (
            (
                padded[1:-1, 1:-1]
                + padded[:-2, 1:-1]
                + padded[2:, 1:-1]
                + padded[1:-1, :-2]
                + padded[1:-1, 2:]
            )
            / np.float32(5.0)
        ).astype(np.float32)
    dz_dx = np.gradient(smoothed, cell_size_m, axis=1)
    dz_dy = -np.gradient(smoothed, cell_size_m, axis=0)
    slope = np.hypot(dz_dx, dz_dy).astype(np.float32)
    gate = np.minimum(np.float32(1.0), slope / np.float32(0.03)).astype(np.float32)
    steer_x = (-dz_dx).astype(np.float32)
    steer_y = (-dz_dy).astype(np.float32)
    steer_norm = np.hypot(steer_x, steer_y).astype(np.float32)
    steer_ok = steer_norm > np.float32(1.0e-6)
    steer_x = np.divide(
        steer_x,
        steer_norm,
        out=np.zeros_like(steer_x),
        where=steer_ok,
    ).astype(np.float32)
    steer_y = np.divide(
        steer_y,
        steer_norm,
        out=np.zeros_like(steer_y),
        where=steer_ok,
    ).astype(np.float32)

    vx_raw = (
        np.float32(0.65 * adv_x)
        + np.float32(0.85) * dome_x
        + np.float32(margin_spread_weight) * margin_w * out_x
        + np.float32(topo_steer_weight) * gate * steer_x
    ).astype(np.float32)
    vy_raw = (
        np.float32(0.65 * adv_y)
        + np.float32(0.85) * dome_y
        + np.float32(margin_spread_weight) * margin_w * out_y
        + np.float32(topo_steer_weight) * gate * steer_y
    ).astype(np.float32)

    noise_x = (grid_x * np.float32(2.5e-6)).astype(np.float32)
    noise_y = (grid_y * np.float32(2.5e-6)).astype(np.float32)
    perlin = perlin_noise_2d(noise_x, noise_y, seed)
    angle_rad = np.radians((np.float32(2.0) * perlin - np.float32(1.0)) * np.float32(15.0))
    cos_a = np.cos(angle_rad).astype(np.float32)
    sin_a = np.sin(angle_rad).astype(np.float32)
    vx_rot = (vx_raw * cos_a - vy_raw * sin_a).astype(np.float32)
    vy_rot = (vx_raw * sin_a + vy_raw * cos_a).astype(np.float32)

    flow_norm = np.hypot(vx_rot, vy_rot).astype(np.float32)
    flow_ok = flow_norm >= np.float32(1.0e-6)
    vx = np.divide(
        vx_rot,
        flow_norm,
        out=np.full(vx_rot.shape, np.float32(adv_x), dtype=np.float32),
        where=flow_ok,
    ).astype(np.float32)
    vy = np.divide(
        vy_rot,
        flow_norm,
        out=np.full(vy_rot.shape, np.float32(adv_y), dtype=np.float32),
        where=flow_ok,
    ).astype(np.float32)
    return vx, vy


def _eval_flow_aligned_noise(
    grid_x: NDArray[np.float32],
    grid_y: NDArray[np.float32],
    vx: NDArray[np.float32],
    vy: NDArray[np.float32],
    frequency: float,
    anisotropy: float,
    mode: Literal["perlin", "ridged", "worley_f1"],
    seed: int,
) -> NDArray[np.float32]:
    """
    Evaluate 2D noise stretched along the local ice-flow vector `(vx, vy)`.

    Projects world coordinates into local streamline-aligned coordinates
    `s_along = grid_x * vx + grid_y * vy` and
    `s_across = -grid_x * vy + grid_y * vx`, divides `s_along` by `anisotropy`
    (`>= 1.0`), and dispatches to extant `perlin_noise_2d`,
    `ridged_multifractal`, or `worley_noise_2d(..., distance_mode="f1")`.

    ARGS:
        grid_x (NDArray[np.float32]): Cropped 2D `(h, w)` world x-coordinates.
        grid_y (NDArray[np.float32]): Cropped 2D `(h, w)` world y-coordinates.
        vx (NDArray[np.float32]): Unit flow x-component of shape `(h, w)`.
        vy (NDArray[np.float32]): Unit flow y-component of shape `(h, w)`.
        frequency (float): Cross-flow spatial frequency in cycles/m (`> 0.0`).
        anisotropy (float): Along-flow stretch ratio (`>= 1.0`; higher = longer
            streamlined troughs and drumlins).
        mode (Literal["perlin", "ridged", "worley_f1"]): Extant noise generator
            to evaluate in streamline coordinates.
        seed (int): Deterministic RNG seed.

    RETURNS:
        NDArray[np.float32]: 2D `(h, w)` noise array in `[0.0, 1.0]`.
    """
    ## 1. Validate mode in _VALID_FLOW_NOISE_MODES, frequency > 0.0, anisotropy >= 1.0, and shapes match.
    ## 2. Project:
    ##      s_along = grid_x * vx + grid_y * vy
    ##      s_across = -grid_x * vy + grid_y * vx
    ##      u = (s_along / anisotropy) * frequency
    ##      v = s_across * frequency
    ## 3. Dispatch:
    ##      - "perlin": return perlin_noise_2d(u, v, seed)
    ##      - "ridged": return ridged_multifractal(u, v, seed, frequency=1.0, octaves=3)
    ##      - "worley_f1": return np.clip(worley_noise_2d(u, v, seed, distance_mode="f1"), 0.0, 1.0)
    if mode not in _VALID_FLOW_NOISE_MODES:
        raise ValueError("mode is not one of the supported flow-noise modes")
    if frequency <= 0.0:
        raise ValueError("frequency must be > 0.0")
    if anisotropy < 1.0:
        raise ValueError("anisotropy must be >= 1.0")
    shape = grid_x.shape
    if (
        grid_y.shape != shape
        or vx.shape != shape
        or vy.shape != shape
        or grid_x.ndim != 2
    ):
        raise ValueError("flow-aligned noise inputs must share the same 2D shape")
    grid_x_f = np.asarray(grid_x, dtype=np.float32)
    grid_y_f = np.asarray(grid_y, dtype=np.float32)
    vx_f = np.asarray(vx, dtype=np.float32)
    vy_f = np.asarray(vy, dtype=np.float32)
    # 4-orientation directional blend (0, 45, 90, 135 deg) weighted by local
    # unit flow (vx, vy) using exact analytical partition-of-unity weights
    # sum_k max(0, cos(2 * (theta - theta_k)))^2 == 1.0, allowing full 360-deg
    # radial dome fanning without coordinate phase swirls.
    cx = np.float32(0.5 * (float(grid_x_f[0, 0]) + float(grid_x_f[-1, -1])))
    cy = np.float32(0.5 * (float(grid_y_f[0, 0]) + float(grid_y_f[-1, -1])))
    dx = grid_x_f - cx
    dy = grid_y_f - cy
    wx, wy = apply_domain_warp(
        dx,
        dy,
        seed + 97,
        frequency=3.5e-6,
        warp_strength=95_000.0,
        octaves=2,
    )
    inv_aniso = np.float32(1.0 / float(anisotropy))
    freq_f = np.float32(frequency)

    def _eval_basis(u_arr: NDArray[np.float32], v_arr: NDArray[np.float32], s: int) -> NDArray[np.float32]:
        if mode == "perlin":
            return perlin_noise_2d(u_arr, v_arr, s)
        if mode == "ridged":
            return ridged_multifractal(u_arr, v_arr, s, frequency=1.0, octaves=3)
        return np.asarray(
            np.clip(
                worley_noise_2d(u_arr, v_arr, s, distance_mode="f1"),
                np.float32(0.0),
                np.float32(1.0),
            ),
            dtype=np.float32,
        )

    if anisotropy <= 1.0001:
        u0 = (wx * freq_f).astype(np.float32)
        v0 = (wy * freq_f).astype(np.float32)
        return _eval_basis(u0, v0, seed)

    # Normalize flow defensively so dot products stay in [-1, 1]
    fnorm = np.hypot(vx_f, vy_f).astype(np.float32)
    fok = fnorm > np.float32(1.0e-6)
    ux = np.divide(vx_f, fnorm, out=np.zeros_like(vx_f), where=fok).astype(np.float32)
    uy = np.divide(vy_f, fnorm, out=np.full_like(vy_f, np.float32(-1.0)), where=fok).astype(np.float32)

    basis_angles = (0.0, 0.25 * math.pi, 0.5 * math.pi, 0.75 * math.pi)
    blended = np.zeros(shape, dtype=np.float32)
    weight_sum = np.zeros(shape, dtype=np.float32)
    for k_idx, theta_k in enumerate(basis_angles):
        ck = np.float32(math.cos(theta_k))
        sk = np.float32(math.sin(theta_k))
        dot_k = (ux * ck + uy * sk).astype(np.float32)
        cos_2d = np.float32(2.0) * dot_k * dot_k - np.float32(1.0)
        w_k = np.maximum(np.float32(0.0), cos_2d)
        w_k = (w_k * w_k).astype(np.float32)
        if not bool(np.any(w_k > np.float32(1.0e-6))):
            continue
        s_along = (wx * ck + wy * sk).astype(np.float32)
        s_across = (-wx * sk + wy * ck).astype(np.float32)
        u_k = (s_along * inv_aniso * freq_f).astype(np.float32)
        v_k = (s_across * freq_f).astype(np.float32)
        b_k = _eval_basis(u_k, v_k, seed + k_idx * 101)
        blended += w_k * b_k
        weight_sum += w_k

    out_arr = np.divide(
        blended,
        weight_sum,
        out=np.zeros_like(blended),
        where=weight_sum > np.float32(1.0e-6),
    )
    return np.asarray(
        np.clip(out_arr, np.float32(0.0), np.float32(1.0)),
        dtype=np.float32,
    )


def _warp_glacial_margin_distances(
    inside_mask: NDArray[np.bool_],
    dist_in_m: NDArray[np.float32],
    dist_out_m: NDArray[np.float32],
    grid_x: NDArray[np.float32],
    grid_y: NDArray[np.float32],
    cell_size_m: float,
    margin_warp_amplitude_m: float,
    seed: int,
) -> tuple[
    NDArray[np.bool_],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
]:
    """
    Domain-warp an ice-sheet polygon signed distance field into organic glacial lobes.

    Forms `sdf = dist_in_m - dist_out_m`, perturbs it with two-scale Perlin
    lobe noise (`~180 km` macro lobes + `~50 km` finger tongues), and
    recomputes exact Euclidean inward/outward distances to the warped snout
    (preserving finite distances when the ice enters from an outer map edge).

    ARGS:
        inside_mask (NDArray[np.bool_]): Unwarped cropped ice-sheet mask.
        dist_in_m (NDArray[np.float32]): Unwarped inward distance (m).
        dist_out_m (NDArray[np.float32]): Unwarped outward distance (m).
        grid_x (NDArray[np.float32]): Cropped 2D world x-coordinates (m).
        grid_y (NDArray[np.float32]): Cropped 2D world y-coordinates (m).
        cell_size_m (float): Horizontal cell spacing in meters (`> 0.0`).
        margin_warp_amplitude_m (float): Peak lobe displacement in meters
            (`>= 0.0`; `0.0` returns unwarped inputs).
        seed (int): Deterministic RNG seed for lobe Perlin fields.

    RETURNS:
        tuple[NDArray[np.bool_], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
            `(warped_inside_mask, warped_dist_in_m, warped_dist_out_m, warped_d_norm)`.
    """
    if margin_warp_amplitude_m < 0.0:
        raise ValueError("margin_warp_amplitude_m must be >= 0.0")
    if (
        margin_warp_amplitude_m == 0.0
        or not bool(np.any(inside_mask))
        or not bool(np.any(~inside_mask))
    ):
        d_norm = (
            dist_in_m
            / np.float32(max(float(np.max(dist_in_m)), cell_size_m))
        ).astype(np.float32)
        return inside_mask, dist_in_m, dist_out_m, d_norm

    gx = np.asarray(grid_x, dtype=np.float32)
    gy = np.asarray(grid_y, dtype=np.float32)
    p_macro = perlin_noise_2d(
        (gx * np.float32(4.2e-6)).astype(np.float32),
        (gy * np.float32(4.2e-6)).astype(np.float32),
        seed + 51,
    )
    p_tongue = perlin_noise_2d(
        (gx * np.float32(1.6e-5)).astype(np.float32),
        (gy * np.float32(1.6e-5)).astype(np.float32),
        seed + 52,
    )
    warp_m = (
        np.float32(margin_warp_amplitude_m)
        * (
            np.float32(0.78) * (np.float32(2.0) * p_macro - np.float32(1.0))
            + np.float32(0.22) * (np.float32(2.0) * p_tongue - np.float32(1.0))
        )
    ).astype(np.float32)
    sdf_warped = (dist_in_m - dist_out_m + warp_m).astype(np.float32)
    warped_inside = np.ascontiguousarray(sdf_warped > np.float32(0.0), dtype=np.bool_)
    if not bool(np.any(warped_inside)):
        warped_inside = inside_mask

    if bool(np.any(~warped_inside)):
        warped_in = (
            np.sqrt(_squared_edt_2d(~warped_inside)).astype(np.float32)
            * np.float32(cell_size_m)
        )
    else:
        warped_in = (
            _distance_to_false_px(warped_inside) * np.float32(cell_size_m)
        ).astype(np.float32)
    warped_out = (
        np.sqrt(_squared_edt_2d(warped_inside)).astype(np.float32)
        * np.float32(cell_size_m)
    )
    warped_d_norm = (
        warped_in / np.float32(max(float(np.max(warped_in)), cell_size_m))
    ).astype(np.float32)
    return warped_inside, warped_in, warped_out, warped_d_norm


def _sync_glacial_geology_crop(
    vol_crop: NDArray[np.uint8],
    surf_before_m: NDArray[np.float32],
    surf_after_m: NDArray[np.float32],
    geology_z_resolution: int,
    deposit_rock: int = _ROCK_REGOLITH,
    min_change_m: float = 1.0,
    regolith_paint_threshold_m: float = 15.0,
) -> None:
    """
    Sync cropped 3D geology voxels to updated glacial continuous surface elevation.

    Only modifies columns whose elevation changed by more than `min_change_m`
    (preserving untouched terrain bit-identical):
        - Scoured / kettle-excavated columns (`top_k_after < top_k_before`):
          clears removed slices to `_ROCK_AIR` (`0`), exposing underlying
          sedimentary or crystalline metamorphic shield bedrock (`2`).
        - Deposited columns (`top_k_after > top_k_before`, drumlins / moraines /
          outwash): fills newly raised slices with `deposit_rock`
          (`_ROCK_REGOLITH = 4`).
        - Sub-voxel till mantle: whenever net deposition
          `surf_after_m - surf_before_m >= regolith_paint_threshold_m` (even if
          `< geology_z_resolution` so `top_k` stays the same), paints the top
          solid slice `top_k_after` with `deposit_rock` (`4`) so retreating
          ground-moraine and outwash plains appear in surface geology.

    ARGS:
        vol_crop (NDArray[np.uint8]): Mutable cropped 3D `(n_z, h, w)` geology
            array updated in-place.
        surf_before_m (NDArray[np.float32]): Cropped 2D `(h, w)` surface
            elevation in meters prior to the glacial pass.
        surf_after_m (NDArray[np.float32]): Cropped 2D `(h, w)` surface
            elevation in meters after the glacial pass.
        geology_z_resolution (int): Vertical voxel thickness in meters (`> 0`).
        deposit_rock (int): Rock code written into newly deposited slices.
            Defaults to `_ROCK_REGOLITH` (`4`).
        min_change_m (float): Minimum `|surf_after_m - surf_before_m|` in
            meters required to trigger a voxel column update. Defaults to `1.0`.
        regolith_paint_threshold_m (float): Minimum positive deposition in
            meters (`> 0.0`) required to paint the top solid slice with
            `deposit_rock` even when thickness is smaller than one voxel slice.
            Defaults to `15.0`.
    """
    if vol_crop.ndim != 3:
        raise ValueError("vol_crop must be a 3D array")
    if (
        surf_before_m.shape != vol_crop.shape[1:]
        or surf_after_m.shape != vol_crop.shape[1:]
    ):
        raise ValueError("surface crops must match the geology crop shape")
    if geology_z_resolution <= 0:
        raise ValueError("geology_z_resolution must be > 0")
    if deposit_rock not in _VALID_ROCK_TYPES:
        raise ValueError("deposit_rock must be a valid rock code")
    if regolith_paint_threshold_m <= 0.0:
        raise ValueError("regolith_paint_threshold_m must be > 0.0")
    n_z = int(vol_crop.shape[0])
    top_k_before = np.empty(surf_before_m.shape, dtype=np.int16)
    _extract_top_k_kernel(
        np.ascontiguousarray(vol_crop, dtype=np.uint8),
        top_k_before,
        _ROCK_AIR,
    )
    height, width = surf_before_m.shape
    z_res = float(geology_z_resolution)
    for row in range(height):
        for col in range(width):
            delta_z = float(surf_after_m[row, col]) - float(
                surf_before_m[row, col]
            )
            if abs(delta_z) <= min_change_m:
                continue
            top_k_after = (
                math.floor(
                    (float(surf_after_m[row, col]) - _GEOLOGY_FLOOR_ELEV_M)
                    / z_res
                )
                - 1
            )
            top_k_after = min(max(top_k_after, -1), n_z - 1)
            prev_k = int(top_k_before[row, col])
            if top_k_after < prev_k:
                vol_crop[top_k_after + 1 : prev_k + 1, row, col] = _ROCK_AIR
            elif top_k_after > prev_k:
                vol_crop[prev_k + 1 : top_k_after + 1, row, col] = deposit_rock
            if delta_z >= regolith_paint_threshold_m and top_k_after >= 0:
                vol_crop[top_k_after, row, col] = deposit_rock


@njit(parallel=True)
def _glacial_weighted_diffusion_kernel(
    z_in: NDArray[np.float32],
    z_out: NDArray[np.float32],
    pin_mask: NDArray[np.bool_],
    erod_weight: NDArray[np.float32],
    coeff: float,
    row0: int,
    row1: int,
    col0: int,
    col1: int,
) -> None:
    height, width = z_in.shape
    for row in prange(row0, row1):
        for col in range(col0, col1):
            if pin_mask[row, col]:
                z_out[row, col] = z_in[row, col]
                continue
            w = float(erod_weight[row, col])
            if w <= 0.0:
                z_out[row, col] = z_in[row, col]
                continue
            w = min(w, 1.0)
            z_here = float(z_in[row, col])
            north = float(z_in[row - 1, col]) if row > 0 else z_here
            south = float(z_in[row + 1, col]) if row + 1 < height else z_here
            west = float(z_in[row, col - 1]) if col > 0 else z_here
            east = float(z_in[row, col + 1]) if col + 1 < width else z_here
            lap = (north + south + west + east) - 4.0 * z_here
            z_out[row, col] = np.float32(z_here + (coeff * w) * lap)


def _apply_glacial_scour_crop(
    vol_crop: NDArray[np.uint8],
    surf_crop: NDArray[np.float32],
    sink_crop: NDArray[np.bool_],
    inside_mask: NDArray[np.bool_],
    d_norm: NDArray[np.float32],
    grid_x: NDArray[np.float32],
    grid_y: NDArray[np.float32],
    vx: NDArray[np.float32],
    vy: NDArray[np.float32],
    intensity: float,
    scour_depth_m: float,
    trough_depth_m: float,
    scour_anisotropy: float,
    smoothing_passes: int,
    scour_erodibility_by_rock: Mapping[int, float],
    geology_xy_resolution: int,
    geology_z_resolution: int,
    seed: int,
    scour_base_level_m: float = 35.0,
    planation_frac: float = 0.45,
    n_workers: int = 1,
    tile_size: int | None = None,
) -> float:
    """
    Execute interior ice-sheet stripping, flow-aligned trough gouging, and peak rounding.

    Operates in-place on `vol_crop` and `surf_crop` inside the ice-sheet core
    (`d_norm > 0.20`, land cells `inside_mask & ~sink_crop`):
        1. Reads current surface rock (`_extract_top_k_kernel` +
           `_extract_surface_rock_kernel`) and weights stripping by
           `scour_erodibility_by_rock` (higher = more scour: regolith `2.2×` >
           sedimentary `1.0×` >> volcanic `0.30×` > metamorphic `0.20×`),
           naturally unroofing bare metamorphic shield bedrock (`2`).
        2. Adds anisotropic flow-aligned ridged gouges
           (`_eval_flow_aligned_noise(..., mode="ridged")`) to carve elongated
           lake troughs and coastal fjords.
        3. Runs `smoothing_passes` of extant `_diffusion_sweep_kernel`
           (`coeff = 0.18`, pinning `~inside_mask | sink_crop` fixed) to round
           sharp pre-glacial summits into glaciated whaleback domes.
        4. Syncs stripped voxels immediately via `_sync_glacial_geology_crop`
           so subsequent drumlin/moraine regolith deposits sit directly on top
           of the newly exposed substrate.

    ARGS:
        vol_crop (NDArray[np.uint8]): Mutable cropped 3D `(n_z, h, w)` geology
            volume updated in-place.
        surf_crop (NDArray[np.float32]): Mutable cropped 2D `(h, w)` continuous
            surface elevation in meters updated in-place.
        sink_crop (NDArray[np.bool_]): Cropped 2D `(h, w)` ocean sink mask
            (pinned unchanged).
        inside_mask (NDArray[np.bool_]): Cropped 2D `(h, w)` ice-sheet mask.
        d_norm (NDArray[np.float32]): Normalized interior distance in `[0, 1]`.
        grid_x (NDArray[np.float32]): Cropped 2D `(h, w)` world x-coordinates.
        grid_y (NDArray[np.float32]): Cropped 2D `(h, w)` world y-coordinates.
        vx (NDArray[np.float32]): Unit ice-flow x-component of shape `(h, w)`.
        vy (NDArray[np.float32]): Unit ice-flow y-component of shape `(h, w)`.
        intensity (float): Positive ice-sheet magnitude multiplier.
        scour_depth_m (float): Baseline broad interior stripping depth in
            meters (`>= 0.0`).
        trough_depth_m (float): Baseline flow-aligned trough/fjord gouge depth
            in meters (`>= 0.0`).
        scour_anisotropy (float): Along-flow elongation factor (`>= 1.0`).
        smoothing_passes (int): Peak-rounding diffusion sweeps inside the ice
            sheet (`>= 0`).
        scour_erodibility_by_rock (Mapping[int, float]): Complete rock-code
            (`0`–`4`) glacial scour erodibility multipliers (higher = more
            easily stripped).
        geology_xy_resolution (int): Horizontal cell size in meters (`> 0`).
        geology_z_resolution (int): Vertical voxel thickness in meters (`> 0`).
        seed (int): Deterministic RNG seed.
        n_workers (int): Numba worker threads (`>= 1`). Defaults to `1`.
        tile_size (int | None): Optional tile size (`None` = single pass).
            Defaults to `None`.

    RETURNS:
        float: Total net rock volume scoured (`m^3`, `>= 0.0`) for mass-aware
            scaling of terminal moraines and outwash plains.
    """
    ## 1. Record surf_before = surf_crop.copy(); build 5-element float32 erod_lut from scour_erodibility_by_rock.
    ## 2. Extract top_k & surface_rock via extant _extract_top_k_kernel + _extract_surface_rock_kernel.
    ## 3. Compute active_land = inside_mask & ~sink_crop and
    ##    scour_w = _smoothstep(0.20, 0.55, d_norm) * active_land.
    ## 4. Evaluate flow-aligned ridged troughs:
    ##      trough_n = _eval_flow_aligned_noise(grid_x, grid_y, vx, vy, frequency=1.8e-5,
    ##                                          anisotropy=scour_anisotropy, mode="ridged", seed=seed + 11)
    ## 5. Compute rock-weighted scour delta:
    ##      erod = erod_lut[surface_rock]
    ##      dz_scour = (scour_depth_m + trough_depth_m * trough_n) * intensity * scour_w * erod
    ##      dz_scour = np.minimum(dz_scour, 3.0 * (scour_depth_m + trough_depth_m) * intensity)
    ##      surf_crop -= dz_scour
    ## 6. If smoothing_passes > 0:
    ##      pin_mask = ~active_land (plus 1-cell crop border set True)
    ##      for _pass in range(smoothing_passes):
    ##          for row0, row1, col0, col1 in _iter_xy_tiles(h, w, tile_size):
    ##              _diffusion_sweep_kernel(z_a, z_b, pin_mask, 0.18, row0, row1, col0, col1)
    ##          swap z_a, z_b -> write back to surf_crop.
    ## 7. Ensure ocean sinks unchanged: surf_crop[sink_crop] = surf_before[sink_crop].
    ## 8. Sync stripped voxels immediately:
    ##      _sync_glacial_geology_crop(vol_crop, surf_before, surf_crop, geology_z_resolution)
    ## 9. Return float(np.sum(np.maximum(0.0, surf_before - surf_crop))) * (float(geology_xy_resolution) ** 2).
    _configure_numba(n_workers)
    _validate_n_workers_tile_size(n_workers, tile_size)
    surf_before = surf_crop.copy()
    erod_lut = np.zeros(5, dtype=np.float32)
    for rock_code in range(5):
        if rock_code not in scour_erodibility_by_rock:
            raise ValueError("scour_erodibility_by_rock must include rock codes 0..4")
        coeff = float(scour_erodibility_by_rock[rock_code])
        if coeff < 0.0:
            raise ValueError("scour_erodibility_by_rock values must be >= 0")
        erod_lut[rock_code] = np.float32(coeff)

    height, width = surf_crop.shape
    top_k = np.empty((height, width), dtype=np.int16)
    surface_rock = np.empty((height, width), dtype=np.uint8)
    vol_contig = np.ascontiguousarray(vol_crop, dtype=np.uint8)
    _extract_top_k_kernel(vol_contig, top_k, _ROCK_AIR)
    _extract_surface_rock_kernel(vol_contig, top_k, surface_rock, _ROCK_AIR)

    active_land = inside_mask & ~sink_crop
    scour_w = _smoothstep(0.05, 0.35, np.asarray(d_norm, dtype=np.float32))
    scour_w = (scour_w * active_land.astype(np.float32)).astype(np.float32)
    trough_n = _eval_flow_aligned_noise(
        grid_x,
        grid_y,
        vx,
        vy,
        frequency=1.8e-5,
        anisotropy=scour_anisotropy,
        mode="ridged",
        seed=seed + 11,
    )
    erod = erod_lut[surface_rock]
    relief_above = np.maximum(
        np.float32(0.0),
        surf_crop - np.float32(scour_base_level_m),
    )
    dz_scour = (
        (
            np.float32(0.35 * scour_depth_m)
            + relief_above * np.float32(planation_frac)
            + (
                np.float32(trough_depth_m)
                + relief_above * np.float32(0.32)
            )
            * trough_n
        )
        * np.float32(intensity)
        * scour_w
        * erod
    ).astype(np.float32)
    bedrock_swell = (
        np.float32(scour_base_level_m)
        + np.float32(20.0) * (np.float32(1.0) - trough_n) * scour_w
    ).astype(np.float32)
    surf_floor = np.minimum(surf_before, bedrock_swell)
    surf_crop[active_land] = np.maximum(
        surf_crop[active_land] - dz_scour[active_land],
        surf_floor[active_land],
    )

    if smoothing_passes > 0:
        pin_mask = np.ascontiguousarray(~active_land, dtype=np.bool_)
        pin_mask[0, :] = True
        pin_mask[-1, :] = True
        pin_mask[:, 0] = True
        pin_mask[:, -1] = True
        erod_smooth = np.ascontiguousarray(erod, dtype=np.float32)
        z_a = np.ascontiguousarray(surf_crop, dtype=np.float32)
        z_b = np.empty_like(z_a)
        for _pass in range(smoothing_passes):
            for row0, row1, col0, col1 in _iter_xy_tiles(height, width, tile_size):
                _glacial_weighted_diffusion_kernel(
                    z_a,
                    z_b,
                    pin_mask,
                    erod_smooth,
                    0.20,
                    row0,
                    row1,
                    col0,
                    col1,
                )
            z_a, z_b = z_b, z_a
        surf_crop[:, :] = z_a

    surf_crop[active_land] = np.maximum(
        surf_crop[active_land],
        surf_floor[active_land],
    )
    surf_crop[sink_crop] = surf_before[sink_crop]
    _sync_glacial_geology_crop(
        vol_crop,
        surf_before,
        surf_crop,
        geology_z_resolution,
    )
    lowered = np.maximum(np.float32(0.0), surf_before - surf_crop)
    return float(np.sum(lowered)) * (float(geology_xy_resolution) ** 2)


def _apply_drumlin_kettle_crop(
    surf_crop: NDArray[np.float32],
    sink_crop: NDArray[np.bool_],
    inside_mask: NDArray[np.bool_],
    d_norm: NDArray[np.float32],
    grid_x: NDArray[np.float32],
    grid_y: NDArray[np.float32],
    vx: NDArray[np.float32],
    vy: NDArray[np.float32],
    intensity: float,
    drumlin_height_m: float,
    kettle_depth_m: float,
    drumlin_anisotropy: float,
    seed: int,
) -> NDArray[np.float32]:
    """
    Synthesize flow-aligned drumlin hummocks and kettle-lake pockets in the mid-belt.

    Operates across the subglacial flow belt (`0.10 < d_norm < 0.60`, land cells
    only), adding elongated low till hills (`_eval_flow_aligned_noise(...,
    mode="perlin")`) and excavating shallow Worley-centered kettle depressions
    (`_eval_flow_aligned_noise(..., mode="worley_f1")`).

    ARGS:
        surf_crop (NDArray[np.float32]): Mutable cropped 2D `(h, w)` surface
            elevation in meters updated in-place.
        sink_crop (NDArray[np.bool_]): Cropped 2D `(h, w)` ocean sink mask.
        inside_mask (NDArray[np.bool_]): Cropped 2D `(h, w)` ice-sheet mask.
        d_norm (NDArray[np.float32]): Normalized interior distance in `[0, 1]`.
        grid_x (NDArray[np.float32]): Cropped 2D `(h, w)` world x-coordinates.
        grid_y (NDArray[np.float32]): Cropped 2D `(h, w)` world y-coordinates.
        vx (NDArray[np.float32]): Unit ice-flow x-component of shape `(h, w)`.
        vy (NDArray[np.float32]): Unit ice-flow y-component of shape `(h, w)`.
        intensity (float): Positive ice-sheet magnitude multiplier.
        drumlin_height_m (float): Baseline elongated drumlin hill amplitude in
            meters (`>= 0.0`).
        kettle_depth_m (float): Baseline kettle-lake depression depth in meters
            (`>= 0.0`).
        drumlin_anisotropy (float): Along-flow drumlin stretch ratio (`>= 1.0`).
        seed (int): Deterministic RNG seed.

    RETURNS:
        NDArray[np.float32]: Signed 2D `(h, w)` elevation delta applied to
            `surf_crop` (positive on drumlins, negative in kettles).
    """
    ## 1. Compute belt_w = _smoothstep(0.10, 0.25, d_norm) * _inverted_smoothstep(0.60, 0.35, d_norm) * (inside_mask & ~sink_crop).
    ## 2. Evaluate elongated drumlin bumps:
    ##      drum_n = _eval_flow_aligned_noise(grid_x, grid_y, vx, vy, frequency=3.5e-5,
    ##                                        anisotropy=drumlin_anisotropy, mode="perlin", seed=seed + 21)
    ##      drumlin_h = drumlin_height_m * intensity * belt_w * (drum_n ** 1.5)
    ## 3. Evaluate Worley kettle-lake pockets:
    ##      kettle_f1 = _eval_flow_aligned_noise(grid_x, grid_y, vx, vy, frequency=2.5e-5,
    ##                                           anisotropy=max(1.5, drumlin_anisotropy * 0.5),
    ##                                           mode="worley_f1", seed=seed + 22)
    ##      kettle_cut = kettle_depth_m * intensity * belt_w * _inverted_smoothstep(0.35, 0.0, kettle_f1)
    ## 4. delta_mid = (drumlin_h - kettle_cut).astype(np.float32)
    ## 5. surf_crop += delta_mid; return delta_mid.
    d_norm_f = np.asarray(d_norm, dtype=np.float32)
    gx_f = np.asarray(grid_x, dtype=np.float32)
    gy_f = np.asarray(grid_y, dtype=np.float32)
    active_land = inside_mask & ~sink_crop
    land = active_land.astype(np.float32)

    # Patchy, inland drumlin swarms (flow-aligned) vs broader rolling hummocky till
    till_belt = (
        _smoothstep(0.02, 0.14, d_norm_f)
        * _inverted_smoothstep(0.62, 0.35, d_norm_f)
        * land
    ).astype(np.float32)
    drumlin_zone = (
        _smoothstep(0.14, 0.30, d_norm_f)
        * _inverted_smoothstep(0.64, 0.38, d_norm_f)
        * land
    ).astype(np.float32)
    swarm_p = perlin_noise_2d(
        (gx_f * np.float32(3.2e-6)).astype(np.float32),
        (gy_f * np.float32(3.2e-6)).astype(np.float32),
        seed + 24,
    )
    swarm_w = (
        drumlin_zone * _smoothstep(0.32, 0.68, swarm_p)
    ).astype(np.float32)
    # Weight of isotropic hummocky dead-ice drift (dominant near margin & between swarms)
    hummock_frac = np.clip(
        np.float32(1.0) - np.float32(0.80) * swarm_w,
        np.float32(0.20),
        np.float32(1.0),
    ).astype(np.float32)

    swell_n = _eval_flow_aligned_noise(
        grid_x,
        grid_y,
        vx,
        vy,
        frequency=8.5e-6,
        anisotropy=drumlin_anisotropy,
        mode="perlin",
        seed=seed + 21,
    )
    drum_n = _eval_flow_aligned_noise(
        grid_x,
        grid_y,
        vx,
        vy,
        frequency=2.0e-5,
        anisotropy=drumlin_anisotropy,
        mode="perlin",
        seed=seed + 23,
    )
    flow_hill_n = (
        np.float32(0.62) * swell_n + np.float32(0.38) * drum_n
    ).astype(np.float32)

    hummock_lo = perlin_noise_2d(
        (gx_f * np.float32(9.0e-6)).astype(np.float32),
        (gy_f * np.float32(9.0e-6)).astype(np.float32),
        seed + 25,
    )
    hummock_hi = perlin_noise_2d(
        (gx_f * np.float32(2.2e-5)).astype(np.float32),
        (gy_f * np.float32(2.2e-5)).astype(np.float32),
        seed + 26,
    )
    hummock_n = (
        np.float32(0.62) * hummock_lo + np.float32(0.38) * hummock_hi
    ).astype(np.float32)

    hill_n = (
        (np.float32(1.0) - hummock_frac) * flow_hill_n
        + hummock_frac * hummock_n
    ).astype(np.float32)
    drumlin_h = (
        np.float32(drumlin_height_m)
        * np.float32(intensity)
        * till_belt
        * (
            np.float32(0.05)
            + np.float32(0.95) * np.power(hill_n, np.float32(1.55))
        )
    ).astype(np.float32)
    swale_cut = (
        np.float32(0.26 * drumlin_height_m)
        * np.float32(intensity)
        * till_belt
        * np.power(np.float32(1.0) - hill_n, np.float32(1.5))
    ).astype(np.float32)
    kettle_flow = _eval_flow_aligned_noise(
        grid_x,
        grid_y,
        vx,
        vy,
        frequency=1.8e-5,
        anisotropy=max(3.5, drumlin_anisotropy * 0.85),
        mode="worley_f1",
        seed=seed + 22,
    )
    kettle_iso = np.asarray(
        np.clip(
            worley_noise_2d(
                (gx_f * np.float32(1.8e-5)).astype(np.float32),
                (gy_f * np.float32(1.8e-5)).astype(np.float32),
                seed + 27,
                distance_mode="f1",
            ),
            np.float32(0.0),
            np.float32(1.0),
        ),
        dtype=np.float32,
    )
    kettle_f1 = (
        (np.float32(1.0) - hummock_frac) * kettle_flow
        + hummock_frac * kettle_iso
    ).astype(np.float32)
    kettle_cut = (
        np.float32(kettle_depth_m)
        * np.float32(intensity)
        * till_belt
        * _inverted_smoothstep(0.32, 0.0, kettle_f1)
    ).astype(np.float32)
    surf_before = surf_crop.copy()
    surf_next = (
        surf_before + drumlin_h - swale_cut - kettle_cut
    ).astype(np.float32)
    kettle_floor = np.minimum(surf_before, np.float32(28.0))
    surf_next[active_land] = np.maximum(
        surf_next[active_land],
        kettle_floor[active_land],
    )
    delta_mid: NDArray[np.float32] = np.asarray(
        surf_next - surf_before, dtype=np.float32
    )
    surf_crop[:, :] = surf_next
    return delta_mid


def _apply_moraine_outwash_crop(
    surf_crop: NDArray[np.float32],
    sink_crop: NDArray[np.bool_],
    inside_mask: NDArray[np.bool_],
    dist_in_m: NDArray[np.float32],
    dist_out_m: NDArray[np.float32],
    grid_x: NDArray[np.float32],
    grid_y: NDArray[np.float32],
    intensity: float,
    moraine_height_m: float,
    moraine_belt_width_m: float,
    moraine_n_bands: int,
    outwash_width_m: float,
    outwash_thickness_m: float,
    scoured_volume_m3: float,
    cell_size_m: float,
    seed: int,
) -> NDArray[np.float32]:
    """
    Build arcuate terminal/recessional moraines and exterior outwash plains (sandurs).

    Synthesizes scalloped, meltwater-breached moraine bands along the inside
    margin (`0 < dist_in_m <= moraine_belt_width_m`) and a valley-hugging
    outwash apron just outside the snout (`0 < dist_out_m <= outwash_width_m`),
    capped so total deposited volume never exceeds `1.25 * scoured_volume_m3`
    when upstream scour occurred.

    ARGS:
        surf_crop (NDArray[np.float32]): Mutable cropped 2D `(h, w)` surface
            elevation in meters updated in-place.
        sink_crop (NDArray[np.bool_]): Cropped 2D `(h, w)` ocean sink mask.
        inside_mask (NDArray[np.bool_]): Cropped 2D `(h, w)` ice-sheet mask.
        dist_in_m (NDArray[np.float32]): Distance inward from margin in meters.
        dist_out_m (NDArray[np.float32]): Distance outward from margin in
            meters.
        grid_x (NDArray[np.float32]): Cropped 2D `(h, w)` world x-coordinates.
        grid_y (NDArray[np.float32]): Cropped 2D `(h, w)` world y-coordinates.
        intensity (float): Positive ice-sheet magnitude multiplier.
        moraine_height_m (float): Baseline outer terminal moraine peak height
            in meters (`>= 0.0`).
        moraine_belt_width_m (float): Width of the marginal moraine zone in
            meters (`> 0.0` when `moraine_height_m > 0.0`).
        moraine_n_bands (int): Number of arcuate moraine bands (`>= 1`; outer
            terminal ridge tallest, inner recessional ridges progressively
            lower).
        outwash_width_m (float): Exterior outwash plain reach beyond the ice
            margin in meters (`>= 0.0`).
        outwash_thickness_m (float): Baseline outwash sandur thickness at the
            margin in meters (`>= 0.0`).
        scoured_volume_m3 (float): Net rock volume (`m^3`) scoured upstream in
            `_apply_glacial_scour_crop` used to cap deposited volume.
        cell_size_m (float): Horizontal cell spacing in meters (`> 0.0`).
        seed (int): Deterministic RNG seed for lobe warping and breach gaps.

    RETURNS:
        NDArray[np.float32]: Non-negative 2D `(h, w)` deposited thickness field
            added to `surf_crop` (written to voxels as `_ROCK_REGOLITH = 4`).
    """
    ## 1. Initialize moraine_raw = zeros, outwash_raw = zeros (float32).
    ## 2. Terminal & recessional moraines (if moraine_height_m > 0.0 and moraine_belt_width_m > 0.0):
    ##      - Warp dist_in_m with low-freq Perlin:
    ##          p_warp = perlin_noise_2d(grid_x * 4.0e-6, grid_y * 4.0e-6, seed + 31)
    ##          d_warped = dist_in_m + (2.0 * p_warp - 1.0) * (0.25 * moraine_belt_width_m)
    ##      - Active belt: inside_mask & ~sink_crop & (d_warped > 0.0) & (d_warped <= moraine_belt_width_m)
    ##      - u = clip(d_warped / moraine_belt_width_m, 0.0, 1.0)
    ##      - bands = (0.5 * (1.0 - cos(2.0 * pi * moraine_n_bands * u))) ** 1.5 * (1.0 - 0.55 * u)
    ##      - Meltwater breach gaps: breach_w = 0.35 + 0.65 * perlin_noise_2d(grid_x * 1.2e-5, grid_y * 1.2e-5, seed + 32)
    ##      - moraine_raw[active] = moraine_height_m * intensity * bands[active] * breach_w[active]
    ## 3. Exterior outwash plain / sandur (if outwash_thickness_m > 0.0 and outwash_width_m > 0.0):
    ##      - margin_land = inside_mask & ~sink_crop & (dist_in_m <= 2.0 * cell_size_m)
    ##      - If np.any(margin_land):  # skip outwash when ice margin has no land cells (e.g., all-ocean sheet)
    ##          * Active apron: ~inside_mask & ~sink_crop & (dist_out_m > 0.0) & (dist_out_m <= outwash_width_m)
    ##          * u_out = dist_out_m / outwash_width_m
    ##          * apron_w = exp(-2.5 * u_out) * (1.0 - u_out)
    ##          * margin_elev = float(np.median(surf_crop[margin_land]))
    ##          * valley_w = np.clip(
    ##                _inverted_smoothstep(margin_elev + 400.0, margin_elev - 100.0, surf_crop),
    ##                0.15, 1.0
    ##            )
    ##          * outwash_raw[active] = outwash_thickness_m * intensity * apron_w[active] * valley_w[active]
    ## 4. Mass-conservation cap:
    ##      dep_m = (moraine_raw + outwash_raw).astype(np.float32)
    ##      raw_vol = float(np.sum(dep_m)) * (cell_size_m ** 2)
    ##      if scoured_volume_m3 > 0.0 and raw_vol > 1.25 * scoured_volume_m3:
    ##          dep_m *= np.float32((1.25 * scoured_volume_m3) / raw_vol)
    ## 5. surf_crop += dep_m; return dep_m.
    moraine_raw = np.zeros(surf_crop.shape, dtype=np.float32)
    outwash_raw = np.zeros(surf_crop.shape, dtype=np.float32)
    grid_x_f = np.asarray(grid_x, dtype=np.float32)
    grid_y_f = np.asarray(grid_y, dtype=np.float32)
    if moraine_height_m > 0.0 and moraine_belt_width_m > 0.0:
        p_warp = perlin_noise_2d(
            (grid_x_f * np.float32(4.5e-6)).astype(np.float32),
            (grid_y_f * np.float32(4.5e-6)).astype(np.float32),
            seed + 31,
        )
        d_warped = (
            dist_in_m
            + (np.float32(2.0) * p_warp - np.float32(1.0))
            * np.float32(0.45 * moraine_belt_width_m)
        ).astype(np.float32)
        active = (
            inside_mask
            & ~sink_crop
            & (dist_in_m > np.float32(0.0))
            & (dist_in_m <= np.float32(moraine_belt_width_m))
        )
        u_env = np.clip(
            dist_in_m / np.float32(moraine_belt_width_m),
            np.float32(0.0),
            np.float32(1.0),
        ).astype(np.float32)
        envelope = (
            (
                np.float32(0.38)
                + np.float32(0.62) * _smoothstep(0.0, 0.28, u_env)
            )
            * _inverted_smoothstep(1.0, 0.42, u_env)
        ).astype(np.float32)
        u_wave = np.clip(
            d_warped / np.float32(moraine_belt_width_m),
            np.float32(0.0),
            np.float32(1.0),
        ).astype(np.float32)
        soft_wave = (
            np.float32(0.55)
            + np.float32(0.45)
            * (
                np.float32(0.5)
                * (
                    np.float32(1.0)
                    - np.cos(
                        np.float32(2.0 * math.pi * moraine_n_bands) * u_wave
                    )
                )
            )
        ).astype(np.float32)
        p_lobe = perlin_noise_2d(
            (grid_x_f * np.float32(7.0e-6)).astype(np.float32),
            (grid_y_f * np.float32(7.0e-6)).astype(np.float32),
            seed + 32,
        )
        p_hummock = perlin_noise_2d(
            (grid_x_f * np.float32(2.0e-5)).astype(np.float32),
            (grid_y_f * np.float32(2.0e-5)).astype(np.float32),
            seed + 34,
        )
        # Isotropic knob-and-kettle dead-ice relief + meltwater breach gaps (Urstromtal corridors)
        lobe_hills = (
            np.float32(0.18)
            + np.float32(0.52) * p_lobe
            + np.float32(0.30) * p_hummock
        ).astype(np.float32)
        moraine_raw[active] = (
            np.float32(moraine_height_m)
            * np.float32(intensity)
            * envelope[active]
            * soft_wave[active]
            * lobe_hills[active]
        ).astype(np.float32)

    if outwash_thickness_m > 0.0 and outwash_width_m > 0.0:
        margin_land = (
            inside_mask
            & ~sink_crop
            & (dist_in_m <= np.float32(2.0 * cell_size_m))
        )
        if bool(np.any(margin_land)):
            active_apron = (
                ~inside_mask
                & ~sink_crop
                & (dist_out_m > np.float32(0.0))
                & (dist_out_m <= np.float32(outwash_width_m))
            )
            u_out = (dist_out_m / np.float32(outwash_width_m)).astype(np.float32)
            apron_w = (
                np.exp(np.float32(-2.2) * u_out) * (np.float32(1.0) - u_out)
            ).astype(np.float32)
            outwash_mod = (
                np.float32(0.65)
                + np.float32(0.35)
                * perlin_noise_2d(
                    (grid_x_f * np.float32(8.0e-6)).astype(np.float32),
                    (grid_y_f * np.float32(8.0e-6)).astype(np.float32),
                    seed + 33,
                )
            ).astype(np.float32)
            margin_elev = float(np.median(surf_crop[margin_land]))
            valley_w = np.clip(
                _inverted_smoothstep(
                    margin_elev + 400.0,
                    margin_elev - 100.0,
                    np.asarray(surf_crop, dtype=np.float32),
                ),
                np.float32(0.15),
                np.float32(1.0),
            ).astype(np.float32)
            outwash_raw[active_apron] = (
                np.float32(outwash_thickness_m)
                * np.float32(intensity)
                * apron_w[active_apron]
                * outwash_mod[active_apron]
                * valley_w[active_apron]
            ).astype(np.float32)

    dep_m = (moraine_raw + outwash_raw).astype(np.float32)
    raw_vol = float(np.sum(dep_m)) * (float(cell_size_m) ** 2)
    if scoured_volume_m3 > 0.0 and raw_vol > 1.25 * scoured_volume_m3:
        dep_m *= np.float32((1.25 * scoured_volume_m3) / raw_vol)
    surf_crop += dep_m
    return dep_m


# End Glaciation helpers -----------------------------------------------------------


def glacierize(
    glacial_province_gpkg: str | Path,
    glacial_province_layer: str,
    glaciation_epoch: int,
    input_geology_raster_path: str | Path,
    output_geology_raster_path: str | Path,
    geology_z_resolution: int,
    seed: int,
    epoch_column: str = "glaciation_epoch",
    input_surface_raster_path: str | Path | None = None,
    output_surface_raster_path: str | Path | None = None,
    ocean_mask_gpkg: str | Path | None = None,
    ocean_mask_layer: str | None = None,
    ocean_mask_name: str = "Ocean",
    advance_deg: float = 180.0,
    n_domes: int = 3,
    intensity: float = 1.0,
    margin_warp_amplitude_m: float = 110_000.0,
    margin_spread_weight: float = 0.85,
    topo_steer_weight: float = 0.45,
    scour_depth_m: float = 220.0,
    scour_base_level_m: float = 35.0,
    planation_frac: float = 0.45,
    trough_depth_m: float = 220.0,
    scour_anisotropy: float = 4.5,
    smoothing_passes: int = 25,
    scour_erodibility_by_rock: Mapping[int, float] | None = None,
    drumlin_height_m: float = 120.0,
    kettle_depth_m: float = 15.0,
    drumlin_anisotropy: float = 4.5,
    moraine_height_m: float = 110.0,
    moraine_belt_width_m: float = 180_000.0,
    moraine_n_bands: int = 2,
    outwash_width_m: float = 120_000.0,
    outwash_thickness_m: float = 55.0,
    regolith_paint_threshold_m: float = 15.0,
    n_workers: int = 1,
    tile_size: int | None = None,
    verbose: bool = True,
) -> None:
    """
    Simulate one continental ice-sheet glaciation epoch on the 3D geology volume.

    Loads user-defined ice-sheet extent polygon(s) for `glaciation_epoch` from
    `glacial_province_gpkg` (minimal schema: `fid`, `epoch_column`, `geometry`),
    dissolves overlapping polygons of the same epoch into one coherent ice
    sheet, synthesizes a 2D ice-flow vector field (`_build_ice_flow_field`),
    and applies three concentric glacial zones in geology space:
        1. **Interior scour zone** (`_apply_glacial_scour_crop`): strips loose
           regolith (`4`) and sedimentary cover (`1`) to unroof resistant
           metamorphic shield bedrock (`2`), gouges flow-aligned troughs/fjords,
           and rounds sharp pre-glacial peaks.
        2. **Mid-belt drumlins & kettles** (`_apply_drumlin_kettle_crop`):
           sculpts elongated till hills and shallow kettle-lake depressions.
        3. **Marginal moraines & outwash plain** (`_apply_moraine_outwash_crop`):
           deposits scalloped arcuate terminal/recessional moraines and an
           exterior valley-hugging sandur apron (`_ROCK_REGOLITH = 4`), mass-
           capped by upstream scoured rock volume.

    Operates strictly in geology space; high-resolution DEM updates remain the
    domain of `update_topography()`.

    REQUIREMENTS FOR `update_topography()` COMPATIBILITY:
        1. Continuous `float32` surface tracking: accepts an optional
           `input_surface_raster_path` and writes `output_surface_raster_path`
           (single-band `float32` matching the geology grid). Passing
           `(surface_before, surface_after)` to `update_topography()` preserves
           smooth `30–110 m` moraines, drumlins, and shallow kettle basins
           without `100 m` voxel stair-stepping.
        2. Preserve geology grid identity: writes the output 3D geology raster
           with the exact `(n_z, height, width)`, `uint8` dtype, `CRS`, and
           `Affine` transform of `input_geology_raster_path`.
        3. Base-level ocean pinning: accepts optional `ocean_mask_gpkg` /
           `ocean_mask_layer` / `ocean_mask_name` (`_rasterize_ocean_sink_mask`
           selects `Type == "ocean"`) so marine cells remain pinned untouched.
        4. Downstream `update_topography()` usage note: glacial scour creates
           negative deltas while moraines/outwash create positive deltas, so
           call `update_topography()` with `clamp_micro_relief_to_base=False`
           and `fluvial_erosion_steps=0` (or `1` if light post-glacial meltwater
           dissection is desired).

    PARALLELIZATION & PERFORMANCE:
        - Runs strictly on the padded crop around the dissolved ice-sheet
          polygon using Numba CPU kernels (`_squared_edt_2d`,
          `_extract_top_k_kernel`, `_diffusion_sweep_kernel`) and vectorized
          extant noise functions (`~1–2 s` on a `5 km` dev grid; scales cleanly
          across `n_workers` threads at `500 m` production resolution).

    ARGS:
        glacial_province_gpkg (str | Path): Path to the input GeoPackage
            containing glacial extent polygons.
        glacial_province_layer (str): Layer name inside
            `glacial_province_gpkg` (e.g., `"20261226_glacial_province"`).
        glaciation_epoch (int): Integer glaciation epoch to simulate.
        input_geology_raster_path (str | Path): Path to the input 3D `uint8`
            geology GeoTIFF.
        output_geology_raster_path (str | Path): Destination path for the
            glaciated 3D `uint8` geology GeoTIFF.
        geology_z_resolution (int): Vertical slice thickness of the geology
            raster in meters (`> 0`).
        seed (int): Deterministic RNG seed for flow deflection, troughs,
            drumlins, kettles, and moraine lobe warping.
        epoch_column (str): Column name in `glacial_province_layer` storing the
            integer glaciation epoch. Defaults to `"glaciation_epoch"`.
        input_surface_raster_path (str | Path | None): Optional continuous
            surface elevation GeoTIFF prior to glaciation. Resampled onto the
            geology grid if needed; initialized from voxels when `None`.
            Defaults to `None`.
        output_surface_raster_path (str | Path | None): Optional destination
            path for the glaciated single-band `float32` continuous surface
            GeoTIFF. Defaults to `None`.
        ocean_mask_gpkg (str | Path | None): Optional GeoPackage containing the
            ocean polygon (`Type == "ocean"`). Must be paired with
            `ocean_mask_layer`. Defaults to `None`.
        ocean_mask_layer (str | None): Layer name inside `ocean_mask_gpkg`.
            Defaults to `None`.
        ocean_mask_name (str): Retained for signature parity with
            `elevate_geology` / `run_erosion_epoch`; `_rasterize_ocean_sink_mask`
            filters strictly by `Type == "ocean"`. Defaults to `"Ocean"`.
        advance_deg (float): General compass bearing ice advances *toward* in
            `[0.0, 360.0]` (`0°/360°=N`, `90°=E`, `180°=S`, `270°=W`). Defaults
            to `180.0` (southward advance).
        n_domes (int): Number of automatic interior ice-sheet accumulation
            domes (`>= 1`) producing radially fanning lobes and interlobate
            seams. Defaults to `3`.
        intensity (float): Positive magnitude multiplier (`>= 0.0`; `0.0`
            copies input unchanged) scaling scour depth, drumlin/kettle relief,
            moraine height, and outwash thickness. Defaults to `1.0`.
        margin_warp_amplitude_m (float): Peak two-scale Perlin lobe warp in
            meters (`>= 0.0`; `0.0` disables margin warping) applied to the
            polygon signed distance field before building flow, scour, and
            moraines. Defaults to `110_000.0`.
        margin_spread_weight (float): Weight (`>= 0.0`) blending radial outward
            margin flow near the snout. Defaults to `0.85`.
        topo_steer_weight (float): Weight (`>= 0.0`) blending downhill
            topographic valley steering. Defaults to `0.45`.
        scour_depth_m (float): Baseline broad interior stripping depth in
            meters (`>= 0.0`). Defaults to `220.0`.
        scour_base_level_m (float): Elevation floor in meters protecting
            lowlands from being scoured below sea level while allowing distinct
            low glaciated plains. Defaults to `35.0`.
        planation_frac (float): Relief-proportional planation fraction in
            `[0.0, 1.0]` trimming protruding mountain elevation above
            `scour_base_level_m`. Defaults to `0.45`.
        trough_depth_m (float): Baseline flow-aligned trough/fjord gouge depth
            in meters (`>= 0.0`). Defaults to `220.0`.
        scour_anisotropy (float): Along-flow elongation ratio (`>= 1.0`) for
            scour troughs. Defaults to `4.5`.
        smoothing_passes (int): Peak-rounding diffusion sweeps inside the ice
            sheet (`>= 0`). Defaults to `25`.
        scour_erodibility_by_rock (Mapping[int, float] | None): Optional per-rock
            glacial scour erodibility overrides keyed by rock code (`0`–`4`;
            higher = more easily stripped). Missing keys default to
            `_DEFAULT_GLACIAL_SCOUR_ERODIBILITY`. Defaults to `None`.
        drumlin_height_m (float): Baseline retreating till & elongated drumlin
            hill height in meters (`>= 0.0`). Defaults to `120.0`.
        kettle_depth_m (float): Baseline mid-belt elongated finger-lake/kettle
            depth in meters (`>= 0.0`, floored above `+10 m`). Defaults to
            `15.0`.
        drumlin_anisotropy (float): Along-flow drumlin stretch ratio (`>= 1.0`).
            Defaults to `4.5`.
        moraine_height_m (float): Baseline rolling moraine peak height in
            meters (`>= 0.0`). Defaults to `110.0`.
        moraine_belt_width_m (float): Width of the marginal moraine zone inside
            the rim in meters (`> 0.0`). Defaults to `180_000.0`.
        moraine_n_bands (int): Number of soft arcuate terminal/recessional
            moraine swells (`>= 1`). Defaults to `2`.
        outwash_width_m (float): Exterior outwash plain reach beyond the snout
            in meters (`>= 0.0`). Defaults to `120_000.0`.
        outwash_thickness_m (float): Baseline outwash sandur thickness at the
            snout in meters (`>= 0.0`). Defaults to `55.0`.
        regolith_paint_threshold_m (float): Minimum net glacial deposition
            (`> 0.0`, meters) required to paint the top solid voxel (`top_k`)
            with `_ROCK_REGOLITH` (`4`) even when thinner than one voxel slice.
            Defaults to `15.0`.
        n_workers (int): Numba CPU worker threads (`>= 1`). Defaults to `1`.
        tile_size (int | None): Optional `(y, x)` tile edge length (`None` =
            single full-grid pass). Defaults to `None`.
        verbose (bool): If `True`, log timing, scoured volume, and rock counts
            via `_log_sim(..., flush=True)`. Defaults to `True`.

    RETURNS:
        None: Writes the glaciated 3D `uint8` geology GeoTIFF to
            `output_geology_raster_path` and, when provided, updated single-band
            `float32` continuous surface GeoTIFF to `output_surface_raster_path`.

    RAISES:
        FileNotFoundError: If `glacial_province_gpkg`,
            `input_geology_raster_path`, or any provided optional input raster
            or ocean mask GeoPackage does not exist.
        ValueError: If CRS values are missing or do not match (via
            `cross_check_crs`); if geology grid validation fails; if the
            dissolved ice-sheet geometry does not overlap the geology grid
            (raised by `_crop_province_window`); if scalar parameters fail
            bounds checks (`geology_z_resolution <= 0`, `intensity < 0`,
            `advance_deg` outside `[0, 360]`, `moraine_n_bands < 1`,
            `moraine_belt_width_m <= 0`, etc.); or if ocean mask args are
            unpaired.

    TESTS:
        - Unit tests for `_load_glacial_epoch` (epoch filter, schema/CRS
          validation), `_build_ice_flow_field` (unit length, advance_deg
          direction, outward margin fan), `_eval_flow_aligned_noise`,
          `_apply_glacial_scour_crop` (metamorphic resists scour vs sedimentary/
          regolith, positive scoured volume), `_apply_drumlin_kettle_crop`,
          `_apply_moraine_outwash_crop` (arcuate moraine + mass cap + exterior
          outwash), `_sync_glacial_geology_crop`, and `glacierize` (empty epoch
          or `intensity == 0.0` copies cleanly; ocean sinks stay pinned).
        - Visual end-to-end validation via the dev runner notebook.
    """
    ## 1. Validate scalar parameters (geology_z_resolution > 0, intensity >= 0.0,
    ##    0.0 <= advance_deg <= 360.0, weights >= 0.0, depths/heights/widths >= 0.0,
    ##    scour_anisotropy >= 1.0, drumlin_anisotropy >= 1.0, smoothing_passes >= 0,
    ##    moraine_belt_width_m > 0.0, moraine_n_bands >= 1, ocean_mask args paired),
    ##    validate n_workers/tile_size via _validate_n_workers_tile_size, call _configure_numba(n_workers).
    ## 2. Load & validate ice-sheet polygons for glaciation_epoch via
    ##    glacial_gdf = _load_glacial_epoch(glacial_province_gpkg, glacial_province_layer,
    ##                                      glaciation_epoch, epoch_column=epoch_column).
    ## 3. Read 3D geology volume via extant _infer_geology_grid + _read_geology_volume + _validate_geology_grid;
    ##    verify _north_up_square_pixels(geology_transform).
    ## 4. Cross-check CRS alignment via cross_check_crs(glacial_gdf.crs, geology_crs) (else raise ValueError).
    ## 5. Initialize continuous float32 surface_m via extant _resample_surface_to_geology (if input_surface_raster_path)
    ##    else extant _surface_from_geology_volume(geology_volume, geology_z_resolution).
    ## 6. Build ocean sink_mask (exact same pattern as elevate_geology / run_erosion_epoch):
    ##      - If ocean_mask_gpkg is not None: verify CRS via cross_check_crs and call _rasterize_ocean_sink_mask(...)
    ##      - Else: sink_mask = surface_m <= 0.0
    ## 7. Merge _DEFAULT_GLACIAL_SCOUR_ERODIBILITY with scour_erodibility_by_rock (validate keys 0..4, values >= 0.0).
    ## 8. If glacial_gdf.empty or intensity == 0.0:
    ##      Skip glacial modification entirely (step 9 still writes the unchanged geology_volume
    ##      and, when requested, the initialized surface_m as a clean copy).
    ##    Else:
    ##      a. Dissolve overlapping polygons of the same epoch into one coherent ice sheet:
    ##           sheet_geom = unary_union(list(glacial_gdf.geometry))
    ##      b. Crop window padded by max(outwash_width_m, 2.0 * cell_size_m) via extant _crop_province_window
    ##         (raises ValueError if sheet_geom does not overlap the geology grid):
    ##           r0, r1, c0, c1, grid_x, grid_y, inside_mask, _interior_w = _crop_province_window(
    ##               sheet_geom, geology_affine, (height, width), margin_m=margin_m
    ##           )
    ##           vol_crop = geology_volume[:, r0:r1, c0:c1]
    ##           surf_crop = surface_m[r0:r1, c0:c1]
    ##           sink_crop = sink_mask[r0:r1, c0:c1]
    ##      c. Compute finite inward & outward Euclidean margin distances:
    ##           - If np.any(~inside_mask):
    ##               # Normal case (including an ice sheet touching a northern/outer map edge):
    ##               # unpadded _squared_edt_2d(~inside_mask) is finite everywhere AND does NOT
    ##               # create a fake terminal moraine wall along the map edge where ice enters!
    ##               dist_in_m = np.sqrt(_squared_edt_2d(~inside_mask)).astype(np.float32) * cell_size_m
    ##           - Else (degenerate case: ice covers 100% of the crop):
    ##               # Fall back to padded extant _distance_to_false_px so dist_in_m stays finite.
    ##               dist_in_m = _distance_to_false_px(inside_mask) * cell_size_m
    ##           - If np.any(inside_mask):
    ##               dist_out_m = np.sqrt(_squared_edt_2d(inside_mask)).astype(np.float32) * cell_size_m
    ##           - Else:
    ##               dist_out_m = np.full(inside_mask.shape, np.float32(np.inf), dtype=np.float32)
    ##           - d_norm = dist_in_m / max(float(np.max(dist_in_m)), cell_size_m)
    ##      d. Build 2D unit ice-flow vector field:
    ##           vx, vy = _build_ice_flow_field(
    ##               surf_crop, inside_mask, dist_in_m, grid_x, grid_y,
    ##               advance_deg=advance_deg, cell_size_m=cell_size_m,
    ##               margin_spread_weight=margin_spread_weight,
    ##               topo_steer_weight=topo_steer_weight, seed=seed,
    ##           )
    ##      e. Interior scour, trough gouging, peak rounding & immediate voxel strip:
    ##           scoured_vol_m3 = _apply_glacial_scour_crop(
    ##               vol_crop, surf_crop, sink_crop, inside_mask, d_norm,
    ##               grid_x, grid_y, vx, vy, intensity=intensity,
    ##               scour_depth_m=scour_depth_m, trough_depth_m=trough_depth_m,
    ##               scour_anisotropy=scour_anisotropy, smoothing_passes=smoothing_passes,
    ##               scour_erodibility_by_rock=merged_scour_lut,
    ##               geology_xy_resolution=geology_xy_resolution,
    ##               geology_z_resolution=geology_z_resolution,
    ##               seed=seed, n_workers=n_workers, tile_size=tile_size,
    ##           )
    ##      f. Record surf_post_scour = surf_crop.copy(); run mid-belt drumlins/kettles and
    ##         marginal moraines/outwash:
    ##           _apply_drumlin_kettle_crop(
    ##               surf_crop, sink_crop, inside_mask, d_norm, grid_x, grid_y, vx, vy,
    ##               intensity=intensity, drumlin_height_m=drumlin_height_m,
    ##               kettle_depth_m=kettle_depth_m, drumlin_anisotropy=drumlin_anisotropy, seed=seed,
    ##           )
    ##           _apply_moraine_outwash_crop(
    ##               surf_crop, sink_crop, inside_mask, dist_in_m, dist_out_m, grid_x, grid_y,
    ##               intensity=intensity, moraine_height_m=moraine_height_m,
    ##               moraine_belt_width_m=moraine_belt_width_m, moraine_n_bands=moraine_n_bands,
    ##               outwash_width_m=outwash_width_m, outwash_thickness_m=outwash_thickness_m,
    ##               scoured_volume_m3=scoured_vol_m3, cell_size_m=cell_size_m, seed=seed,
    ##           )
    ##      g. Sync deposited till/moraines/outwash (rock 4) & excavated kettles (rock 0):
    ##           _sync_glacial_geology_crop(
    ##               vol_crop, surf_post_scour, surf_crop, geology_z_resolution,
    ##               deposit_rock=_ROCK_REGOLITH,
    ##           )
    ## 9. Write updated 3D geology via extant _write_geology_volume(...) and optional continuous
    ##    surface_m via extant _write_float32_raster(...).
    ## 10. Log timing, scoured volume, max_z, and rock counts via extant _log_sim("glac:done", ..., verbose=verbose).
    t_start = time.perf_counter()
    if geology_z_resolution <= 0:
        raise ValueError("geology_z_resolution must be > 0")
    if intensity < 0.0:
        raise ValueError("intensity must be >= 0.0")
    if not math.isfinite(advance_deg) or advance_deg < 0.0 or advance_deg > 360.0:
        raise ValueError("advance_deg must be in [0.0, 360.0]")
    if n_domes < 1:
        raise ValueError("n_domes must be >= 1")
    if margin_warp_amplitude_m < 0.0:
        raise ValueError("margin_warp_amplitude_m must be >= 0.0")
    if planation_frac < 0.0 or planation_frac > 1.0:
        raise ValueError("planation_frac must be in [0.0, 1.0]")
    if regolith_paint_threshold_m <= 0.0:
        raise ValueError("regolith_paint_threshold_m must be > 0.0")
    if margin_spread_weight < 0.0 or topo_steer_weight < 0.0:
        raise ValueError("ice-flow weights must be >= 0.0")
    if (
        scour_depth_m < 0.0
        or trough_depth_m < 0.0
        or drumlin_height_m < 0.0
        or kettle_depth_m < 0.0
        or moraine_height_m < 0.0
        or outwash_width_m < 0.0
        or outwash_thickness_m < 0.0
    ):
        raise ValueError("glacial depths, heights, and widths must be >= 0.0")
    if scour_anisotropy < 1.0 or drumlin_anisotropy < 1.0:
        raise ValueError("anisotropy values must be >= 1.0")
    if smoothing_passes < 0:
        raise ValueError("smoothing_passes must be >= 0")
    if moraine_belt_width_m <= 0.0:
        raise ValueError("moraine_belt_width_m must be > 0.0")
    if moraine_n_bands < 1:
        raise ValueError("moraine_n_bands must be >= 1")
    if (ocean_mask_gpkg is None) != (ocean_mask_layer is None):
        raise ValueError("ocean mask args must be paired")
    _validate_n_workers_tile_size(n_workers, tile_size)
    _configure_numba(n_workers)

    glacial_gdf = _load_glacial_epoch(
        glacial_province_gpkg,
        glacial_province_layer,
        glaciation_epoch,
        epoch_column=epoch_column,
    )
    geology_xy_resolution, geology_bbox = _infer_geology_grid(
        input_geology_raster_path
    )
    geology_volume, geology_crs, geology_transform = _read_geology_volume(
        input_geology_raster_path,
        geology_xy_resolution,
        geology_z_resolution,
        geology_bbox,
    )
    geology_volume = np.ascontiguousarray(geology_volume, dtype=np.uint8)
    height = int(geology_volume.shape[1])
    width = int(geology_volume.shape[2])
    _validate_geology_grid((height, width), geology_xy_resolution, geology_bbox)
    if not _north_up_square_pixels(geology_transform):
        raise ValueError("geology raster must use north-up square pixels")
    geology_affine = cast(rasterio.Affine, geology_transform)
    if glacial_gdf.crs is None or not bool(
        cross_check_crs(  # type: ignore[no-untyped-call]
            glacial_gdf.crs,
            geology_crs,
        )
    ):
        raise ValueError("CRS values are missing or do not match")

    if input_surface_raster_path is not None:
        surface_path = Path(input_surface_raster_path)
        if not surface_path.exists():
            raise FileNotFoundError(f"Raster does not exist: {surface_path}")
        surface_m = _resample_surface_to_geology(
            input_surface_raster_path,
            geology_crs,
            geology_transform,
            (height, width),
        )
    else:
        surface_m = _surface_from_geology_volume(
            geology_volume,
            geology_z_resolution,
        )
    surface_m = np.ascontiguousarray(surface_m, dtype=np.float32)

    if ocean_mask_gpkg is not None:
        mask_path = Path(ocean_mask_gpkg)
        if not mask_path.exists():
            raise FileNotFoundError(f"Ocean mask does not exist: {mask_path}")
        mask_gdf = gpd.read_file(mask_path, layer=ocean_mask_layer)
        if mask_gdf.crs is None or not bool(
            cross_check_crs(  # type: ignore[no-untyped-call]
                mask_gdf.crs,
                geology_crs,
            )
        ):
            raise ValueError("CRS values are missing or do not match")
        sink_mask = _rasterize_ocean_sink_mask(
            ocean_mask_gpkg,
            ocean_mask_layer,
            ocean_mask_name,
            geology_crs,
            geology_transform,
            (height, width),
        )
    else:
        sink_mask = surface_m <= np.float32(0.0)
    sink_mask = np.ascontiguousarray(sink_mask, dtype=np.bool_)

    merged_scour_lut = dict(_DEFAULT_GLACIAL_SCOUR_ERODIBILITY)
    if scour_erodibility_by_rock is not None:
        for rock_code, coeff in scour_erodibility_by_rock.items():
            if int(rock_code) not in _VALID_ROCK_TYPES:
                raise ValueError("scour_erodibility_by_rock keys must be in 0..4")
            if float(coeff) < 0.0:
                raise ValueError("scour_erodibility_by_rock values must be >= 0")
            merged_scour_lut[int(rock_code)] = float(coeff)

    scoured_vol_m3 = 0.0
    if not glacial_gdf.empty and intensity > 0.0:
        sheet_geom = unary_union(list(glacial_gdf.geometry))
        cell_size_m = float(geology_xy_resolution)
        margin_m = (
            max(float(outwash_width_m), float(margin_warp_amplitude_m))
            + 2.0 * cell_size_m
        )
        r0, r1, c0, c1, grid_x, grid_y, inside_mask, _interior_w = (
            _crop_province_window(
                sheet_geom,
                geology_affine,
                (height, width),
                margin_m=margin_m,
            )
        )
        vol_crop = geology_volume[:, r0:r1, c0:c1]
        surf_crop = surface_m[r0:r1, c0:c1]
        sink_crop = sink_mask[r0:r1, c0:c1]
        if bool(np.any(~inside_mask)):
            dist_in_m = (
                np.sqrt(_squared_edt_2d(~inside_mask)).astype(np.float32)
                * np.float32(cell_size_m)
            )
        else:
            dist_in_m = (
                _distance_to_false_px(inside_mask) * np.float32(cell_size_m)
            ).astype(np.float32)
        if bool(np.any(inside_mask)):
            dist_out_m = (
                np.sqrt(_squared_edt_2d(inside_mask)).astype(np.float32)
                * np.float32(cell_size_m)
            )
        else:
            dist_out_m = np.full(
                inside_mask.shape,
                np.float32(np.inf),
                dtype=np.float32,
            )
        inside_mask, dist_in_m, dist_out_m, d_norm = (
            _warp_glacial_margin_distances(
                inside_mask,
                dist_in_m,
                dist_out_m,
                grid_x,
                grid_y,
                cell_size_m=cell_size_m,
                margin_warp_amplitude_m=margin_warp_amplitude_m,
                seed=seed,
            )
        )
        vx, vy = _build_ice_flow_field(
            surf_crop,
            inside_mask,
            dist_in_m,
            grid_x,
            grid_y,
            advance_deg=advance_deg,
            cell_size_m=cell_size_m,
            margin_spread_weight=margin_spread_weight,
            topo_steer_weight=topo_steer_weight,
            seed=seed,
            n_domes=n_domes,
        )
        scoured_vol_m3 = _apply_glacial_scour_crop(
            vol_crop,
            surf_crop,
            sink_crop,
            inside_mask,
            d_norm,
            grid_x,
            grid_y,
            vx,
            vy,
            intensity=intensity,
            scour_depth_m=scour_depth_m,
            trough_depth_m=trough_depth_m,
            scour_anisotropy=scour_anisotropy,
            smoothing_passes=smoothing_passes,
            scour_erodibility_by_rock=merged_scour_lut,
            geology_xy_resolution=geology_xy_resolution,
            geology_z_resolution=geology_z_resolution,
            seed=seed,
            scour_base_level_m=scour_base_level_m,
            planation_frac=planation_frac,
            n_workers=n_workers,
            tile_size=tile_size,
        )
        surf_post_scour = surf_crop.copy()
        _apply_drumlin_kettle_crop(
            surf_crop,
            sink_crop,
            inside_mask,
            d_norm,
            grid_x,
            grid_y,
            vx,
            vy,
            intensity=intensity,
            drumlin_height_m=drumlin_height_m,
            kettle_depth_m=kettle_depth_m,
            drumlin_anisotropy=drumlin_anisotropy,
            seed=seed,
        )
        _apply_moraine_outwash_crop(
            surf_crop,
            sink_crop,
            inside_mask,
            dist_in_m,
            dist_out_m,
            grid_x,
            grid_y,
            intensity=intensity,
            moraine_height_m=moraine_height_m,
            moraine_belt_width_m=moraine_belt_width_m,
            moraine_n_bands=moraine_n_bands,
            outwash_width_m=outwash_width_m,
            outwash_thickness_m=outwash_thickness_m,
            scoured_volume_m3=scoured_vol_m3,
            cell_size_m=cell_size_m,
            seed=seed,
        )
        _sync_glacial_geology_crop(
            vol_crop,
            surf_post_scour,
            surf_crop,
            geology_z_resolution,
            deposit_rock=_ROCK_REGOLITH,
            regolith_paint_threshold_m=regolith_paint_threshold_m,
        )

    _write_geology_volume(
        output_geology_raster_path,
        geology_volume,
        geology_crs,
        geology_transform,
    )
    if output_surface_raster_path is not None:
        _write_float32_raster(
            output_surface_raster_path,
            surface_m,
            geology_crs,
            geology_transform,
        )
    rock_counts = [
        int(np.count_nonzero(geology_volume == rock_code))
        for rock_code in range(5)
    ]
    _log_sim(
        "glac:done",
        (
            f"t={time.perf_counter() - t_start:.2f}s "
            f"scoured={scoured_vol_m3:.3e}m3 "
            f"max_z={float(np.max(surface_m)):.0f}m "
            f"rocks={rock_counts}"
        ),
        verbose=verbose,
    )






