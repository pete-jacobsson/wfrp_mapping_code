"""Physical geography simulation functions for the WFRP mapping pipeline."""

### IMPORTS ###
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np
import rasterio  # type: ignore[import-untyped]
from numpy.typing import NDArray
from pyproj import CRS
from rasterio.transform import from_origin  # type: ignore[import-untyped]
from rasterio.warp import Resampling, reproject  # type: ignore[import-untyped]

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
    raster = np.rint(scaled).astype(np.int16)

    output_path = Path(ocean_floor_raster_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    crs = CRS.from_user_input(ocean_floor_raster_crs)
    transform = from_origin(
        minx,
        maxy,
        ocean_floor_raster_resolution,
        ocean_floor_raster_resolution,
    )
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
_ROCK_SEDIMENTARY = 1
_ROCK_METAMORPHIC = 2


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
