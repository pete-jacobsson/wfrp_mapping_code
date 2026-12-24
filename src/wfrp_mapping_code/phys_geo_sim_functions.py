"""Physical geography simulation functions for the WFRP mapping pipeline."""


### IMPORTS ###



def make_ocean_floor():
    """
    This function uses a combination of noise functions to generate a realistic ocean floor topography. It combines Perlin noise and fractal noise to create varying depths and features such as trenches and ridges. The output is a 2D array representing the ocean floor elevations, which can be used in further simulations or visualizations.

    NOISE LAYERS & IMPLEMENTATION ORDER:
        1. Domain Warping (low-frequency Perlin): Offsets the 2D coordinate grid so subsequent tectonic features curve into sinuous arcs rather than grid-aligned bands.
        2. Base Topography (Perlin Hybrid Multifractal): Generates broad ocean basins with smooth abyssal plains and progressively rougher detail at higher relief.
        3. Mid-Ocean Ridges (Ridged Multifractal): Adds sharp, branching ridge systems derived from `(1 - |perlin|)^p` on the warped coordinates.
        4. Oceanic Trenches (Inverted Ridged Multifractal or inverted Worley F2-F1): Subtracts narrow, deep trench bands along tectonic-like boundaries.
        5. Seamounts & Abyssal Hills (Masked Billow / High-frequency Worley): Adds localized volcanic seamounts and hills modulated by a low-frequency cluster mask.
        6. Blending & Scaling: Combines weighted layers, normalizes/scales to `max_amplitude`, and exports the resulting elevation array to a GeoTIFF raster.

    ARGS:
        ocean_floor_raster_path (str): The file path where the generated ocean floor raster will be saved.
        ocean_floor_raster_crs (str): The coordinate reference system for the raster.
        ocean_floor_raster_resolution (int): The resolution of the raster in meters per pixel.
        ocean_floor_raster_bbox (tuple): The bounding box coordinates for the raster.
        seed (int): The random seed for reproducible results.
        max_amplitude (float): The maximum amplitude of the noise functions, controlling the depth variation.

    RETURNS:
        None: The function saves the generated raster to the specified path.

    Tests:
        - None (visual test by the user)

    """
