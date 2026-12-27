"""Replay the runner-notebook volcanism cells against current outputs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from wfrp_mapping_code.phys_geo_sim_functions import run_volcanoes, update_topography
from wfrp_mapping_code.viz_functions import (
    make_topo_diagnostic,
    visualize_geology,
    visualize_topography,
)

base_dir = Path("/workspaces/wfrp_data/wfrp_mapping_3rd_pass")
manual_input_dir = base_dir / "manual_input"
simulation_output_dir = base_dir / "phys_geo_simulation"
ocean_polygon_path = manual_input_dir / "oldworld_hydro_layers.gpkg"
ocean_polygon_layer = "water_bodies"
ocean_polygon_name = "Ocean"
simulation_seed = 1
geology_z_resolution = 100
spine_output_gpkg_path = simulation_output_dir / "mountain_spines.gpkg"
spine_output_layer = "mountain_spines_02"
geology_epoch_1_raster_path = simulation_output_dir / "geology_epoch_1.tif"
geology_output_surface_raster_path = simulation_output_dir / "surface_epoch_1.tif"
geology_output_flow_acc_raster_path = simulation_output_dir / "flow_acc_epoch_1.tif"
topography_epoch_1_raster_path = simulation_output_dir / "topography_epoch_1.tif"
topo_n_workers = 6
topo_tile_size = 512
topo_resampling_method = "lanczos"
topo_clamp_overshoot = True
topo_micro_relief_amplitude_m = 450.0
topo_micro_relief_gate_delta_m = 580.0
topo_micro_relief_frequency = 2.6e-5
topo_micro_relief_octaves = 6
topo_micro_relief_lacunarity = 2.15
topo_micro_relief_gain = 0.55
topo_micro_relief_sharpness = 2.4
topo_rock_roughness_weights = {0: 0.0, 1: 0.65, 2: 1.0, 3: 0.85, 4: 0.35}
topo_clamp_micro_relief_to_base = True
topo_viz_stretch_gamma = 0.55
topo_viz_hillshade = True
topo_viz_flow_acc_raster_path = geology_output_flow_acc_raster_path
topo_viz_flow_acc_quantile = 0.97

volc_epoch = 1
magmatic_province_gpkg_path = (
    manual_input_dir / "20261223_oldworld_physical_rev0.gpkg"
)
magmatic_province_layer = "magmatic_provinces"
geology_volc_epoch_1_raster_path = (
    simulation_output_dir / "geology_volc_epoch_1.tif"
)
surface_volc_epoch_1_raster_path = (
    simulation_output_dir / "surface_volc_epoch_1.tif"
)
topography_volc_epoch_1_raster_path = (
    simulation_output_dir / "topography_volc_epoch_1.tif"
)
volc_spines_gpkg_path = spine_output_gpkg_path
volc_spines_layer = spine_output_layer
run_volcanoes_params = {
    "magmatic_province_gpkg": magmatic_province_gpkg_path,
    "magmatic_province_layer": magmatic_province_layer,
    "volc_epoch": volc_epoch,
    "input_geology_raster_path": geology_epoch_1_raster_path,
    "output_geology_raster_path": geology_volc_epoch_1_raster_path,
    "input_surface_raster_path": geology_output_surface_raster_path,
    "output_surface_raster_path": surface_volc_epoch_1_raster_path,
    "geology_z_resolution": geology_z_resolution,
    "seed": simulation_seed,
    "spines_gpkg_path": volc_spines_gpkg_path,
    "spines_layer": volc_spines_layer,
    "verbose": True,
}

print("RUN run_volcanoes", flush=True)
run_volcanoes(**run_volcanoes_params)
print("DONE run_volcanoes", flush=True)

print("RUN visualize_geology", flush=True)
visualize_geology(
    geology_volc_epoch_1_raster_path,
    z_resolution=geology_z_resolution,
    mask_paths=[ocean_polygon_path],
    mask_layers=[ocean_polygon_layer],
    mask_names=[ocean_polygon_name],
    title=f"Volcanic Geology — Epoch {volc_epoch}",
)
print("DONE visualize_geology", flush=True)

volc_update_topography_params = {
    "base_topography_raster_path": topography_epoch_1_raster_path,
    "baseline_geology_raster_path": geology_epoch_1_raster_path,
    "updated_geology_raster_path": geology_volc_epoch_1_raster_path,
    "output_topography_raster_path": topography_volc_epoch_1_raster_path,
    "geology_z_resolution": geology_z_resolution,
    "seed": simulation_seed,
    "resampling_method": topo_resampling_method,
    "clamp_overshoot": topo_clamp_overshoot,
    "micro_relief_amplitude_m": topo_micro_relief_amplitude_m,
    "micro_relief_gate_delta_m": topo_micro_relief_gate_delta_m,
    "micro_relief_frequency": topo_micro_relief_frequency,
    "micro_relief_octaves": topo_micro_relief_octaves,
    "micro_relief_lacunarity": topo_micro_relief_lacunarity,
    "micro_relief_gain": topo_micro_relief_gain,
    "micro_relief_sharpness": topo_micro_relief_sharpness,
    "rock_roughness_weights": topo_rock_roughness_weights,
    "baseline_surface_raster_path": geology_output_surface_raster_path,
    "updated_surface_raster_path": surface_volc_epoch_1_raster_path,
    "clamp_micro_relief_to_base": topo_clamp_micro_relief_to_base,
    "fluvial_erosion_steps": 0,
    "n_workers": topo_n_workers,
    "tile_size": topo_tile_size,
}
print("RUN update_topography", flush=True)
update_topography(**volc_update_topography_params)
print("DONE update_topography", flush=True)

print("RUN visualize_topography", flush=True)
visualize_topography(
    topography_volc_epoch_1_raster_path,
    mask_paths=[ocean_polygon_path],
    mask_layers=[ocean_polygon_layer],
    mask_names=[ocean_polygon_name],
    stretch_gamma=topo_viz_stretch_gamma,
    hillshade=topo_viz_hillshade,
    flow_acc_raster_path=topo_viz_flow_acc_raster_path,
    flow_acc_quantile=topo_viz_flow_acc_quantile,
    title=f"Topography (Post-Volcanism) — Epoch {volc_epoch}",
)
print("DONE visualize_topography", flush=True)

topo_diagnostics_volc_epoch_1 = make_topo_diagnostic(
    topography_volc_epoch_1_raster_path,
    geology_volc_epoch_1_raster_path,
)
print(topo_diagnostics_volc_epoch_1, flush=True)
print("ALL_VOLC_CELLS_OK", flush=True)
