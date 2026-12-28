# Physical Geography — Next Extensions Handover (Rivers, Lakes, Open Borders & Crisp Glaciation)

Design assessment and implementation handover for the five post-E2E realism extensions, referencing [phys_geo_sim_functions.py](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/phys_geo_sim_functions.py), [20261223_phys_geo_dev_runner.ipynb](file:///workspaces/wfrp_mapping_code/20261223_phys_geo_dev_runner.ipynb), and [20261227_phys_geo_pt1_e2e.ipynb](file:///workspaces/wfrp_mapping_code/20261227_phys_geo_pt1_e2e.ipynb).

---

## 1. River Basin Widening & Terraces (Replacing Narrow Slits)

### Assessment
**Valid and high-leverage.** Currently `_fastscape_incision_kernel` cuts strictly 1D vertically on a single D8 cell (`5 km` geology / `1 km` topography), while hillslope diffusion (`L_diff ≈ 2–3 km < 1 geology cell`) cannot laterally widen valleys. Adding discharge-coupled lateral bank erosion directly solves narrow slit valleys, naturally produces stepped river terraces across multi-epoch uplift/erosion cycles, and lets trunk channels shift smoothly inside broad basins (softening macro-scale straight D8 lock-in).

### Proposed Implementation
- **New private Numba helper:** `_apply_lateral_valley_widening_kernel` invoked inside `_make_erosion_step` (and optionally `_apply_fluvial_erosion_step`) immediately after `_fastscape_incision_kernel` and before hillslope diffusion / sediment routing.
- **Mechanism:**
  1. Identify active channel cells where `flow_acc_m2 >= widening_min_flow_acc_m2` (e.g., upper `~5–8%` of catchment discharge) and `dz_incise = z_before - z_incised > 0`.
  2. For each 8-neighbor bank cell `n` higher than the channel (`z[n] > z[c]`), compute lateral bank cut:
     `cut = min(max_bank_cut, lateral_rate * dt_step * (Q / Q_ref)^0.5 * erod_rock[n] * (z[n] - z[c]))`
     (optionally attenuated `0.35×` onto a second ring for `15–30 km` major trunk basins at `5 km` resolution).
  3. **Drainage safety clamp:** Clamp `z_new[n] >= z[c] + min_bank_slope * dist` so widening never drops a bank below the thalweg or creates drainage cycles.
  4. **Lithological contrast:** Weight by `erosion_k_by_rock[surface_rock[n]]` so soft `sedimentary`/`regolith` plains widen into broad alluvial basins while `metamorphic`/`volcanic` cores remain crisp narrow gorges and water gaps.
  5. **Terrace emergence:** Subsequent uplift/base-level drops incise a narrower inner channel into the previously widened valley floor, automatically stranding paired valley benches/terraces.
- **Volume/sediment accounting:** Add widened bank material (`z_incised - z_widened`) into `sed_load` in `_sediment_route_kernel` (or compute `z_before - z_widened` directly) so mass is conserved into downstream floodplains and the ocean.

---

## 2. Canonical Rivers Linked to Specific Erosion Epochs (Reik, Stir, Talabec, etc.)

### Assessment
**Valid and cleanly compatible with the existing GeoPackage workflow.** The key is to treat canonical rivers as *graded, self-perpetuating erosion conduits* rather than static stamped ditches (a flat ditch creates sinks or gets abandoned by D8).

### Input Schema Recommendation
- Store canonical rivers in a dedicated LineString layer in `oldworld_hydro_layers.gpkg` (e.g., `canonical_rivers`, separate from the `water_bodies` polygon layer):
  - `river_name` (`str`, e.g., `"Reik"`, `"Stir"`, `"Talabec"`)
  - `erosion_epoch` (`int`, epoch in which the river emerges/activates)
  - `strength` (`float`, optional relative valley width/erodibility multiplier, default `1.0`)
  - `geometry` (`LineString` / `MultiLineString`, digitized upstream → downstream, with tributary endpoints snapped to trunk rivers)

### Proposed Implementation
- **New private helpers:**
  - `_load_canonical_rivers_epoch(gpkg, layer, erosion_epoch)` (mirrors `_load_magmatic_epoch` / `_load_glacial_epoch`, CRS cross-checked).
  - `_seed_canonical_river_valleys(vol, surface_m, sink_mask, rivers_gdf, ...)` (runs once at the start of the matching erosion epoch).
  - `_apply_canonical_river_k_boost(k_mult, rivers_gdf, ...)` (boosts `k_spatial_mult` by `×1.5–2.2` along a `1–2` cell corridor for all active rivers with `river.erosion_epoch <= current_erosion_epoch`).
- **Graded valley seeding algorithm:**
  1. Rasterize each polyline onto the geology grid as an ordered pixel chain (auto-orienting headwater → mouth by comparing endpoint elevations / ocean proximity if needed; process trunk rivers before tributaries so confluences inherit the trunk's graded elevation).
  2. Enforce a strictly monotonically non-increasing longitudinal profile along the chain (`z_target[i] = min(z_current[i], z_target[i-1] - eps)`), carving a modest initial trough (`~15–40 m` at centerline, cosine-feathered across `1–2` cells / `10–15 km` half-width) while respecting `sink_mask`.
  3. Sync stripped voxels immediately (`_sync_geology_to_surface_kernel`).
- **Why it is self-sustaining:** Once seeded with a monotonic gradient + higher corridor `K`, D8 drainage immediately captures adjacent tributaries into the canonical conduit, and Fastscape + Section 1 lateral basin widening naturally enlarge and maintain the river valley across all future epochs.

---

## 3. Black Water — Impact/Crater Lake Event

### Assessment
**Valid and leverages existing endorheic basin logic with minimal new code.** `_compute_gridded_flow_accumulation` already detects closed depressions, retains large/deep ones as internal lakes with exact `basin_spill_m`, routes rivers into them, and lets smaller or rim-breached bowls spill naturally across their lowest rim saddle.

### Input Data
- Reuse `oldworld_hydro_layers.gpkg` (`water_bodies` layer, `Name == "Black Water"` / `Type == "lake"`, plus optional `crater_epoch`, `depth_m`, `rim_height_m` attributes — or pass `lake_name="Black Water"` explicitly at the target pipeline stage).

### Proposed Implementation
- **New public/helper function:** `punch_crater` (or `apply_crater_lake`, operating strictly in geology space like `run_volcanoes` and `glacierize` so `update_topography` handles DEM reconstruction seamlessly):
  1. Crop window around the polygon (`_crop_province_window`) and compute inward/outward EDT distances (`dist_in_m`, `dist_out_m`).
  2. **Bowl excavation (`inside_mask & ~sink_crop`):** Excavate a smooth Perlin-roughened bowl (`-depth_m * smooth_bowl(d_norm)`, e.g., `180–320 m` deep, floored safely above datum or sea level as desired).
  3. **Ejecta rim (`0 < dist_out_m <= rim_width_m`):** Raise a decaying outer rim (`+40–90 m * exp(-2.5 * u_out) * rim_perlin`), with Perlin asymmetry guaranteeing one natural low saddle for eventual drainage outflow.
  4. Sync geology voxels (stripping excavated slices to `_ROCK_AIR`, optionally painting thin regolith/breccia on the floor and rim).
- **Post-punch behavior (zero special-casing):** Run subsequent erosion epochs normally. Surrounding streams drain into Black Water; if its area/depth exceeds `(endorheic_min_area_km2, endorheic_min_depth_m)` it behaves as a closed crater lake filling gradually with regolith until breached, or if below threshold Priority-Flood breaches the lowest rim saddle into an outflow river while preserving the crater depression.

---

## 4. Off-Map Rivers — Open-Flux Inland Borders Without `0 m` Cliffs

### Assessment
**Valid and physically cleaner than either `0 m` border cliffs or fully closed inland walls.** Right now (after Stage 1 of [lowland_evolution.md](file:///workspaces/wfrp_mapping_code/agent_exchange_notes/lowland_evolution.md)), inland map borders are completely closed, which eliminated the `0 m` border cliffs but forces eastern rivers (e.g., east of the World's Edge Mountains) to make long U-turns around the map to reach the Ocean.

### Proposed Implementation (Split Ocean Base-Level Sinks vs. Elevation-Preserving Outflow Borders)
Separate `sink_mask` into two distinct physical roles:
1. **`ocean_sink_mask` (`Type == "ocean"`):** Fixed `z <= 0 m` base level AND moisture recharge source for `_orographic_advection_kernel`.
2. **`open_border_mask` (non-ocean outer 1-cell raster rim, optional flag `allow_border_outflow: bool = True`):**
   - **Flow routing (`_compute_gridded_flow_accumulation`):** Include `open_border_mask` as terminal outflow nodes (`receiver_idx = -1`) in Priority-Flood and D8 ONLY for routing/export (water and sediment reaching an `open_border_mask` cell leave the domain and disappear).
   - **Elevation handling (`_apply_fluvial_erosion_step`, `_make_erosion_step`):**
     - **NEVER** clamp `open_border_mask` to `0.0 m` (keep `z_new[ocean_sink_mask] = min(z_new[ocean_sink_mask], 0.0)` strictly on `ocean_sink_mask`).
     - Update each `open_border_mask` cell gently at the end of a step to avoid "hanging" rivers on a frozen border rim: e.g., match the lowest adjacent interior donor elevation minus a gentle reference slope (`z_border_new = min(z_border, z_min_donor - S_ref * dx)` where `S_ref ~ 0.0005`, floored above `0 m`), OR hold fixed at natural elevation with zero-flux diffusion on non-channel border pixels.
   - **Climate isolation (`_set_erosion_climate` / `_orographic_advection_kernel`):** Pass **only** `ocean_sink_mask` so inland borders never recharge atmospheric moisture.
- **Expected result:** Rivers sloping off the eastern/northern/southern edges exit cleanly and export their sediment off-map, with **zero `0 m` border cliffs** and **zero artificial `100 m` edge ravines**.

---

## 5. Glaciation Blur — Root Causes & Fix Strategy

### Diagnosis: Will Post-Glacial Erosion Alone Fix It?
**No — only partially.** Light post-glacial erosion (e.g., E2E Stage 12: `5` steps at `0.5`) will carve crisp dendritic rivers and *Urstromtäler* across the till plain, **but it will not un-blur the glaciated northern mountains or restore `1 km` sub-grid drift detail**. We need targeted changes inside `glacierize` (and its `update_topography` pass), paired with light post-glacial erosion afterward.

### Why Glaciation Currently Looks Blurry
1. **Heavy isotropic diffusion (`smoothing_passes = 20` at `5 km`):** `20` Laplacian sweeps smooth over a `~15–20 km` radius, turning the glaciated northern range into a Gaussian-blurred smudge rather than crisp glacial mountains (real glaciated ranges — Norway, Scotland, BC — combine rounded shoulders with **sharp U-shaped glacial valleys, cirques, and resistant arêtes**).
2. **Suppressed `1 km` micro-relief on till (`rock_roughness_weights[4] = 0.08`, `gate_delta_m = 450 m`):** Lowered to prevent `ridged_multifractal` from punching blue `0 m` pits into Norsca, which left `5 km` Lanczos-upsampled till/moraine blobs almost completely devoid of `1–5 km` surface texture.
3. **Smooth low-frequency drift:** Smooth `5 km` Perlin drumlins/moraines inherently read soft when upsampled `5×` to `1 km`.

### Proposed Fix (Code + Pipeline)
1. **In `glacierize` (`_apply_glacial_scour_crop` & `_apply_moraine_outwash_crop`):**
   - Reduce `smoothing_passes` (`20 → 6–8`) and restrict diffusion more strongly by elevation/rock so resistant `metamorphic`/`volcanic` ridges retain crisp crests while valleys widen into clean U-shaped troughs.
   - Sharpen mountain glacial trough/pass incision (higher-contrast flow-aligned ridged troughs on high-relief areas) so the glaciated range reads as *ice-carved*, not out-of-focus.
   - Add a crisp secondary high-frequency ridge/kettle octave on outer moraines (`frequency ~ 3.5e-5` at `5 km`).
2. **In `update_topography` (for glaciated regolith `4`):**
   - Instead of crushing `rock_roughness_weights[4]` to `0.08`, clamp negative `micro_relief` on scoured lowlands (`base + delta > 0`) so `micro_relief` can NEVER push land below `max(5 m, 0.4 * (base + delta))` when `clamp_micro_relief_to_base=True`.
   - That lets us safely raise glacial till roughness back to `~0.18–0.22` (or use a softer billow/hummock micro-relief on rock `4`), restoring crisp `1 km` knob-and-kettle micro-topography without bringing back Norsca blue speckle!
3. **Post-glacial erosion (E2E Stage 12):** Follow glaciation with `3–5` steps at `intensity ~ 0.35–0.5` to etch sharp post-glacial rivers and ice-marginal meltwater troughs across the drift.

---

## 6. Suggested Implementation Order
1. **Open-flux off-map borders (Q4)** — smallest, foundational change to `_compute_gridded_flow_accumulation` / `_make_erosion_step` / `_apply_fluvial_erosion_step`.
2. **River basin widening & terraces (Q1)** — core erosion-engine upgrade in `_make_erosion_step`.
3. **Canonical rivers linked to erosion epochs (Q2)** — plugs directly into Q1's widening + spatial `K` corridor.
4. **Black Water crater lake (Q3)** — standalone geology-space event function (`punch_crater`) running naturally through Q1–Q4 erosion.
5. **Crisp glaciation pass (Q5)** — tighten `glacierize` diffusion/troughs + lowland-safe `micro_relief` clamping in `update_topography`, verified with post-glacial erosion.
