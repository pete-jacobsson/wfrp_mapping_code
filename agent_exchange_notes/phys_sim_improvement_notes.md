# Physical Simulation — Improvement Notes & Revised Architecture

Synthesized from 15 Epoch 1 calibration iterations on [20261223_phys_geo_dev_runner.ipynb](file:///workspaces/wfrp_mapping_code/20261223_phys_geo_dev_runner.ipynb) and geomorphological review of the resulting elevation profiles.

---

## 1. Executive Diagnosis (Why Parameter Tuning Hit a Ceiling)

1. **1D tube/skeleton bias:** Extruding uplift via `f(distance_to_polyline)` produces narrow positive tubes ("fish-skeleton" crests) rather than broad, folded crustal belts. Narrowing flanks makes ranges look skinny; widening them makes them smooth pillows.
2. **Missing 2D tectonic provinces:** Uplift vanishes beyond `~2 * half_width` from a spine, so regions between converging chains drop back to sea-level plains (~140 m) instead of forming elevated intermontane plateaus (Anatolia, Tibet, Iranian Plateau).
3. **Missing subtractive dissection & 2D crumpling:** Young orogens (Alps, Himalayas, Zagros) get their high-frequency "crumpled" relief and rare dominant passes from **broad, domain-warped 2D folding** combined with **subtractive fluvial/glacial valley carving** — not additive 1D peaks plus isotropic noise.

---

## 2. Revised Architecture Pipeline

```text
  [Manual Canonical GPKG]     [Base Ocean Floor DEM]     [Ocean Polygon Mask]
   (master sutures, epochs)     (initial continental       (fixed base-level
             |                   relief, 1 km)              sink, z <= 0 m)
             v                         |                           |
  +------------------------------+     |                           |
  | 1. draw_mountain_spines      |     |                           |
  |  - Perlin macro-warp sutures |     |                           |
  |  - Numba spatial-hash colon. |     |                           |
  |  - Output: suture/fault net  |     |                           |
  +--------------+---------------+     |                           |
                 |                     v                           |
                 |        +-------------------------+              |
                 |        | 2. make_base_geology    |              |
                 |        |  (3D uint8 voxel stack) |              |
                 |        +------------+------------+              |
                 v                     v                           v
  +-------------------------------------------------------------------------+
  | 3. elevate_geology (Epoch k)                                            |
  |                                                                         |
  |  [A] 2D Tectonic Fields (domain-warped coordinates (x,y)->(x+wx,y+wy)): |
  |      - Per-chain consistent vergence (by master spine_name)             |
  |      - Broad orogenic welt + anisotropic tangent-aligned "crumple" fold |
  |      - Intermontane plateau province field (d1+d2 multi-chain bridge +  |
  |        broad welt, domain-warped, e.g. Anatolia uplands)                |
  |      - Detached, patchy, crumpled foreland nappes (above decollement)   |
  |                                                                         |
  |  [B] Coupled Syn-Tectonic Loop (for step = 1 .. n_steps):               |
  |      +--> 3D backward advection (_advect_geology_step)                  |
  |      |      + continuous float surface elevation tracker (surface_m)    |
  |      |--> Syn-tectonic fluvial erosion (_apply_fluvial_erosion_step):   |
  |      |      1. Mark fixed sinks (Ocean polygon z <= 0 m + raster edges) |
  |      |      2. Thresholded depression handling:                         |
  |      |         - minor pits -> priority-flood breach/fill (passes)      |
  |      |         - large cut-off basins -> internal endorheic sinks       |
  |      |      3. Implicit gridded drainage: D8 receivers + Fastscape      |
  |      |         stack_order + flow_acc (transient 2D raster per step)    |
  |      |      4. Implicit Braun-Willett stream-power E = K(rock)*A^m*S^n  |
  |      |         + physical hillslope diffusion -> strips 3D voxels       |
  |      |      5. Mass-conserving sediment flux Q_s -> deposits regolith(4)|
  |      +--> Secondary cliff clamp (_apply_talus_sloughing, light)         |
  +-------------------+---------------------------------+-------------------+
                      | (updated 3D geology_epoch_k)    | (continuous
                      v                                 |  surface_m)
  +-----------------------------------------------------+-------------------+
  | 4. update_topography                                                    |
  |  - Upsample continuous delta (eliminates 100 m voxel terracing)         |
  |  - Add rock-weighted ridged micro-relief clamped >= base_topography     |
  +-----------------------------------+-------------------------------------+
                                      v
  +-------------------------------------------------------------------------+
  | 5. visualize_topography & visualize_geology                             |
  |  - Piecewise/gamma hypsometric stretch + optional hillshade overlay     |
  +-----------------------------------+-------------------------------------+
                                      v
  [After Final Epoch Only] 6. Permanent Hydrology Extraction (rivers & lakes)
```

---

## 3. Function Inventory: Keep / Modify / Add / Drop

### Keep (Core Building Blocks)
| Function | Module | Role in Revised Pipeline |
| :--- | :--- | :--- |
| `make_ocean_floor` | `phys_geo_sim_functions.py` | Generates initial continental/ocean-floor relief (seeds early drainage & basins). |
| `make_base_geology` + helpers | `phys_geo_sim_functions.py` | Initializes the 3D `uint8` stratigraphic voxel volume. |
| `perlin_noise_2d`, `worley_noise_2d`, `apply_domain_warp`, `perlin_hybrid_multifractal`, `ridged_multifractal` | `phys_geo_sim_functions.py` | Reusable noise & coordinate-warping primitives for macro waviness, crumpled folds, and micro-relief. |
| `_advect_geology_step` / `_advect_tile_kernel` | `phys_geo_sim_functions.py` | Core 3D pull-warp rock advection along dipping thrust ramps. |
| `visualize_geology`, `visualize_mountain_spines` | `viz_functions.py` | Diagnostic plotting of 3D slices and spine network. |

### Modify / Upgrade
| Function | Module | Required Changes |
| :--- | :--- | :--- |
| `draw_mountain_spines`, `_colonize_mountain_spines`, `_kill_consumed_attractors`, `_assign_attractor_pulls`, `_displace_spines_midpoint` | `phys_geo_sim_functions.py` | 1) Replace dense `(A, N, 2)` pairwise matrices with a pure-Numba 2D uniform spatial hash grid (`@njit(parallel=True)`, zero new dependencies — `scipy` is not installed).<br>2) Add smooth long/medium-wavelength (`100–400 km`) 2D Perlin macro-displacement on canonical master spines (`_macro_warp_master_spines`) before colonization. |
| `_assign_spine_vergence` | `phys_geo_sim_functions.py` | Assign deterministic vergence per **master chain** (`spine_name` / root ancestor) when `vergence_column=None`, eliminating per-segment Voronoi seams. |
| `_build_spine_uplift_field` / `_uplift_tile_kernel` | `phys_geo_sim_functions.py` | 1) Apply 2D coordinate domain warping (`apply_domain_warp`) prior to distance evaluation.<br>2) Widen into a broad orogenic welt (`150–300 km`).<br>3) Modulate flanks with tangent-aligned anisotropic ridged/folded noise for "crumpled" thrust-sheet texture instead of smooth exponential ramps. |
| `_build_nappe_displacement_field` / `_nappe_tile_kernel` | `phys_geo_sim_functions.py` | 1) Push nappe offset further into the foreland.<br>2) Multiply amplitude by a low-frequency Perlin/Worley patch mask (creates discrete regional belts like Jura/Siwaliks instead of a continuous collar).<br>3) Add multi-octave anisotropic fold roughness so nappes are broken hill ranges, not smooth ribbons. |
| `elevate_geology` | `phys_geo_sim_functions.py` | 1) Combine welt + province + nappe uplift fields.<br>2) Maintain a **continuous `float32` surface elevation raster (`surface_m`)** across `n_steps` alongside the `uint8` voxel stack (eliminates 100 m terracing & enables realistic slope/flow math).<br>3) Pass `ocean_mask` (sink) into `erosion_step_fn` and let syn-tectonic erosion drive basement unroofing instead of relying on extreme `cover_thinning_factor`. |
| `update_topography` (`_extract_geology_surface`, `_upsample_geology_delta`, `_synthesize_rock_micro_relief`) | `phys_geo_sim_functions.py` | 1) Consume continuous `surface_m` (or gently pre-smooth coarse voxel `delta`) to eliminate concentric 100 m terrace rings.<br>2) Clamp negative micro-relief perturbations so uplifted land cannot drop below `base_topography` (eliminates sub-sea-level foothill moats). |
| `visualize_topography` | `viz_functions.py` | Add optional piecewise/gamma hypsometric stretch, hillshade overlay, and optional diagnostic thresholded `flow_acc` channel overlay. |

### Add (New Components)
| Proposed Function | Module | Purpose |
| :--- | :--- | :--- |
| `_macro_warp_master_spines` | `phys_geo_sim_functions.py` | Applies vectorized 2D Perlin macro-waviness to densified master spines prior to colonization (with optional endpoint sine-taper and exclusion-mask backoff). |
| `_build_tectonic_province_field` | `phys_geo_sim_functions.py` | Resolution-independent `@njit(parallel=True)` tiled kernel computing broad crustal welt + multi-chain elliptical bridge (`d_1 + d_2 <= province_bridge_distance_m`) in domain-warped coordinates with rolling internal plateau relief (Anatolia/Tibet). |
| `_compute_gridded_flow_accumulation` | `phys_geo_sim_functions.py` | Transient 2D D8 gridded drainage helper (Numba): flat-array Barnes Priority-Flood (breaching minor pits, retaining large endorheic basins with `basin_spill_m`), parallel D8 receivers, Fastscape `stack_order`, and `flow_acc_m2`. |
| `_apply_fluvial_erosion_step` (default `erosion_step_fn`) | `phys_geo_sim_functions.py` | Unconditionally stable Braun & Willett (2013) Fastscape implicit stream-power solver + stability-substepped physical hillslope diffusion (`m^2/step`) + mass-conserving sediment flux `Q_s` deposition + parallel per-column 3D voxel sync. |

### Drop / Retire / Demote
| Function / Mechanism | Action | Rationale |
| :--- | :--- | :--- |
| `_fractal_draw_spines`, `_sample_junction_positions`, `_resolve_non_overlapping_spur` (and obsolete single-use ray helpers) | **Drop** | Already commented out / superseded by space colonization (`_colonize_mountain_spines`) + midpoint displacement. |
| Extreme `cover_thinning_factor` (`0.96`) as primary piercing driver | **Demote** | Keep light tectonic thinning optional, but shift primary crystalline core exposure to syn-tectonic fluvial erosion + diffusion. |
| Heavy `_apply_talus_sloughing` (`critical_slope_deg = 6.5°`) as primary mountain sculptor | **Demote** | Retain as a lightweight cliff/scree angle-of-repose clamp (made resolution-aware) after fluvial incision and hillslope diffusion take over valley carving. |

---

## 4. Committed Erosion & Drainage Design (Implicit Gridded Flow Accumulation)

### Core Decision
Syn-tectonic erosion uses **implicit gridded flow accumulation** (transient 2D `flow_dir` and `flow_acc` rasters recomputed on every uplift step inside `_apply_fluvial_erosion_step`). Permanent vector river/lake extraction is explicitly deferred to a post-final-epoch hydrology stage so drainage can dynamically capture, divert, and incise antecedent gorges across Epochs 1–3.

### Per-Step Mechanics
1. **Base-level sinks:** Rasterize the `Ocean` polygon (`water_bodies / Ocean`, fixed at `z <= 0 m`) plus outer raster borders as open-drainage sinks.
2. **Thresholded depression handling (passes vs. endorheic lakes):**
   - **Minor pits / saddle traps** (below configurable spill-depth or area threshold): resolve via priority-flood filling/breaching so headwaters incise across rising ridges and form **rare dominant passes**.
   - **Large cut-off basins** (above threshold, seeded by `ocean_floor.tif` relief + surrounding uplift): preserve as **internal endorheic sinks** (inland seas / Anatolian-style lakes) that trap incoming sediment/regolith and flatten their basin floors.
3. **Implicit gridded routing (`_compute_gridded_flow_accumulation`):** Compute steepest-descent (D8 or D∞) flow directions and topological upstream contributing area `A` (`flow_acc`, in `m^2`) directly on `surface_m` (no vector rivers persisted).
4. **Rock-dependent incision & deposition:**
   - Apply stream-power incision `E = K(rock_code) * A^m * S^n` (soft sedimentary `1` and regolith `4` erode fastest; crystalline metamorphic `2` resists erosion, naturally unroofing resistant alpine cores) plus linear hillslope diffusion.
   - Sync the resulting continuous `surface_m` back into the 3D `uint8` geology volume (stripping air-exposed slices and depositing transported alluvium/regolith `4` in low-slope valleys and endorheic basins).
5. **Dev diagnostics:** Optionally pass the final-step `flow_acc` raster to `visualize_topography` as a thresholded channel overlay without committing to a vector river schema.

---

## 5. Confirmed Code-Level Blockers (Reference Log from Iter 1–15)

| # | Blocker | Observed Evidence (Iter 1–15) | Addressed By |
| :--- | :--- | :--- | :--- |
| **1** | Per-segment random vergence (`vergence_column=None`) | Straight Voronoi seams across northern chain whenever `hinterland/foreland > 1.5×` (Iter 1, 3). | Upgrade `_assign_spine_vergence` to per-chain grouping (`spine_name`). |
| **2** | `100 m` voxel Z-quantization terracing | Concentric "wedding-cake" rings on broad flanks & low nappes (Iter 1–4). | Track continuous `surface_m` in `elevate_geology` & pass to `update_topography`. |
| **3** | Cover thinning vs. talus peak-shaving trade-off | `cover_thinning=0.65` left `14–46 px` metamorphic; hitting `951 px` via `0.96` + `6.5°` shaved ~900 m off summits (Iter 6–15). | Syn-tectonic fluvial erosion (`_apply_fluvial_erosion_step`) unroofs cores physically. |
| **4** | Zero-centered micro-relief foothill moats | `amp=420, gate=100` dug `-237 m` sub-sea-level moat around foothills (Iter 11). | Clamp micro-relief output `>= base_topography` in `update_topography`. |
| **5** | Linear `terrain` colormap crushes lowlands | `0–400 m` plains/nappes collapse to uniform blue next to `4,800 m` peaks. | Piecewise/gamma hypsometric stretch + hillshade in `visualize_topography`. |
| **6** | Dense `(A, N, 2)` spine colonization runtime | Cell 11 takes ~3 min/run, blocking joint spine + uplift calibration. | Replace dense distance arrays with pure-Numba 2D uniform spatial hash grid (`scipy` not installed). |


---

## 6. Handover — Performance Fix, Physics Overhaul & Monitoring Suite (2026-12-26)

### Implemented Changes
1. **38-Minute Bottleneck Fixed (`_compute_gridded_flow_accumulation`):**
   - Replaced the pure-Python `O(n_labels * n_cells)` depression loop and `O(n_cells)` grading loop with single-pass `O(N)` Numba kernels `_aggregate_depressions_kernel` and `_grade_filled_pits_kernel`.
   - Verified runtime dropped from **~38 min** to **44.2 s** total for `elevate_geology` (warm fluvial step: **`0.33–0.43 s / step`**; `draw_mountain_spines`: **`15.4 s`**; `update_topography`: **`18.0 s`**).
2. **Province Bridge Overhaul (`_build_tectonic_province_field` / `_province_tile_kernel`):**
   - Merged touching canonical arc segments (`distance < 25 km`, `_PROVINCE_ARC_MERGE_DIST_M`) via union-find into unified tectonic chains (`irrana_mtns + black_mtns_w + black_mtns_e`), eliminating self-bridged 3,000 m brown junction domes.
   - Added `between_w` opposite-direction cosine factor (`cos_between = -(dx1*dx2 + dy1*dy2)/(d1*d2)` smoothstepped over `[0.0, 0.65]`) so intermontane plateaus form strictly *between* converging arcs.
   - Strictly capped `h_welt`, `h_bridge`, and `h_out <= province_max_uplift_m` (`650 m` in notebook).
3. **Regolith Blanketing Fix & Active Fluvial Carving (`_apply_fluvial_erosion_step` / `_sync_geology_to_surface_kernel`):**
   - Passed `z_pre_dep` (pre-deposition elevation) into `_sync_geology_to_surface_kernel` so `_ROCK_REGOLITH` (`4`) is written *only* when net sediment deposition exceeds `1.0 m` (pure sub-slice tectonic uplift rounding extends existing bedrock instead of coating peaks in regolith).
   - Calibrated Cell 13 `geology_erosion_k_by_rock` to dimensionless epoch-integrated scale (`{0: 0.0, 1: 2.5, 2: 0.4, 3: 0.8, 4: 5.0}`, `deposition_slope_deg = 0.25`, `sediment_deposition_frac = 0.15`), producing active `~130–327 m/step` fluvial valley incision, natural dendritic drainage through the intermontane upland, and valley-floor regolith ribbons.
4. **Continental Macro-Curvature & Continuous Surface Wiring (Notebook Cells 10, 13, 16, 18):**
   - Cell 10: `spine_macro_warp_amplitude_m = 140_000.0`, `spine_macro_warp_frequency = 1.6e-6`.
   - Cell 13: `geology_domain_warp_amplitude_m = 110_000.0`, `geology_crumple_amplitude_frac = 0.40`, `geology_foreland/hinterland_half_width_m = 85k / 115k`, `geology_nappe_offset_m = 210_000.0`, `geology_nappe_patch_threshold = 0.48`, `geology_nappe_roughness_amplitude_m = 140.0`, `geology_province_max_uplift_m = 650.0`.
   - Cell 16: Wired `topo_baseline_surface_raster_path = ocean_floor_raster_path` and `topo_updated_surface_raster_path = geology_output_surface_raster_path` (`mode=continuous`, eliminating 100 m voxel terrace rings).
5. **Full Live Monitoring Suite (`_log_sim` + Notebook Cell 18 Summary):**
   - `draw_mountain_spines`, `elevate_geology`, and `update_topography` now stream timestamped stage timings, per-step `adv/fluv/tal` breakdown, `erode_max`/`dep_max`, elevation percentiles, and surface rock counts (`sed/meta/reg`) with `flush=True`.
   - Cell 18 prints `[summary:topo]` percentiles (`min/p50/p75/p90/p95/p99/max`) and `[summary:surface_rock]` counts right below the plot.

### Verified Baseline Metrics (Post-Fix Run)
- **Plots:** `verify_spines.png`, `verify3_geo.png`, `verify3_topo.png` in conversation scratch dir.
- **Topography (`mode=continuous`):** `min=-72 m`, `p50=154 m`, `p90=791 m`, `p99=2,640 m`, `max=7,492 m` (ready for next calibration pass to tune peak ceiling down from `~7,500 m` to `~4,800–5,200 m` via `geology_peak_height_range_m` or slightly higher `K`).
- **Surface rock:** `sed=963,209`, `meta=541`, `regolith=34,650` (confined cleanly to carved valleys/basins).

### Flagged Docstring / Signature Updates (Awaiting User Approval per `AGENTS.md`)
No function signatures or docstrings were modified in `src/` during this pass. Recommend approving updates for:
1. `_build_tectonic_province_field`: document touching-arc union-find merge (`_PROVINCE_ARC_MERGE_DIST_M = 25 km`), `between_w` opposite-direction cosine mask, and strict `<= province_max_uplift_m` cap.
2. `_apply_fluvial_erosion_step`: update `erosion_k_by_rock` docstring & `_DEFAULT_EROSION_K` to epoch-integrated scale (`~1–5` sed / `~0.3–0.6` meta when `dt` sums to `1.0/epoch`), and document the `z_pre_dep` > `1.0 m` regolith-only deposition rule.
3. `update_topography`: align docstring with actual `_resample_surface_to_geology` behavior (accepts `1 km` `int16` `ocean_floor.tif` and resamples by area-average to `5 km` `float32`, rather than rejecting shape/dtype mismatches).
4. Remove stale `RAISES: NotImplementedError` placeholder entries from `_macro_warp_master_spines`, `_build_tectonic_province_field`, `_compute_gridded_flow_accumulation`, and `_apply_fluvial_erosion_step`.
5. Optional `verbose: bool = True` parameter on `draw_mountain_spines`, `elevate_geology`, and `update_topography` if quiet mode is desired for automated tests.
