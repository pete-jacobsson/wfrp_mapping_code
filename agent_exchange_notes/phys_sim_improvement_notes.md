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
