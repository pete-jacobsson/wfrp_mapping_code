# Lowland Evolution Diagnosis — Coastal Cliffs, Elevated Plains & Rivers to Nowhere

Diagnostic handover based on the latest dev-runner output ([20261223_phys_geo_dev_runner.ipynb](file:///workspaces/wfrp_mapping_code/20261223_phys_geo_dev_runner.ipynb), Cells 4, 7, 13–18, 26–30; especially Cycle 4 `n_steps=10, intensity=0.5`) and code inspection of [phys_geo_sim_functions.py](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/phys_geo_sim_functions.py) and [viz_functions.py](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/viz_functions.py).

---

## 1. Executive Summary

Switching `visualize_topography` from `PowerNorm(0.55)` to `LogNorm(1, vmax + 1)` expanded the `0–150 m` elevation band across half the colorbar, exposing two tightly coupled issues that are driven by **three concrete code bugs** compounding **three structural geomorphic causes**:

| Observed Symptom | Primary Code Bugs | Structural / Geomorphic Causes |
| --- | --- | --- |
| **Plain sits flat at `100–150 m` & every coast (and map edge!) is a `~100 m` cliff** | 1. Unguarded `_polynomial_smooth_max` adds **`+51 m` phantom uplift** to every lowland pixel.<br>2. `np.ascontiguousarray` aliases `sink_mask` in-place, snapping **all 4 outer map borders to `0 m`**. | 1. `make_ocean_floor` stretches the entire bbox onto `[0, 250] m` (land median `~115–130 m`) with **no coastal elevation taper**.<br>2. `elevate_geology` snaps Ocean cells to `0 m`, creating a `100–200 m` vertical step cliff on step 0.<br>3. Lowland diffusion (`L_diff ≈ 2.5 km < 1 cell`) + cycle-starved coastal discharge cannot grade the cliff inland beyond `~15–35 km`. |
| **"Rivers to nowhere" & `~100 m` deep ravines carved into the plain** | 3. `_reroute_filled_pits_kernel` routes filled depressions **uphill** to `min(n_idx)` (NW rim), trapping **~45–50% of lowland cells in closed drainage cycles**. | 4. `_continental_swell_m` (`±20 m` at `10 km` = `2` coarse cells) peppers the flat plain with thousands of shallow pits that feed Bug 3.<br>5. Purely vertical 1D D8 Fastscape incision with tiny diffusion cuts `1–2` cell (`5–10 km`) wide, `80–120 m` deep knickpoint gorges from `0 m` coasts/borders into the `140 m` plateau.<br>6. `flow_acc_quantile=0.97` on precip-weighted flow (`10×` range) + unplotted endorheic pits visually fragment channels. |

---

## 2. Detailed Diagnosis — Why All Coasts Are `~100 m` Cliffs on a `100–150 m` Plain

### 2.1 Un-tapered `make_ocean_floor` Baseline + Instant Step-Cliff Initialization
- **Where:** `make_ocean_floor` ([phys_geo_sim_functions.py](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/phys_geo_sim_functions.py#L1028-L1370)), Cell 4 (`ocean_max_amplitude = 250.0`), and `elevate_geology` ([phys_geo_sim_functions.py](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/phys_geo_sim_functions.py#L8605)).
- **Mechanism:**
  1. `make_ocean_floor` generates noise blind to the `Ocean` polygon and min-max stretches the full domain to `[0, 250] m`. In `ocean_floor.tif` (Cell 7), nearly every coastline already sits at `100–250 m` (e.g., NW peninsula `150–250 m`, southern peninsulas `120–180 m`; median *land* elevation is `~115–130 m`).
  2. At `elevate_geology` initialization (`line 8605`), `surface_m[sink_mask] = np.minimum(surface_m[sink_mask], 0.0)` instantaneously drops every ocean cell to `0.0 m` while leaving adjacent land cells at `100–200 m`. Before any uplift or erosion runs, 100% of coastlines begin as a single-pixel `100–200 m` vertical step.
  3. Downstream in `update_topography`, `delta_coarse_m = upd_surface - base_surface` has a sharp step across the shore (`-150 m` in ocean vs `+50 m` on land), which `Resampling.lanczos` interpolates over `~2.5–5 km` onto the `1 km` DEM.

### 2.2 [BUG 1] Phantom `+51 m` Global Uplift from `_polynomial_smooth_max`
- **Where:** `_polynomial_smooth_max` ([phys_geo_sim_functions.py](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/phys_geo_sim_functions.py#L4460-L4463)), `_province_tile_kernel` ([phys_geo_sim_functions.py](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/phys_geo_sim_functions.py#L5579)), and `elevate_geology` ([phys_geo_sim_functions.py](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/phys_geo_sim_functions.py#L8572)).
- **Code:**
  ```python
  def _polynomial_smooth_max(a: float, b: float, k: float) -> float:
      h = max(k - abs(a - b), 0.0) / k
      return max(a, b) + h * h * k * 0.25
  ```
- **Mechanism (verified numerically):**
  - Unlike `_uplift_tile_kernel` (which guards smooth-max behind `has_uplift`), `_polynomial_smooth_max(0.0, 0.0, k)` returns **`0.25 * k`**, not `0.0`.
  - In `_province_tile_kernel` (`line 5579`), `h_base = _polynomial_smooth_max(h_welt, h_bridge, 100.0)` adds **`+25.0 m` everywhere** (even 2,000 km from any spine). Confirmed directly by Cell 14's log: `[elevate:province] ... nonzero=100.0%`.
  - In `elevate_geology` (`line 8572`), `_smooth_max_2d(uplift_m, province_m, 150.0, blended)` evaluates `smax(0.0, 25.0, 150.0) = 51.04 m`, lifting **every single land pixel on the continent uniformly by `+51 m`** (`+4.25 m/step` over 12 steps) while Ocean sinks remain pinned at `0 m`.
  - Confirmed directly by Cell 14's log: global `z p50` climbs monotonically from `90 m` (`init`) → `109` → `114` → `119` → ... → `153 m` (`step 12/12`), locking the lowland plain into the `130–160 m` tabletop seen in Cycle 4 (`p50 = 145 m`).
  - **Cascade into Cell 17 (`update_topography`):** Because every land pixel got `delta ≈ +51 m > 25 m`, `_apply_topography_fluvial_dissection` (`active = |delta_up_m| > 25.0`) ran `1 km` fluvial dissection over the **entire `4800 × 5200` map** (`[topo:fluvial] crop=(4800x5200)`) instead of only the mountains, and unlocked nonzero `micro_relief` across the lowlands.

### 2.3 [BUG 2] In-Place Mutation of `sink_mask` Turns All Four Map Edges Into `0 m` Cliffs
- **Where:** `_compute_gridded_flow_accumulation` ([phys_geo_sim_functions.py](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/phys_geo_sim_functions.py#L7307-L7311)) and `_apply_fluvial_erosion_step` ([phys_geo_sim_functions.py](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/phys_geo_sim_functions.py#L7830-L7915)).
- **Mechanism (verified numerically):**
  - `np.ascontiguousarray(sink_mask, dtype=np.bool_)` returns a **view (no copy)** whenever `sink_mask` is already C-contiguous `bool`.
  - `_compute_gridded_flow_accumulation` mutates `fixed_sinks[0, :] = fixed_sinks[-1, :] = fixed_sinks[:, 0] = fixed_sinks[:, -1] = True` **in-place**, silently adding all four outer raster edges to the caller's `sink_mask`.
  - Immediately afterward in `_apply_fluvial_erosion_step` (`line 7915`), `z_new[sinks] = np.minimum(z_new[sinks], 0.0)` snaps the **northern, eastern, and southern continental edges to `0.0 m`** on Step 1 of `elevate_geology`.
  - This produces the neon-green/blue `100–150 m` cliff rim and edge-draining notches visible along the top, right, and bottom map borders in Cells 15, 18, and 30.
  - It also breaks `run_erosion_epoch`'s climate isolation (`line 13351` comment): after Step 1 mutates `sink_mask`, Steps 2–10 treat the inland eastern/northern/southern map edges as moisture-recharging ocean in `_orographic_advection_kernel`.

### 2.4 Why Erosion Does Not Flatten the Coastal Cliff
- **Negligible diffusion length:** Across `elevate_geology` (`17` steps, `D = 1.5e6`, total `dt = 1.42`) + Cycle 4 (`10` steps, `D = 2.0e6`, total `dt = 0.5`), cumulative `D * T = 3.13e6 m^2`, giving a diffusion length `L_diff = sqrt(2 * D * T) ≈ 2.5 km` — **half of one `5 km` geology cell**. Hillslope diffusion cannot bevel a `100 m` step over more than `~1` pixel.
- **Starved coastal drainage area:** Because inland rivers are trapped in cycles (Section 3.1), coastal interfluves carry tiny contributing area (`A ≈ 1–5` cells). At `A = 1` cell (`25 km^2`), `alpha = dt * K * A^0.45 / dx ≈ 0.085/step` in Cycle 4 — coastal retreat stalls within `15–35 km` (`3–7` cells) of the shore, preserving a nearly uniform `~100 m` escarpment around every coastline.

---

## 3. Detailed Diagnosis — Why "Rivers to Nowhere" Form `~100 m` Deep Ravines

### 3.1 [BUG 3 — Critical] `_reroute_filled_pits_kernel` Shatters Plain Drainage Into Cycles
- **Where:** `_reroute_filled_pits_kernel` ([phys_geo_sim_functions.py](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/phys_geo_sim_functions.py#L7078-L7188)), introduced in commit `8cc72ac` alongside `_continental_swell_m`.
- **Code defect (`lines 7126-7140`):**
  ```python
  for neigh in range(8):
      ...
      if int(labels[n_idx]) == basin_label:
          continue
      if best_out < 0 or n_idx < best_out:
          best_out = n_idx
  ...
  flood_dir[idx] = best_out
  ```
- **Mechanism (verified numerically):**
  1. For every perimeter cell `idx` of a filled minor depression (`labels[idx] == basin_label`), the kernel picks `best_out = min(n_idx)` — simply the **NW-most** non-basin neighbor — **without checking whether `n_idx` is the Priority-Flood spill outlet or even lower than `z_fill`**.
  2. Almost every basin rim neighbor is **uphill** (`surface_m[best_out] > z_fill[idx]`) and drains *back into* the depression.
  3. `_grade_filled_pits_kernel` (`line 7075`) then propagates `z_work[idx] = max(z_fill[idx], z_work[best_out] + 1e-4)` from those uphill rim cells, creating **closed D8 drainage cycles** (`idx -> rim -> idx` or internal loops) in virtually every filled depression.
  4. `_build_stack_order_kernel` (`lines 6958-6964`) never visits cycle cells during sink-outward BFS and appends them in arbitrary row-major order at the end of `stack_order`.
  5. **Consequences matching Cycle 4 plots directly:**
     - **Abrupt mid-plain "rivers to nowhere":** Mountain and plain streams flow downhill until they hit any shallow depression, enter a cycle, and their `flow_acc` vanishes on the spot — producing the parallel N/NW-hooking stubs terminating mid-plain north of the range and across the SE/NE plains.
     - **Cycle floor pinning:** In `_fastscape_incision_kernel`, `z_val = max(z_val, z_recv)` pulls pit cells *upward* toward uphill cycle receivers, preventing shallow plain basins from ever incising toward sea level.
     - **Compounded by `_continental_swell_m` ([phys_geo_sim_functions.py](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/phys_geo_sim_functions.py#L1000-L1025)):** Adding `±20 m` ripples at `10 km` wavelength (`2` coarse cells on the `5 km` grid!) onto a flat plain creates thousands of shallow closed depressions. On a synthetic `ocean_floor + swell + 51 m` plain, **47.6% of all land cells are trapped in drainage cycles on step 0**, cutting off over half of continental runoff from reaching the coast.

### 3.2 Purely Vertical 1D Fastscape Knickpoint Ravines Into the `100–150 m` Tabletop
- Wherever a stream *does* reach a `0 m` sink (coastline or mutated map edge), the `100–150 m` cliff launches a headward knickpoint wave at stream-power celerity `c = K * A^0.45`:
  - `N = 10` cells (`250 km^2`): `c ≈ 25 km/unit-dt` → `~50 km` headward gorge across Epoch 1 + Cycle 4.
  - `N = 50` cells (`1,250 km^2`): `c ≈ 52 km/unit-dt` → `~100 km` headward gorge.
  - `N = 200` cells (`5,000 km^2`): `c ≈ 97 km/unit-dt` → `~185 km` headward gorge.
- Because D8 Fastscape cuts **strictly vertically on 1-pixel (`5 km`) channels** with **zero lateral bank erosion / valley widening** and `L_diff ≈ 2.5 km < 1 cell`, channel floors drop to `0–40 m` while neighboring interfluves remain frozen at `110–150 m`.
- Controlled 10-step synthetic verification confirms: at `20–30 km` inland from a `0 m` coast on a swell-textured plain, channel floors reach `min = 0.4–2.6 m` while adjacent plain interfluves remain at `p90 = 113–132 m` — literally `~100–130 m` deep box-canyon ravines cut into a tabletop plain.

### 3.3 Secondary Visual & Sub-Grid Contributors
- **Global `flow_acc_quantile = 0.97` on precipitation-weighted flow:** In `run_erosion_epoch`, `flow_acc_m2` is weighted by `precip_factor ∈ [0.25, 2.5]` (`10×` contrast). Wet foothills/coasts cross the 97th percentile easily while drier plains sit below it, making channels appear and vanish abruptly.
- **Unrendered retained endorheic sinks:** True closed basins meeting `endorheic_min_area_km2 = 15_000` and `endorheic_min_depth_m = 120 m` terminate rivers at a single pit cell (`receiver = -1`) without a lake polygon overlay.
- **Sub-zero lows (`min = -160 m` in Cycle 4):** Calling `update_topography` with `clamp_micro_relief_to_base = False` re-adds centered `±450 m` `ridged_multifractal` micro-relief wherever `|delta_up_m| > 0` (including deeply incised coastal gorges), pushing low eroded channels below `0 m`.

---

## 4. Prioritized Fix Plan

### Priority 1 — Surgical Bug Fixes (Do First; High Leverage, Zero Architecture Churn)

1. **Fix `_reroute_filled_pits_kernel` ([phys_geo_sim_functions.py](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/phys_geo_sim_functions.py#L7078-L7188)):**
   - **Root fix:** Do **not** seed the randomized depression flood from arbitrary `labels[n_idx] != basin_label` rim neighbors. Seed it **strictly from the true Priority-Flood spill outlet cell(s)** of each non-retained basin — i.e., cells `idx` inside `basin_label` whose *original* Priority-Flood `flood_dir[idx]` already exits the basin (`labels[flood_dir[idx]] != basin_label`), preserving that exact outgoing `flood_dir[idx]`!
   - Then expand inward inside `basin_label` using the perturbed priority heap so every basin cell flows acyclically toward the true lowest spill outlet (`z_work` remains strictly monotonically increasing upstream of the outlet, **guaranteeing 0 cycles**).
   - **Unit test to add:** Assert on multi-basin synthetic DEMs (including `_continental_swell_m`) that 100% of non-sink cells terminate at a sink (`receiver == -1`) and `sum(flow_acc[eff_sinks]) == total_domain_area`.

2. **Remove outer map-border sinks — Ocean is the ONLY fixed sink (plus fix `sink_mask` in-place mutation):**
   - **Design requirement:** **Ocean (`sink_mask`, `Type == "ocean"`) must be the ONLY fixed base-level sink.** Outer raster borders (`row=0`, `row=H-1`, `col=0`, `col=W-1`) must **not** act as drainage sinks or clamped base levels.
   - **Required code changes:**
     - In `_compute_gridded_flow_accumulation` ([phys_geo_sim_functions.py](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/phys_geo_sim_functions.py#L7316-L7319)): replace `fixed_sinks = np.ascontiguousarray(sink_mask, dtype=np.bool_)` with `fixed_sinks = np.array(sink_mask, dtype=np.bool_, copy=True)` (prevents mutating caller's `sink_mask` in-place) **and remove** the 4 lines setting `fixed_sinks[0, :]`, `fixed_sinks[-1, :]`, `fixed_sinks[:, 0]`, `fixed_sinks[:, -1] = True`.
     - In `_apply_fluvial_erosion_step` ([lines 7883–7886](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/phys_geo_sim_functions.py#L7883-L7886)) and `_make_erosion_step` ([lines 12835–12838](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/phys_geo_sim_functions.py#L12835-L12838)): remove the 4 border-pinning lines on `diffusion_sinks` so inland border cells evolve under the kernel's existing zero-flux Neumann boundary (`north = z_here` at `row == 0`, etc.) instead of being frozen as sinks.
     - In `_apply_topography_fluvial_dissection` ([lines 9542–9545](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/phys_geo_sim_functions.py#L9542-L9545)): do not pin crop edges that lie on the outer raster boundary (`r0 == 0`, `r1 == height`, `c0 == 0`, `c1 == width`) as sinks unless they are ocean (`z <= 0`).
   - **Expected drainage behavior:** Priority-Flood seeds strictly from Ocean (`sink_mask`) cells. Inland map edges act as closed no-outflow boundaries so eastern, northern, and southern rivers route across the continent to the Ocean (or into retained large endorheic basins) instead of cutting notches off the edge of the map.
   - **Docstring / unit-test note (requires user approval per `AGENTS.md`):**
     - Existing docstrings on `_compute_gridded_flow_accumulation`, `_apply_fluvial_erosion_step`, `_make_erosion_step`, and `run_erosion_epoch` explicitly mention pinning outer raster borders as sinks and should be updated to state that `sink_mask` (Ocean) is the sole fixed sink.
     - Synthetic unit tests in [tests/test_phys_geo_erosion.py](file:///workspaces/wfrp_mapping_code/tests/test_phys_geo_erosion.py) currently pass an all-`False` `sink = np.zeros((HEIGHT, WIDTH), dtype=np.bool_)` relying on implicit border sinks; update those tests to mark an explicit ocean edge in `sink` (and validate `np.any(sink_mask)` or raise `ValueError` when no sink exists in `sink_mask`).
   - **Unit tests to add:** Assert `sink_mask` is never mutated in-place; assert non-ocean border cells have `receiver_idx >= 0` (drain inward toward ocean, not `-1`), keep `z > 0`, and do not act as sinks or moisture-recharging ocean cells.

3. **Fix `_polynomial_smooth_max` zero-floor bias ([phys_geo_sim_functions.py](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/phys_geo_sim_functions.py#L4460-L4463)):**
   - Guard zero operands so blending zero uplift with zero (or small) uplift never invents phantom elevation:
     - Either require `if a <= 0.0: return b` / `if b <= 0.0: return a` inside `_polynomial_smooth_max` (or scale `k_eff = min(k, min(a, b))` for smooth `C^1` transition to zero when both are positive and exact `max(a, b)` when either is `0.0`).
   - Result: eliminates the `+51 m` global tabletop lift (`[elevate:province]` `nonzero` drops from `100%` to the true orogenic province), keeps untouched lowlands exact `delta == 0.0`, and stops Cell 17's `1 km` fluvial dissection from firing across the entire `4800 × 5200` map.

### Priority 2 — Geomorphic Lowland & Coastal Realism (After Priority 1 Verification)

4. **Add a coastal elevation taper / continental margin ramp in `make_ocean_floor` (or a dedicated base-conditioning step):**
   - Pass the `Ocean` polygon mask into `make_ocean_floor` (or apply a post-step using existing `_squared_edt_2d`) to multiply the `[0, 250] m` base field by a smooth distance-from-coast ramp, e.g.:
     - `0 m` inside the Ocean polygon;
     - Smooth ramp (`smoothstep` or power curve) over `~150–300 km` inland (optionally domain-warped by Perlin noise so some coasts form gentle `0–20 m` alluvial plains while selected headlands/peninsulas still rise to `60–120 m` coastal hills/cliffs).
   - This removes the artificial global `100 m` shoreline step before tectonics even start and gives continental lowlands a realistic `0 → 50 → 150 m` drainage gradient toward the sea.

5. **Increase `_continental_swell_m` wavelength (`10 km → 50–100 km`):**
   - At `5 km` geology resolution, `_SWELL_WAVELENGTH_M = 10_000.0` sits at the 2-cell Nyquist limit, generating noisy single-cell potholes rather than continental drainage divides.
   - Raising wavelength to `~60–100 km` (and optionally lowering amplitude to `~10–15 m`, tapered near the coast) steers rivers smoothly without creating hundreds of artificial closed pits.

6. **Evaluate lowland valley widening & `update_topography` micro-relief on erosion epochs:**
   - Re-run Epoch 1 + Erosion Cycle 4 after Fixes 1–5 to inspect coastal grading and trunk-river valley profiles.
   - If lowland trunk valleys still look overly slot-like after cycles are gone, consider: (a) slightly higher lowland `hillslope_diffusivity_m2` or gentler `deposition_slope_deg` / higher `sediment_deposition_frac` to build wider alluvial floodplains, and (b) gating `micro_relief` in `update_topography` on **erosion** runs (`micro_relief_amplitude_m = 0.0` or lower) so repeated erosion cycles don't stack fresh `±450 m` ridged noise onto already-detailed valleys and dig `-160 m` coastal troughs.

---

## 5. Acceptance Checks After Implementing Fixes

1. **Drainage integrity:** `0%` of cells in cycles on full `960 × 1040` Epoch 1 and Cycle 4 grids; major rivers run continuously from mountain cores all the way to the Ocean (or true large endorheic basins).
2. **No phantom lowland lift:** Distant plains outside spines/provinces show `0.0 m` uplift in `elevate_geology`; `[elevate:province]` `nonzero < 50%`; Cell 17 `topo:fluvial` crops tightly around uplifted ranges rather than `(4800x5200)`.
3. **Ocean is the sole sink (no border sinks or border cliffs):** Non-ocean outer map border cells never have `receiver_idx == -1`, stay at natural plain elevations (no green/blue `0 m` rim or edge-exiting river stubs), and all open drainage routes exclusively to the Ocean polygon (or retained endorheic basins).
4. **Realistic coastal & lowland hypsometry:** Coastlines grade smoothly from `0 m` through `10–50 m` coastal plains into `80–150 m` interiors, without universal `100 m` shoreline cliffs or `100 m` deep box-canyon lowland ravines.
