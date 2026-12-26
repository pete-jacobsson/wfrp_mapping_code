# Erosion Epochs Handover (`erode_mountains`)

Design summary and implementation handover for dedicated quiescent erosion epochs (uplift halted; terrain erodes between tectonic epochs).

---

## 1. High-Level Control Parameters

| Parameter | Purpose |
| --- | --- |
| `n_steps: int` | Number of erosion sub-steps (controls temporal resolution of divide migration, knickpoint retreat, and unroofing). |
| `step_intensity: float` | Per-step multiplier scaling effective erosion `dt` and hillslope diffusivity. |

Reuses the existing `5 km` Fastscape + talus + continuous `float32` `surface_m` engine (`~0.6 s/step`) and `1 km` `update_topography` pass.

---

## 2. Substrate Resistance (Relative Rock Erodibility `K`)

Anchored to sedimentary = `1.0×` (aligned with calibrated Epoch 1 ratios):

| Rock Type | Code | Erodibility (`K` mult) | Relative Resistance | Geomorphic Behaviour |
| --- | :---: | :---: | :---: | --- |
| **Regolith** | `4` | `2.2 – 2.5×` | `~0.4` | Unconsolidated; washes out of basins/slopes until buried |
| **Sedimentary** | `1` | `1.0×` | `1.0` | Baseline; carves broad valleys, cuestas, mature plains |
| **Volcanic / Magmatic** | `3` | `0.25 – 0.35×` | `~3 – 4` | Resistant; volcanic necks, mesas, plutonic massifs |
| **Metamorphic** | `2` | `0.15 – 0.20×` | `~5 – 7` | Most resistant; persists as worn crystalline cores / shield roots |
| **Air** | `0` | `0.0` | — | — |

---

## 3. Regolith → Sedimentary Lithification (Compaction)

Stateless burial-depth column scan (`@njit`, no extra 3D age array; `< 10 ms` on `960×1040×150`):

- Scan each column downward from `top_k`.
- Any regolith voxel (`4`) at depth `>= burial_depth_m` below the current surface converts to sedimentary (`1`).
- **Default threshold:** `burial_depth_m = 200.0` (`2` slices at `100 m` z-res), applied at the end of each erosion step (or `300.0 m` mid-epoch / `200.0 m` at epoch end).
- Thin active surface regolith (`0–200 m`) stays loose and re-workable; thick basin fills compact into sedimentary strata ready to fold in later epochs.

---

## 4. Local Variation: Lightweight Orographic Moisture-Advection Model (Preferred)

Selected over topography-blind Perlin erosion provinces and full atmospheric simulation.

### Mechanism
1. Define prevailing wind direction(s) (fixed vector, latitudinal bands, or seed-randomized per epoch/step).
2. Recharge moisture `M = 1.0` over Ocean/lake sink cells.
3. Sweep upwind → downwind in a single `@njit` pass (`~10–20 ms`):
   - Upwind ascent (`dz/ds > 0`) precipitates moisture → **wet windward slopes** and depletes `M` downwind.
   - Downwind descent behind crests receives depleted `M` → **dry rain-shadow leeward slopes & arid interiors**.
4. Multiply by mild low-frequency Perlin perturbation (`±15–25%`) for regional storm-track variance.

### Coupling to Erosion
- Output a normalized 2D `precip_factor` (`~0.25–2.5`).
- Weight **both** local runoff (`cell_area * precip_factor` in flow accumulation) and local erodibility (`K * precip_factor^m`).
- Re-evaluate each step so rain shadows shrink dynamically as ranges wear down.

### Extensibility / Interface
- `climate_mode: Literal["uniform", "perlin", "orographic"] = "orographic"`
- Optional `precip_raster_path` or callable override so an external climate model can be dropped in later without modifying the erosion core.
- Reusable downstream for rivers, lakes, biomes, and human geography.

---

## 5. Open Next Steps (Before Coding)
1. Confirm exact default wind vector(s) and `precip_factor` clamp range.
2. Confirm whether `burial_depth_m = 200.0` runs every step or uses a two-tier mid/end-epoch threshold.
3. Draft `erode_mountains` signature, docstrings, and private helpers (`_compute_orographic_precip_field`, `_lithify_buried_regolith_kernel`) in `src/wfrp_mapping_code/phys_geo_sim_functions.py`.
