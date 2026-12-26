# River Channel Realism — Diagnostic Notes & Proposed Fixes

Observations from Epoch 1 topography & drainage verification ([20261223_phys_geo_dev_runner.ipynb](file:///workspaces/wfrp_mapping_code/20261223_phys_geo_dev_runner.ipynb), `rev_cell_18_0.png` / `flow_acc_epoch_1.tif`).

---

## 1. Observed Symptom
Although active Fastscape fluvial incision (`K_sed = 2.5`) replaced the worst parallel diagonal lines in the central intermontane basin with branching dendritic valleys, **extended ruler-straight river channels** still appear in two zones:
1. **Lowland plains & distal foreland** (SE plains `x = 1e6..2e6, y = 1.5e6..2.5e6`; NE plains `x = 0.5e6..1.5e6, y = 4.5e6..5.0e6`) — long straight `0°`, `45°`, and `90°` channel segments stretching `100–300 km`.
2. **Filled closed depressions / flat valley bottoms** — straight radiating rays aligned with cardinal/diagonal grid axes.

---

## 2. Root Causes
1. **D8 8-direction lattice lock-in:** Standard steepest-descent D8 (`_d8_receivers_kernel`) can only route water in `45°` increments. On any broad, gently tilted plain (low-frequency `ocean_floor.tif` swells or smooth distal uplift tails), flow locks onto the single nearest cardinal/diagonal lattice axis for hundreds of kilometers.
2. **Octagonal Priority-Flood flat grading (`_grade_filled_pits_kernel`):** Minor closed depressions are filled with a deterministic `1e-4 m` step along BFS flood order. Because BFS expands as an octagonal/diamond wave on a square grid, `flood_dir` inside filled flats points along dead-straight `45°/90°` rays.
3. **Low mid/high-frequency relief on continental lowlands (`make_ocean_floor`):** Untouched plains have very smooth long-wavelength gradients (`~0–250 m` over `1,000+ km`), giving D8 nothing to deflect around.

---

## 3. Proposed Fixes (Ordered by Leverage & Simplicity)

### Fix 1 — Add mid/high-frequency subtle swells to `make_ocean_floor`
- **Where:** `make_ocean_floor` (and/or notebook Cell 4 ocean-floor parameters).
- **What:** Add subtle multi-octave continental relief (`±15–30 m` at `30–100 km` wavelengths, optionally domain-warped) on top of the broad ocean-floor swells.
- **Why:** Gives lowland drainage gentle real-world topography (ancient cuestas, glacial moraines, subtle basins) to wind around instead of sliding down a uniform plane.

### Fix 2 — Deterministic sinuous noise inside filled basins (`_grade_filled_pits_kernel`)
- **Where:** `_compute_gridded_flow_accumulation` / `_grade_filled_pits_kernel` in [phys_geo_sim_functions.py](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/phys_geo_sim_functions.py).
- **What:** Replace the uniform `1e-4 m` flat BFS grade with a tiny deterministic Perlin/hash-modulated grade (or noise-weighted Priority-Flood edge perturbation of `~0.2–2.0 m` inside filled depressions, keeping strict monotonicity toward the spill outlet).
- **Why:** Breaks the octagonal BFS wavefront so rivers crossing filled basins meander organically rather than snapping to `45°` rays.

### Fix 3 — Small deterministic slope jitter in `_d8_receivers_kernel` (Rho8-style)
- **Where:** `_d8_receivers_kernel` in [phys_geo_sim_functions.py](file:///workspaces/wfrp_mapping_code/src/wfrp_mapping_code/phys_geo_sim_functions.py).
- **What:** Multiply each candidate neighbor's effective slope by a small deterministic spatial perturbation `1.0 + jitter * (2 * hash_or_perlin - 1)` (e.g. `jitter = 0.05–0.10`, zero elevation change, only affects flow direction selection on low-gradient slopes; keep `flood_dir` fallback intact to guarantee zero cycles).
- **Why:** Directly breaks D8 `45°` compass lock-in on gently tilted plains and smooth distal mountain flanks at near-zero compute cost (`< 0.01 s`).

### Fix 4 — Post-orogeny cartographic river extraction (Future Hydrology Stage)
- Once all tectonic epochs (Epochs 1–3) are complete, extract permanent vector rivers from the final `1 km` topography using **D∞ / MFD** or smoothed spline centerlines of `flow_acc` + meandering floodplain synthesis on low-slope alluvial reaches (`slope < 0.1°`).
