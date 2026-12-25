# WFRP Mapping Code

Programmatic cartographic simulation pipeline for generating an updated map of the Warhammer Fantasy Roleplay (WFRP) Old World.

The project is built in two broad stages:
1. **Physical geography** *(in progress)* — reconstructs base ocean floor topography, 3D subsurface/surface geology, mountain spines, tectonic uplift, erosion, and hydrology (rivers and lakes) from manually defined constraints.
2. **Human geography** *(planned)* — will build settlement, political, economic, and infrastructure simulations on top of the generated physical landscape.

The codebase follows a functional library design: reusable functions live in `src/wfrp_mapping_code/` and are composed, configured, and visually validated in interactive development runner notebooks.

## Where to Find Things

- **Pipeline spec & dev runner:** [20261223_phys_geo_dev_runner.ipynb](20261223_phys_geo_dev_runner.ipynb) — full physical geography process outline, input/output descriptions, simulation parameters, and step-by-step execution/visualization cells.
- **Core library:** `src/wfrp_mapping_code/`
  - [phys_geo_sim_functions.py](src/wfrp_mapping_code/phys_geo_sim_functions.py) — procedural terrain/bathymetry noise and base geology simulation functions.
  - [cart_functions.py](src/wfrp_mapping_code/cart_functions.py) — coordinate reference system (CRS) loading and validation utilities.
  - [viz_functions.py](src/wfrp_mapping_code/viz_functions.py) — topography and vector-mask visualization helpers.
- **Automated tests:** `tests/` — `pytest` suite covering unit-tested utilities. Visual/acceptance checks are run in the dev notebooks.
- **Environment & tooling:** [pyproject.toml](pyproject.toml) and `.devcontainer/` — Python dependencies, `pytest`, `ruff`, and `mypy` configuration.
- **Development workflow & AI guidelines:** [AGENTS.md](AGENTS.md) — architecture conventions, testing workflow, and project rules.

## Data Layout

Data lives outside this repository under `/workspaces/wfrp_data` (raw inputs are never modified):

- **Manual inputs:** `/workspaces/wfrp_data/wfrp_mapping_3rd_pass/manual_defined_input` (mountain spines, ocean/lake polygons, canonical rivers, etc.)
- **Programmatic inputs:** `/workspaces/wfrp_data/wfrp_mapping_3rd_pass/manual_defined_input/programmatic_input` (generated base ocean floor and base geology rasters)
- **Simulation outputs:** `/workspaces/wfrp_data/wfrp_mapping_3rd_pass/phys_geo_simulation` (derived topography, geology, rivers, lakes, and downstream simulation outputs)

## Development Commands

```bash
source .venv/bin/activate
pytest
ruff check .
mypy .
```
