# `scm_nyc` — Structural Causal Model of NYC Apartment Asking Rents (Manhattan, Brooklyn & Queens)

A from-scratch, end-to-end **Structural Causal Model (SCM)** of NYC residential apartment asking rents built on the complete Manhattan, Brooklyn, and Queens StreetEasy panel (**2,722,210 observed asking-rent episodes**, **143,151 buildings**, **1,448,402 physical units**, **2010–2026**) joined to raw NYC municipal & geospatial datasets (MapPLUTO, Building Footprints, LPC Landmarks, MTA Subway + Weekday Peak GTFS schedules, NYC Parks, Coastline, NYC DOT Truck Routes, LODES Employment, and Manhattan DHCR/RGB Rent Stabilization).

## Architecture

1. **From-Scratch Data & Geospatial Engineering (`scm_nyc/data/`)**
   - [`build_geospatial.py`](data/build_geospatial.py): Exact metric projection, PLUTO structural capital, footprint roof/ceiling height proxies, LPC historic district signed border distances, MTA GTFS AM peak Dijkstra rail commute times to Midtown & FiDi, Second Avenue Subway treatment geometry, elevated rail track corridors, park frontage, NYC coastline, through/local truck routes, LODES gravity-weighted job accessibility, and statutory ETPA 1974 rent-stabilization indicators.
   - [`build_panel.py`](data/build_panel.py): Zero-spill streaming DuckDB C++ parser over 2.72M raw StreetEasy listing JSON records extracting structured building amenities, unit features, views, private outdoor space, price-change trajectories, listing channel (`PARTNER`/`FEED`/`OWNER`), negation-aware text flags, pre-FARE-Act (2022–May 2025) building fee regimes, and 4 deterministic leak-free evaluation splits.
   - [`enrich_panel_v3.py`](data/enrich_panel_v3.py) & [`enrich_panel_v4.py`](data/enrich_panel_v4.py): Streaming enrichment adding exact Architectural Stack/Line identifiers (`176,294` shared vertical stacks), Front (`#3F`) vs Rear (`#3R`) orientation, cardinal window sunlight exposures, 28 contiguous 1.5 km Spatial Block holdout tiles, untapped 5-borough PLUTO physical capital (exact `pluto_bldg_class`, zoning tiers, corner lot, FAR, lot/building geometry, major alteration eras), 3,954 canonical NYC street corridors + Manhattan Avenue flags, 26 NYC DOE School Districts + exact border proximity, Brooklyn L-train & 60th St Congestion Pricing coordinates, and Manhattan mechanism validation tables (HPD Violations, 311 Acoustic Noise, DOF Storefront Vacancy).

2. **Exact 2-Level & 3-Level Rao-Blackwellized Collapsed GPU Bayesian SCM (`scm_nyc/models/`)**
   - [`design.py`](models/design.py), [`design_v3.py`](models/design_v3.py), [`design_v4.py`](models/design_v4.py) & [`design_v5.py`](models/design_v5.py): Causal DAG-aligned design matrices scaling from `M2` → `M3` ($P=1{,}674$) → `M4a` ($P=2{,}552$) → **`M5a` ($P=3{,}188$)** with explicit policy breaks, break-aware RW2 monthly trend, Borough/Bedroom/Building-Tier $\times$ Time dynamics, 190 neighborhood + 62 precinct + 26 school district (+ `School District × 2BR+ Family`) + 260 street corridor REs, 3-scale whitened 2D Matérn-3/2 spatial GPs, **Manhattan-Grid Anisotropic Matérn-3/2 GP** ($28.9^\circ$ rotation), **16 Spatially-Varying Coefficient (SVC) 2D GPs** with full posterior uncertainty maps ($\text{SD}$ & $\Pr(\beta>0)$), 4-era spatiotemporal drift GP, and strictly pre-treatment heteroskedasticity.
   - [`collapsed_bayes.py`](models/collapsed_bayes.py), [`collapsed_bayes_3level.py`](models/collapsed_bayes_3level.py), [`modal_app_m6.py`](modal_app_m6.py) & [`modal_app_m7.py`](modal_app_m7.py): Exact GPU PyTorch CUDA samplers analytically integrating out **1,771,035 active hierarchical random effects** (`143k Buildings → 176k Architectural Lines → 1.45M Units`) in $O(N)$ closed-form 3-level nested Sherman-Morrison (IEEE FP64), with 4-level Student-$t$ tails, Spatial NNGP Kriging, **`M6` Unified Two-Stage Bayesian-Robinson 3-Level SCM**, and **`M7` Dynamic Temporal-Decay 3-Level Bayesian-Robinson SCM** (adding strictly causal temporal-decay unit & building states + Stage-3 refiner + L-BFGS heteroskedastic Student-$t$ calibration).
   - [`sbc.py`](models/sbc.py) & [`sbc_3level.py`](models/sbc_3level.py): Exact dense-matrix algebraic proof ($< 10^{-11}$) + 2-level & 3-level Simulation-Based Calibration verifying causal & hyperparameter recovery under severe confounding and heavy tails.
   - [`sqft_mediator.py`](models/sqft_mediator.py): Joint structural mediator sub-model for `log(square_feet)` with Heckman Inverse Mills Ratio MNAR reporting-selection test and Pearlian direct vs area-mediated path decomposition.

3. **Sixteen Independent Quasi-Experimental & Policy Studies, 3-Tier Panel-DML & Sensitivity (`scm_nyc/causal/`)**
   - [`quasi_experiments.py`](causal/quasi_experiments.py): Studies 1–5 (FARE Act June 2025 DiD/Event Study, Second Ave Subway 2017 DiD, COVID-19 WFH 2015–2026, Within-Unit Upgrade Event Studies, ETPA/HSTPA Rent-Stab & Spatial Boundary RDDs).
   - [`frontier_studies.py`](causal/frontier_studies.py): Studies 6–9 (Within-Architectural-Line Floor × Elevator Curve, Front `#3F` vs Rear `#3R` Acoustic Noise Mechanism & Cardinal Sunlight Exposure, Negative-Control Placebo Falsifications & Oster $\delta^*$ Bounds, FARE Act General-Equilibrium Welfare Accounting & Equilibrium Optimal Landlord Markup).
   - [`frontier_studies_v5.py`](causal/frontier_studies_v5.py): Studies 10–13 (Manhattan Congestion Pricing Jan 2025 60th St Boundary DiD, NYC DOE School District Boundary Difference-in-Discontinuities, NY Good Cause Eviction Apr 2024 2009 Cutoff DiD, L-Train Shutdown Scare 2016–18 & Surprise Jan-2019 Cancellation Event Study, Unmasking Latent Building Quality $\alpha_b$ via Raw Manhattan HPD Violations / 311 Noise / DOF Storefront Vacancy, and Dynamic Within-Unit Search-Demand Elasticity).
   - [`frontier_studies_v6.py`](causal/frontier_studies_v6.py): Studies 14–16 (Unit Quality Decay ACF $\rho(\Delta t)$ & Gut-Renovation Capital Depreciation Half-Life, Manhattan HousingDB 50+ Unit Local New-Supply Event Study, HSTPA 2019 Rent-Stabilization General-Equilibrium Spillover, and Prospective Policy Counterfactual Simulator for Second Avenue Subway Phase 2 in East Harlem, Walk-Up W/D Electrification Mandate & 2025–2026 Active Market Mispricing Audit).
   - [`dml_and_ml_benchmark.py`](causal/dml_and_ml_benchmark.py) & [`panel_dml_v4.py`](causal/panel_dml_v4.py): Chernozhukov et al. (2018) 5-Fold Building-Grouped Cross-Fitted LightGBM DML across Building/Urban, Within-Building, and Within-Unit tiers (passing both raw + group-demeaned confounders in v4) + 5-split competitive LightGBM leaderboard.
   - [`sensitivity.py`](causal/sensitivity.py): Cinelli-Hazlett (2020) Robustness Values ($RV_{q=1}$) and Naive OLS vs Mundlak CRE Hausman confounding bias audit.

4. **Structural Search-Matching & Overpricing Equilibrium (`scm_nyc/search/`)**
   - [`pricing_equilibrium.py`](search/pricing_equilibrium.py): Downstream post-treatment collider system mapping initial overpricing $\delta_0 = \log(P_0 / R^*)$ to Price Cuts, Free-Month Concessions, Right-Censored Log-Normal AFT Days-on-Market, Competing-Risks Delisting Failure, and Expected Annual Landlord Revenue.

5. **Pearlian Counterfactual Engine, Interactive Atlas & Monograph (`scm_nyc/counterfactuals/`, `scm_nyc/report/`)**
   - [`engine.py`](counterfactuals/engine.py) & [`query.py`](counterfactuals/query.py): Level-2 `do(X=x)` interventions, Level-3 unit-level Abduction-Action-Prediction counterfactuals with Borough×Tier×Size×Post-WFH CATE switching and `--hood` M5a 2D SVC neighborhood slope + posterior uncertainty lookups.
   - [`build_visuals.py`](report/build_visuals.py), [`build_visuals_v3.py`](report/build_visuals_v3.py), [`build_visuals_v5.py`](report/build_visuals_v5.py), [`build_visuals_v6.py`](report/build_visuals_v6.py), [`write_monograph.py`](report/write_monograph.py) & [`write_monograph_v3.py`](report/write_monograph_v3.py): 16 interactive theme-aware HTML dashboards (including 6-surface 2D NYC SVC Atlas with posterior uncertainty) and full 19-section Technical Monograph.

## Reproducible Modal Execution & Counterfactual CLI

```bash
# 1. Iteration 2–4: 2L/3L SBC + Studies 1-9 + M2/M3/M4a/M4b + Fixed 3-Tier Panel-DML v4
ops/job light -m 1G -- uv run --extra modal modal run scm_nyc/modal_app.py --stage full_scm
ops/job light -m 1G -- uv run --extra modal modal run scm_nyc/modal_app_v3.py --stage all
ops/job light -m 1G -- uv run --extra modal modal run scm_nyc/modal_app_v4.py --stage all

# 2. Iteration 5–6: M5a (PLUTO+16SVC) + Studies 10-16 + Fair LGBM v4 + M6 & M7 Dynamic 3L SCM
ops/job light -m 1G -- uv run --extra modal modal run scm_nyc/modal_app_v5.py
ops/job light -m 1G -- uv run --extra modal modal run scm_nyc/modal_app_m6.py
ops/job light -m 1G -- uv run --extra modal modal run scm_nyc/modal_app_m7.py

# 3. Query Pearlian L2/L3 counterfactuals + M5a local neighborhood SVC slopes & uncertainty
ops/job light -m 1G -- uv run python -m scm_nyc.counterfactuals.query \
  --base-rent 4500 --boro MN --elevator 0 --bedrooms 2 --hood "Upper West Side" \
  --do in_unit_laundry_wb=1 --do south_exposure=1 --overprice 0.08
```
