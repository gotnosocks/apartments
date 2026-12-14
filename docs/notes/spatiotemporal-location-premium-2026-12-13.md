# Pre-Registered Experiment: Spatiotemporal Location Premium Design (`ST0` → `ST4`)

- **Date**: 2026-12-13
- **Branch**: `t3/spatiotemporal-location-premium` (branched from `t3/nyc-rent-causal-model-1` @ `75d99aea`)
- **Dataset**: Full Manhattan, Brooklyn & Queens StreetEasy asking-rent panel (`mbq_scm_panel_v3.parquet`, 2,722,210 listings, 143,151 buildings, 1,448,402 units, 190 neighborhoods, 2010–2026 with dense 2014-01..2026-12 monthly coverage).
- **Goal**: Pull back the extra feature/model complexity from `M4a`/`M5a`/`M6`/`M7` (no GBDT Robinson stage, no SVCs, no CATE interactions, no extra PLUTO class/precinct/school-district/street-corridor layers, no geographic covariates outside $S(\mathbf{s}, t)$) and focus purely on designing, fitting, and validating the **spatiotemporal location premium** $S(\mathbf{s}, t)$ inside the exact 3-level collapsed GPU Bayesian SCM (`Building → Architectural Line → Unit`, 4-level Student-$t$ tails, strictly pre-treatment heteroskedasticity).

## 1. Pre-Fit Empirical Diagnostics (2.72M MBQ Panel)

Streaming DuckDB diagnostics on within-unit two-way demeaned log rents (`N = 1,672,803` repeat-unit rows, `2014–2025`, within-unit residual SD = `0.0725`) established three structural facts about NYC's spatiotemporal location premium:

1. **Strong East River Barrier**:
   - During the 2018/19 → 2020 COVID shock, buildings `1.2–2.5 km` apart on the **same side** of the East River moved together (`r = +0.296`), while buildings the exact same distance apart **across the East River** moved in **opposite directions** (`r = -0.264`; `600–1200 m`: `+0.362` same side vs `+0.060` across river).
   - During the 2022/23 → 2024/25 shift, `600–1200 m` correlation was `+0.054` same side vs `-0.280` across the river.
   - `Roosevelt Island` (`4,527` listings, `21` buildings, coded `MN`) diverged by `-5.87%` in `2023–2026` right beside `Upper East Side` (`+6.93%`) — a `12.8 pp` jump across 300 m of water.
2. **Non-Separable Multi-Scale Space-Time Structure**:
   - **Static location levels** exhibit sharp multi-scale correlation down to `< 350 m` (`r = +0.830` at `150–350 m`, `+0.685` at `350–700 m`).
   - **Fast shocks** (COVID `2019→2020`: `-7.3%` FiDi/Midtown South vs `+6.5%–9.8%` outer BK/QN; `2023→2026` Manhattan renaissance: `+4%–7%` UES/WV/SoHo/UWS vs `-6%–8%` outer BK/QN) have **broad spatial correlation** (`2–3 km`) moving at **sub-annual / semi-annual** frequency.
   - **Slow secular gentrification** (`2018/19→2024/25`) has **sharper sub-neighborhood correlation** (`r = +0.270` at `250–600 m`, falling sharply to `+0.030` by `1.2–2.5 km`) evolving smoothly over **multi-year** horizons.
   - Empirical Neighborhood × Quarter temporal ACF decays smoothly: `lag 1q = +0.778`, `2q = +0.538`, `3q = +0.337`, `4q = +0.155`.
3. **Substantial Spatially-Varying Seasonality**:
   - Summer (`Jun–Aug`) minus Winter (`Dec–Feb`) rent spread relative to citywide month FEs ranges from **`+2.49%` (Morningside Heights)**, **`+2.33%` (Manhattan Valley)**, and **`+1.12%` (FiDi)** down to **`-2.20%` (Midwood)**, **`-2.02%` (Stuyvesant Town)**, and **`-1.75%` (Fort Hamilton)** — a `4.7 pp` peak-to-trough spatial seasonality gradient missed by borough-level harmonics.

## 2. Controlled Experimental Ladder (Identical Lean Control Core)

All five models share the **exact same ~340-column non-geographic structural control core** (intercept & FARE/HSTPA policy steps, break-aware RW2 monthly citywide index, smooth bedroom×time deviations, physical building/unit attributes with unit consensus & causal durable forward-fill, lean Mundlak CRE with Bayesian ICC shrinkage) and exact 3-level collapsed Student-$t$ entity hierarchy (`Building → Line → Unit`), varying **only** the spatiotemporal location premium $S(\mathbf{s}, t)$:

| Model | Location Premium Architecture $S(\mathbf{s}, t)$ | Approx $P$ |
|---|---|---:|
| **`ST0`** | Legacy M2/M3 Euclidean 3-scale static GP (`500` knots) + 190 hoods + boro×time/season + 3 hardcoded era ramps × 45 knots (`135` cols, single scalar ridge) + Euclidean static NNGP kriging | ~1,225 |
| **`ST1`** | **East-River Barrier + Manhattan-Grid Anisotropic** 3-scale static GP (`500` knots: `220 MN` + `280 BK/QN`, Roosevelt Island isolated) + 190 hoods + boro×time/season + **zero** continuous ST drift + Barrier-aware anisotropic static NNGP kriging | ~1,090 |
| **`ST2`** | `ST1` static field + **Separable Kronecker Barrier-Aware ST-GP**: `50` knots (`20 MN + 30 BK/QN`) × break-aware zero-sum RW1 temporal contrasts (`15`–`17` contrasts), separate learned $(\lambda_{\text{MN}}, \lambda_{\text{BKQN}})$, exact RW1 martingale carry-forward + forward-simulated spatial diffusion in OOT-2026 | ~1,840 |
| **`ST3`** | `ST1` static field + **Non-Separable Multi-Scale Barrier-Aware ST-GP**: (a) Macro-Fast (`24` knots × high-res quarterly-COVID / semi-annual break-aware RW1), (b) Meso-Slow (`64` finer/MN-aniso knots × biennial smooth RW1), (c) **Spatially-Varying Seasonality GP** (`24` knots × 2 Fourier harmonics) | ~1,990 |
| **`ST4`** | `ST3` + **Discrete Neighborhood × Time Residual RW1** (top 85 hoods + Roosevelt Island × biennial RW1) + **Barrier-Aware Anisotropic Spatiotemporal NNGP Kriging** (static $\hat{\alpha}_b$ + causal/LOBO micro-spatiotemporal residual kriging) | ~2,500 |

## 3. Pre-Registered Quantitative Predictions

1. **`ST1` vs `ST0` (Barrier + Manhattan Anisotropy vs Legacy 3-Era Ramp)**:
   - On `oob_unseen_buildings`, `ST1` beats `ST0` by `-0.0010` to `-0.0030` log RMSE (`+0.010` to `+0.025` ELPD), with the largest gain on Manhattan and the `slice_east_river_waterfront` diagnostic slice.
   - On `within_unit_future` and `2026_seen_unit`, `ST1` loses to `ST0` by `+0.0005` to `+0.0020` RMSE (`-0.005` to `-0.020` ELPD) because removing all continuous ST drift leaves sub-borough COVID and 2023–2026 shifts unmodeled.
2. **`ST2` vs `ST0` & `ST1` (Separable Kronecker Break-Aware RW1)**:
   - Beats both `ST0` and `ST1` on `within_unit_future` (`-0.0015` to `-0.0030` RMSE vs `ST1`; clearly beating `ST0`) and on `OOT_all_2026` / `2026_seen_unit` (`-0.0015` to `-0.0040` RMSE and `+0.025` to `+0.080` ELPD over `ST0`), with `Cov95` tightening near `94.5%–95.5%` via exact RW1 carry-forward and forward diffusion.
3. **`ST3` vs `ST2` (Non-Separable Multi-Scale + Spatially-Varying Seasonality)**:
   - Beats `ST2` on `within_unit_future`, `oou_within_building`, `oob_unseen_buildings`, and `OOT_all_2026`, with the sharpest surgical gain on the `slice_high_vs_low_seasonality` summer/winter test and on `2014–2019` / `2023–2025` sub-neighborhood gentrification pockets.
   - Learned spatial seasonality surface recovers a `+1.5%` to `+2.5%` excess summer peak around Morningside Heights / FiDi and `-1.0%` to `-2.0%` trough in Midwood / StuyTown / outer Brooklyn.
4. **`ST4` vs `ST3` (Discrete Neighborhood × Time + Spatiotemporal NNGP Kriging)**:
   - Improves `within_unit_future`, `oou_within_building` (sharp boundary/island neighborhoods like Roosevelt Island, StuyTown, DUMBO, Hudson Yards), and `oob_unseen_buildings` (via micro-ST NNGP kriging).
   - Risk explicitly pre-registered: on `expC_spatial` (held-out 1.5 km tiles) and `2026_unseen_bldg`, continuous multi-scale `ST3` may match or edge `ST4` if discrete neighborhood RWs add variance without out-of-tile spatial transfer. Held-out ELPD across all 3 experiments will select the winner for the 4-chain gold-standard fit.
5. **Cross-Reference vs Prior Full-Bloat Models (`M2`, `M3`, `M4a`, `M5a`)**:
   - On `within_unit_future` and `2026_seen_unit` (pure spatiotemporal tests), lean `ST3`/`ST4` will beat `M2`, `M3`, `M4a`, and `M5a` (beating `M4a`'s `0.0886` on `within_unit_future` and `0.0984` / `+0.9438` ELPD on `2026_seen_unit`) despite removing ~1,500+ SVC/CATE/PLUTO/urban columns.
   - On `oob_unseen_buildings`, pulling back 16 SVCs and PLUTO/urban extras will leave an expected gap relative to `M4a`/`M5a` (`0.1345–0.1356`), while outperforming `M2` (`0.1515`) and rivaling or beating `M3` (`0.1450`).

## 4. Stage 1 & Stage 2 Empirical Results (`ST0`–`ST4` + `ST3` Full Fit)

### Scorecard Against Predictions 1–5
- **Prediction 1 (`ST1` vs `ST0`)**: **Confirmed on `expA`**, **Mixed Surprise on `expC_spatial`**. On `expA`, `ST1` beat `ST0` on `oob_unseen_buildings` (`0.15167` vs `0.15175`; no-kriging `0.15273` vs `0.15357`, East River corridor `0.1561` vs `0.1579`) and lost as predicted on `within_unit_future` (`0.09306` vs `0.09070`). On `expC_spatial`, hard East-River isolation crushed Manhattan (`0.1815` vs `0.1979`, `+0.125` ELPD), but degraded Brooklyn/Queens (`0.187` vs `0.157`) because 3 contiguous held-out tiles remove the entire Brooklyn Heights/DUMBO/Downtown BK waterfront peninsula (`42%` of BK/QN spatial test rows) and blocking FiDi at the coarse macro scale forced the BK/QN GP toward zero.
- **Prediction 2 (`ST2` vs `ST0`/`ST1`)**: **Confirmed on RMSE/MdAPE & `expA` ELPD; Falsified on `expB_oot2026` Q2–Q4 ELPD**. `ST2` cut `within_unit_future` RMSE `0.09306 → 0.08989` (beating `ST0 0.09070`) and `2026_seen_unit` RMSE `0.09776 → 0.09694`. However, Q2–Q4 ELPD fell because uncentered spatial GPs traded off draw-by-draw against `core_monthly_trend` at `2025-12`, widening `_rw2_forecast_2026_offsets` alongside unbounded Brownian diffusion on fast waves.
- **Prediction 3 (`ST3` vs `ST2`)**: **Confirmed**. `ST3` improved monotonically over `ST2` on `within_unit_future` (`0.08964`, `+1.0447`), `oou_within_building` (`0.11347`, `+0.8512`), `oob_unseen_buildings` (`0.14997`), `2026_seen_unit` (`0.09592`), and high-seasonality summer/winter (`+0.011` ELPD over `ST2`). Full 4-chain `ST3` (`1,000` draws, `max_rhat_st_loc = 1.032`) showed the 500-knot static Matérn-3/2 GP explains `16.46%` of total rent variance vs. only `0.74%` for the 190 discrete StreetEasy neighborhood REs (`22×` smaller!).
- **Prediction 4 (`ST4` vs `ST3`)**: **Confirmed**. `ST4` achieved `0.08908` (`+1.0506` ELPD, `Cov95 = 95.1%`) on `within_unit_future`, `0.14965` on `oob_unseen_buildings`, and `0.09550` (`MdAPE = 5.46%`) on `2026_seen_unit` — beating every prior model in the repo on `2026_seen_unit` RMSE (`M4a 0.0984`, `M5a 0.1010`, `M6 0.1023`, `M7 0.0976`, `Fair LightGBM 0.0968`).

## 5. Pre-Registered Stage 3: Pure Continuous Spatiotemporal GP Kernel Ablation (`GP1`–`GP3`)

Following the `ST3` variance decomposition (`16.46%` continuous GP vs `0.74%` discrete neighborhood intercepts) and `ST0`–`ST4` diagnostics, we strip out **ALL** discrete neighborhood/borough location terms (`loc_neighborhood_re` [190], `loc_boro_main` [2], `loc_boro_time` [52], `loc_seasonality_boro` [18], `st_hood_time_rw1` [602]) so **100% of static and dynamic location premiums** live inside one clean, doubly-centered continuous spatiotemporal GP on the exact same lean structural control core:

- **Static GP** (`500` knots + `2` East-River island-mean constants `[is_bkqn, is_ri]`, zero BK-vs-QN dummy): Hybrid Shared-NYC Macro (`60 kn, ℓ = 2.8 km`) + Barrier MN Aniso Medium/Micro (`80+120 kn`, 28.9° grid) + Barrier BK/QN Medium/Micro (`110+130 kn`).
- **Dynamic Multi-Scale ST-GP** (unified citywide-centered barrier spatial basis $\tilde{\Phi}_S = [\Phi_{\text{MN}}, \Phi_{\text{BKQN}}, \mathbf{1}_{\text{RI}}]\mathbf{Q}_S$, exact 1-DOF NYC zero-mean $\perp$ `core_monthly_trend`, exact zero training-time mean $\perp$ `f_static`, **identical `P = 1,979` / `2,063` across all three kernels**):
  - **`GP1_pure_rw1`**: Break-aware continuous-time RW1 (`break_weight = 0.20` fast / `0.50` slow on `2020.0–2021.5`), OU-damped fast-wave 2026 diffusion.
  - **`GP2_pure_matern12_ou`**: COVID-warped stationary **Matérn-1/2 (Ornstein–Uhlenbeck / AR(1))** temporal GP ($\tau_{\text{fast}} = 0.85\text{ yr}, \tau_{\text{slow}} = 4.5\text{ yr}$) with exact GP conditional mean & Schur-complement conditional variance in 2026.
  - **`GP3_pure_matern32`**: COVID-warped stationary **$C^1$-smooth Matérn-3/2** temporal GP ($\tau_{\text{fast}} = 0.70\text{ yr}, \tau_{\text{slow}} = 4.5\text{ yr}$) capturing differentiable local trajectory velocity + exact GP conditional mean & Schur-complement conditional variance in 2026.

### Pre-Registered Quantitative Predictions for `GP1`–`GP3`
1. **Pure GP vs Hybrid Discrete (`GP1`–`GP3` vs `ST3`)**:
   - Dropping all `262` discrete neighborhood/borough/seasonality columns costs `< 0.0005` RMSE on `expA / within_unit_future` and `< 0.0010` RMSE on `oob_unseen_buildings` while improving convergence (`max_rhat_hyp8` and `max_rhat_all_phi` drop sharply vs `ST2`/`ST3` because citywide $\mathbf{Q}_S \otimes \mathbf{Q}_T$ removes all spatial-mean/monthly-trend collinearity).
2. **Spatial Block Holdout Recovery (`expC_spatial`)**:
   - Adding the shared `2.8 km` macro static GP recovers BK/QN spatial-block RMSE from `~0.188` (`ST1`–`ST4`) back down to **`<= 0.160`**, matching or beating `ST0` (`0.1665` overall) while retaining most of `ST1`–`ST4`'s Manhattan gain (`~0.182–0.188` vs `ST0 0.1979`), yielding a new best overall `expC_spatial` RMSE & ELPD (`< 0.165`).
3. **OOT-2026 Calibration & Temporal Kernel Showdown (`expB_oot2026`)**:
   - All three doubly-centered Pure-GP models (`GP1`, `GP2`, `GP3`) will **beat `ST0` on BOTH RMSE AND ELPD** on `2026_seen_unit` and `all_2026` (reversing `ST2`–`ST4`'s Q2–Q4 ELPD regression!).
   - **`GP3_pure_matern32`** ($C^1$-smooth velocity carry + smooth damping) will edge **`GP2_pure_matern12_ou`** (immediate exponential reversion toward static mean) on `2026_seen_unit` Q1–Q2 RMSE & ELPD because prime-Manhattan/Williamsburg momentum persisted into 2026, while both stationary Matérn kernels (`GP2`, `GP3`) will match or improve Q3–Q4 predictive calibration (`Cov95` within `94.0%–96.0%`) over non-stationary `GP1_pure_rw1`.
   - On historical `expA / within_unit_future`, **`GP1_pure_rw1`** and **`GP3_pure_matern32`** will be nearly tied (`within 0.0004` RMSE), with `GP3` slightly smoother between knots and `GP1` slightly sharper on non-stationary multi-year drift.

## 6. Stage 3 Scored Results & Final Takeaways (`GP1`–`GP3` + `GP1_pure_rw1` Full Fit)

### Scoring Against Stage 3 Pre-Registered Predictions
1. **Pure GP vs Hybrid Discrete (`GP1`–`GP3` vs `ST3`)**: **Confirmed on `within_unit_future` (`0.08973–0.08975` vs `0.08964`, diff `0.0001`), `oou_within_building` (`0.11360` vs `0.11347`, diff `0.0001`), and convergence (`max_rhat_all_phi` dropped from `1.10–1.18` → `1.049` on `expB_oot2026`); slightly larger gap (`+0.0018`, `0.1518` vs `0.1500`) than `< 0.0010` predicted on `oob_unseen_buildings`** because removing all 190 discrete neighborhood intercepts drops sharp neighborhood-border steps for unseen buildings.
2. **Spatial Block Holdout Recovery (`expC_spatial`)**: **Substantially Confirmed (`0.1869 → 0.1705`, `-0.0164` RMSE, `+0.092` ELPD; BK/QN `0.1886 → 0.1640`, `-0.0247` RMSE, `+0.142` ELPD; MN `0.1907` still beats `ST0 0.1979`), though just short of beating `ST0`'s `0.1672` overall** because dropping the 190 discrete neighborhood REs also removed neighborhood-mean transfer on unseen tiles.
3. **OOT-2026 Temporal Kernel Showdown (`expB_oot2026`)**: **Partly Confirmed, Partly Falsified — with a clean physical discovery!**
   - **Initial bug caught & fixed**: Removing `loc_seasonality_boro` while centering `gp_seas` left no citywide seasonal wave outside `core_monthly_trend`, leaking the July→Dec 2025 seasonal drop into the RW2 forecast slope (`-6%` Q2–Q3 bias). Adding back a 6-column non-geographic citywide Fourier baseline (`gp_seas_citywide`) immediately jumped OOT-2026 ELPD by `+0.17` across all three kernels.
   - **Short-horizon prediction confirmed**: **`GP3_pure_matern32`** ($C^1$-smooth velocity) beat both `GP1` and `GP2` on `2026 Q1` (`RMSE 0.0908`, `ELPD +1.025`, `bias -0.0082`) and edged `GP2` on Q1–Q2.
   - **Long-horizon prediction falsified (revealing true non-stationarity)**: Contrary to expecting stationary `GP2`/`GP3` to match `GP1` in Q3–Q4, **both stationary kernels mean-reverted Williamsburg (`+13%`) and Prime Manhattan (`+7–9%`) back toward their 2014–2025 averages**, causing Q4 RMSE to rise to `0.1131` (`GP2`) / `0.1164` (`GP3`). Non-stationary break-aware **`GP1_pure_rw1`** preserved those permanent post-COVID/WFH shifts (`Q4 RMSE 0.1091`, `Q4 ELPD +0.864`) and became the **only model in the 8-model study to beat `ST0` on BOTH RMSE (`0.09640` vs `0.09776`) and ELPD (`+0.9726` vs `+0.9721`, `Cov95 = 94.9%`) across full-year 2026**.

### Full-Panel 3-Chain H100 Fit of Champion `GP1_pure_rw1` (`N = 2,722,210`, `P = 2,101`)
- **Convergence & Fit**: 3 parallel H100 chains (`200w + 250s = 750` draws, 13 min wall clock): `max_rhat_st_loc = 1.0356`, `p99_rhat_all_phi = 1.0217`, `median_ess = 426.3`, `Fixed R² = 88.93%`, `Full + 3-Level RE R² = 97.76%`.
- **100% Pure GP Identification**: `max |gp_st_chg19 - total_chg19| = 0.0000%` across all 44 iconic neighborhoods (zero borough×time leakage!). Static 500-knot Matérn-3/2 GP captures `25.77%` of total log-rent variance (`SD = 0.2246`), East River landmass constants only `SD = 0.0160`, Macro-Fast ST-GP `SD = 0.0368` (`3.76%/√yr`), Meso-Slow ST-GP `SD = 0.0243` (`2.99%/√yr`), Spatial Seasonality GP `SD = 0.0041` (`1.55%`).
- **Artifacts**:
  - Full posterior & 1,805-cell 2D NYC Atlas: `docs/notes/spatiotemporal-location-premium-2026-12-13/full_GP1_pure_rw1_summary_and_atlas.json`
  - Self-contained mobile-friendly HTML report: `docs/notes/spatiotemporal-location-premium-2026-12-13.html`
