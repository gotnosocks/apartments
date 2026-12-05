# MBQ Held-Scales Live Refresh — Pre-Fit Predictions (2026-12-05)

Committed before launching today's live MBQ refresh fit on Modal (`CLAUDE.md`).

## 1. Target Dataset

- **Dataset:** `/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-alldata-dense-nyc-mbq-market-bedtext-textflags` (`rows-46c28a792e87f72e.parquet`).
- **Scoring day:** `2026-12-05`.
- **Cohorts:** Manhattan + Brooklyn + Queens (`mbq_zones`, `~97.4%` of all NYC rental ads), closed `onefit` held-out ads (≥1 yr) plus today's open-market ads.

## 2. Model & Run Plan

- **Run name / label:** `mbq-live-1205`.
- **Model:** `drift-building-phase-unitkn-ablate`.
- **Split / dof:** `--split onefit --level-dof 4`.
- **Held scales:** `--scales-fixed mbq-c2mo-all` (new set below).
- **Variant:** `--variant layrng,size,sv_gp_mo,marks,seg_add,floor_poly,ad_core,scalar_sigma,biweekly_walk,attr_changes,bld_monthly,textflags_v2,mbq_zones,slow_trim,seg_slow`.
- **Shape:** `1× H200 --large --lean`, `4 × (150 + 1,500) k=12` independent dispersed starts (no `em_warm`). Estimated cost `~$2.00–$2.60`, plus `today_cpu` `~$1.20` after gate pass.

### Held-Scales Pools Added (`frontier/src/rentfrontier/drift_scales.py`)

Both sets are the exact posterior means of the converged 6-chain free-scales MBQ run
`drift-building-phase-unitkn-ablate-b0-onefit-87c5f49a-mbq-c2mo-of` (gate PASS: `max split
R-hat = 1.00607`, `min bulk ESS = 1,568.6`; `444` kept draws across 6 chains):

- `"mbq-c2mo"` — `nu`, `sigma[4]`, `unit_sd`, `drift_sd`, `drift_tau`, `bld_sd[3]`
  (Manhattan, Brooklyn, Queens), `building_ar_sd`, `building_ar_rho`, `tau`,
  `phase_scale[39]`. Verified to match `drift_scales.resolve(<run dir>)` exactly.
- `"mbq-c2mo-all"` — `**SETS["mbq-c2mo"]` plus `amp[3]`, `gp_amp[5]`, `gp_ls[5]`.

## 3. Pre-Fit Quantitative Predictions

1. **Official 4-chain convergence gate:** **PASS** — `max split R-hat <= 1.010` and
   `min bulk ESS > 400` on every scalar and coefficient.
2. **Closed ≥1-yr held-out performance:** `elpd/row` in `[1.285, 1.300]`, `medAE` in
   `[3.85%, 4.00%]`, 80% coverage in `[79.5%, 80.5%]`.
3. **Open-market (`2026-12-05`) ads:** count `~9,200–10,500` across Manhattan, Brooklyn and
   Queens; closed-heldout Deals validation strictly monotone (`Spearman >= 0.95` on DOM and
   cut share).
4. **`drift_today` self-check:** `width80_ratio` in `[0.99, 1.01]`, `median_abs` gap
   `<= 0.004`.

## 4. Results & Predictions Scored

_(To be filled once the fit and `today_cpu` pass land.)_
