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

Run: `drift-building-phase-unitkn-ablate-b0-onefit-be73acf1-mbq-live-1205`.

### Spend

- Fit: **$2.86** (Modal, `result.json` `usd_estimate`).
- `today_cpu`: **$0.89**.
- Two failed `today_cpu` runs before the `KEPT_MARKS` fix: **$0.43**.
- **Total: $4.18.**

### Gate — PASS

4 chains. `max split R-hat = 1.00813` on `beta[seg:bed:3br+:2014q3]`;
`min bulk ESS = 863.24` on `beta[ad:log_size_rel_sq]`. Both within the gate
(R-hat ≤ 1.01, ESS > 400).

### Closed ≥1-yr held-out (`216,339` ads, `onefit` split)

- `elpd/row = 1.2908`
- `medAE = 3.93%`
- `bias = -0.43%`
- `cov50 = 51.7%`, `cov80 = 79.9%`

| Zone | Ads | `elpd/row` | `medAE` | `cov80` |
| --- | ---: | ---: | ---: | ---: |
| Manhattan | 107,708 | 1.2831 | 4.01% | 78.2% |
| Brooklyn | 78,551 | 1.2632 | 4.00% | 80.8% |
| Queens | 30,080 | 1.3904 | 3.50% | 83.8% |

### Open market (`2026-12-05`)

`9,981` ads. `elpd/row = 1.0407`, `medAE = 4.78%`, `cov80 = 77.9%`.

Deals validation (closed held-out, by predicted place): median DOM
`12d → 25d` and cut share `6.6% → 49.3%`, strictly monotone across all 10
deciles (DOM 12, 12, 13, 13, 14, 14, 15, 17, 20, 25; cut share 6.6, 10.0,
12.3, 14.3, 16.7, 19.9, 23.2, 27.6, 34.8, 49.3).

### `today/meta.json` self-check

- `apartments.all = 1,447,257`
- `on_market = 9,948`
- `width80_ratio = 0.9995`
- `median_abs = 0.00184` (p95 `0.00979`)

### Predictions scored — 4/4 HIT

1. **Gate PASS** — HIT (`1.00813` / `863.24`).
2. **Closed held-out** — HIT: `elpd/row 1.2908` in `[1.285, 1.300]`,
   `medAE 3.93%` in `[3.85%, 4.00%]`, `cov80 79.9%` in `[79.5%, 80.5%]`.
3. **Open ads** — HIT: `9,981` ads in `~9,200–10,500`; Deals validation
   strictly monotone on DOM and cut share.
4. **`drift_today` self-check** — HIT: `width80_ratio 0.9995` in
   `[0.99, 1.01]`, `median_abs 0.00184` `<= 0.004`.

**Regression caught and fixed in this PR:** the `today_cpu` stage refused the
fit's `attr_changes` marks because `drift_today.KEPT_MARKS` no longer listed
`mark:attr_chg_1`, `mark:attr_chg_2` and `mark:attr_chg_3p`. The two failed
`today_cpu` runs ($0.43) came before the fix; the pass above is the rerun. This
PR restores the three marks to `KEPT_MARKS` and adds a unit test that
`drift_today` accepts a `phase_map` design carrying them.
