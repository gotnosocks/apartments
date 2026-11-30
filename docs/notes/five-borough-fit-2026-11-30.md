# Five-Borough Whole-City Expansion — Pre-Fit Predictions (2026-11-30)

Committed before launching the first full five-borough NYC fit on Modal (`CLAUDE.md`).

## 1. Backfill & Dataset Summary

Completed full-city StreetEasy GraphQL backfill across all six previously uncovered NYC regions (`$8.19` total Oxylabs spend, `0` truncated bands, `0` unanswered slices, `987,455` newly exported ads, `89,157` newly exported buildings):

| Region | Hits | Buildings | Units | Oxylabs $ |
|---|---:|---:|---:|---:|
| `staten-island` | `5,166` | `2,015` | `3,792` | `$0.03` |
| `manhattan-upper` | `194,858` | `6,409` | `83,758` | `$2.28` |
| `queens-west` | `377,413` | `29,748` | `202,704` | `$3.58` |
| `queens-east` | `73,031` | `12,129` | `46,017` | `$0.39` |
| `brooklyn-south-east` | `303,338` | `31,424` | `176,766` | `$1.52` |
| `bronx` | `76,217` | `7,429` | `45,948` | `$0.39` |
| **Total new backfill** | **`1,030,023`** | **`89,154`** | **`558,985`** | **`$8.19`** |

- **Pipeline build:** `rows-dc38d9cca90b89ee.parquet` (`2,861,416` rows), `ads-4cd239ed79e1ef33.parquet` (`3,216,934` ads), `records-93e32f43a75e7ecc.parquet` (`3,351,070` records).
- **Five-borough external snapshots:**
  - Registry: `/data1/apartments/external/registry/20261130-729ec57-5boro-full-extend/registry.parquet` (`159,379` NYC buildings, `100.00%` located, `0` unplaced: `158,966` local DuckDB `buildings.lots` + `413/413` NYC GeoSearch).
  - MapPLUTO (`26v2`): `/data1/apartments/external/pluto/20261130-729ec57-5boro-full/pluto.parquet` (`153,191` lots).
  - Footprints: `/data1/apartments/external/footprints/20261130-729ec57-5boro-full/footprints.parquet` (`193,174` footprints).
  - LPC Landmarks: `/data1/apartments/external/lpc/20261130-729ec57-5boro-full/lpc.parquet` (`19,936` rows).
- **Market dataset:** `/data1/apartments/frontier/datasets/b0-dc38d9cca90b89ee-alldata-dense-nyc-market-bedtext-textflags` (scoring day `2026-11-30`, `344` set aside):

| Borough | Fit-Ready Ads | Buildings | Units | Open (`2026-11-30`) | HSGP Lengthscale & Modes (99.5% radial) |
|---|---:|---:|---:|---:|---|
| **Manhattan** | `1,278,706` | `28,107` | `571,638` | `4,568` | `1.00 km` / `111` modes |
| **Brooklyn** | `1,046,325` | `75,857` | `624,990` | `3,225` | `1.25 km` / `190` modes |
| **Queens** | `391,098` | `39,054` | `249,414` | `1,837` | `1.75 km` / `230` modes |
| **Bronx** | `67,222` | `7,075` | `45,986` | `483` | `1.50 km` / `98` modes |
| **Staten Island** | `4,349` | `1,704` | `3,678` | `46` | `2.50 km` / `51` modes |
| **All 5 Boroughs** | **`2,787,700`** | **`151,797`** | **`1,495,706`** | **`10,159`** | **`680` total modes** (vs `2,675` in 2-zone) |

## 2. Planned Fit Configuration & Cost Estimate

- **Model:** `drift-building-phase-unitkn-ablate` (`--split onefit`, `--level-dof 4`)
- **Variant:** `layrng,size,sv_gp_mo,marks,seg_add,floor_poly,ad_core,scalar_sigma,biweekly_walk,attr_changes,bld_monthly,textflags_v2,five_zones,fast_scales_p7,slow_trim,seg_slow`
- **Container plan (pooled 4 chains):** `2× H200 --large --lean`, `2 × (300 + 2,600) k=10` per container (seeds `1` and `2`), pooled via `rentfrontier.drift_pool`.
- **Estimated Modal spend:** `~$9.50–$11.50` for the 2-container free-scales 5-borough base fit (`~$1.20` additional for 5-borough `today.parquet` over `1.50M` apartments once the fit passes the gate). Subsequent weekly 5-borough held-scales refreshes will run in `1× H200` for `~$2.50–$3.50`.

## 3. Pre-Fit Quantitative Predictions

1. **Convergence gate:** Pooled 4 chains pass (`max split R-hat <= 1.01`, `min bulk ESS > 400`) on all traced scalars, 5-zone `amp`/`bld_sd`/`zone_level`, and coefficients. *Primary risk:* `bld_sd[queens]` or `bld_sd[brooklyn]` if uncleaned outer-borough studio/placeholder clusters behave like the Nov 10 outer-borough outliers, or slower mixing on `seg:zone:staten_island:*` given `4,349` rows.
2. **Per-borough rent levels vs. Manhattan (`borough_vs_manhattan_pct`, holding apartment & building features constant):**
   - Brooklyn: `-18%` to `-28%`
   - Queens: `-26%` to `-36%`
   - Bronx: `-38%` to `-50%`
   - Staten Island: `-40%` to `-55%`
3. **Per-borough building spreads (`bld_sd`):**
   - Manhattan `0.10–0.12`, Brooklyn `0.065–0.085`, Queens `0.06–0.09`, Bronx `0.05–0.09`, Staten Island `0.05–0.12`.
4. **Closed `onefit` held-out performance (≥1-yr closed ads across all 5 boroughs):**
   - `ELPD/row`: `1.22` to `1.29`
   - Median absolute error: `3.8%` to `4.3%`
   - 80% interval coverage: `79.2%` to `80.5%` overall, and within `77%–82%` in each of Manhattan, Brooklyn, Queens, and Bronx individually.
5. **Closed-heldout Deals validation:** Strictly monotone DOM and cut-share gradients across score tenths (bottom tenth median DOM `<= 14d`, cut share `<= 8%`; top tenth median DOM `>= 26d`, cut share `>= 50%`).
6. **Borough-vs-Manhattan temporal divergence (`seg:zone:*`):** Brooklyn, Queens, and Bronx rise `+6%` to `+14%` relative to Manhattan during 2020–2021 (COVID flight from Manhattan), then partially revert in 2022–2024 as Manhattan rebounds.

## 4. Results (To Be Scored After Fit Lands)

*Pending Modal budget approval and fit completion.*
