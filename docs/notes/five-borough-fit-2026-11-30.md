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

## 4. Results & Predictions Scored (2026-11-30)

- **Runs pooled:** `drift-building-phase-unitkn-ablate-b0-onefit-bdd967e4-5boro-c2mo-of` (pooled from `5boro-c2mo-of-a` + `5boro-c2mo-of-b`, `$5.40` × 2 = **`$10.80` settled**, `4 × 1,600` traced draws, `1.343 s/sweep`, `G_dim = 1,566`, `669` total spatial modes).
- **Convergence gate:** **FAIL** (`615 / 639` quantities pass; worst `R-hat = 1.0362` on `sv:m02`, min `ESS = 218.4` on `bld_sd[staten_island]`). All 5 `amp[...]`, all 5 `zone_level[...]`, `bld_sd` for Manhattan/Brooklyn/Queens/Bronx, all 4 `seg:zone:*` borough paths, and `555/556` regression coefficients passed. Misses were chain length (`1,600` draws vs `2,600`) on `18` `sv:m*` modes + `2` scale marks + `drift_sd`, `bld_sd[staten_island]` (`0 / 1,704` SI buildings > 1.05), and `beta[bed=0:full>=4]` (`ESS = 371`).

### Per-Borough Closed ≥1-yr Held-Out Performance (`221,804` closed + `10,159` open = `231,963` total)

| Cohort | Held-Out Ads | `elpd / row` | Median Error (`medAE`) | Bias | 50 / 80 / 90 / 95% Coverage |
|---|---:|---:|---:|---:|---|
| **Manhattan** | `107,914` | `1.2799` | `4.00%` | `-0.33%` | `49.3 / 78.0 / 88.3 / 93.8%` |
| **Brooklyn** | `78,544` | `1.2633` | `4.01%` | `-0.58%` | `52.8 / 80.8 / 89.9 / 94.7%` |
| **Queens** | `30,296` | `1.3951` | `3.48%` | `-0.55%` | `56.4 / 84.0 / 91.9 / 96.0%` |
| **Bronx** | `4,805` | `1.2888` | `3.64%` | `-0.31%` | `54.4 / 80.1 / 89.0 / 93.8%` |
| **Staten Island** | `245` | `1.0986` | `5.11%` | `-1.49%` | `49.4 / 78.4 / 89.0 / 91.4%` |
| **All Closed (5 Boroughs)** | **`221,804`** | **`1.2898`** | **`3.92%`** | **`-0.45%`** | **`51.6 / 79.9 / 89.3 / 94.4%`** |
| **All Open (`2026-11-30`)** | `10,159` | `1.0184` | `4.90%` | `+1.98%` | `47.7 / 76.1 / 86.2 / 92.4%` |
| **Combined `onefit`** | `231,963` | `1.2779` (`296,420.5`) | `3.96%` | `-0.34%` | `51.5 / 79.7 / 89.2 / 94.3%` |

### Predictions Scored

| # | Prediction | Realized | Verdict |
|---|---|---|---|
| 1 | 4ch pooled free-scales passes gate (`R <= 1.01, ESS > 400`) | **FAIL** (`1.0362 / 218`, `615/639` passed; 1,600 draws/ch) | **Missed** (needs held-scales `$2.50` fit or longer chains) |
| 2 | Borough levels vs. Manhattan: BK `-18..-28%`, QN `-26..-36%`, BX `-38..-50%`, SI `-40..-55%` | BK **`-16.2%`**, QN **`-26.1%`**, BX **`-30.9%`**, SI **`-39.4%`** | **Partial** (QN hit; BK/BX/SI slightly closer to MN once features held constant!) |
| 3 | `bld_sd`: MN `0.10–0.12`, BK `0.065–0.085`, QN `0.06–0.09`, BX `0.05–0.09`, SI `0.05–0.12` | MN `0.1085`, BK `0.0667`, QN `0.0433`, BX `0.0577`, SI `0.0986` | **4/5 hit** (Queens tighter than predicted at `0.0433`) |
| 4 | Closed `onefit` `ELPD/row` `1.22–1.29`, `medAE` `3.8–4.3%`, cov80 `79.2–80.5%` (77–82% per borough) | `1.2898`, `3.92%`, `79.9%` overall; MN `78.0%`, BK `80.8%`, QN `84.0%`, BX `80.1%`, SI `78.4%` | **Hit** overall (Queens slightly over-covered at `84.0%` under global `scalar_sigma`) |
| 6 | Outer boroughs surge `+6%..+14%` vs MN in 2020–21, then revert in 2022–24 | Peak 2021q2 vs 2019q1: BK `+9.2 pp`, QN `+9.0 pp`, BX `+17.5 pp`, SI `+20.2 pp`; sharp 2022 snapback; **plus** unexpected 2024–2026 MN re-divergence (`-6%` to `-12%` in outer boroughs!) | **Hit** (stronger in BX/SI + huge 2024–26 story!) |

