"""Unified Next-Generation NYC Rent Structural Causal Model (v2 / M8–M9).

Synthesizes:
  1. `scm_nyc` (Gemini): 5-borough MapPLUTO/urban/GTFS/school/street geospatial capital,
     exact architectural vertical stack/line hierarchy, 2D Manhattan-Grid anisotropic &
     16-SVC GPs, Pearlian L2/L3 counterfactuals, and 16 quasi-experimental studies.
  2. `rentfrontier` (`c2-monthly`): Exact continuous-time Unit OU + Student-t lasting level,
     Monthly Building AR(1) dynamic path, lease-phase mean & heteroskedastic variance,
     monthly anchored Matérn-3/2 stochastic volatility GP, strictly as-of `bedtext`, `layrng`,
     `attr_changes`, `sizefill.asof_size(same_bed_first=True)`, `textflags_v2`, and strict
     MCMC convergence gate (split R-hat <= 1.01, bulk ESS > 400).
  3. `rent_scm` (GPT): Strict UTC event-clock chronological filtering (opening vs. close+7d
     release), coherent discrete offer-lifecycle law (opening gross -> weekly path -> final
     gross & discrete concession package -> integer dollar-grid & RGB 1-year guideline
     formula -> latest net), return-rate selection bounds, reverse-time falsifications,
     and exact apples-to-apples benchmarks (81,050 Jul-Nov 2026, 2,660 Fold-9 transfer,
     and blind Dec 13 export arrivals).
"""
