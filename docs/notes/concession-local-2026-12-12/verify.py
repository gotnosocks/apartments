"""Independent arithmetic check on extracted pairs and a fixed-discount sensitivity test."""

import json
import math
from collections import defaultdict
from statistics import fmean
import duckdb
from check import setup, ROOT, summarize

with duckdb.connect(config={"threads": 2, "memory_limit": "1200MB"}) as db:
    setup(db)
    records = defaultdict(list)
    for b, i, unit, y, age, p, n, fast, prior in db.sql("""
        select c.building,c.listing_id,t.split_unit,c.actual,c.age,c.price,c.net,c.rapid,c.prior_id
        from comps c join targets t using(listing_id)
        where c.cohort=11 order by c.listing_id,c.prior_id
    """).fetchall():
        records[b, i, unit, y].append((age, p, n, fast, prior))
    rows = []
    full = []
    units = set()
    used = set()
    for (b, i, unit, y), pairs in records.items():
        if not any(t[3] for t in pairs):
            continue

        def estimate(method):
            costs, weights = [], []
            for age, p, n, fast, prior in pairs:
                if fast:
                    if method == "skip":
                        continue
                    if method == "offer":
                        p = n
                    if method == "fixed":
                        p *= 11 / 12
                costs.append(math.log(p))
                weights.append(0.5 ** (age / 90))
            return math.exp(fmean(costs, weights=weights)) if costs else None

        base, net, skip, fixed = map(estimate, ("base", "offer", "skip", "fixed"))
        full.append((b, y, base, net, fixed))
        if skip is None:
            continue
        units.add((b, unit))
        used.update(prior for age, p, n, fast, prior in pairs if fast)
        rows.append((b, y, base, net, skip, fixed))
    out = json.loads((ROOT / "results.json").read_text())["11_rapid_90"]
    assert len(full) == out["exposed"] and len(rows) == out["common"]["n"]
    for idx, key in enumerate(("baseline", "restored", "omitted"), 2):
        assert (
            abs(
                fmean(abs(row[idx] - row[1]) for row in rows)
                - out["common"][key]["mae"]
            )
            < 1e-7
        )
    assert (
        abs(
            fmean(abs(n - y) - abs(p - y) for _, y, p, n, _ in full)
            - out["all_exposed_delta_mae"]
        )
        < 1e-7
    )
    results = dict(
        distinct_test_units=len(units),
        distinct_affected_comparables=len(used),
        all_exposed=summarize(full),
        common_fixed_vs_exact=summarize(
            [(b, y, fixed, net, skip) for b, y, base, net, skip, fixed in rows]
        ),
        definitions={
            "all_exposed": "baseline is current price, restored uses earlier net, fixed applies one free month on twelve to flagged comparables",
            "common_fixed_vs_exact": "baseline is fixed 1/12 discount on flagged comparables, restored uses earlier net, omitted excludes flagged comparables",
        },
    )
    results["all_exposed"]["fixed"] = results["all_exposed"].pop("omitted")
    (ROOT / "checks.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
