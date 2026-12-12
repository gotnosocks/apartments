"""Inspect a failed convergence diagnostic, without reading predictions or held-out rents."""

import csv
import json
import numpy as np
from pathlib import Path
import duckdb

from audit import FIT, compare

HERE = Path(__file__).resolve().parent
TERM = "seg:bed:3br+:2014q3"


def inspect(path):
    r = json.loads((path / "result.json").read_text())
    q = r["diagnostics"]["per_quantity"]
    k = "beta[" + TERM + "]"
    spec = q[k]
    with np.load(path / "posterior.npz") as z:
        x = z["trace/beta"][:, :, list(z["names"]).index(TERM)]
        assert x.shape == (4, 1500)
        out = dict(
            run=path.name,
            passed=r["diagnostics"]["passes"],
            monitoring=len(q),
            over_limit=sum(s["rhat"] > 1.01 for s in q.values()),
            term_rhat=spec["rhat"],
            term_ess=spec["ess"],
            max_rhat=r["diagnostics"]["max_rhat"],
            min_ess=r["diagnostics"]["min_ess"],
            chains_mean=float(x.mean()),
            chains_sd=float(x.std()),
            chain_spread=float(np.ptp(x.mean(axis=1))),
            split_spread=float(np.ptp(x.reshape(8, -1).mean(axis=1))),
            lag1=float(np.mean([np.corrcoef(v[1:], v[:-1])[0, 1] for v in x])),
        )
    print(
        path.name[-16:],
        out["term_rhat"],
        out["max_rhat"],
        out["over_limit"],
        out["lag1"],
    )
    return out


def populations():
    r = json.loads((FIT / "result.json").read_text())
    with (
        np.load(FIT / "posterior.npz") as z,
        np.load(compare.BASE / "posterior.npz") as ref,
    ):
        held = z["heldout"]
        assert np.array_equal(held, ref["heldout"])
    assert r["sizes"]["coefficients"] == 443
    assert r["phase"]["factor_rows"]["mark:changed_counts"] == 313681
    with duckdb.connect(config=compare.DB) as c:
        c.sql("set timezone='UTC'")
        c.register("split", dict(pos=np.arange(len(held)), held=held))
        # Use the ordered parquet row number and exclude all test records before profiling.
        c.sql(f"""create temp table training as
          select listing_id,building,onefit_reference_unit_id as original, price_at::date as day,
             bedrooms,full_baths,latest_ask,bed_text_fewer,shared_space_v2,
             coalesce(min(bedrooms) over w <> max(bedrooms) over w,false) as divided
          from read_parquet('{r["dataset"]}/rows.parquet',file_row_number=true)
          join split on file_row_number=pos where not held
          window w as (partition by building,onefit_reference_unit_id)""")
        assert c.sql("select count(*) from training").fetchone() == (2492898,)
        # Calendar knots have support on both sides. Other bedroom groups also enter the centered design.
        c.sql(f"""copy (with knots as (select unnest(generate_series(date '2014-01-01',date '2026-10-01',interval 3 month))::date as knot),
        weighted as (select *,case when day<knot then 1-(knot-day)/ (knot-(knot-interval '3 months')::date)
                          else 1-(day-knot)/ ((knot+interval '3 months')::date-knot) end as weight
               from training join knots on day>(knot-interval '3 months') and day<(knot+interval '3 months'))
        select knot,bedrooms>=3 as large,count(*) as n, count(distinct building) as buildings,
           round(sum(weight),2) as mass,countif(divided) as divided,
           countif(bed_text_fewer) as fewer,countif(shared_space_v2) as shared,
           countif(bedrooms>=6) as six_plus,countif(full_baths=0) as no_full,
           quantile_cont(latest_ask,0.01) p01,median(latest_ask) p50,quantile_cont(latest_ask,0.99) p99
        from weighted group by all order by knot,large) to '{HERE}/support.csv' (header)""")
        print(
            c.sql(f"""select * from '{HERE}/support.csv' where large and knot in
            (date '2014-04-01',date '2014-07-01',date '2014-10-01',date '2015-07-01')""").fetchall()
        )


if __name__ == "__main__":
    populations()
    prior = (
        compare.BASE.parent
        / "drift-building-phase-unitkn-ablate-b0-onefit-be73acf1-mbq-live-1205"
    )
    rows = [inspect(path) for path in [prior, compare.BASE, compare.FIT, FIT]]
    with (HERE / "diagnostics.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
