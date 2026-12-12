"""Price-invariant training eligibility on fixed pre-split histories. No new prices."""

from pathlib import Path
import duckdb
from replay import DB, OUT, DATA, inputs


def endpoint(c, name, split, *, mode, perturb=False):
    if split not in ("original", "replication"):
        raise ValueError("unregistered split")
    own = f"if(t.{split},t.first_ask*1.5,t.first_ask)" if perturb else "t.first_ask"
    peer = {
        "low": f"if(p.{split},750,p.first_ask)",
        "high": f"if(p.{split},50000,p.first_ask)",
        "training": "p.first_ask",
    }[mode]
    training = f"and p.included and not p.{split}" if mode == "training" else ""
    sql = Path("pipeline/models/analysis/latest_ask.sql").read_text()
    suffix = sql[sql.index("s1 AS (") :]
    suffix = suffix.replace(
        "SELECT listing_id, price_at, first AS first_ask, price AS latest_ask, how FROM s4",
        """SELECT s4.listing_id,s4.price AS latest_ask,s4.how,
              s2.price AS chosen_before_page,s2.how AS route_before_page
            FROM s4 join s2 using(listing_id)""",
    )
    if "route_before_page" not in suffix:
        raise ValueError("review the current price chooser before running")
    c.sql(f"""create or replace temp table {name} as with peer as (
        select t.listing_id,t.price_at,{own} as first,median(ln({peer})) as peer
        from kept t semi join hits using(listing_id)
        left join kept p on t.listing_id<>p.listing_id and t.building=p.building and t.bedrooms=p.bedrooms
           {training}
        group by t.listing_id,t.price_at,t.first_ask,t.{split}),{suffix}""")


def decisions(c, split, perturb=False):
    for key in ("low", "high", "training"):
        endpoint(c, key + "_pass", split, mode=key, perturb=perturb)
    names = ("chosen_before_page", "route_before_page", "latest_ask", "how")
    different = " or ".join(
        f"l.{x} is distinct from {other}.{x}" for x in names for other in ("h", "t")
    )
    return c.sql(f"""select k.listing_id,k.{split} as held, k.open,
            ({different}) as unstable,
            k.latest_ask<>t.latest_ask as different_price, k.latest_ask_how<>t.how as different_route,
            t.latest_ask as protected_gross,t.how as protected_route
        from low_pass l join high_pass h using(listing_id)
        join training_pass t using(listing_id) join kept k using(listing_id)
        order by k.listing_id""").to_arrow_table()


def study(c):
    inputs(c)
    c.sql(f"""create temp table kept_fields as
            select a.listing_id,a.square_feet as raw_area,r.square_feet as model_area,
               a.first_ask,r.latest_gross, r.latest_ask,r.months_free,
               len(a.ledger_entries)>0 as manual
            from '{DATA}/ads-096b2a43d57b2fac.parquet' a
            join '{DATA}/rows-46c28a792e87f72e.parquet' r using(listing_id)
            semi join hits using(listing_id)""")
    for split in ("original", "replication"):
        result = decisions(c, split)
        c.register("bound_result", result)
        mutated = decisions(c, split, True)
        assert result.filter(~result["held"].to_numpy()).equals(
            mutated.filter(~mutated["held"].to_numpy())
        )
        summary = c.sql("""select held, count(*),countif(unstable),countif(different_price),
            countif(different_route),countif(not unstable and (different_price or different_route)),
            countif(unstable and raw_area>=2000),countif(unstable and manual),
            countif(unstable and months_free>0)
            from bound_result join kept_fields using(listing_id) group by held order by held""").fetchall()
        print(split, summary, flush=True)
        assert all(row[5] == 0 for row in summary)
        if split == "replication":
            assert summary[1][3:5] == (0, 0)
        c.sql(f"""copy (select listing_id,held,open,unstable,different_price,different_route
            from bound_result where unstable or different_price or different_route
            order by listing_id) to '{OUT}/{split}-bound.csv' (header)""")
        c.sql(f"""copy (select * from bound_result join kept_fields using(listing_id)
                 where unstable) to '{OUT}/{split}-bound.parquet' (format parquet)""")


if __name__ == "__main__":
    with duckdb.connect(config=DB) as db:
        study(db)
