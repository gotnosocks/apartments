"""Replay both concession policies on a read-only December 11 DuckDB snapshot.

No production catalog, model or shared table is changed. Only local temp
tables and an ID-level review queue in output/prices are written.
"""

import argparse
from pathlib import Path
from time import monotonic

import duckdb
from replay import body
from snapshot import OUT


def validate(path):
    start = monotonic()
    with duckdb.connect(
        str(path),
        read_only=True,
        config={"threads": 3, "memory_limit": "3GB", "preserve_insertion_order": False},
    ) as c:
        c.sql("set timezone='UTC'")
        c.sql(f"set temp_directory='{OUT.resolve()}/spill'")
        assert c.sql("select count(*) from analysis.rows").fetchone() == (2867342,)
        c.sql("create temp table candidate as " + body("analysis/concessions"))
        counts = c.sql("""select count(*),count(distinct listing_id),countif(stale_price_only)
                     from candidate""").fetchone()
        assert counts[:2] == (237636, 237636), counts
        print(
            "All terms, distinct, marked",
            counts,
            round(monotonic() - start),
            flush=True,
        )
        old = c.sql("describe analysis.concessions").fetchall()
        shared = ", ".join(x[0] for x in old if x[0] != "stale_price_only")
        for a, b in (
            ("candidate", "analysis.concessions"),
            ("analysis.concessions", "candidate"),
        ):
            mismatch = c.sql(f"""select count(*) from (select {shared} from {a} except all
                         select {shared} from {b})""").fetchone()
            assert mismatch == (0,), mismatch
        c.sql("""create temp table flagged as select c.listing_id, r.latest_ask,r.latest_gross,r.months_free,
                r.lease_term,r.square_feet
            from candidate c join analysis.rows r using(listing_id) where c.stale_price_only""")
        mismatch = c.sql(f"""select count(*) from flagged f full join (
            select * from '{OUT}/archive-timeline.parquet' where stale_only) t using(listing_id)
            where f.listing_id is null or t.listing_id is null or f.latest_ask is distinct from t.latest_ask""").fetchone()
        assert mismatch == (0,), mismatch
        sql = body("analysis/ledger_rows").replace("analysis.concessions", "candidate")
        for withhold in (False, True):
            c.sql(
                "create or replace temp table alternate as select listing_id, latest_gross, latest_ask, months_free,lease_term,square_feet from ("
                + sql.replace("@VAR('withhold_stale_concessions')", str(withhold))
                + ")"
            )
            stats = c.sql("""select count(*),
                countif(r.latest_gross is distinct from a.latest_gross),
                countif(r.latest_ask is distinct from a.latest_ask),
                countif(r.months_free is distinct from a.months_free),
                countif(r.lease_term is distinct from a.lease_term),
                countif(r.square_feet is distinct from a.square_feet),
                countif(f.listing_id is null and (r.latest_ask is distinct from a.latest_ask or
                    r.months_free is distinct from a.months_free or r.lease_term is distinct from a.lease_term)),
                countif(f.listing_id is not null and a.latest_ask<>a.latest_gross)
                from analysis.rows r join alternate a using(listing_id) left join flagged f using(listing_id)""").fetchone()
            print("Withhold", withhold, stats, round(monotonic() - start), flush=True)
            if withhold:
                assert stats == (2867342, 0, 1287, 1340, 1340, 0, 0, 0), stats
            else:
                assert stats == (2867342, 0, 0, 0, 0, 0, 0, 1287), stats
        c.sql(f"""copy (select listing_id,gap,discounted,yr,fold
              from '{OUT}/archive-timeline.parquet' where stale_only
              order by gap desc,listing_id) to '{OUT}/review.csv' (header)""")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("snapshot", type=Path)
    validate(p.parse_args().snapshot)
