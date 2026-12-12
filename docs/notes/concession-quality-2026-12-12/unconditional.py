"""Apply the locked additional veto. Keep every building in the first review out of confirmation."""

import duckdb

from extract import DB, OUT
from rentfrontier.annual_eligibility import eligible


def apply(c, tag, fold):
    path = OUT / f"{tag}-unconditional-{fold}.parquet"
    c.sql(f"""create or replace temp table trial as
       select p.*, eligible(a.txt) as take, prior.building is null as fresh
       from (select * from '{OUT}/{tag}-annual-{fold}.parquet' where proposed>0) p
       join 'output/identity/{tag}.parquet' a using(listing_id)
       left join prior on p.building=prior.building""")
    c.sql(f"""copy (select * exclude(take) from trial where take order by listing_id)
               to '{path}' (format parquet,compression zstd)""")
    print(
        tag,
        fold,
        c.sql("""select fresh,count(*),countif(months_free is null),
        count(months_free),countif(proposed=months_free),countif(lease_term=12),
        countif(proposed=months_free and lease_term=12) from trial where take group by all order by 1""").fetchall(),
        flush=True,
    )


if __name__ == "__main__":
    with duckdb.connect(config=DB) as db:
        db.create_function(
            "eligible", eligible, ["VARCHAR"], "BOOLEAN", null_handling="special"
        )
        db.sql(f"""create temp table prior as select distinct building from read_csv('{OUT}/key.csv',all_varchar=true)
                    join '{OUT}/archive-annual-1.parquet' using(listing_id)""")
        for source in ["archive", "fit"]:
            for half in [0, 1]:
                apply(db, source, half)
