"""Measure parser coverage and disagreement without rental targets."""

import argparse

import duckdb

from inventory import DB, OUT, DATA, BUILDS
from rentfrontier.home_area import home_area


def scan(c, tag, fold):
    c.sql("set timezone='UTC'")
    path = OUT / f"{tag}-claims-{fold}.parquet"
    c.create_function(
        "home_area",
        home_area,
        ["VARCHAR", "DOUBLE"],
        "INTEGER",
        null_handling="special",
    )
    c.sql(f"""create temp table candidates as select * exclude(txt),home_area(txt,bedrooms) proposed
         from '{OUT}/{tag}-mentions.parquet' where fold={fold}""")
    c.sql(f"""copy (select * from candidates where proposed is not null order by listing_id)
             to '{path}' (format parquet,compression zstd)""")
    print(
        tag,
        fold,
        c.sql(f"""select count(*),count(square_feet),countif(proposed=square_feet),
             countif(abs(proposed-square_feet)<=0.1*square_feet),
             countif(abs(proposed-square_feet)>0.3*square_feet),countif(square_feet is null)
             from '{path}'""").fetchone(),
    )
    print(
        "previous same bedroom",
        c.sql(f"""select count(*),countif(abs(prev-proposed)<=.10*prev),
                    countif(abs(prev-proposed)>.30*prev) from (
                    select a.listing_id,median(b.square_feet) prev,a.proposed
                    from '{path}' a
                    join '{DATA}/rows-{BUILDS[tag]}.parquet' b
                    on a.building=b.building and a.split_unit=b.split_unit
                    and a.bedrooms=b.bedrooms and b.price_at::date<a.price_at::date
                    where a.square_feet is null and b.square_feet is not null group by all)""").fetchone(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=BUILDS)
    p.add_argument("fold", type=int, choices=[0, 1])
    a = p.parse_args()
    with duckdb.connect(config=DB) as c:
        scan(c, a.tag, a.fold)
