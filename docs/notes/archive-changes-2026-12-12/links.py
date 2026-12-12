"""Check every changed history pair against masked evidence and unchanged comparisons."""

import sys
from pathlib import Path

import duckdb

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "identity-quality-2026-12-11")
)
from snapshot import DATA, FILES, setup
from evidence import packet

ORIGINAL = DATA / f"rows-{FILES['archive'][0]}.parquet"
BEFORE = DATA / f"rows-{FILES['fit'][0]}.parquet"
TRIAL = Path("output/quality-candidate/rows-4ad79c2e62a429b2.parquet")


def sample(c, name, other):
    # The archive side supplies attributes for both analyses. Assign direction
    # relative to time for the refresh and relative to the proposal for the trial.
    c.sql(f"""create or replace temp table shared as
        select a.listing_id,a.building,a.split_unit x,b.split_unit y
        from '{ORIGINAL}' a join '{other}' b using(listing_id)
        where a.building=b.building""")
    c.sql("""create or replace temp table affected as
        select * from shared semi join
        (select building from shared where x<>y) using(building)""")
    c.sql(f"""create or replace temp table edges as
        select a.listing_id i,b.listing_id j,a.building,
        case when {"a.x=b.x" if name == "refresh" else "a.y=b.y"}
          then '{name}_join' else '{name}_loss' end stratum
        from affected a join affected b using(building)
        where a.listing_id<b.listing_id and ((a.x=b.x)<>(a.y=b.y))""")
    c.sql(f"""create or replace temp table ads as
        select r.listing_id,r.building,r.price_at,split_part(r.page,'/',-1) as label,
          r.bedrooms,r.full_baths,r.half_baths,r.square_feet,r.listed_floor,s.x,s.y
        from '{ORIGINAL}' r join affected s using(listing_id,building)
        semi join edges using(building)""")
    if name == "candidate":
        for same, label in ((True, "linked"), (False, "apart")):
            c.sql(f"""insert into edges
                select a.listing_id i,b.listing_id j,a.building,'{label}'
                from ads a join ads b using(building,bedrooms)
                where a.listing_id<b.listing_id
                  and (a.x=b.x)={same} and (a.y=b.y)={same}
                  and ({same} or a.listed_floor=b.listed_floor)
                order by md5('control:'||i||':'||j) limit 30""")
    print(
        c.sql(
            "select stratum,count(*),count(distinct building) from edges group by all"
        ).fetchall()
    )
    return (
        c.sql("""select e.stratum,a.building,a.listing_id prior_id,b.listing_id,
       a.price_at prior_at,b.price_at,a.label prior_label,b.label,
       a.bedrooms beds0,b.bedrooms,a.full_baths full0,b.full_baths,
       a.half_baths half0,b.half_baths,a.square_feet size0,b.square_feet,
       a.listed_floor floor0,b.listed_floor,count(*) over(partition by stratum) population
       from edges e join ads a on a.listing_id in (e.i,e.j)
       join ads b on b.listing_id in (e.i,e.j)
       where (a.price_at,a.listing_id)<(b.price_at,b.listing_id)
       order by e.stratum,e.i,e.j""")
        .to_arrow_table()
        .to_pylist()
    )


if __name__ == "__main__":
    with duckdb.connect(
        config={
            "memory_limit": "1100MB",
            "threads": 2,
            "preserve_insertion_order": False,
        }
    ) as db:
        setup(db)
        cases = sample(db, "refresh", BEFORE) + sample(db, "candidate", TRIAL)
        assert len(cases) == 119
        packet(db, cases, "links", 120)
