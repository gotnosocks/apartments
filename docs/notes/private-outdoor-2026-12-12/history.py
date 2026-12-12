"""Compute exact changes to the fitted outdoor mean with the original UTC cutoff."""

import csv
import duckdb
import numpy as np
from inventory import HERE, OUT, BASE, DB

HASH = "2d2eb47afcfa22e018da2af202d908569cc0211667b5cfa998ee9fece641db32"


def build(c):
    c.sql("set timezone='UTC'")
    c.sql(f"set temp_directory='{OUT}/spill'")
    c.sql(f"""create temp table claims as select listing_id,route from '{OUT}/fit-claims.parquet'
           where route is not null""")
    # Restrict both sides to the relevant histories. Null unit IDs stand alone.
    c.sql(f"""create view model as select listing_id,building,unit_id,
        price_at::date as day,open,carried_heldout as held from '{BASE}/rows.parquet'""")
    c.sql("""create temp table relevant as select m.*,c.route
       from model m left join claims c using(listing_id)
       where c.route is not null or exists (
         select 1 from model q join claims z using(listing_id)
         where q.building=m.building and q.unit_id=m.unit_id)""")
    c.sql("""create temp table exposed as
        with g as (select h.listing_id,h.route,h.open,h.building,md5_number_lower(h.building)%2=1 as reserved,
           count(t.listing_id) as prior_n,
           count(*) filter(where t.route='linked') + if(h.route='linked',1,0) as linked,
           count(*) filter(where t.route='heading') + if(h.route='heading',1,0) as heading
           from relevant h left join relevant t
           on h.building=t.building and h.unit_id=t.unit_id and t.day<h.day and not t.held
           where h.held group by h.listing_id,h.route,h.open,h.building)
        select * from g where linked+heading>0""")
    r = c.sql("""select reserved,open,count(*) as affected,count(distinct building) buildings,
            countif(route is not null) own,countif(route is null) earlier_only,
            countif(linked>0) any_linked, countif(heading>0) any_heading,
            round(avg((linked+heading)/(prior_n+1)),12) mean_increment
            from exposed group by 1,2 order by 1,2""")
    print(r.fetchall(), flush=True)
    with (HERE / "exposure.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(r.columns)
        w.writerows(r.fetchall())


def groups_for(c, ids):
    c.register("scores", dict(listing_id=ids, pos=np.arange(len(ids))))
    d = c.sql("""select pos, coalesce((linked+heading)/(prior_n+1),0) as shift,
                   coalesce(reserved,false) reserved,coalesce(open,false) active,
                   route is not null own,coalesce(heading=0,false) pure_linked,
                   coalesce(linked=0,false) pure_heading
                   from scores left join exposed using(listing_id) order by pos""").fetchnumpy()
    assert np.array_equal(d["pos"], np.arange(226320))
    ix = d["shift"] > 0
    assert d["shift"].max() <= 1 and c.sql(
        "select count(*) from exposed"
    ).fetchone() == (int(ix.sum()),)
    groups = {}
    for key, sel in [
        ("all", ix),
        ("own", d["own"]),
        ("history_only", ix & ~d["own"]),
        ("linked", d["pure_linked"]),
        ("heading", d["pure_heading"]),
    ]:
        closed = sel & ~d["active"]
        groups[key] = closed
        groups[key + "_reserved"] = closed & d["reserved"]
        groups[key + "_discovery"] = closed & ~d["reserved"]
        groups[key + "_active"] = sel & d["active"]
    return ix, d["shift"], groups


if __name__ == "__main__":
    with duckdb.connect(config=DB) as c:
        build(c)
