"""Same-ad, single-record candidates. Verify code actually used by the model."""

import csv
import json
import duckdb
import numpy as np
from inventory import DATA, DB, FILES, HERE, OUT

from pathlib import Path

BASE = Path(
    "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-clock-split-1212"
)
HASH = "2d2eb47afcfa22e018da2af202d908569cc0211667b5cfa998ee9fece641db32"


def build(c):
    c.sql("set timezone='UTC'")
    c.sql(f"set temp_directory='{OUT}/spill'")
    paths = json.loads((BASE / "inputs.json").read_text())
    snapshot = Path(paths["rentfrontier.building_zones_unit.SNAPSHOT"])
    c.sql(f"""create temp table singles as
       select listing_id::varchar as listing_id from '{DATA}/records-{FILES["fit"][2]}.parquet'
       group by listing_id having count(*)=1""")
    c.sql(f"""create temp table marks as select l.listing_id,l.building,l.yr,l.fold,
       if(l.laundry_type is null,'unset','building') arm,u.laundry,
       s.listing_id is not null and a.records=1 as single_record,
       u.laundry is not distinct from coalesce(l.laundry_type,'unstated') as aligned
       from '{OUT}/fit.parquet' l
       join '{DATA}/ads-{FILES["fit"][1]}.parquet' a using(listing_id)
       left join '{snapshot}/unit_features.parquet' u using(listing_id)
       left join singles s using(listing_id)
       where l.placed and not l.veto and not l.conflicting
       and l.laundry_type is distinct from 'in_unit'""")
    assert c.sql(
        "select count(*),count(distinct listing_id),countif(not aligned) from marks"
    ).fetchone() == (19996, 19996, 0)
    c.sql(f"""create temp table target as
        select m.*,b.open,b.carried_heldout,b.unit_id,b.price_at
        from marks m join '{BASE}/rows.parquet' b using(listing_id,building)""")
    c.sql(f"""create temp table exposed as
       with previous as (
          select t.listing_id,count(r.listing_id)>0 has_prior
          from target t left join '{BASE}/rows.parquet' r on
             r.unit_id=t.unit_id and r.building=t.building and
             not r.carried_heldout and r.price_at<t.price_at
          where t.carried_heldout and t.single_record group by t.listing_id)
       select t.*,p.has_prior from target t left join previous p using(listing_id)
       where single_record""")
    report = c.sql("""select arm,fold,count(*) as candidates,count(distinct building) as buildings,
       countif(not carried_heldout) as training,countif(carried_heldout and not open) as closed,
       countif(carried_heldout and open) as active,countif(has_prior and not open) as with_prior
       from exposed group by 1,2 order by 1,2""")
    print(report.fetchall())
    with (HERE / "exposure.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(report.columns)
        w.writerows(report.fetchall())
    print(
        c.sql(
            "select arm,count(*),countif(not single_record) from target group by 1"
        ).fetchall()
    )


def groups_for(c, ids):
    c.register("scores", dict(listing_id=ids, pos=np.arange(len(ids))))
    d = c.sql("""select s.pos,e.arm is not null affected, e.arm='building' as building,
       e.fold=1 as reserved,e.has_prior,e.open as active,e.yr
       from scores s left join exposed e using(listing_id) order by s.pos""").fetchnumpy()
    assert np.array_equal(d["pos"], np.arange(226320))
    affected = d["affected"]
    assert c.sql("select count(*) from exposed where carried_heldout").fetchone() == (
        int(affected.sum()),
    )
    building = d["building"].filled(False)
    active = d["active"].filled(False)
    reserved = d["reserved"].filled(False)
    prior = d["has_prior"].filled(False)
    groups = {}
    for name, sel in [
        ("all", affected),
        ("unset", affected & ~building),
        ("building", affected & building),
    ]:
        closed = sel & ~active
        groups[name] = closed
        groups[name + "_reserved"] = closed & reserved
        groups[name + "_discovery"] = closed & ~reserved
        groups[name + "_prior"] = closed & prior
        groups[name + "_no_prior"] = closed & ~prior
        groups[name + "_active"] = sel & active
    return affected, building, groups


if __name__ == "__main__":
    with duckdb.connect(config=DB) as c:
        build(c)
