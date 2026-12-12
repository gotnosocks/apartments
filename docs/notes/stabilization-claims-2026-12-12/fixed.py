"""Shift each claim type separately, including the change to each unit mean."""

import argparse
import csv
from pathlib import Path
import duckdb
import numpy as np

from rentfrontier.building_zones_kitchen_sink import past_means, unit_groups
from rentfrontier.b0data import sha256
from sample import OUT, HERE, DB
from compare import load
from shift_score import measure

BASE = Path(
    "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-clock-split-1212"
)
HASH = "2d2eb47afcfa22e018da2af202d908569cc0211667b5cfa998ee9fece641db32"


def changes(db, ids, arm):
    db.sql(
        f"""create or replace temp table relevant as
      with src as (
        select m.listing_id,m.building,m.unit_id,m.open,m.price_at::date as day,
               m.carried_heldout as held,m.rent_stabilized as orig,
               if(a.arm=?, true, false) as changed
        from '{BASE}/rows.parquet' m left join '{OUT}/fit.parquet' a using(listing_id))
      select * from src m where changed or exists(
        select 1 from src t where t.changed and t.building=m.building and t.unit_id=m.unit_id)
    """,
        params=[arm],
    )
    df = db.sql("from relevant").df()
    direction = 1 if arm == "unit" else -1
    assert (df.orig[df.changed] == (direction < 0)).all()
    delta = df.changed.to_numpy(float) * direction
    held = df.held.to_numpy(bool)
    x = df.orig.to_numpy(float)
    means = past_means(np.column_stack((x, x + delta)), unit_groups(df), df.day, ~held)
    expected = dict(
        zip(df.listing_id[held], (means[:, 1] - means[:, 0])[held], strict=True)
    )
    # Independently calculate the increment with a strict day predicate.
    db.register("positions", {"listing_id": ids, "pos": np.arange(len(ids))})
    values = db.sql("""with history as (
        select h.listing_id,h.changed,h.open,md5_number_lower(h.building)%2=1 as reserved,
           count(t.listing_id) as earlier,count(t.listing_id) filter (where t.changed)+h.changed::int as edits
        from relevant h left join relevant t
        on h.building=t.building and h.unit_id=t.unit_id and t.day<h.day and not t.held
        where h.held group by h.listing_id,h.changed,h.open,h.building)
        select pos,coalesce(changed,false) own,coalesce(open,false) active,
        coalesce(reserved,false) reserved,coalesce(edits/(earlier+1),0) fraction
        from positions left join history using(listing_id) order by pos""").fetchnumpy()
    assert np.array_equal(values["pos"], np.arange(226320))
    shift = direction * values["fraction"]
    np.testing.assert_allclose(
        shift, [expected.get(k, 0) for k in ids], atol=1e-12, rtol=0
    )
    affected = shift != 0
    groups = {}
    for name, mask in (
        ("all", affected),
        ("own", values["own"]),
        ("history_only", affected & ~values["own"]),
    ):
        closed = mask & ~values["active"]
        groups[name] = closed
        groups[name + "_reserved"] = closed & values["reserved"]
        groups[name + "_discovery"] = closed & ~values["reserved"]
        groups[name + "_active"] = mask & values["active"]
    return (
        affected,
        groups,
        {
            "flag:rent_stabilized": direction * values["own"].astype(float),
            "umean:flag:rent_stabilized": shift,
        },
    )


def run(path, score):
    info, stored = load(path)
    assert info["diagnostics"]["passes"] and info["split"] == "carried"
    assert info["dataset_observations_sha256"] == HASH == sha256(BASE / "rows.parquet")
    assert Path(info["dataset"]) == BASE
    with duckdb.connect(config=DB) as db:
        db.sql("set timezone='UTC'")
        db.sql(f"set temp_directory='{OUT}/spill'")
        with (HERE / "exposure.csv").open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["arm", "group", "n"])
            for arm in ("unit", "building"):
                ix, groups, v = changes(db, stored["listing"], arm)
                for k, mask in groups.items():
                    w.writerow([arm, k, mask.sum()])
                print(arm, ix.sum(), groups["own"].sum(), flush=True)
                if score:
                    measure(
                        path,
                        stored,
                        ix,
                        {k: m for k, m in groups.items() if m.any()},
                        v,
                        HERE / f"{arm}.csv",
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--score", action="store_true")
    run(**vars(p.parse_args()))
