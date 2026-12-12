"""Rebuild all floor columns twice, including all history of affected buildings.

Estimate scale from an earlier fit, never a target or score in this experiment.
"""

import dataclasses
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from rentfrontier import building_attrs
from rentfrontier import building_zones_floor_asof as asof
from rentfrontier import building_zones_kitchen_sink as ks
from rentfrontier.drift_building_phase_unitkn_ablate import apply_floor_poly

from trial import DB, TRIAL
from snapshot import BASE as PREVIOUS


@dataclasses.dataclass
class Floor:
    names: list
    x: np.ndarray
    y: np.ndarray
    site: np.ndarray
    count: dict


def replay():
    inputs = json.loads((TRIAL / "inputs.json").read_text())

    def source(field):
        return Path(inputs["rentfrontier." + field])

    registry = pd.read_parquet(
        source("building_attrs.REGISTRY"), columns=["building", "bbl"]
    )
    pluto = pd.read_parquet(
        source("building_attrs.PLUTO"),
        columns=["bbl", "numfloors", "bldgclass", "yearbuilt"],
    )
    lots = building_attrs.nyc_lots(registry, pluto)
    del registry, pluto
    with duckdb.connect(config=DB) as db:
        db.sql("set timezone='UTC'")
        db.sql(f"create view observations as select * from '{TRIAL}/rows.parquet'")
        db.sql("""create temp table relevant as
           select listing_id,building,unit_id,price_at,bedrooms,full_baths,text_floor,carried_heldout,open
           from observations semi join (select distinct building from observations where text_floor is not null)
           using(building)""")
        frame = (
            db.sql("select * from relevant order by listing_id")
            .to_arrow_table()
            .to_pandas()
        )
        ads = (
            db.sql(f"""select listing_id,{",".join(asof.AD_FIELDS)}
           from '{source("building_zones_floor_asof3.ROWS")}' semi join relevant using(listing_id)""")
            .to_arrow_table()
            .to_pandas()
        )
        amenities = (
            db.sql(f"""select listing_id,states,gym
           from '{source("building_zones_floor_asof.AMENITIES") / "amenities.parquet"}'
           semi join relevant using(listing_id)""")
            .to_arrow_table()
            .to_pandas()
        )
    names = [*ks.BASE_COLUMNS, *ks.FLOOR_COLUMNS]
    site = np.unique(frame.building, return_inverse=True)[1]
    train = ~frame.carried_heldout.to_numpy(bool)

    def design(data):
        d = Floor(
            names,
            np.zeros((len(data), len(names)), dtype=np.float32),
            np.zeros(len(data)),
            site,
            {},
        )
        return apply_floor_poly(ks.asof_base(d, data, train, ads, amenities, lots))

    a = design(frame.drop(columns=["text_floor"]))
    b = design(frame)
    assert a.names == b.names
    changed = frame.text_floor.notna().to_numpy()
    diff = b.x - a.x
    assert np.array_equal(changed, np.any(diff != 0, axis=1))
    use = np.flatnonzero(np.any(diff != 0, axis=0))
    print(len(frame), len(np.unique(site)), changed.sum(), [a.names[j] for j in use])
    assert all(a.names[j].startswith(("unit:elev_", "unit:walkup_")) for j in use)
    with np.load(PREVIOUS / "posterior.npz") as z:
        old = z["names"].tolist()
        coef = z["trace/beta"].mean(axis=(0, 1))
    shift = diff[:, use] @ np.array([coef[old.index(a.names[j])] for j in use])
    held = changed & ~train & ~frame.open.to_numpy(bool)
    elevator = a.x[:, a.names.index("bld:elevator")] > 0
    for name, m in dict(
        all_rows=changed, held=held, elevator=held & elevator, walkup=held & ~elevator
    ).items():
        x = shift[m]
        print(
            name,
            len(x),
            np.quantile(abs(x), [0.5, 0.9, 0.99]),
            sum(abs(x) > 0.01),
            sum(abs(x) > 0.02),
            np.sum(x * x),
        )

    columns = [a.names[j] for j in use]
    keep = changed & ~train
    delta = pd.DataFrame(
        diff[keep][:, use], columns=columns, index=frame.listing_id[keep]
    )
    return delta, pd.Series(elevator[keep], index=delta.index)


if __name__ == "__main__":
    replay()
