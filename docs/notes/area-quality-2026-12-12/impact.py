"""Replay the control's size sources in complete buildings. Does not read model outcomes."""

import json
import duckdb
import numpy as np
import pandas as pd

from inventory import DB, BASE, OUT, DATA, BUILDS
from rentfrontier import building_zones_floor_asof as model


def impact():
    result = json.loads((BASE / "result.json").read_text())
    with np.load(BASE / "pred_scores.npz") as z:
        ids = z["listing"]
    with duckdb.connect(config=DB) as db:
        db.sql("set timezone='UTC'")
        db.register("held", {"listing_id": ids})
        db.sql(f"""create temp table claims as select listing_id,building,proposed,fold
           from '{OUT}/fit-claims-*.parquet' where square_feet is null""")
        db.sql(f"""create temp table subjects as
           select f.listing_id, f.building, f.unit_id,f.price_at,f.bedrooms, f.full_baths, f.open,
              p.square_feet,p.page, h.listing_id is not null as held, c.proposed,c.fold
           from '{result["dataset"]}/rows.parquet' f
             semi join claims using(building)
             join '{DATA}/rows-{BUILDS["fit"]}.parquet' p using(listing_id)
             left join claims c using(listing_id) left join held h using(listing_id)""")
        print(
            "Matched model rows",
            db.sql(
                "select count(*),count(proposed),count(distinct building) from subjects"
            ).fetchone(),
            flush=True,
        )
        summaries = []
        for part in range(5):
            group = db.sql(f"""select * from subjects where md5_number_lower(building)%5={part}
                     order by listing_id""").df()
            sources = model.size_table(group, ~group.held.to_numpy())
            subset = group.loc[
                group.proposed.notna(),
                ["listing_id", "building", "open", "held", "fold", "proposed"],
            ]
            summaries.append(
                subset.merge(
                    sources[["listing_id", "size_source"]],
                    on="listing_id",
                    validate="one_to_one",
                )
            )
        rows = pd.concat(summaries, ignore_index=True)
        assert rows.listing_id.is_unique
        print(rows.groupby(["fold", "held", "size_source"]).size())
        print("open and missing", len(rows[rows.open & (rows.size_source == "none")]))
        rows.sort_values("listing_id").to_parquet(OUT / "impact.parquet", index=False)


if __name__ == "__main__":
    impact()
