"""Recheck the model's own source text for the two-reader room review queue.

Restricted to a retrospective audit. These ads were chosen after viewing
aggregate outcomes. Do not feed this list into the ledger or the model.
"""

from sample import BASE, DATA, DB, OUT
import duckdb
import numpy as np

if __name__ == "__main__":
    with duckdb.connect(config=DB) as db, np.load(BASE / "pred_scores.npz") as z:
        db.register("hold", dict(listing_id=z["listing"]))
        path = DATA / "records-70586b3678ef518d.parquet"
        db.sql(f"""create temp table chosen as
            select listing_id::varchar as listing_id from '{OUT}/rooms.csv'
            where google='room' and openai='room' and not shared_space_v2 and in_baseline""")
        db.sql(f"""create temp table latest as
            select listing_id::varchar as listing_id, arg_max_null(json_extract_string(raw_listing_json,'$.description'),
            struct_pack(t:=greatest(collected_at,last_collected_at),id:=response_id)) as txt
            from '{path}' semi join chosen using(listing_id)
            where greatest(collected_at,last_collected_at) is not null group by all""")
        queue = db.sql(f"""select c.listing_id, l.txt=a.txt as same_text,
             h.listing_id is not null as held_out
             from chosen c left join latest l using(listing_id)
             left join '{OUT}/archive-signals.parquet' a using(listing_id)
             left join hold h using(listing_id) order by c.listing_id""")
        queue.write_csv(str(OUT / "room-queue.csv"), header=True)
        print(
            db.sql(
                f"""select same_text,held_out,count(*) from '{OUT}/room-queue.csv' group by all"""
            ).fetchall()
        )
