"""Profile text evidence and coded terms. No asks, residuals or targets."""

import argparse

import duckdb
import numpy as np

from extract import DB, BASE, OUT

FILTER = """basis='net' and kind='exact' and offers=1 and months between .5 and 4
            and months*2=round(months*2) and (term is null or term between 12 and 24)"""


def profile(tag, fold):
    with duckdb.connect(config=DB) as c:
        c.sql(f"""create temp view proposals as
            select *,case when yr<2020 then 'pre' when yr<2023 then 'pandemic' else 'recent' end era
            from '{OUT}/{tag}-parse.parquet' where fold={fold} and {FILTER}""")
        print(
            tag,
            fold,
            "by era, total, missing, observed, agree, within .05, agreement on stated term",
        )
        for r in c.sql("""select era,count(*),countif(months_free is null),count(months_free),
            countif(months_free=months),countif(abs(months_free-months)<=0.05),
            countif(term is not null and lease_term is not null),countif(term=lease_term)
            from proposals group by 1 order by 1""").fetchall():
            print(r)
        print("link / term, missing, coded, exact agreement")
        print(
            c.sql("""select linked,term is not null,countif(months_free is null),
                    count(months_free),countif(months_free=months)
                    from proposals group by all order by all""").fetchall()
        )
        if tag == "fit":
            with np.load(BASE / "pred_scores.npz") as z:
                c.register("hold", dict(listing_id=z["listing"]))
            import json

            source = json.loads((BASE / "result.json").read_text())["dataset"]
            print(
                "coverage",
                c.sql(f"""select era,count(*),count(h.listing_id),countif(f.open),
              countif(h.listing_id is not null and term is not null), countif(h.listing_id is not null and linked)
              from proposals p join '{source}/rows.parquet' f using(listing_id) left join hold h using(listing_id)
              where months_free is null group by era order by era""").fetchall(),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=["fit", "archive"])
    p.add_argument("fold", type=int, choices=[0, 1])
    args = p.parse_args()
    profile(args.tag, args.fold)
