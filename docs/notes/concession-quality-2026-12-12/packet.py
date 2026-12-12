"""Draw new masked annual-incentive confirmation cases and near misses."""

import csv
import json
import random
import re

import duckdb

from extract import DB, OUT
from rentfrontier.net_months import masked


def packet(c):
    rows = c.sql(f"""with eligible as (
        select a.listing_id, a.proposed is not null as positive, coalesce(a.proposed,p.months) as months
        from '{OUT}/archive-annual-1.parquet' a left join '{OUT}/archive-parse.parquet' p using(listing_id)
        where a.months_free is null and a.lease_term is null
          and (a.proposed>0 or (p.months between .5 and 4 and p.months*2=round(p.months*2)))),
      sample as (select * from eligible qualify row_number() over(partition by positive
         order by md5('terms1212:'||listing_id))<=if(positive,150,50))
      select listing_id,positive,months,txt from sample join 'output/identity/archive.parquet' using(listing_id)
      order by listing_id""").fetchall()
    write(rows, OUT, "t", 1252026)


def refinement(c):
    rows = c.sql(f"""with seen as (
       select distinct building from read_csv('{OUT}/key.csv',all_varchar=true)
       join '{OUT}/archive-annual-1.parquet' using(listing_id)),
      eligible as (
        select a.listing_id, v.listing_id is not null as positive, a.proposed as months
        from '{OUT}/archive-annual-1.parquet' a anti join seen using(building)
        left join '{OUT}/archive-unconditional-1.parquet' v using(listing_id)
        where a.months_free is null and a.lease_term is null and a.proposed>0),
      sample as (select * from eligible qualify row_number() over(partition by positive
         order by md5('unconditional1212:'||listing_id))<=if(positive,150,50))
      select listing_id,positive,months,txt from sample join 'output/identity/archive.parquet' using(listing_id)
      order by listing_id""").fetchall()
    write(rows, OUT / "refined", "u", 1262026)


def write(rows, dest, prefix, seed):
    assert (
        len(rows) == len({r[0] for r in rows}) == 200 and sum(r[1] for r in rows) == 150
    )
    random.Random(seed).shuffle(rows)
    key = []
    blind = []
    for i, (lid, positive, months, txt) in enumerate(rows):
        ref = f"{prefix}{i + 1:04d}"
        key.append(dict(id=ref, listing_id=lid, positive=int(positive), months=months))
        clean = re.sub(
            r"(?i)https?://\S+|[\w.+-]+@[\w.-]+|\b(?:\+?1[ -.])?\(?\d{3}\)?[ -.]*\d{3}[ -.]*\d{4}\b",
            "[contact]",
            txt,
        )
        clean = masked(clean).replace("$0", "[masked]")
        blind.append(dict(id=ref, months=months, text=" ".join(clean.split())))
    (dest / "blind").mkdir(exist_ok=True, parents=True)
    for i in (0, 1):
        (dest / f"blind/terms-{i + 1}.jsonl").write_text(
            "".join(
                json.dumps(r, ensure_ascii=False) + "\n"
                for r in blind[100 * i : 100 * (i + 1)]
            )
        )
    with (dest / "key.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(key)
    print("Prepared", len(rows), "ads")


if __name__ == "__main__":
    with duckdb.connect(config=DB) as db:
        import sys

        if "--refined" in sys.argv:
            refinement(db)
        else:
            packet(db)
