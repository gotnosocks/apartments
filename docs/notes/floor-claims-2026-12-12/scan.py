"""Screen for explicit unit floor evidence without training on rent or overrides."""

import argparse
import csv
from collections import Counter
import re
import duckdb
from claims import stated
from inventory import DB, OUT

SPECIAL = r"GARDEN|GDN|^GF?$|^GRD|GROUND|BSMT|BASEMENT|CELLAR|LOWER|^LL\d*$|^PH|PENT"


def eligible_label(page):
    label = re.search(r"/([^/?#]+)/?$", page or "")
    if not label:
        return False
    value = re.sub(r"^(APT|UNIT|NO)[-_.]?", "", label[1].upper())
    return not re.search(SPECIAL, re.sub(r"[^0-9A-Z]", "", value))


def screen(c, tag, fold):
    hits = Counter()
    with (OUT / f"{tag}-{fold}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["listing_id", "level", "route", "usable"])
        q = c.execute(f"""select f.listing_id,f.page,t.txt,f.building_floor_count,f.listed_floor from '{OUT}/{tag}.parquet' f
               join '{OUT}/{tag}-copy.parquet' t using(listing_id)
               where f.fold={fold} and f.ordinal order by f.listing_id""")
        while batch := q.fetchmany(1000):
            for k, page, t, cap, known in batch:
                result = stated(t)
                if result is None:
                    continue
                level, route = result
                safe = eligible_label(page) and (
                    level <= cap if cap is not None and cap >= 1 else level <= 9
                )
                hits[route] += 1
                w.writerow([k, level, route, safe])
    print(tag, fold, hits, flush=True)
    print(
        c.sql(f"""select route,count(*),
        countif(floor_status='label_proxy'),countif(floor_status='label_proxy' and listed_floor=level),
        countif(listed_floor is null and usable),countif(listed_floor is null and usable and level>=10)
        from read_csv('{OUT}/{tag}-{fold}.csv',types={{'listing_id':'varchar'}}) join '{OUT}/{tag}.parquet' using(listing_id)
        group by all order by route""").fetchall(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=["archive", "fit"])
    p.add_argument("fold", type=int, choices=[0, 1])
    args = p.parse_args()
    with duckdb.connect(config=DB) as c:
        screen(c, args.tag, args.fold)
