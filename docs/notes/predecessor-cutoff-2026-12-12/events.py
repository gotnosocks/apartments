"""Choose only prices from the earlier ad, then compare to independent pipeline dates."""

import argparse
import csv
from datetime import datetime, UTC
import json
from pathlib import Path
from collections import Counter
import duckdb
from rentfrontier import price_prefix
from rentfrontier.b0data import sha256

BASE = Path(
    "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-clock-first-1212"
)
TRIAL = Path(
    "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-clock-prior-1212"
)
HERE = Path(__file__).resolve().parent
OUT = Path("output/asof")
PIN = "31a32fd86b2edad280c554d9b0d5a058d745d02cf4e56082707f422d58ae030e"
DB = dict(threads=2, memory_limit="1250MB", preserve_insertion_order=False)


def extract(c, state):
    manifest = json.loads((BASE / "manifest.json").read_text())
    assert sha256(BASE / "rows.parquet") == PIN == manifest["rows_sha256"]
    record = manifest["build"]["records"]
    assert sha256(Path(record["path"])) == record["sha256"]
    catalog = json.loads(
        (state.parents[1] / "datasets/catalog.ndjson").read_text().splitlines()[-1]
    )
    assert record["sha256"] == catalog["records"]["sha256"]
    c.sql("set timezone='UTC'")
    c.sql(f"set temp_directory='{OUT}/spill'")
    c.sql(f"attach '{state}' as pipeline (read_only)")
    c.sql(f"create view frame as select * from '{BASE}/rows.parquet'")
    c.sql("""create temp table cut as select o.listing_id,o.first_day as posted,o.first_ask,min(t.price_at::date) as cutoff
       from frame o join frame t using(building,unit_id)
       where o.latest_day_how='first, before test' and t.carried_heldout
       and not o.carried_heldout and not o.open and o.first_day=o.latest_day and o.first_ask=o.latest_ask
       group by all""")
    c.sql(f"""create temp table recent as select listing_id,
           arg_max(response_id,struct_pack(t:=greatest(collected_at,last_collected_at),id:=response_id)) as response_id
           from '{record["path"]}' semi join cut using(listing_id) group by listing_id""")
    raw = c.sql(f"""select a.*,json_extract(r.raw_listing_json,'$.pricing.priceChanges') as changes
             from '{record["path"]}' r semi join recent using(listing_id,response_id) join cut a using(listing_id)
             order by a.listing_id""").fetchall()
    assert len(raw) == len({r[0] for r in raw}) == 1447
    independent = {
        k: (day, price)
        for k, day, price in c.sql("""select t.listing_id,arg_max(k.day::date,k.n),arg_max(k.price,k.n)
          from cut t join pipeline.ads.kept_changes k on t.listing_id=k.listing_id
          where k.day::date>=t.posted and k.day::date<t.cutoff group by 1""").fetchall()
    }
    summary = Counter()
    decisions = []
    for lid, posted, opening, end, changes in raw:
        events = json.loads(changes or "[]") or []
        answer = price_prefix.pick(posted, opening, end, events)
        mutate = []
        for e in events:
            local = datetime.fromisoformat(e["changedAt"])
            if local.date() >= end or local.astimezone(UTC).date() >= end:
                mutate.append(dict(e, price=0.001))
            else:
                mutate.append(e)
        assert answer == price_prefix.pick(posted, opening, end, mutate[::-1])
        day, value, route = answer
        assert posted <= day < end
        summary[route] += 1
        summary["new_day"] += int(day != posted)
        summary["changed"] += int(value != opening)
        summary["lower"] += int(value < opening)
        summary["higher"] += int(value > opening)
        if (day, value) != independent.get(lid, (posted, opening)):
            crossing = any(
                datetime.fromisoformat(e["changedAt"]).date()
                < end
                <= datetime.fromisoformat(e["changedAt"]).astimezone(UTC).date()
                for e in events
            )
            summary["utc_boundary" if crossing else "other_difference"] += 1
            if not crossing:
                print(
                    "check", lid, route, day, independent.get(lid, (posted, opening))[0]
                )
        decisions.append([lid, day, value, route, value != opening, end])
    print(summary, flush=True)
    with (OUT / "choices.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["listing_id", "day", "price", "route", "changed", "cutoff"])
        w.writerows(decisions)
    with (HERE / "events.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["measure", "count"])
        w.writerows(sorted(summary.items()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("state", type=Path)
    args = p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    with duckdb.connect(config=DB) as db:
        extract(db, args.state.resolve())
