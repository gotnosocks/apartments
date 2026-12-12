"""Screen only consecutive versions of the same listing, preserving conflicting evidence."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import duckdb
from inventory import HERE, OUT, DB, DATA, FILES, CACHE

LAYOUT = (
    "bedroomCount",
    "roomCount",
    "livingAreaSize",
    "fullBathroomCount",
    "halfBathroomCount",
)
TERMS = (
    "price",
    "monthsFree",
    "leaseTermMonths",
    "netEffectiveRent",
    "furnishedRent",
    "monthlyFees",
    "moveInFees",
    "additionalFees",
    "totalMonthlyPrice",
)


def key(x):
    d = x.get("propertyDetails") or {}
    p = x.get("pricing") or {}
    return (
        (
            x.get("id"),
            x.get("buildingId"),
            x.get("propertyId"),
            x.get("urlPath"),
            x.get("onMarketAt"),
            d.get("address"),
        ),
        tuple(d.get(f) for f in LAYOUT),
        tuple(p.get(f) for f in TERMS),
    )


def scan(c, tag):
    path = DATA / f"records-{FILES[tag][2]}.parquet"
    c.sql(f"set temp_directory='{OUT}/spill'")
    c.sql(f"""create temp table chosen as select listing_id::varchar listing_id from '{path}'
        semi join (select listing_id::bigint listing_id from '{CACHE}/{tag}.parquet'
                   where coalesce(length(lower(txt)),0)<=20) using(listing_id)
        group by listing_id having count(*)>1""")
    res = c.sql(f"""select listing_id::varchar, greatest(collected_at,last_collected_at) t, response_id,raw_listing_json
             from '{path}' semi join chosen using(listing_id)""")
    versions = defaultdict(list)
    for lid, t, r, raw in res.fetchall():
        versions[lid].append((t, r, json.loads(raw)))
    report = Counter()
    status = Counter()
    output = OUT / f"earlier-{tag}.jsonl"
    with output.open("w") as f:
        for lid in sorted(versions):
            events = sorted(versions[lid], key=lambda event: event[:2])
            time, resp, current = events[-1]
            assert len((current.get("description") or "").lower()) <= 20
            choices = [
                e
                for e in events
                if e[0] < time and len((e[2].get("description") or "").lower()) >= 150
            ]
            if not choices:
                continue
            report["prior_150"] += 1
            t, r, prior = choices[-1]
            status[(prior["status"], current["status"])] += 1
            ks = [key(e[2]) for e in events if e[0] >= t]
            same = [all(k[i] == ks[-1][i] for k in ks) for i in range(3)]
            for label, val in zip(("identity", "layout", "terms"), same, strict=True):
                report[label] += int(val)
            identity, layout, terms = ks[-1]
            if (
                not all(same)
                or not all(identity)
                or str(identity[0]) != lid
                or any(layout[j] is None for j in (0, 3, 4))
                or not terms[0]
            ):
                continue
            report["complete_stable"] += 1
            if prior["status"] != "ACTIVE" or current["status"] == "DRAFT":
                continue
            report["previously_active"] += 1
            f.write(
                json.dumps(
                    dict(
                        listing_id=lid,
                        earlier=r,
                        latest=resp,
                        gap_days=(time - t) // 86400,
                        building=str(identity[1]),
                        unit=identity[-1].get("displayUnit"),
                        bedrooms=layout[0],
                        full=layout[3],
                        half=layout[4],
                        text=prior["description"],
                        final=current.get("description"),
                    ),
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(tag, report, status.most_common(7), flush=True)
    with (HERE / f"versions-{tag}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["measure", "count"])
        w.writerows(report.items())
        w.writerows((a + " to " + b, n) for (a, b), n in sorted(status.items()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=FILES)
    with duckdb.connect(config=DB) as db:
        scan(db, p.parse_args().tag)
