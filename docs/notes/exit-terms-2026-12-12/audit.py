"""Use the last ACTIVE record and a later answer without inferring a lease price."""

from collections import Counter, defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import duckdb
import pyarrow.parquet as pq

from rentfrontier.net_months import net_months
from rentfrontier.market_outcomes import TERMINAL

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "description-availability-2026-12-12"))
from versions import key

sys.path.insert(0, str(HERE.parent / "frozen-market-2026-12-12"))
from crosscheck import PIPELINE, pinned

NY = ZoneInfo("America/New_York")
PRIVATE = Path("output/exit")


def offer(gross, months, term, net):
    return bool(
        gross
        and months
        and term
        and net
        and 0 < months < term
        and abs(gross * (term - months) / term - net) <= 1
    )


def tally(values):
    g, m, t, n, g1, m1, t1, n1 = values
    same = bool(g and g > 0 and g == g1)
    valid = offer(g, m, t, n)
    blank = m1 is None and t1 is None and n1 is None
    return Counter(
        ads=1,
        stable=int(same),
        offer=int(valid),
        stable_offer=int(same and valid),
        lost=int(valid and blank),
        stable_lost=int(same and valid and blank),
        stable_kept=int(same and valid and (m, t, n) == (m1, t1, n1)),
    )


def controls(db, counts):
    db.sql("""create temp table recent as select listing_id, epoch(fetched) at_time,
        status, page_price,months_free,lease_term,net_effective_rent,
        row_number() over(partition by listing_id order by fetched desc,response_id desc) as pos
        from answers where outcome='record' qualify pos<=2""")
    db.sql("""create temp table controls as select a.listing_id, a.page_price g,a.months_free m,
          a.lease_term t,a.net_effective_rent n,b.page_price g1,b.months_free m1,
          b.lease_term t1,b.net_effective_rent n1
          from recent a join recent b using(listing_id)
          where a.pos=2 and b.pos=1 and a.status='ACTIVE' and b.status='ACTIVE'
          and a.at_time<b.at_time""")
    for row in db.sql("""select c.* exclude(listing_id),ad.in_rows from controls c
            join ads ad on c.listing_id=ad.listing_id::bigint""").fetchall():
        stats = tally(row[:-1])
        counts["all_active_control"].update(stats)
        if row[-1]:
            counts["eligible_active_control"].update(stats)


def check(db):
    pinned(db)
    ads = PIPELINE / "datasets/ads-890e28b70fe742ba.parquet"
    rows = PIPELINE / "datasets/rows-909cb2223723d2e6.parquet"
    db.sql(f"create temp view ads as from '{ads}'")
    db.sql("""create temp table ends as select listing_id,
        max(fetched) filter(status='ACTIVE') act,max(fetched) latest
        from answers where outcome='record' group by 1 having act<latest""")
    return {
        i: rest
        for i, *rest in db.sql(f"""with pauses as (
        select a.listing_id, countif(a.status='TEMPORARILY_OFF_MARKET') paused
        from answers a join ends e using(listing_id) where a.fetched>act group by 1)
        select m.listing_id::bigint,m.active_spans,m.off_day,m.ending,
          p.paused,b.latest_gross,b.latest_ask,b.months_free,b.lease_term
        from market m join pauses p on m.listing_id=p.listing_id::bigint
         left join '{rows}' b on m.listing_id=b.listing_id""").fetchall()
    }


def analyze(row, matched):
    i = row["listing_id"]
    a, b = (json.loads(row[k + "_raw"]) for k in ("active", "last"))
    assert a["status"] == "ACTIVE" and row["status"] == b["status"]
    fields = ("price", "monthsFree", "leaseTermMonths", "netEffectiveRent")
    g, m, t, n, g1, m1, t1, n1 = values = [
        doc["pricing"].get(k) for doc in [a, b] for k in fields
    ]
    stats = tally(values)
    if not stats["stable_lost"]:
        return stats, None
    stats["same_text"] = int(
        bool(a["description"]) and a["description"] == b["description"]
    )
    stats["empty_text"] = int(not b["description"])
    stats["matches_free_months"] = int(net_months(b["description"]) == m)
    stats["matches_annual"] = int(
        t == 12 and net_months(b["description"], annual_only=True) == m
    )
    if not row["in_rows"] or b["status"] not in TERMINAL or matched is None:
        return stats, None
    spans, off, ending, paused, gross, latest, free, term = matched
    identity, layout, _ = key(a)
    at = datetime.fromtimestamp(row["active_at"], NY).date()
    if not (
        ending == b["status"]
        and off
        and 0 <= (off - at).days <= 7
        and spans == 1
        and not paused
        and all(identity)
        and (identity, layout) == key(b)[:2]
        and a["pricing"].get("priceChanges") == b["pricing"].get("priceChanges")
        and gross == latest == g
        and free is None
        and term is None
    ):
        return stats, None
    stats["review"] = 1
    for k in ("same_text", "empty_text", "matches_free_months", "matches_annual"):
        stats["review_" + k] = stats[k]
    return stats, dict(
        listing_id=i,
        active_sha=row["active_sha"],
        last_sha=row["last_sha"],
        gap_days=(off - at).days,
        months=m,
        term=t,
        amount=round(g * m / t, 2),
        text_unchanged=stats["same_text"],
        exact_annual=stats["matches_annual"],
        status=ending,
    )


def run():
    counts = defaultdict(Counter)
    with duckdb.connect(
        str(PIPELINE / "state/pipeline.duckdb"),
        read_only=True,
        config={"threads": 2, "memory_limit": "1350MB"},
    ) as db:
        extra = check(db)
        controls(db, counts)
    assert len(extra) == 16313
    review = []
    ids = set()
    for tag in ["fit", "archive"]:
        for batch in pq.ParquetFile(
            f"output/active/{tag}.parquet", pre_buffer=False
        ).iter_batches(batch_size=256):
            for row in batch.to_pylist():
                i = row["listing_id"]
                stats, target = analyze(row, extra[i] if tag == "archive" else None)
                groups = [tag]
                if tag == "fit":
                    ids.add(i)
                if row["in_rows"]:
                    groups.extend([tag + "_eligible", tag + "_" + row["status"]])
                    if tag == "archive":
                        groups.append("repeat" if i in ids else "new")
                for k in groups:
                    counts[k].update(stats)
                if target:
                    review.append(target)
    print(len(review))
    keys = sorted(set().union(*counts.values()))
    with (HERE / "summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["population", *keys])
        for k, v in sorted(counts.items()):
            w.writerow([k, *[v[j] for j in keys]])
    if review:
        with (PRIVATE / "review.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(review[0]))
            w.writeheader()
            w.writerows(review)


if __name__ == "__main__":
    run()
