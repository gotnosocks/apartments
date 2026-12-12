"""Separate different clocks from ambiguous dates or changed source coverage."""

import csv
from datetime import date
import json
from pathlib import Path
import sys

import duckdb

from compare import SNAPSHOTS, HERE, earlier
from rentfrontier.b0data import sha256


def compare(db, root, prefix):
    src = earlier(prefix)
    m = json.loads((src / "manifest.json").read_text())["market"]
    day = date.fromisoformat(m["scoring_day"])
    ads = Path(m["ads"])
    assert sha256(ads) == m["ads_sha256"]
    db.read_parquet(str(ads)).create_view("ads", replace=True)
    db.read_parquet(str(src / "rows.parquet")).create_view("frozen", replace=True)
    db.read_parquet(str(root / str(day) / "rows.parquet")).create_view(
        "backtest", replace=True
    )
    db.sql(f"""create or replace temp table moved as
        select f.listing_id, f.status earlier_status,b.status later_status,
          f.latest_ask<>b.latest_ask edited, b.off_day is null missing_off,
          greatest(b.off_day,b.final_day) end_proxy,
          date '{day}' cutoff, date '{day}'-greatest(b.off_day,b.final_day) age_proxy
        from frozen f join backtest b using(listing_id) where f.open and not b.open""")
    q = db.sql("""with c as (select m.*,cast(a.fetched at time zone 'America/New_York' as date) captured
                 from moved m left join ads a using(listing_id))
          select cutoff, earlier_status,
            case when later_status='IN_CONTRACT' then 'contract'
                 when later_status in ('DELISTED','NO_LONGER_AVAILABLE','RENTED') then 'terminal'
                 else 'other' end as later,
            case when captured between cutoff-1 and cutoff then 'recent'
                 when captured < cutoff-1 then 'stale' else 'unknown_or_after' end as prior,
            count(*) n, countif(edited) asks_changed,
            countif(missing_off) missing_exit,
            countif(age_proxy>1) proxy_older_than_day_before,
            countif(not missing_off and end_proxy<captured) end_before_capture,
            countif(not missing_off and end_proxy=captured) same_day,
            countif(not missing_off and end_proxy>captured) end_after_capture
          from c group by all order by 1,2,3,4""")
    rows = q.to_arrow_table().to_pylist()
    assert (
        sum(r["n"] for r in rows)
        == db.sql("select count(distinct listing_id) from moved").fetchone()[0]
    )
    return rows


if __name__ == "__main__":
    with duckdb.connect(config={"memory_limit": "960MB", "threads": 2}) as db:
        result = [r for k in SNAPSHOTS for r in compare(db, Path(sys.argv[1]), k)]
    with (HERE / "timing.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(result)
