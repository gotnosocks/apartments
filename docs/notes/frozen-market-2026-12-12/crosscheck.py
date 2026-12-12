"""Compare accepted outcomes against an independent episode table and actual replies."""

import csv
import json
from pathlib import Path
import re
import sys

import duckdb

from compare import HERE
from rentfrontier.b0data import sha256

PIPELINE = Path("/data1/apartments/pipeline")


def pinned(db):
    data = PIPELINE / "datasets"
    (m,) = [
        json.loads(line)
        for line in (data / "catalog.ndjson").read_text().splitlines()
        if json.loads(line).get("ads_file", {}).get("path")
        == "ads-890e28b70fe742ba.parquet"
    ]
    for name in ("market", "answers"):
        spec = m["models"]["ads." + name]
        path = spec["table"]
        assert re.fullmatch(r"pipeline\.sqlmesh__ads\.ads__" + name + r"__[0-9]+", path)
        assert db.sql("select count(*) from " + path).fetchone()[0] == spec["rows"]
        db.sql(f"create temp view {name} as select * from {path}")
    return m["ads_file"]["sha256"]


def check(db, p, sha):
    m = json.loads((p / "manifest.json").read_text())
    assert m["later_ads"] == sha and m["outcomes_sha256"] == sha256(
        p / "outcomes.parquet"
    )
    db.sql(f"""create or replace temp view y as from '{p}/outcomes.parquet'""")
    assert (
        db.sql("""select count(*) from y where (reason='observed') is distinct from
       (off_day is not null) or (reason='observed') is distinct from (followup_ask is not null)""").fetchone()[
            0
        ]
        == 0
    )
    db.sql("""create or replace temp table matched as
        select y.*, a.fetched old_time,b.fetched last_time
        from y left join answers a on y.prior_response_id=a.response_id and a.listing_id=y.listing_id::bigint
                and a.outcome='record' and a.status=y.earlier_status
            left join answers b on y.later_response_id=b.response_id and b.listing_id=y.listing_id::bigint
                and b.outcome='record' and b.status=y.later_status
        where reason='observed'""")
    n, distinct, missing, bad = db.sql("""select count(*),count(distinct y.listing_id),
        countif(old_time is null or last_time is null or last_time<=old_time),
        countif(t.active_spans is distinct from 1 or t.off_day is distinct from y.off_day
         or t.ending is distinct from y.later_status)
        from matched y left join market t using(listing_id)""").fetchone()
    assert n == distinct == m["reasons"]["observed"] and missing == bad == 0, (
        n,
        distinct,
        missing,
        bad,
    )
    observations = (
        db.sql("""with ordered as (
        select m.listing_id,a.fetched,a.response_id,a.status,a.outcome,m.last_time,
          max(a.fetched) filter(a.status in ('DELISTED','NO_LONGER_AVAILABLE','RENTED'))
            over(partition by m.listing_id order by a.fetched,a.response_id rows between unbounded preceding and 1 preceding) last_end
        from matched m join answers a on m.listing_id::bigint=a.listing_id and a.fetched>=m.old_time)
        select count(distinct listing_id) filter(status='ACTIVE' and last_end is not null) reopened,
          count(distinct listing_id) filter(outcome='missing' and fetched>last_time) trailing_missing,
          count(distinct listing_id) filter(status in ('RENTED','DELISTED','NO_LONGER_AVAILABLE') and fetched<last_time) earlier_terminal,
          count(distinct listing_id) filter(status='TEMPORARILY_OFF_MARKET') paused
        from ordered""")
        .to_arrow_table()
        .to_pylist()[0]
    )
    return dict(
        day=m["scoring_day"],
        snapshot=p.name[2:],
        open=m["open"],
        observed=n,
        **observations,
    )


if __name__ == "__main__":
    base = Path(sys.argv[1])
    with duckdb.connect(
        str(PIPELINE / "state/pipeline.duckdb"),
        read_only=True,
        config={"threads": 1, "memory_limit": "820MB"},
    ) as db:
        sha = pinned(db)
        rows = []
        for path in sorted(base.glob("y-???????")):
            row = check(db, path, sha)
            print(row, flush=True)
            rows.append(row)
    assert len(rows) == 7
    assert all(
        not (r["reopened"] or r["paused"] or r["earlier_terminal"]) for r in rows
    )
    with (HERE / "crosscheck.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda x: x["day"]))
