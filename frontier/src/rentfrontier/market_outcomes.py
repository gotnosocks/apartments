"""Attach later observations to the open ads of a frozen market, for evaluation only.

    python -m rentfrontier.market_outcomes EARLIER LATER OUT

Use two current-market snapshots, not calendar reconstructions. OUT is
a separate directory without any training data. The only price it can
contain is the later net-effective asking rent for an eligible closure.
"""

import argparse
import json
import math
import tempfile
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from .b0data import sha256
from .market import OPEN

NY = ZoneInfo("America/New_York")
TERMINAL = {"RENTED", "NO_LONGER_AVAILABLE", "DELISTED"}
SCHEMA = pa.schema(
    [
        ("listing_id", pa.string()),
        ("earlier_status", pa.string()),
        ("later_status", pa.string()),
        ("prior_response_id", pa.int64()),
        ("later_response_id", pa.int64()),
        ("reason", pa.string()),
        ("off_day", pa.date32()),
        ("followup_ask", pa.float64()),
    ]
)


def registered(db, src, prefix):
    m = json.loads((src / "manifest.json").read_text())
    market = m["market"]
    if market["backtest"] is not False:
        raise ValueError("expected a captured market, not a backtest")
    rows = src / "rows.parquet"
    ads = Path(market["ads"])
    if (
        sha256(rows) != m["rows_sha256"]
        or sha256(ads) != market["ads_sha256"]
        or market["ads_sha256"] != m["build"]["ads"]["sha256"]
    ):
        raise ValueError("market rows or ads do not match their manifest")
    db.read_parquet(str(rows)).create_view(prefix)
    ads_table = db.read_parquet(str(ads))
    if (
        str(ads_table.types[ads_table.columns.index("fetched")])
        != "TIMESTAMP WITH TIME ZONE"
    ):
        raise ValueError("expected timestamps with time zone")
    ads_table.create_view(prefix + "_ads")
    n, ids, opened, bad = (
        db.sql(f"""select count(*), count(distinct listing_id), countif(open),
        countif(open is distinct from coalesce(status in {OPEN},false) or open is null)
        from {prefix}""").fetchone()
    )
    if n != ids or bad or n != m["rows"] or opened != market["open"]:
        raise ValueError("invalid market membership")
    return m


def history_reason(row):
    """Require one episode in the final answer. The source may rewrite its history."""
    if row["matches"] != 1 or abs(row["record_at"] - row["later_at"]) > 0.00001:
        return "capture_mismatch"
    if row["raw_id"] != row["listing_id"] or row["raw_status"] != row["later_status"]:
        return "capture_mismatch"
    events = []
    try:
        for event in json.loads(row["changes"] or "[]"):
            when = datetime.fromisoformat(event["changedAt"])
            if when.utcoffset() is None or when.timestamp() > row["later_at"]:
                return "invalid_history"
            events.append((when, event["status"]))
    except (ValueError, KeyError, TypeError):
        return "invalid_history"
    events.sort(key=lambda e: e[0])
    if not events or events[-1][1] != row["later_status"]:
        return "invalid_history"
    starts = []
    exits = []
    previous = None
    last_time = None
    for when, status in events:
        if not isinstance(status, str) or (when == last_time and status != previous):
            return "invalid_history"
        last_time = when
        if status == "ACTIVE" and previous != "ACTIVE":
            starts.append(when.astimezone(NY).date())
        if previous in ("ACTIVE", "IN_CONTRACT") and status not in (
            "ACTIVE",
            "IN_CONTRACT",
        ):
            exits.append(when.astimezone(NY).date())
        previous = status
    if len(starts) > 1:
        return "reopened"
    if starts != [row["first_day"]] or exits != [row["off_day"]]:
        return "invalid_history"
    if row["intermediate_exit"]:
        return "intermediate_exit"
    return "observed"


def classify(row, day):
    if row["earlier_status"] != "ACTIVE":
        return "paused"
    prior = datetime.fromtimestamp(row["prior_at"], NY).date()
    if not day - timedelta(days=1) <= prior <= day:
        return "outside_capture_window"
    if not row["first_day"] or row["first_day"] > day:
        return "invalid_start"
    if row["later_at"] is None:
        return "missing"
    if row["later_status"] in OPEN:
        return "still_open"
    if row["later_status"] not in TERMINAL:
        return "unresolved"
    if not row["included"]:
        return "later_ineligible"
    if (
        row["later_response_id"] is None
        or row["prior_response_id"] == row["later_response_id"]
        or datetime.fromtimestamp(row["later_at"], NY).date() <= day
    ):
        return "no_fresh_answer"
    if not row["same_identity"]:
        return "identity_changed_or_unknown"
    if row["open_on_page"] != 1:
        return "multiple_open_ads"
    if not row["same_layout"]:
        return "layout_changed_or_unknown"
    if row["later_first"] != row["first_day"]:
        return "start_changed"
    end = row["off_day"]
    if (
        end is None
        or end <= day
        or end > datetime.fromtimestamp(row["later_at"], NY).date()
    ):
        return "unconfirmed_exit"
    if not row["final_day"] or not row["first_day"] <= row["final_day"] <= end:
        return "ask_outside_episode"
    ask = row["ask"]
    if ask is None or not math.isfinite(ask) or ask <= 0:
        return "invalid_ask"
    return history_reason(row)


def capture_evidence(db, records, expected):
    """Pair raw captures for evaluation. This includes rejected outcomes, never export it."""
    db.sql("""create temp table cohort as select listing_id, building, status, first_day,
        bedrooms, full_baths, half_baths from earlier where open""")
    db.sql("""create temp table joined as
        select p.listing_id, p.status earlier_status, b.status later_status,
          a.response_id prior_response_id, b.response_id later_response_id,
          epoch(a.fetched) prior_at, epoch(b.fetched) later_at,
          p.first_day, b.first_day later_first, b.off_day, l.final_day, l.latest_ask ask,
          l.listing_id is not null included,
          count(*) over (partition by a.page,a.unit_id) open_on_page,
          a.page!='' and a.page=b.page and a.unit_id!='' and a.unit_id=b.unit_id
            and p.building!='' and p.building=l.building and a.building_id!='' and a.building_id=b.building_id same_identity,
          p.bedrooms=l.bedrooms and p.full_baths=l.full_baths and p.half_baths=l.half_baths
            and (a.square_feet is null or b.square_feet is null or a.square_feet=b.square_feet) same_layout,
          a.status is not distinct from p.status and a.first_day is not distinct from p.first_day
            and a.fetched is not null and a.response_id is not null
            and (l.listing_id is null or (l.status is not distinct from b.status
              and l.off_day is not distinct from b.off_day and l.first_day is not distinct from b.first_day)) as consistent_ads
        from cohort p left join earlier_ads a using(listing_id)
        left join later_ads b using(listing_id) left join later l using(listing_id)""")
    n, ids, bad = db.sql(
        "select count(*), count(distinct listing_id), countif(not consistent_ads) from joined"
    ).fetchone()
    if n != expected or n != ids or bad:
        raise ValueError("inconsistent source ads for the open cohort")
    db.read_parquet(str(records)).create_view("records")
    # A repeated payload can keep the response ID of its first capture.
    # Select the latest capture independently and reject tied winners.
    cursor = db.sql(f"""with captures as (
        select a.listing_id, a.prior_at, a.later_at, r.collected_at,
          greatest(r.collected_at,r.last_collected_at) as last_at,
          json_extract_string(raw_listing_json, ['$.id','$.status','$.statusChanges']) j
        from records r join joined a on r.listing_id=a.listing_id::bigint
        where a.later_status in {tuple(sorted(TERMINAL))}
       ), ranked as (
        select *, max(last_at) over (partition by listing_id) as record_at from captures
       ), evidence as (
        select listing_id, record_at, countif(last_at=record_at) matches,
          any_value(j) filter (last_at=record_at) as payload,
          bool_or(j[2] in {tuple(sorted(TERMINAL | {"TEMPORARILY_OFF_MARKET"}))}
            and last_at>prior_at+0.00001 and collected_at<later_at-0.00001) intermediate_exit
        from ranked group by 1,2
       )
       select a.*,record_at,matches,intermediate_exit,payload[1] raw_id,
        payload[2] raw_status,payload[3] changes
       from joined a left join evidence using(listing_id) order by a.listing_id""")
    return cursor.to_arrow_table().to_pylist()


def observations(db, records, day, expected):
    for row in capture_evidence(db, records, expected):
        reason = classify(row, day)
        yield {k: row[k] for k in SCHEMA.names if k in row} | {
            "reason": reason,
            "off_day": row["off_day"] if reason == "observed" else None,
            "followup_ask": row["ask"] if reason == "observed" else None,
        }


def build(earlier: Path, later: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        with duckdb.connect(
            config={
                "threads": 2,
                "memory_limit": "1800MB",
                "temp_directory": temp,
                "preserve_insertion_order": False,
            }
        ) as db:
            past = registered(db, earlier, "earlier")
            future = registered(db, later, "later")
            day = date.fromisoformat(past["market"]["scoring_day"])
            if day >= date.fromisoformat(future["market"]["scoring_day"]):
                raise ValueError("expected a later market day")
            records = future["build"]["records"]
            if sha256(Path(records["path"])) != records["sha256"]:
                raise ValueError("records do not match manifest")
            rows = list(observations(db, records["path"], day, past["market"]["open"]))
        dest = Path(temp) / "outcomes"
        dest.mkdir()
        file = dest / "outcomes.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), file)
        result = dict(
            earlier_rows=past["rows_sha256"],
            later_rows=future["rows_sha256"],
            earlier_ads=past["market"]["ads_sha256"],
            later_ads=future["market"]["ads_sha256"],
            records=records["sha256"],
            scoring_day=day.isoformat(),
            through=future["market"]["scoring_day"],
            open=len(rows),
            reasons=dict(Counter(r["reason"] for r in rows)),
            outcomes_sha256=sha256(file),
        )
        (dest / "manifest.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
        dest.rename(out)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("earlier", "later", "out"):
        parser.add_argument(name, type=Path)
    print(json.dumps(build(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
