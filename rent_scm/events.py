"""Extract dated price and status paths from the same archived answers as the panel."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .prepare import ROOT, SNAPSHOT, WORK, manifest, verify

SCHEMA = json.dumps(
    {
        "statusChanges": [{"changedAt": "VARCHAR", "status": "VARCHAR"}],
        "pricing": {"priceChanges": [{"changedAt": "VARCHAR", "price": "DOUBLE"}]},
    }
)


def extract(root: Path, work: Path) -> None:
    """Duplicate answers are coalesced. Match last fetch, not first response id."""
    meta = manifest(root, SNAPSHOT)
    for key in ("records", "ads_file"):
        verify(root / meta[key]["path"], meta[key]["sha256"])
    db = duckdb.connect(
        config={
            "threads": 2,
            "memory_limit": "1150MB",
            "preserve_insertion_order": False,
            "temp_directory": str(work / "tmp"),
        }
    )
    db.read_parquet(str(work / "panel.parquet")).create_view("p")
    db.read_parquet(str(root / meta["records"]["path"])).create_view("raw")
    db.read_parquet(str(root / meta["ads_file"]["path"])).create_view("ads")
    # Match microsecond timestamps to the listing export before interpreting any log.
    db.execute("""
        create temp table keys as
        select a.listing_id,epoch_us(a.fetched) as stamp from (
            select listing_id::bigint as listing_id,fetched from ads where in_rows
        ) a semi join p using (listing_id)
    """)
    path = work / "events.parquet"
    tmp = path.with_suffix(".partial")
    # Project and compress *before* joining. Otherwise the join can spill
    # gigabytes of irrelevant text and nested objects on a small host.
    with TemporaryDirectory(dir=work) as scratch:
        narrow = Path(scratch) / "narrow.parquet"
        db.execute(
            f"""copy (
              select listing_id,epoch_us(to_timestamp(last_collected_at)) as stamp,
                json_transform(raw_listing_json,'{SCHEMA}') as v
              from raw where listing_type='rental'
            ) to ? (format parquet,compression zstd)""",
            [str(narrow)],
        )
        db.read_parquet(str(narrow)).create_view("narrow")
        db.execute(
            """copy (
              select listing_id,v.statusChanges as statuses,v.pricing.priceChanges as prices
              from narrow semi join keys using(listing_id,stamp)
            ) to ? (format parquet,compression zstd)""",
            [str(tmp)],
        )
    db.read_parquet(str(tmp)).create_view("logs")
    audit = (
        db.sql("""
        select (select count(*) from p) as expected, count(*) as n,
          count(distinct listing_id) as unique_ids,
          sum(len(prices)) as prices,sum(len(statuses)) as statuses,
          countif(coalesce(len(prices),0)=0) as without_prices,
          countif(coalesce(len(statuses),0)=0) as without_statuses
        from logs
    """)
        .df()
        .iloc[0]
        .astype(int)
        .to_dict()
    )
    if audit["expected"] != audit["n"] or audit["n"] != audit["unique_ids"]:
        raise ValueError(f"Incomplete match to the snapshot: {audit}")
    audit["crosscheck"] = (
        db.sql("""
        select year(day) as yr,count(*) as n,
        countif(rent=prices[1].price) as first_price_matches,
        countif(gross=prices[-1].price) as last_price_matches
        from logs join p using(listing_id)
        where day between '2024-01-01' and '2026-11-30'
        group by 1 order by 1
    """)
        .df()
        .astype(int)
        .to_dict("records")
    )
    # Verify the local calendar convention on the raw history strings. The
    # policy clock deliberately takes the recorded New York wall time.
    audit["clock"] = {}
    for field in ("prices", "statuses"):
        src = db.sql(f"""
            with stamps as (select unnest({field}).changedAt as stamp from logs)
            select count(*) as records,
                countif(ends_with(stamp,'-04:00')) as daylight,
                countif(ends_with(stamp,'-05:00')) as standard,
                countif(try_cast(left(stamp,23) as timestamp) is null) as unreadable,
                countif((try_cast(stamp as timestamptz) at time zone 'America/New_York')
                       ::date <> try_cast(left(stamp,10) as date)) as different_day
            from stamps
        """)
        audit["clock"][field] = src.df().iloc[0].astype(int).to_dict()
    db.close()
    tmp.rename(path)
    print(audit)
    (work / "events.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    extract(args.root, args.work)
