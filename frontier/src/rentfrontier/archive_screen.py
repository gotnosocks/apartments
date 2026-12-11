"""Screen every fit-ready listing in the latest clean pipeline build.

    python -m rentfrontier.archive_screen OUT [--catalog PIPELINE_DATASETS]

This produces review strata and history checks. Ranks use asks and all buildings.
Never use this output as features, training exclusions or automatic corrections.
"""

import argparse
import json
import tempfile
from pathlib import Path

import duckdb

from . import api_records


def compute(db, rows: Path):
    """Build the archive table in a fresh connection. Limit to columns used."""
    db.sql("set timezone='UTC'")
    db.read_parquet(str(rows)).create_view("p")
    # For each row remove its entire building's contribution to price ranks and ties.
    db.sql("""create temp table ranks as with grp as (
    select listing_id,year(price_at) yr,latest_ask,bedrooms,neighbourhood,building,
           count(*) over g - count(*) over b as peers,
           rank() over go - rank() over bo as cheaper,
           count(*) over (partition by neighbourhood,year(price_at),bedrooms,latest_ask)
           -count(*) over (partition by neighbourhood,year(price_at),bedrooms,building,latest_ask) as tied
    from p
    window g as (partition by neighbourhood,year(price_at),bedrooms),
           b as (partition by neighbourhood,year(price_at),bedrooms,building),
           go as (g order by latest_ask), bo as (b order by latest_ask))
    select listing_id,yr,peers, (cheaper+0.5*tied)/nullif(peers,0) pct from grp""")

    # Require an unambiguous prior and current timestamp.
    db.sql("""create temp table hist as
        with pieces as (select *,count(*) over(partition by building,split_unit,price_at) nt from p
        where split_unit is not null), w as (
        select listing_id,bedrooms,full_baths,square_feet,nt,
        lag(bedrooms) over win prev_bed, lag(full_baths) over win prev_bath,
        lag(square_feet) over win prev_area, lag(nt) over win prev_nt
        from pieces window win as (partition by building,split_unit order by price_at,listing_id))
        select listing_id,nt=1 and prev_nt=1 as has_prior,
        nt=1 and prev_nt=1 and bedrooms<>prev_bed as bed_change,
        nt=1 and prev_nt=1 and bedrooms=prev_bed and full_baths<>prev_bath as bath_change,
        nt=1 and prev_nt=1 and square_feet>0 and prev_area>0 and greatest(square_feet/prev_area,prev_area/square_feet)>=1.3 as area_change
        from w""")

    db.sql("""create temp table archive as
    select p.listing_id,yr,peers,pct,coalesce(has_prior,false) has_prior,bed_change,bath_change,area_change,months_free>0 as concession,
           p.square_feet is null as missing_area
    from p join ranks using(listing_id) left join hist using(listing_id)""")
    db.sql("""create temp view screen as
        select *, case when peers<100 then 'sparse' when pct<.01 then 'low'
          when pct>.99 then 'high' else 'ordinary' end as stratum
        from archive""")


def screen(out: Path, catalog: Path):
    if out.exists():
        raise FileExistsError(out)
    entry = api_records.catalog_entry(catalog)
    files = {
        name: api_records.checked(entry, name, catalog) for name in ("rows", "ads_file")
    }
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        dest = Path(work) / "report"
        dest.mkdir()
        with duckdb.connect(
            config={
                "threads": 4,
                "memory_limit": "3GB",
                "preserve_insertion_order": False,
                "temp_directory": str(Path(work) / "spill"),
            }
        ) as db:
            compute(db, Path(files["rows"]["path"]))
            db.read_parquet(files["ads_file"]["path"]).create_view("ads")
            n, ids = db.sql(
                "select count(*),count(distinct listing_id) from screen"
            ).fetchone()
            if n != ids or n != files["rows"]["rows"]:
                raise ValueError("expected one screen result per fit-ready listing")
            if db.sql(
                """select exists (
                (select listing_id from ads where in_rows) except all (select listing_id from screen)
                ) or (select count(*) from ads where in_rows)<>?""",
                params=[n],
            ).fetchone()[0]:
                raise ValueError("ads and rows disagree on the fit-ready population")
            db.sql("""select * from screen order by yr,listing_id""").write_parquet(
                str(dest / "screen.parquet"), compression="zstd"
            )
            db.sql("""select yr, stratum,count(*) as ads,count(*) filter(where has_prior) as repeats,
                count(*) filter(where bed_change) as bed_changes,count(*) filter(where bath_change) as bath_changes,
                count(*) filter(where area_change) as area_changes from screen group by all order by yr,stratum""").write_csv(
                str(dest / "years.csv"), header=True
            )
            db.sql("""select in_rows,fate,label_fate,count(*) as ads,countif(len(ledger_entries)>0) as with_ledger
                from ads group by all order by in_rows,fate,label_fate""").write_csv(
                str(dest / "coverage.csv"), header=True
            )
            totals = dict(
                db.sql(
                    "select stratum,count(*) from screen group by all order by stratum"
                ).fetchall()
            )
        report = dict(inputs=files, strata=totals)
        (dest / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        dest.rename(out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--catalog", type=Path, default=api_records.DATASETS)
    args = parser.parse_args()
    print(json.dumps(screen(args.out, args.catalog), indent=2))
