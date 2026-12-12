"""Check whether one-year repeat offers track changes in NYC's published guidelines.

The unobserved legal base, occupancy and lease start are not inferred here.
The price marker uses only the prior ad, which may have been archived later.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd

from .evaluate import dump, load
from .prepare import ROOT, SNAPSHOT, WORK, manifest, verify

HERE = Path(__file__).with_name("results")
PATTERN = r"\brent[ -]*stabili[sz](?:ed|ation|ing|e)\b"
NEGATIVE = (
    r"\b(?:not|no|never|non|isn['’]t|isnt|no longer|not subject to|not a|not under|not currently|not an?)"
    r"[ -]+(?:an?[ -]+)?rent[ -]*stabili|\bfree market.{0,30}\bnot.{0,12}stabili|\bde[ -]*stabili"
)
SCHEDULE = {2022: 325, 2023: 300, 2024: 275, 2025: 300, 2026: 0}
RATES = (325, 300, 275)
TOLERANCE = 1.10


def markers(db: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return db.execute(
        """with src as (
       select r.listing_id::bigint as listing_id, collected_at, response_id,
           lower(coalesce(raw_listing_json->>'$.description','')) as txt
       from records r where r.listing_type='rental'
    ), marks as (
       select listing_id,collected_at,response_id,regexp_matches(txt,?) as flag,
           regexp_matches(txt,?) as negative from src
    )
    select listing_id,negative from (select * from marks
        qualify row_number() over(partition by listing_id order by collected_at,response_id)=1)
    where flag order by listing_id""",
        [PATTERN, NEGATIVE],
    ).df()


def pairs(db: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Fetch only immediate predecessors. Do not skip conflicting or unclosed ads."""
    db.sql("""create temp table links as
       select listing_id, lag(listing_id) over(partition by uid order by day, listing_id) as prev
       from panel where day>='2014-01-01' and day<'2026-12-01'
    """)
    return db.sql("""
        select a.listing_id,a.bid,a.uid,a.area,a.boro,a.day,a.rent,a.net,a.gross,
          b.listing_id as prev,b.day as earlier,b.end_day as prior_end,b.rent as prev_open,
          b.gross as prev_gross,b.net as prev_net,b.captured as captured_prior,
          m.listing_id is not null and not m.negative and not coalesce(c.program,false) as marked,
          not coalesce(b.regulated,false) and coalesce(b.described,false) and m.listing_id is null
              and not coalesce(c.program,false) as comparison,
          abs(b.gross%5)>0 as odd
        from links l join panel a on a.listing_id=l.listing_id join panel b on b.listing_id=l.prev
        left join tags m on m.listing_id=l.prev left join program c on c.listing_id=l.prev
        where a.day>='2016-01-01' and a.bid=b.bid and a.uid=b.uid
          and a.beds=b.beds and a.baths=b.baths and b.gross>=1200
          and a.day-b.day between 305 and 425 and b.end_day+7<a.day
          and (b.sqft is null or a.sqft is null or
               abs(ln(nullif(b.sqft,0)/nullif(a.sqft,0)))<.10)
        order by a.day,a.listing_id
    """).df()


def extract(work: Path, root: Path) -> dict:
    spec = manifest(root, SNAPSHOT)["records"]
    verify(root / spec["path"], spec["sha256"])
    verify(
        work / "panel.parquet",
        load(HERE / "arrival_plan.json")["history_sha256"]["panel.parquet"],
    )
    with (
        TemporaryDirectory(dir=work) as tmp,
        duckdb.connect(
            config={
                "memory_limit": "820MB",
                "threads": 2,
                "preserve_insertion_order": False,
                "temp_directory": tmp,
            }
        ) as db,
    ):
        db.read_parquet(str(root / spec["path"])).create_view("records")
        db.read_parquet(str(work / "program.parquet")).create_view("program")
        db.read_parquet(str(work / "panel.parquet")).create_view("panel")
        print("Extracting nonmonetary language in chronological order", flush=True)
        tagged = markers(db)
        if tagged.listing_id.duplicated().any():
            raise ValueError("Duplicate tag")
        db.register("tags", tagged)
        print("Linking consecutive openings", flush=True)
        d = pairs(db)
    if (
        d.listing_id.duplicated().any()
        or (d.marked & d.comparison).any()
        or not (
            (d.prior_end + pd.Timedelta(days=7) < d.day).all()
            and (d.day - d.earlier).dt.days.between(305, 425).all()
        )
    ):
        raise ValueError("Incorrect timing, record identity, or group overlap")
    d["period"] = d.day.dt.year - (d.day.dt.month < 10).astype(int)
    d.to_parquet(work / "guidelines.parquet", compression="zstd", index=False)
    info = dict(
        n=len(d),
        tags=len(tagged),
        excluded_negated=int(tagged.negative.sum()),
        n_marked=int(d.marked.sum()),
        n_controls=int(d.comparison.sum()),
        prior_captured_in_time=int((d.marked & d.captured_prior.lt(d.day)).sum()),
        schedule_bp=SCHEDULE,
        method="One-year rates by October of commencement year",
    )
    dump(work / "guideline_sample.json", info)
    return info


def match(
    d: pd.DataFrame,
    bp: int,
    target: str = "rent",
    baseline: str = "prev_gross",
    tolerance: float = TOLERANCE,
) -> np.ndarray:
    delta = d[target].to_numpy(dtype=float) - d[baseline].to_numpy(dtype=float) * (
        1 + bp / 10000
    )
    if not np.isfinite(delta).all():
        raise ValueError("Invalid price")
    return (np.abs(delta) <= tolerance + 1.0e-8).astype(float)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(extract(args.work, args.root))
