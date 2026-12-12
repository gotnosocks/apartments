"""Most recent nominal offer, available before the new ad and excluding ambiguous repeats."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd

from .evaluate import dump, load
from .guidelines import markers
from .index import DATE
from .prepare import ROOT, SNAPSHOT, WORK, manifest, verify

HERE = Path(__file__).with_name("results")
MAX_DAYS = 1461


def eligible(f: pd.DataFrame, prior: pd.DataFrame) -> pd.DataFrame:
    """A key match alone cannot authorize the price, controls or intervention."""
    required = ["listing_id", "uid", "bid", "day", "beds", "baths", "sqft"]
    d = f[required].merge(
        prior,
        how="left",
        on="listing_id" if "listing_id" in prior else "uid",
        validate="1:1" if "listing_id" in prior else "m:1",
    )
    if len(f) != len(d) or not np.array_equal(f.listing_id, d.listing_id):
        raise ValueError("Invalid prior match")
    days = (pd.to_datetime(d.day) - pd.to_datetime(d.prior_day)).dt.days
    keep = (
        d.bid.eq(d.prior_bid)
        & d.beds.eq(d.prior_beds)
        & d.baths.eq(d.prior_baths)
        & days.between(1, MAX_DAYS)
        & (d.prev_gross > 0)
        & ((pd.to_datetime(d.prior_end) + pd.Timedelta(days=7)) < pd.to_datetime(d.day))
        & (
            d.sqft.isna()
            | d.prior_sqft.isna()
            | (np.log(d.sqft / d.prior_sqft).abs() < 0.10)
        )
    )
    z = f.copy()
    z["prior_gap"] = np.where(keep, days, np.nan)
    z["prev_gross"] = np.where(keep, d.prev_gross, np.nan)
    z["marked"] = (keep & d.prior_marked.eq(True)).to_numpy()
    z["annual"] = (keep & days.between(305, 425) & (d.prev_gross >= 1200)).to_numpy()
    return z


def snapshot(work: Path, root: Path, date: str) -> dict:
    """Save the last released offer per unit, dropping any superseded by a more recent ad."""
    if date != DATE:
        raise ValueError("Build a matching as-of index first")
    src = manifest(root, SNAPSHOT)["records"]
    verify(root / src["path"], src["sha256"])
    verify(
        work / "panel.parquet",
        load(HERE / "arrival_plan.json")["history_sha256"]["panel.parquet"],
    )
    folder = work / "prices"
    folder.mkdir(exist_ok=True)
    with (
        TemporaryDirectory(dir=work) as tmp,
        duckdb.connect(
            config={
                "memory_limit": "950MB",
                "threads": 1,
                "preserve_insertion_order": False,
                "temp_directory": tmp,
            }
        ) as db,
    ):
        db.read_parquet(str(root / src["path"])).create_view("records")
        tag = markers(db)
        if (
            len(tag) != load(HERE / "guideline_sample.json")["tags"]
            or tag.listing_id.duplicated().any()
        ):
            raise ValueError("Language screen changed")
        db.register("tagged", tag)
        db.read_parquet(str(work / "program.parquet")).create_view("program")
        db.read_parquet(str(work / "panel.parquet")).create_view("panel")
        db.execute("""create temp table tagged_ads as select t.listing_id from tagged t
             left join program c using(listing_id)
             where not t.negative and not coalesce(c.program,false)""")
        db.sql("select listing_id from tagged_ads order by listing_id").write_parquet(
            str(folder / "tags.parquet")
        )
        # Rank all earlier ads before applying eligibility. Never fall back
        # to an older offer when the most recent one has not yet been released.
        db.execute(
            """copy (
          with latest as (select uid,listing_id from panel
                 where day between $date::date-1461 and $date::date-1
                 qualify row_number() over(partition by uid order by day desc, listing_id desc)=1)
          select q.uid,p.bid prior_bid,p.day prior_day,p.end_day prior_end,p.beds prior_beds,
                 p.baths prior_baths,p.sqft prior_sqft,p.gross prev_gross,m.listing_id is not null prior_marked
          from latest q join panel p using(uid,listing_id) left join tagged_ads m using(listing_id)
          where p.end_day+7<$date::date order by q.uid
        ) to $out (format parquet, compression zstd)""",
            dict(date=date, out=str(folder / "last.parquet")),
        )
        n, unique, last = (
            db.read_parquet(str(folder / "last.parquet"))
            .aggregate("count(*), count(distinct uid), max(prior_end)")
            .fetchone()
        )
    if n != unique or not (
        pd.Timestamp(last) + pd.Timedelta(days=7) < pd.Timestamp(date)
    ):
        raise ValueError("Invalid prior index")
    hashes = {}
    for name in ("last.parquet", "tags.parquet"):
        with (folder / name).open("rb") as h:
            hashes[name] = hashlib.file_digest(h, "sha256").hexdigest()
    result = dict(date=date, rows=n, last_end=str(last), files=hashes)
    dump(work / "prior_snapshot.json", result)
    return result


def sample(work: Path, test: bool) -> pd.DataFrame:
    """Join only the relevant estimation window. Build lag information before restricting layout."""
    start, stop = ("2026-07-01", "2026-12-01") if test else ("2026-03-01", "2026-07-01")
    verify(
        work / "index" / "sequential.parquet",
        load(HERE / "numerical.json")["hashes"]["index/sequential.parquet"],
    )
    verify(
        work / "prices" / "tags.parquet",
        load(HERE / "prior_snapshot.json")["files"]["tags.parquet"],
    )
    verify(
        work / "panel.parquet",
        load(HERE / "arrival_plan.json")["history_sha256"]["panel.parquet"],
    )
    with (
        TemporaryDirectory(dir=work) as tmp,
        duckdb.connect(
            config={
                "memory_limit": "620MB",
                "threads": 2,
                "preserve_insertion_order": False,
                "temp_directory": tmp,
            }
        ) as db,
    ):
        for path, key in [
            ("panel", "p"),
            ("index/sequential", "x"),
            ("prices/tags", "m"),
            ("guidelines", "g"),
        ]:
            db.read_parquet(str(work / (path + ".parquet"))).create_view(key)
        db.execute(
            """create temp table f as select x.listing_id,x.bid,x.uid,x.boro,x.day,
           x.sqft,x.beds,x.baths,x.property_n3650,x.gap,x.rent_mu,x.rent_scale,x.net_mu,x.net_scale,x.p_change,
           p.rent,p.net,p.end_day from x join p using(listing_id,bid,uid,day)
           where x.day>=? and x.day<?""",
            [start, stop],
        )
        d = db.sql("select * from f order by day,listing_id").df()
        db.execute(
            """create temp table lags as
           with selected as (select distinct uid from f)
           select listing_id,lag(listing_id) over(partition by uid order by day,listing_id) as previous
           from p semi join selected using(uid) where day>=?::date-1461 and day<?""",
            [start, stop],
        )
        old = db.sql("""select f.listing_id,p.bid prior_bid,p.day prior_day,p.end_day prior_end,
            p.beds prior_beds,p.baths prior_baths,p.sqft prior_sqft,p.gross prev_gross,
            m.listing_id is not null prior_marked
            from f join lags l using(listing_id) join p on l.previous=p.listing_id
            left join m on p.listing_id=m.listing_id where p.day<f.day and p.end_day+7<f.day""").df()
        annual = db.sql("""select g.listing_id,g.prev_gross,g.marked from g semi join f using(listing_id)
                             order by g.listing_id""").df()
    f = eligible(d, old)
    matched = f.loc[f.annual, annual.columns].sort_values(
        "listing_id", ignore_index=True
    )
    pd.testing.assert_frame_equal(matched, annual, check_dtype=False)
    if (
        not f.listing_id.is_unique
        or ((f.prior_gap != f.gap) & f.prior_gap.notna()).any()
    ):
        raise ValueError("Prior history disagrees with chronological index")
    return f


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()
    print(snapshot(args.work, args.root, DATE))
