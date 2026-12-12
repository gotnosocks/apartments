"""How much paired gain is on held-out ads with terminal-minute revisions?"""

import csv
import json
from pathlib import Path
import sys

import duckdb
import numpy as np

from timing import HERE, write

sys.path.insert(0, str(HERE.parent / "identity-quality-2026-12-11"))
from compare import load, compare

RUNS = Path("/data1/apartments/frontier/runs")
INPUT = Path("output/exit-prices")
SAMPLES = [
    ("archive-outliers-2026-12-11", "be73acf1", "bc41e4b1"),
    ("fractional-replication-2026-12-12", "56ffd866", "5bf51bd4"),
]


def scores(code):
    (file,) = RUNS.glob(f"*-{code}-*/pred_scores.npz")
    r, s = load(file.parent)
    assert r["reportable"] and r["diagnostics"]["passes"]
    return r, s


def study(db, note, before, after):
    _, a = scores(before)
    r, b = scores(after)
    for key in ["heldout", "listing", "building", "day", "y"]:
        assert np.array_equal(a[key], b[key])
    db.register("held", dict(listing_id=b["listing"], pos=np.arange(len(b["listing"]))))
    t = db.sql(f"""select pos,f.open,md5_number_lower(f.building)%2=1 reserved,
       c.listing_id is not null edited,q.listing_id is not null flagged
       from held h join '{r["dataset"]}/rows.parquet' f using(listing_id)
       left join read_csv('output/archive-audit/changes.csv',all_varchar=true) c using(listing_id)
       left join flags q using(listing_id)
       order by pos""").fetchnumpy()
    assert np.array_equal(t["pos"], np.arange(226320))
    closed = ~t["open"]
    edited = t["edited"]
    primary = edited & t["reserved"]
    if note.startswith("fractional"):
        primary &= closed
    flags = t["flagged"]
    assert not (flags & t["open"]).any()
    with (HERE.parent / note / "paired.csv").open() as f:
        expected = next(csv.DictReader(f))
    ref = compare(primary, a, b, "primary")
    assert expected["group"] == "primary" and ref["n"] == int(expected["n"])
    assert abs(ref["elpd_delta"] - float(expected["elpd_delta"])) < 1e-6
    for name, group in [
        ("primary", primary),
        ("edited_closed", edited & closed),
        ("closed", closed),
    ]:
        total = compare(group, a, b, name)
        parts = [
            compare(group & mask, a, b, label)
            for label, mask in [("minute", flags), ("rest", ~flags)]
        ]
        assert (
            abs(sum(row.get("elpd_delta", 0) for row in parts) - total["elpd_delta"])
            < 1e-6
        )
        for part in parts:
            yield dict(
                with_feature=after,
                sample=name,
                subset=part["group"],
                n=part["n"],
                buildings=part.get("buildings"),
                gain=part.get("elpd_delta"),
                se=part.get("se"),
                old_error=part.get("before_median_abs_log_error"),
                new_error=part.get("after_median_abs_log_error"),
            )


if __name__ == "__main__":
    summary = json.loads((INPUT / "fit.json").read_text())
    assert summary["rows"]["path"] == "rows-46c28a792e87f72e.parquet"
    with duckdb.connect(config={"threads": 1, "memory_limit": "650MB"}) as db:
        db.sql(
            f"""create temp table flags as select listing_id,response_id from read_csv('{INPUT}/minute-fit.csv',all_varchar=true)"""
        )
        db.sql(
            f"""create view ads as from '/data1/apartments/pipeline/datasets/{summary["ads_file"]["path"]}'"""
        )
        assert db.sql("""select count(*),count(distinct listing_id),countif(
             a.response_id::varchar is distinct from f.response_id or not a.in_rows)
             from flags f left join ads a using(listing_id)""").fetchone() == (
            summary["queued"],
            summary["queued"],
            0,
        )
        write("sensitivity.csv", [r for s in SAMPLES for r in study(db, *s)])
