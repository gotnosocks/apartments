"""Repeat the history screen with fresh answers. Never propagate cross-date flags."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import duckdb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "protected-archive-2026-12-12"))
from links import audit_links, PIPE
from build import digest, resolve
from exit_revisions import bind


def check(db, sample, out):
    meta = json.loads((HERE / "verified.json").read_text())
    assert digest(sample) == meta["sha256"]
    new = PIPE / "datasets" / "rows-e6deb79ae55ebdd2.parquet"
    entry = resolve(new)[2]
    assert entry["rows"]["sha256"] == meta["inputs"]["old"]
    db.sql(f"attach '{PIPE}/state/pipeline.duckdb' as pipeline (read_only)")
    db.read_parquet(str(new)).create_view("eligible")
    bind(db, entry)
    out.mkdir()
    audit_links(db, sample, meta, out.resolve(), out / "review.csv")
    old = Path("output/protected/review.csv")
    artifacts = json.loads(
        (HERE.parent / "archive-quality-2026-12-12/artifacts.json").read_text()
    )
    assert digest(old) == artifacts[str(old)]["sha256"]
    for path, key in [(old, "past"), (out / "review.csv", "present")]:
        db.read_csv(str(path), all_varchar=True).create_view(key)
        assert db.sql(
            f"select count(*)=count(distinct listing_id) from {key}"
        ).fetchone() == (True,)
    q = db.sql("""select coalesce(a.extra,b.extra)::boolean as extra,
        countif(a.listing_id is null) newly_flagged,countif(b.listing_id is null) cleared,
        countif(a.listing_id is not null and b.listing_id is not null) retained,
        countif(a.listing_id is not null and b.listing_id is not null and a is distinct from b) changed
        from past a full join present b using(listing_id) group by 1 order by 1""")
    changes = [dict(zip(q.columns, row, strict=True)) for row in q.fetchall()]
    return dict(
        changes=changes,
        review_sha256=digest(out / "review.csv"),
        sample_sha256=meta["sha256"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sample", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config=dict(
                memory_limit="900MB",
                threads=1,
                temp_directory=tmp,
                preserve_insertion_order=False,
            )
        ) as db,
    ):
        print(
            json.dumps(
                check(db, args.sample, args.destination), indent=2, sort_keys=True
            )
        )
