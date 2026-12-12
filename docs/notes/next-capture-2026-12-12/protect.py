"""Repeat the protected membership study on the next independently rebuilt snapshot."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import duckdb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "protected-archive-2026-12-12"))
from build import OLD, build, digest, resolve
from verify import verify
from row_changes import pairs

CURRENT = OLD.parent / "rows-e6deb79ae55ebdd2.parquet"
PREVIOUS = Path("output/protected/sample/sample.parquet")


def connection(tmp):
    return duckdb.connect(
        config={
            "threads": 1,
            "memory_limit": "1050MB",
            "temp_directory": str(tmp),
            "preserve_insertion_order": False,
        }
    )


def replay(candidate, out):
    report = json.loads((HERE / "refresh.json").read_text())
    assert sum(r["matched"] for r in report["exclusions"]) == 325
    assert digest(CURRENT) == report["new"]["rows"]
    assert (
        digest(PREVIOUS)
        == json.loads(
            (HERE.parent / "protected-archive-2026-12-12/verified.json").read_text()
        )["sha256"]
    )
    original, trial = [resolve(path)[2] for path in (CURRENT, candidate)]
    assert original["ads_file"]["sha256"] == report["new"]["ads"]
    for m, root in ((original, CURRENT.parent), (trial, candidate.parent)):
        assert digest(root / m["records"]["path"]) == m["records"]["sha256"]
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "sample"
        dest.mkdir()
        with connection(Path(tmp) / "builder") as db:
            build(db, dest, CURRENT, candidate)
            changes = pairs(db)
            displaced, extra = (
                db.sql("""select count(*) filter (listing_id not in (from removed)),
                (select count(*) from additions) from old_rows anti join new_rows using(listing_id)""").fetchone()
            )
        with connection(Path(tmp) / "verify") as db:
            checked = verify(db, dest, CURRENT, candidate)
            db.sql(f"""create temp view previous as select listing_id from '{PREVIOUS}'
                anti join '{OLD}' using(listing_id)""")
            db.sql(f"""create temp table common as select a.listing_id,
                  a.response_id=b.response_id same_answer, c.listing_id is not null recovered_again
                  from previous p join '{OLD.parent / "ads-890e28b70fe742ba.parquet"}' a using(listing_id)
                  join old_ads b using(listing_id) left join additions c using(listing_id)""")
            repeat = (
                db.sql("""select same_answer,recovered_again,count(*) ads from common
                group by all order by 1,2""")
                .to_arrow_table()
                .to_pylist()
            )
            assert sum(r["ads"] for r in repeat) == 7640
            n = db.sql(
                "select count(*) from additions anti join previous using(listing_id)"
            ).fetchone()[0]
            assert (
                n + sum(r["ads"] for r in repeat if r["recovered_again"])
                == checked["added"]
            )
            checked.update(
                new_recoveries=n,
                repeated=repeat,
                broad_pairs=changes,
                broad_displaced=displaced,
                broad_added=extra,
                broad_total=trial["rows"]["rows"],
            )
        (dest / "verified.json").write_text(
            json.dumps(checked, indent=2, sort_keys=True) + "\n"
        )
        print(checked, flush=True)
        dest.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    replay(args.candidate, args.destination)
