"""Verify local artifacts against their own snapshots. Output aggregate provenance only."""

import hashlib
import json
from pathlib import Path
import tempfile

import duckdb
import pyarrow.parquet as pq

NOTES = Path(__file__).resolve().parent.parent
LOCAL = Path("output")
SOURCE = Path("/data1/apartments/pipeline/datasets")
CANDIDATE = LOCAL / "quality-candidate"
TRIAL = LOCAL / "protected/sample/sample.parquet"
OUTCOMES = Path("/data1/apartments/tmp/market-followup-20261212")
MARKET = Path("/data1/apartments/tmp/quality-market-20261212/frontier/datasets")
CLOSING = NOTES / "exit-prices-2026-12-12"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify(db):
    report = {}

    def pin(file, meta):
        digest = sha(file)
        assert (
            digest == meta["sha256"]
            and pq.ParquetFile(file).metadata.num_rows == meta["rows"]
        ), file
        report[file.name] = {"sha256": digest, "rows": meta["rows"]}

    def queue(name, file, base, condition, expected):
        db.read_csv(str(file), all_varchar=True).create_view(name)
        count, ids, ok = db.sql(f"""select count(*),count(distinct listing_id),
          countif(({condition}) and b.listing_id is not null)
          from {name} q left join {base} b using(listing_id)""").fetchone()
        assert count == ids == ok == expected, (file, count, ids, ok)
        report[str(file)] = dict(rows=count, source=base, sha256=sha(file))

    archive = read(CLOSING / "monitor.json")
    fit = read(CLOSING / "fit.json")
    candidate = read(CANDIDATE / "catalog.ndjson")
    for name, meta, root in (
        ("fit", fit, SOURCE),
        ("archive", archive, SOURCE),
        ("candidate", candidate, CANDIDATE),
    ):
        for key in ("rows", "ads_file"):
            file = root / meta[key]["path"]
            pin(file, meta[key])
            db.read_parquet(str(file)).create_view(
                name + ("_rows" if key == "rows" else "_ads")
            )
    pin(CANDIDATE / candidate["records"]["path"], candidate["records"])
    pin(TRIAL, read(NOTES / "protected-archive-2026-12-12/verified.json"))
    assert pq.read_schema(TRIAL) == pq.read_schema(SOURCE / archive["rows"]["path"])
    db.read_parquet(str(TRIAL)).create_view("protected")
    for name, summary, file in [
        ("fit", fit, "minute-fit.csv"),
        ("archive", archive, "minute.csv"),
    ]:
        queue(
            "edits_" + name,
            LOCAL / "exit-prices" / file,
            name + "_ads",
            "q.response_id::bigint=b.response_id and q.status=b.status and b.in_rows",
            summary["queued"],
        )
    queue(
        "lost",
        LOCAL / "exit/lost.csv",
        "archive_ads",
        "q.later_id::bigint=b.response_id and q.status=b.status and b.in_rows",
        541,
    )
    queue("narrow", LOCAL / "exit/review.csv", "lost", "q.status=b.status", 310)
    queue(
        "gaps",
        CANDIDATE / "missing-answers.csv",
        "candidate_ads",
        "q.response_id::bigint=b.response_id and q.status=b.status and q.in_rows::bool=b.in_rows",
        738,
    )
    queue("review", LOCAL / "protected/review.csv", "protected", "true", 2115)
    assert db.sql("""select countif(q.extra::bool),countif(q.extra::bool=(a.listing_id is null))
          from review q left join archive_rows a using(listing_id)""").fetchone() == (
        809,
        2115,
    )
    verified = read(NOTES / "market-replay-2026-12-12/verification.json")
    for kind, suffix in (("mbq_filter", ""), ("fractional_beds", "-fractional")):
        path = MARKET / (
            "b0-4ad79c2e62a429b2-alldata-dense-nyc-market-bedtext-textflags-mbq"
            + suffix
        )
        pin(path / "rows.parquet", verified[kind])
        report[kind] = report.pop("rows.parquet")
        m = read(path / "manifest.json")
        assert m["build"]["rows"]["sha256"] == candidate["rows"]["sha256"]
        assert m["rows_sha256"] == report[kind]["sha256"]
        assert not set(pq.read_schema(path / "rows.parquet").names) & {
            "followup_ask",
            "reason",
            "seconds_to_exit",
            "later_response_id",
        }
    for label in (
        "ddd2fe8",
        "c1761f1",
        "4f487ef",
        "6187fa6",
        "b157a29",
        "dc38d9c",
        "46c28a7",
    ):
        p = OUTCOMES / ("y-" + label)
        m = read(p / "manifest.json")
        assert m["later_ads"] == archive["ads_file"]["sha256"]
        pin(p / "outcomes.parquet", dict(rows=m["open"], sha256=m["outcomes_sha256"]))
        report[p.name] = report.pop("outcomes.parquet")
        assert db.sql(f"""select count(distinct listing_id),countif(
            (reason='observed') is distinct from (followup_ask is not null)
            or (reason='observed') is distinct from (off_day is not null))
            from '{p}/outcomes.parquet'""").fetchone() == (m["open"], 0)
    return report


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config={
                "memory_limit": "650MB",
                "threads": 1,
                "temp_directory": tmp,
                "preserve_insertion_order": False,
            }
        ) as db,
    ):
        print(json.dumps(verify(db), sort_keys=True, indent=2))
