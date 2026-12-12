"""Check the two dates' private roles, protected data, review files and outcomes."""

import json
from pathlib import Path
import tempfile

import duckdb
import pyarrow.parquet as pq

from check import LOCAL, NOTES, OUTCOMES, SOURCE, TRIAL, read, sha

NEW = NOTES / "next-capture-2026-12-12"
PRIVATE = LOCAL / "next"


def verify(db):
    results = {}

    def pin(path, digest, rows=None):
        assert sha(path) == digest, path
        if path.suffix == ".parquet":
            assert pq.ParquetFile(path).metadata.num_rows == rows
        results[str(path)] = dict(sha256=digest, rows=rows)

    split = read(NOTES / "recovery-cutoff-2026-12-12/counts.json")
    assert sha(TRIAL) == split["inputs"][str(TRIAL)]
    roles = LOCAL / "cutoff/main/roles.parquet"
    pin(roles, split["roles"], sum(g["n"] for g in split["membership"]))
    db.read_parquet(str(roles)).create_view("roles")
    db.read_parquet(str(TRIAL)).create_view("prior_sample")
    assert db.sql("""select count(*),count(distinct listing_id),
                countif(role='test'),countif(role='train' and open),
                countif(role='train' and extra),countif(role='train' and extra and not review)
             from roles semi join prior_sample using(listing_id)""").fetchone() == (
        2728842,
        2728842,
        226769,
        0,
        7330,
        6583,
    )

    broad = next(Path(f) for f in split["inputs"] if f.endswith("mbq/rows.parquet"))
    assert sha(broad) == split["inputs"][str(broad)]
    db.read_parquet(str(broad)).create_view("broad")
    assert (
        db.sql("""select count(*), countif(r.listing_id is null),countif(b.listing_id is null),
        countif(r.extra),countif(r.role='test'),countif(r.listing_id is null and b.status='ACTIVE')
        from (from broad where open) b full join (from roles where open) r using(listing_id)""").fetchone()
        == (9816, 1, 0, 35, 9780, 1)
    )
    current = read(NEW / "changes.json")["after"]
    for key in ["rows", "ads_file"]:
        meta = current[key]
        path = SOURCE / meta["path"]
        pin(path, meta["sha256"], meta["rows"])
        db.read_parquet(str(path)).create_view("latest_" + key)
    study = read(NEW / "verified.json")
    assert study == read(PRIVATE / "primary/verified.json")
    assert study["inputs"]["old"] == current["rows"]["sha256"]
    sample = PRIVATE / "primary/sample.parquet"
    pin(sample, study["sha256"], study["rows"])
    assert pq.read_schema(sample) == pq.read_schema(SOURCE / current["rows"]["path"])
    db.read_parquet(str(sample)).create_view("latest_sample")
    review = PRIVATE / "history/review.csv"
    pin(review, read(NEW / "relink.json")["review_sha256"], 2116)
    db.read_csv(str(review), all_varchar=True).create_view("reviews")
    assert db.sql("""select count(*),count(distinct listing_id),countif(extra::bool),
           countif(extra::bool=(e.listing_id is null))
           from reviews r join latest_sample s using(listing_id) left join latest_rows e using(listing_id)
           """).fetchone() == (2116, 2116, 809, 2116)
    returns = PRIVATE / "returns.csv"
    pin(returns, read(NEW / "returns.json")["sha256"], 375)
    db.read_csv(str(returns), all_varchar=True).create_view("reappeared")
    assert db.sql("""select count(*),count(distinct listing_id),countif(r.latest_id::bigint=a.response_id
          and r.latest_status=a.status and r.in_rows::bool=a.in_rows)
          from reappeared r join latest_ads_file a using(listing_id)""").fetchone() == (
        375,
        375,
        375,
    )
    monitor = PRIVATE / "witness.csv"
    db.read_csv(str(monitor), all_varchar=True).create_view("witnesses")
    assert db.sql("""select count(*), countif(w is distinct from r)
         from witnesses w full join (select * exclude(open,in_market) from reappeared) r
         using(listing_id)""").fetchone() == (375, 0)
    results[str(monitor)] = dict(sha256=sha(monitor), rows=375)
    previous = read(NOTES / "archive-quality-2026-12-12/artifacts.json")
    latest = read(NEW / "follow.json")
    for summary in read(NEW / "stability.json"):
        code = summary["snapshot"]
        key = {"46c28a7": "dec05", "909cb22": "dec11"}.get(code, "y-" + code)
        folder = OUTCOMES / "fresh" / key
        evidence = folder / "outcomes.parquet"
        m = read(folder / "manifest.json")
        digest = summary.get("sha256", latest["overnight"]["outcomes_sha256"])
        assert digest == m["outcomes_sha256"] and m["through"] == "2026-12-12"
        assert m["later_ads"] == current["ads_file"]["sha256"]
        assert m["later_rows"] == latest["overnight"]["later_rows"]
        assert m["scoring_day"] == summary["day"]
        pin(evidence, digest, summary["open"])
        db.read_parquet(str(evidence)).create_view("observations", replace=True)
        assert db.sql("""select count(distinct listing_id),countif(reason='observed'),
           countif((reason='observed') is distinct from (followup_ask is not null)
              or (reason='observed') is distinct from (off_day is not null)
              or followup_ask<=0 or not isfinite(followup_ask))
           from observations""").fetchone() == (summary["open"], summary["observed"], 0)
        if key == "dec11":
            continue
        p = OUTCOMES / ("y-" + code)
        assert m["earlier_rows"] == read(p / "manifest.json")["earlier_rows"]
        assert sha(p / "outcomes.parquet") == previous[p.name]["sha256"]
        db.read_parquet(str(p / "outcomes.parquet")).create_view(
            "original", replace=True
        )
        assert db.sql("""select count(*),countif(
           (a.prior_response_id,a.earlier_status) is distinct from (b.prior_response_id,b.earlier_status))
           from observations a join original b using(listing_id)""").fetchone() == (
            summary["open"],
            0,
        )
    return results


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config=dict(
                threads=1,
                memory_limit="950MB",
                temp_directory=tmp,
                preserve_insertion_order=False,
            )
        ) as db,
    ):
        print(json.dumps(verify(db), sort_keys=True, indent=2))
