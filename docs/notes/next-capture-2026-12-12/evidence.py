"""Audit every text version underlying the fresh recoveries, independent of status."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import tempfile

import duckdb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "furnishing-2026-12-12"))
sys.path.insert(0, str(HERE.parents[2] / "ops/pipeline"))
from excluded import _description_furnished as original
from rules import scope
from row_changes import digest, resolve
from apartments.historical_dataset import _description_furnished as corrected

DATA = Path("/data1/apartments/pipeline/datasets")
SAMPLE = Path("output/next/primary/sample.parquet")


def inspect(db):
    meta = json.loads((HERE / "verified.json").read_text())
    assert meta["sha256"] == digest(SAMPLE)
    db.read_parquet(str(SAMPLE)).create_view("sample")
    db.sql(
        "attach '/data1/apartments/pipeline/state/pipeline.duckdb' as pipeline (read_only)"
    )
    for k, ref in [("a", "909cb2223723d2e6"), ("b", "e6deb79ae55ebdd2")]:
        path = DATA / f"rows-{ref}.parquet"
        _, ads, m = resolve(path)
        assert (
            m["models"]["ads.answers"]["table"]
            == json.loads((HERE / "refresh.json").read_text())[
                "old" if k == "a" else "new"
            ]["answers"]
        )
        db.read_parquet(str(ads)).create_view(k + "_ads")
        db.sql(f"""create temp view {k}_answers as select listing_id, record_sha256
             from {m["models"]["ads.answers"]["table"]} where outcome='record'""")
    assert m["rows"]["sha256"] == meta["inputs"]["old"]
    source = DATA / m["records"]["path"]
    assert digest(source) == m["records"]["sha256"]
    db.sql(f"""create temp table added as select s.listing_id::bigint listing_id,
              a.response_id<>b.response_id updated
              from sample s anti join '{path}' using(listing_id)
              join a_ads a using(listing_id) join b_ads b using(listing_id)""")
    db.sql(f"""create temp table observed as
        with rec as (select listing_id,record_sha256,
          json_extract_string(raw_listing_json,['$.id','$.description','$.propertyDetails.features.list',
            '$.propertyDetails.features','$.pricing.furnishedRent']) j
          from '{source}' semi join added using(listing_id))
        select listing_id,record_sha256,j[1]::bigint raw_id,coalesce(j[2],'') txt,
             contains(coalesce(nullif(j[3],'[]'),j[4],''),'"FURNISHED"')
             or coalesce(try_cast(j[5] as double)>0,false) structured
        from rec""")
    assert (
        db.sql("""with expected as (select distinct listing_id,record_sha256 from b_answers
          semi join added using(listing_id))
        select count(*)-count(distinct (listing_id,record_sha256)),
         countif(e.listing_id is null or r.listing_id is null or raw_id is distinct from listing_id)
         from expected e full join observed r using(listing_id,record_sha256)""").fetchone()
        == (0, 0)
    )
    records = db.sql("""select listing_id,txt,structured,updated,k.listing_id is null fresh
        from observed r join added using(listing_id) left join (select distinct listing_id,record_sha256
        from a_answers semi join added using(listing_id)) k using(listing_id,record_sha256)
        order by 1,5,2""").fetchall()
    counts = Counter()
    versions = defaultdict(set)
    affirmed = set()
    for key, text, structured, updated, fresh in records:
        counts["records"] += 1
        if original(text):
            counts["amenity_records"] += 1
            assert scope(text)
            affirmed.add(key)
        assert not (structured or corrected(text))
        if fresh:
            counts["new_payloads"] += 1
            counts["changed_descriptions"] += text not in versions[key]
            counts["new_payload_with_outdoor_claim"] += scope(text)
        versions[key].add(text)
    assert len(affirmed) == len(versions) == meta["added"]
    return dict(
        counts,
        listings=len(versions),
        multiple_descriptions=sum(len(x) > 1 for x in versions.values()),
        unique_descriptions=len(set.union(*versions.values())),
        snapshot=m["records"]["sha256"],
    )


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config=dict(threads=1, memory_limit="950MB", temp_directory=tmp)
        ) as db,
    ):
        print(json.dumps(inspect(db), sort_keys=True, indent=2))
