"""Recheck frozen review cohorts against the first complete export of the next day."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import duckdb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "ops/pipeline"))
import missing_answers
import offer_changes
from row_changes import digest, resolve

ROOT = Path("/data1/apartments/pipeline")
DATA = ROOT / "datasets"
OLD = DATA / "rows-909cb2223723d2e6.parquet"
DROPS = Path("output/guard/verified.ndjson")
SAMPLE = Path("output/protected/sample/sample.parquet")
PENDING = Path("output/quality-candidate/missing-answers.csv")


def records(db, sql):
    q = db.sql(sql)
    return [dict(zip(q.columns, r, strict=True)) for r in q.fetchall()]


def screen(db, new):
    report = {}
    study = json.loads(
        (HERE.parent / "protected-archive-2026-12-12/verified.json").read_text()
    )
    artifacts = json.loads(
        (HERE.parent / "archive-quality-2026-12-12/artifacts.json").read_text()
    )
    assert (
        digest(SAMPLE) == study["sha256"]
        and digest(DROPS) == study["inputs"]["exclusions"]
    )
    assert digest(PENDING) == artifacts[str(PENDING)]["sha256"]
    db.sql("set timezone='UTC'")
    db.sql(f"attach '{ROOT}/state/pipeline.duckdb' as pipeline (read_only)")
    for label, path in [("old", OLD), ("new", new)]:
        _, ads, line = resolve(path)
        entry = missing_answers.resolve(ads)
        spec = entry["models"]["ads.answers"]
        assert spec == line["models"]["ads.answers"]
        db.read_parquet(str(ads)).create_view(label + "_ads")
        db.read_parquet(str(path)).create_view(label + "_rows")
        db.sql(f"""create temp view {label}_answers as
           select listing_id,response_id,fetched,record_sha256,outcome from {spec["table"]}""")
        assert db.sql(f"select count(*) from {label}_answers").fetchone() == (
            spec["rows"],
        )
        report[label] = dict(
            built=line["built"],
            rows=line["rows"]["sha256"],
            ads=line["ads_file"]["sha256"],
            answers=spec["table"],
            n=spec["rows"],
        )
    assert report["old"]["rows"] == study["inputs"]["old"]
    assert report["new"]["built"].startswith("2026-12-12")
    with (DATA / "catalog.ndjson").open() as f:
        assert (
            next(m for m in map(json.loads, f) if m["built"].startswith("2026-12-12"))[
                "rows"
            ]["sha256"]
            == report["new"]["rows"]
        )
    db.sql(
        f"""create temp table recovered as select listing_id from '{SAMPLE}' anti join old_rows using(listing_id)"""
    )
    db.sql(f"""create temp table checks as select listing_id::varchar listing_id,reason,
              "when".record_sha256 expected,"when".period::varchar as ym,"when".bedrooms beds
              from read_json_auto('{DROPS}',convert_strings_to_integers=false)""")
    db.sql(f"""create temp table gaps as select listing_id,response_id::bigint as response_id
          from read_csv('{PENDING}',all_varchar=true) where review::bool and in_rows::bool""")
    db.sql("""create temp table subjects as from recovered union all select listing_id from checks
          union all select listing_id from gaps""")
    for side in ("old", "new"):
        db.sql(f"""create temp table {side}_capture as select s.listing_id,a.response_id,
                a.in_rows,a.status,a.fetched,a.furnished,a.exclusion_reasons,x.record_sha256
             from subjects s left join {side}_ads a using(listing_id)
             left join {side}_answers x on x.listing_id=s.listing_id::bigint
                and x.response_id=a.response_id and x.fetched=a.fetched and x.outcome='record'""")
    db.sql("""create temp table checked as
        select a.listing_id,a.response_id old_id,b.response_id new_id,a.record_sha256 old_hash,
         b.record_sha256 new_hash,b.in_rows,b.status,a.status previous_status,b.furnished,b.exclusion_reasons,
         case when b.record_sha256 is null then 'unresolved'
              when b.record_sha256<>a.record_sha256 then 'changed_record'
              when a.response_id=b.response_id then 'same_answer' else 'repeat_record' end as update_kind
        from old_capture a join new_capture b using(listing_id)""")
    assert db.sql(
        "select count(*),count(distinct listing_id),countif(old_hash is null) from checked"
    ).fetchone() == (8089, 8089, 0)
    assert db.sql(
        """select count(*) from checks join checked using(listing_id) where expected<>old_hash"""
    ).fetchone() == (0,)
    assert db.sql(
        "select count(*) from gaps join checked using(listing_id) where old_id<>response_id"
    ).fetchone() == (0,)
    report["exclusions"] = records(
        db,
        """select reason,update_kind,count(*) ads,
       count(*) filter(where c.in_rows and x.expected=c.new_hash and x.beds=r.bedrooms
           and x.ym=strftime(r.period,'%Y-%m')) as matched
       from checks x join checked c using(listing_id) left join new_rows r using(listing_id)
       group by all order by 1,2""",
    )
    report["recovered"] = records(
        db,
        """select update_kind,count(*) ads,countif(in_rows) selected_now,
         countif(furnished and exclusion_reasons=['excluded_furnished']) furniture_alone,
         countif(status is distinct from previous_status) changed_status
         from recovered join checked using(listing_id) group by all order by 1""",
    )
    report["gaps"] = records(
        db,
        """with fresh as (select distinct listing_id from new_answers anti join old_answers using(listing_id,response_id)
         where outcome='missing'
         and listing_id in (select listing_id::bigint from gaps))
         select update_kind,count(*) ads,countif(previous_status='ACTIVE') was_active,
           countif(status='ACTIVE') active_label,countif(in_rows) retained,
           countif(listing_id::bigint in (from fresh)) missing_again
         from gaps join checked using(listing_id) group by all order by 1""",
    )
    # Identify new comparisons by the terminal answer itself. Exclude
    # re-exported comparisons even if their earlier partner changed.
    offer_changes.audit(db, ads)
    db.sql("""create temp table recent as select p.* from pairs p anti join
         (select listing_id,response_id later_id from old_answers) using(listing_id,later_id)
         where p.in_rows""")
    report["offers"] = records(
        db,
        """select p.status,consecutive,gap_days<=1 as close_dates,
          count(*) pairs,count(*) filter(where supported) as eligible,
          count(*) filter(where supported and lost) as lost,
          count(*) filter(where supported and lost and e.response_id=p.earlier_id) as prior_last
          from recent p left join (select listing_id::bigint listing_id,response_id from old_ads) e
          using(listing_id) group by all order by 1,2,3""",
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("new_rows", type=Path)
    args = p.parse_args()
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config=dict(
                memory_limit="1500MB",
                threads=2,
                temp_directory=tmp,
                preserve_insertion_order=False,
            )
        ) as db,
    ):
        print(json.dumps(screen(db, args.new_rows), sort_keys=True, indent=2))
