"""Replay sensitive held-out gross ask routes against the three retrospective training pools."""

import argparse
import json
from pathlib import Path
import tempfile

import duckdb
from cohort import ROOT, TRIAL, BASE, ADDITIONS, sha


def source(db, market, folder, extra):
    build = json.loads(market.with_name("manifest.json").read_text())["build"]
    ads = folder / "pipeline/datasets" / Path(build["ads"]["path"]).name
    if sha(ads) != build["ads"]["sha256"]:
        raise ValueError(ads)
    where = "where a.fate='kept'" if not extra else "where a.fate='kept' and r.extra"
    db.sql(f"""create temp table ads_{extra} as
          select a.listing_id,a.first_ask,a.building,a.bedrooms,a.latest_ask,
             a.months_free>0 as discount,len(a.ledger_entries)>0 as manual,r.role,r.review
          from '{ads}' a left join roles r using(listing_id) {where}""")
    assert db.sql(f"""select count(*)-count(distinct listing_id), countif(first_ask is null or first_ask<=0)
              from ads_{extra}""").fetchone() == (0, 0)
    assert db.sql(f"""select count(*) from (from roles where extra={extra}) anti join ads_{extra}
              using(listing_id)""").fetchone() == (0,)


def evaluate(db, assignment, out):
    m = json.loads((assignment / "counts.json").read_text())
    roles = assignment / "roles.parquet"
    if sha(roles) != m["roles"]:
        raise ValueError("assignment changed")
    db.sql("set timezone='UTC'")
    db.read_parquet(str(roles)).create_view("roles")
    source(db, BASE, ROOT, False)
    source(db, ADDITIONS, TRIAL, True)
    db.sql("""create temp view pool as select *,false as added from ads_false
            union all select *,true as added from ads_true""")
    assert db.sql(
        """select count(*)=count(distinct listing_id) from pool"""
    ).fetchone() == (True,)
    db.sql("""create temp table subjects as select a.* from ads_false a
               semi join (from roles where role='test' and peer_screen) using(listing_id)""")
    db.sql(f"attach '{ROOT}/pipeline/state/pipeline.duckdb' as pipeline (read_only)")
    db.sql("create schema analysis")
    db.sql("""create view analysis.latest_change as
         from pipeline.sqlmesh__analysis.analysis__latest_change__442309837 semi join subjects using(listing_id)""")
    db.sql("""create temp table given as select a.*,s.building,s.bedrooms,s.manual,s.discount
          from pipeline.sqlmesh__analysis.analysis__latest_ask__935815684 a join subjects s using(listing_id)""")
    sql = Path("pipeline/models/analysis/latest_ask.sql").read_text()
    suffix = sql[sql.index("s1 AS (") :]
    results = []
    for name, condition in [
        ("original", "not p.added"),
        ("control", "not p.added and p.role='train'"),
        ("recovery", "p.role='train'"),
        ("stricter", "p.role='train' and not p.review"),
    ]:
        db.sql(f"""create temp table {name} as with peer as (
            select t.listing_id,t.price_at,t.first_ask as first,median(ln(p.first_ask)) as peer
            from given t left join pool p on t.listing_id<>p.listing_id
               and t.building=p.building and t.bedrooms=p.bedrooms and {condition}
            group by t.listing_id,t.price_at,t.first_ask),{suffix}""")
        counts = (
            db.sql(f"""select '{name}' as variant,count(*) as screened,
           count(*) filter (a.latest_ask is distinct from b.latest_ask) as price_difference,
           count(*) filter (a.how is distinct from b.how) as route_difference,
           count(*) filter ((a.latest_ask,a.how) is distinct from (b.latest_ask,b.how) and a.manual) as manual,
           count(*) filter ((a.latest_ask,a.how) is distinct from (b.latest_ask,b.how) and a.discount) as discount
           from given a join {name} b using(listing_id)""")
            .to_arrow_table()
            .to_pylist()[0]
        )
        assert (
            counts["screened"]
            == db.sql(
                "select count(*) from roles where role='test' and peer_screen"
            ).fetchone()[0]
        )
        if name == "original":
            assert counts["price_difference"] == counts["route_difference"] == 0
        results.append(counts)
    db.sql("""create temp table changes as
        select a.listing_id,a.manual,a.discount,
            (b.latest_ask,b.how) is distinct from (a.latest_ask,a.how) as vs_original,
            (b.latest_ask,b.how) is distinct from (c.latest_ask,c.how) as vs_recovery,
            (b.latest_ask,b.how) is distinct from (d.latest_ask,d.how) as vs_stricter
        from given a join control b using(listing_id) join recovery c using(listing_id)
        join stricter d using(listing_id) where vs_original or vs_recovery or vs_stricter""")
    db.sql(
        f"""copy (from changes order by listing_id) to '{out}/price_review.csv' (header)"""
    )
    report = dict(
        roles=m["roles"],
        chooser=sha(Path("pipeline/models/analysis/latest_ask.sql")),
        checks=results,
        queue=sha(out / "price_review.csv"),
        differences=db.sql(
            """select count(*) queued,count(*) filter (vs_recovery or vs_stricter) changed_by_recoveries from changes"""
        )
        .to_arrow_table()
        .to_pylist()[0],
    )
    (out / "prices.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n"
    )
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assignment", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        folder = Path(tmp) / "result"
        folder.mkdir()
        with duckdb.connect(
            config=dict(
                threads=2,
                memory_limit="1200MB",
                temp_directory=tmp,
                preserve_insertion_order=False,
            )
        ) as db:
            evaluate(db, args.assignment, folder)
        folder.rename(args.output)
