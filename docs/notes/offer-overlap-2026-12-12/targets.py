"""Trace evidence into the frozen control without updating its labels."""

import hashlib
import json
from pathlib import Path
import tempfile

import duckdb
from compare import HERE, NOTES, compare, read


def verified(db, name, path, digest):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == digest
    if path.suffix == ".parquet":
        db.read_parquet(str(path)).create_view(name)
    else:
        db.read_csv(str(path), all_varchar=True).create_view(name)


def results(db, query):
    q = db.sql(query)
    return [dict(zip(q.columns, r, strict=True)) for r in q.fetchall()]


def trace(db):
    report = compare(db, False)
    assert report == read(HERE / "counts.json")["archive"]
    # Recreate both ends of the matching ladder with SQL.
    for level, fields in [
        ("building", "building_id"),
        ("offer", "building_id,earlier_day,later_day,bedrooms,months_free,lease_term"),
    ]:
        row = db.sql(f"""with matches as (select distinct c.listing_id closed_id, a.listing_id active_id,
                      c.lost c_loss, a.lost a_loss,c.building_id
                  from pool c join pool a using({fields})
                  where c.status<>'ACTIVE' and a.status='ACTIVE')
          select count(distinct closed_id),count(distinct active_id),count(distinct building_id),
             count(distinct closed_id) filter(c_loss),count(distinct active_id) filter(a_loss) from matches""").fetchone()
        assert row == tuple(
            report[level][key]
            for key in ("closed", "active", "buildings", "closed_loss", "active_loss")
        )
    inputs = read(NOTES / "recovery-cutoff-2026-12-12/counts.json")["inputs"]
    for label, tail in [
        ("original", "market-followup-20261212/market/rows.parquet"),
        ("sample", "protected/sample/sample.parquet"),
    ]:
        (path,) = [p for p in inputs if p.endswith(tail)]
        verified(db, label, Path(path), inputs[path])
    queues = read(NOTES / "archive-quality-2026-12-12/artifacts.json")
    for label, path in [
        ("narrow", "output/exit/review.csv"),
        ("minute", "output/exit-prices/minute.csv"),
    ]:
        verified(db, label, Path(path), queues[path]["sha256"])
    db.sql("""create temp table affected as
         select p.listing_id,p.status,s.building,s.split_unit,s.latest_ask,s.latest_gross,o.latest_ask_how,
            a.page_price gross,a.net_effective_rent net,
            n.listing_id is not null reviewed, m.listing_id is not null revised,
            (o.building,o.unit_id,o.latest_ask,o.open,r.extra) is distinct from
            (s.building,s.split_unit,s.latest_ask,false,false) differs
         from pool p join roles r using(listing_id)
         join pairs x on x.listing_id::varchar=p.listing_id
         join ordered a on x.listing_id=a.listing_id and x.earlier_id=a.response_id
         join sample s on s.listing_id=p.listing_id
         join original o on o.listing_id=p.listing_id
         left join narrow n on n.listing_id=p.listing_id
         left join minute m on m.listing_id=p.listing_id and m.response_id::bigint=x.later_id
         where r.role='train' and p.status<>'ACTIVE' and p.lost""")
    assert db.sql("""select count(*),count(distinct listing_id),
        countif(differs or net is null or gross<=net or latest_ask is null or split_unit is null)
        from affected""").fetchone() == (109, 109, 0)
    labels = results(
        db,
        """select status, count(*) ads,count(distinct building) buildings,
          countif(latest_ask=gross) matches_gross,countif(latest_ask=net) matches_net,
          countif(reviewed) narrow_review,countif(revised) final_minute,
          round(median(latest_ask-net),2) median_change from affected
          group by grouping sets ((status),()) order by 1 nulls last""",
    )
    test = results(
        db,
        """with links as (
       select r.open,s.listing_id,a.listing_id as prior_id,a.building,a.reviewed
       from roles r join sample s using(listing_id)
       join affected a on s.building=a.building and s.split_unit=a.split_unit
       where r.role='test')
       select open,count(*) links,count(distinct listing_id) targets,
          count(distinct building) buildings, count(distinct prior_id) priors,
          count(distinct listing_id) filter (reviewed) with_narrow
       from links group by 1 order by 1""",
    )
    other = results(
        db,
        """select latest_ask_how,latest_ask=latest_gross as model_gross,
              latest_ask>net as above_prior_net,count(*) as ads
           from affected where latest_ask<>gross and latest_ask<>net group by all order by 1,2,3""",
    )
    return dict(labels=labels, test_by_fitted_unit=test, other=other)


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config=dict(
                temp_directory=tmp,
                threads=1,
                memory_limit="950MB",
                preserve_insertion_order=False,
            )
        ) as db,
    ):
        print(json.dumps(trace(db), indent=2, sort_keys=True))
