"""Independently recover ACTIVE → terminal → ACTIVE from timestamped replies."""

import csv
import json
from pathlib import Path
import sys
import tempfile

import duckdb

from stability import sources, SNAPSHOTS, D, F, PIPELINE, HERE, sha256
from closure_followup import audit


def counts(q):
    return [dict(zip(q.columns, r, strict=True)) for r in q.fetchall()]


def check(db, out):
    sha = sources(db)
    path = PIPELINE / "datasets" / "ads-06d8226c85ba9323.parquet"
    assert sha256(path) == sha
    db.read_parquet(str(path)).create_view("latest")
    assert audit(db, path) == json.loads((HERE / "closure.json").read_text())
    db.read_parquet(str(F / "market/rows.parquet")).create_view("current_market")
    assert (
        sha256(F / "market/rows.parquet")
        == json.loads((HERE / "follow.json").read_text())["overnight"]["later_rows"]
    )
    # Build an independent stream sequenced by capture, never by a
    # posting or reported status date. Each witness must be unique.
    db.sql("""create temp table stream as
        select listing_id, response_id, fetched, status from v_answers
        semi join (select listing_id from v_answers where outcome='record'
                   group by 1 having count(*)>=2) using(listing_id)
        where outcome='record'""")
    assert db.sql("""select count(*)-count(distinct (listing_id,fetched))
          from stream""").fetchone() == (0,)
    db.sql("""create temp table spells as
       with ordered as (
         select listing_id, response_id, fetched, status,
           last_value(case when status='ACTIVE' then response_id end ignore nulls)
             over(partition by listing_id order by fetched rows between unbounded preceding and 1 preceding) prior_id,
           first_value(case when status='ACTIVE' then response_id end ignore nulls)
             over(partition by listing_id order by fetched rows between 1 following and unbounded following) back_id
           from stream)
       select * from ordered where prior_id is not null
         and status in ('RENTED','NO_LONGER_AVAILABLE','DELISTED')
         qualify row_number() over(partition by listing_id order by fetched)=1""")
    assert db.sql("""select count(*) from spells s full join followup f using(listing_id)
       where s.listing_id is null or f.listing_id is null or s.status<>f.terminal
          or (s.back_id is not null)<>(f.evidence='active_again')""").fetchone() == (0,)
    db.sql("""create temp table reappeared as
           select s.listing_id,s.prior_id,s.response_id exit_id,s.back_id,
             a.response_id latest_id,s.status first_closure,a.status latest_status,
             m.active_spans,a.in_rows,c.open,
             c.listing_id is not null in_market,
             p.fetched<s.fetched and s.fetched<b.fetched and b.fetched<=a.fetched
             and p.status='ACTIVE' and b.status='ACTIVE' and m.status=a.status as verified
           from spells s join stream p on p.listing_id=s.listing_id and p.response_id=s.prior_id
           join stream b on b.listing_id=s.listing_id and b.response_id=s.back_id
           join latest a on a.listing_id=s.listing_id::varchar join v_market m on m.listing_id=a.listing_id
           left join current_market c on c.listing_id=a.listing_id""")
    assert db.sql("""select count(*),count(distinct listing_id),countif(verified is not true)
                      from reappeared""").fetchone() == (375, 375, 0)
    summary = counts(
        db.sql("""select latest_status,active_spans>1 multiple_spans,
          count(*) ads,countif(in_rows) in_rows,countif(in_market) market,
          countif(open is true) open_ads from reappeared group by all order by 1,2""")
    )
    # Deduplicate losses of eligibility across overlapping vintages.
    lost = []
    for code in (*SNAPSHOTS, "b157a29"):
        new = F / ("y-" + code if code != "46c28a7" else "dec05")
        old = D / ("y-" + code)
        for folder in (new, old):
            assert (
                sha256(folder / "outcomes.parquet")
                == json.loads((folder / "manifest.json").read_text())["outcomes_sha256"]
            )
        lost.append(f"""select x.listing_id,x.later_response_id from '{old}/outcomes.parquet' x
             join '{new}/outcomes.parquet' y using(listing_id)
             where x.reason='observed' and y.reason='later_ineligible'
             and x.later_response_id=y.later_response_id""")
    db.sql("create temp table losses as " + " union ".join(lost))
    losses = counts(
        db.sql("""select a.fate,a.label_fate,a.in_rows,a.exclusion_reasons,a.identity_reasons,
          count(*) ads from losses l join latest a using(listing_id)
          where l.later_response_id=a.response_id group by all order by 1,2,3,4,5""")
    )
    assert (
        sum(r["ads"] for r in losses)
        == db.sql("select count(*) from losses").fetchone()[0]
    )
    q = db.sql("select * exclude(verified) from reappeared order by listing_id")
    with out.open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(q.columns)
        w.writerows(q.fetchall())
    return dict(summary=summary, losses=losses, sha256=sha256(out))


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config=dict(threads=1, memory_limit="950MB", temp_directory=tmp)
        ) as db,
    ):
        print(json.dumps(check(db, Path(sys.argv[1])), sort_keys=True, indent=2))
