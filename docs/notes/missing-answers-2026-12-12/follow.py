"""Link the earlier review queue to later answers. Emit counts, never rents."""

import csv
import json
import sys
from pathlib import Path

import duckdb

HERE = Path(__file__).resolve().parent
OUT = Path("output/missing")
SRC = Path(
    "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-clock-split-1212/rows.parquet"
)


def report(db):
    db.sql("set timezone='UTC'")
    table = json.loads((HERE / "archive.json").read_text())["table"]
    db.sql(
        f"create temp table earlier as from read_csv_auto('{OUT}/fit.csv',header=true)"
    )
    db.sql(
        f"create temp table later as from read_csv_auto('{OUT}/archive.csv',header=true)"
    )
    db.sql(f"""create temp table groups as
        with previous as (
            select e.listing_id,max(a.fetched) last_miss
            from earlier e join {table} a using(listing_id)
            where a.outcome='missing' and a.fetched::date=e.last_missing_day group by 1
        ), followup as (
            select p.listing_id, countif(a.outcome='record') successful,
                countif(a.outcome='missing') missing
            from previous p left join {table} a on a.listing_id=p.listing_id and a.fetched>p.last_miss
            group by 1
        )
        select e.listing_id,e.review,e.status,e.in_rows,
          if(f.successful>0,'record',if(f.missing>0,'missing','none')) followup,
          l.in_rows as later_kept,l.review as later_review,
          case when s.listing_id is null then 'outside'
            when s.open then 'open' when s.carried_heldout then 'closed_test' else 'train' end model_group
        from earlier e join followup f using(listing_id)
        left join later l using(listing_id)
        left join '{SRC}' s on e.listing_id::varchar=s.listing_id""")
    assert db.sql(
        "select count(*),count(distinct listing_id) from groups"
    ).fetchone() == (721, 721)
    assert (
        db.sql(
            "select count(*) from groups where followup<>'record' and later_kept is null"
        ).fetchone()[0]
        == 0
    )
    result = db.sql("""select review,status,in_rows,followup,later_kept,later_review,model_group,count(*) ads
        from groups group by all order by all""")
    with (HERE / "follow.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(result.columns)
        writer.writerows(result.fetchall())
    print(
        db.sql("""select review,followup,count(*),countif(later_kept<>in_rows)
        from groups group by all order by all""").fetchall()
    )
    print(
        db.sql("""select model_group,status,count(*),countif(review)
        from groups where model_group<>'outside' group by all order by all""").fetchall()
    )


if __name__ == "__main__":
    with duckdb.connect(config={"memory_limit": "800MB", "threads": 2}) as db:
        db.execute(f"attach '{Path(sys.argv[1])}' as pipeline (read_only)")
        report(db)
