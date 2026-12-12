"""Select candidates using all available records. Retain one version per distinct text."""

import argparse
import duckdb
from census import DB, OUT
from rules import REQUIRED, scope


def collect(c, tag, fold):
    c.create_function("outdoor_only", scope, ["VARCHAR"], "BOOLEAN")
    c.sql(f"""create temp table checked as
           select *,outdoor_only(txt) as outdoor from '{OUT}/excluded-{tag}.parquet'
           where fold={fold} and sole and identified""")
    c.sql("""create temp table terms as select listing_id::varchar as listing_id,any_value(building) building,
             list(distinct txt order by txt) as copy,any_value(captures) captures,
             count(*) n, bool_or(feature or rate) as explicit, bool_or(described) as marked,
             bool_and(not described or outdoor) as rescue, bool_and(outdoor) as every_text
             from checked group by listing_id""")
    c.sql(f"""copy (select * from terms where rescue and marked and not explicit
                 order by listing_id) to '{OUT}/undo-{tag}-{fold}.parquet' (format parquet,compression zstd)""")
    c.execute(
        f"""copy (select listing_id,building,[txt] as copy from '{OUT}/{tag}.parquet'
           where fold={fold} and regexp_matches(lower(regexp_replace(txt,'[[:space:]]+',' ','g')),?)
           order by listing_id) to '{OUT}/missed-{tag}-{fold}.parquet' (format parquet,compression zstd)""",
        [REQUIRED.pattern],
    )
    print(
        tag,
        fold,
        c.sql("""select rescue,count(*),count(distinct building),countif(captures<>n),
          countif(len(copy)>1),countif(every_text) from terms where not explicit group by rescue""").fetchall(),
        c.sql(
            f"select count(*),count(distinct building) from '{OUT}/missed-{tag}-{fold}.parquet'"
        ).fetchall(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=["archive", "fit"])
    p.add_argument("fold", type=int, choices=[0, 1])
    args = p.parse_args()
    with duckdb.connect(config=DB) as db:
        collect(db, args.tag, args.fold)
