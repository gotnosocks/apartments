"""Independent cohort replay from pipeline posting dates and raw price paths."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import duckdb
import numpy as np
from cohort import (
    BASE,
    ADDITIONS,
    ARCHIVE,
    REG,
    ORIGINAL,
    REVIEW,
    ROOT,
    TRIAL,
    KEYS,
    sha,
)


def replay(db, folder):
    meta = json.loads((folder / "counts.json").read_text())
    for p in (BASE, ADDITIONS, REG, ARCHIVE, ORIGINAL, REVIEW):
        assert sha(p) == meta["inputs"][str(p)]
    roles = folder / "roles.parquet"
    assert sha(roles) == meta["roles"]
    db.sql("set timezone='UTC'")
    db.sql(f"create temp view roles as from '{roles}'")
    db.sql(f"""create temp table items as
      with m as (select listing_id,price_at as model_at,latest_day,open,false as extra from '{BASE}'
        union all select listing_id,price_at,latest_day,open,true from '{ADDITIONS}'),
      ids as (select a.*,o.listing_id is null as extra from '{ARCHIVE}' a
        left join '{ORIGINAL}' o using(listing_id)
        semi join (from '{REG}' where substr(bbl,1,1) in ('1','3','4')) r on a.building=r.building)
      select a.listing_id,a.building,a.unit_id,a.split_unit,a.page,a.label_unit,a.price_at::date posted,
             m.model_at,m.latest_day,m.open,m.extra
      from ids a join m using(listing_id,extra)""")
    assert (
        db.sql("""select count(*) from items i full join roles r using(listing_id)
          where i.listing_id is null or r.listing_id is null or (i.extra,i.open) is distinct from (r.extra,r.open)
             or i.page is null or i.split_unit is null or i.unit_id is null or i.label_unit is null""").fetchone()
        == (0,)
    )
    assert db.sql(
        """select count(*)=count(distinct listing_id) from items"""
    ).fetchone() == (True,)
    assert (
        db.sql(f"""select count(*) from roles r left join
           read_csv('{REVIEW}',all_varchar=true) q using(listing_id)
           where r.review is distinct from coalesce(q.extra::boolean,false)""").fetchone()
        == (0,)
    )
    # Independent implementation of one_fit_split. Rank in UTC before
    # sampling, then apply the one-year minimum age after sampling.
    db.sql("""create temp table pool as
        select * from items anti join (from items where not extra and open) using(building,split_unit)
        where not extra and not open""")
    options = db.sql("""select listing_id from pool
        window w as (partition by split_unit order by model_at desc,listing_id desc)
        qualify row_number() over w=1 and model_at>lead(model_at) over w
        order by listing_id""").fetchnumpy()["listing_id"]
    n = db.sql("select count(*) from pool").fetchone()[0]
    draw = np.random.default_rng(20260922).choice(
        options, min(len(options), round(n * 0.1)), replace=False
    )
    db.register("draw", dict(listing_id=draw))
    db.sql("""create temp table tests as select * from items where not extra and
         (open or (listing_id in (from draw) and model_at<=(select max(model_at) from items where not extra)-interval 365 days))""")
    assert db.sql("""select count(*) from tests full join (from roles where role='test') r using(listing_id)
       where r.listing_id is null or tests.listing_id is null""").fetchone() == (0,)
    digest = hashlib.sha256(
        "\n".join(
            db.sql("select listing_id from tests order by 1").fetchnumpy()["listing_id"]
        ).encode()
    ).hexdigest()
    assert digest == meta["test_ids"]
    # Search all pairs, including non-adjacent ones, independently of
    # the min-date tables. Every cutoff block must have a witness.
    for key in KEYS:
        db.sql(f"""create temp table late_{key} as select distinct a.listing_id
          from items a join tests t using(building,{key})
          where greatest(a.posted,a.latest_day)>=t.posted""")
    blocks = " or ".join(f"i.listing_id in (from late_{k})" for k in KEYS)
    assert db.sql(f"""select count(*) from items i join roles r using(listing_id)
        where r.role is distinct from case
          when i.listing_id in (select listing_id from tests) then 'test'
          when i.open then 'extra_open'
          when i.latest_day not between i.posted and date '2026-12-11' then 'date'
          when i.listing_id in (from late_split_unit) then 'timing'
          when {blocks} then 'other_identity'
          when r.peer_screen then 'price_review' else 'train' end""").fetchone() == (0,)
    # Use the actual s1 through s4 SQL with no peer. Check whether
    # either branch could read a peer, even when its output would tie.
    sql = Path("pipeline/models/analysis/latest_ask.sql").read_text()
    sql = sql[
        sql.index("s1 AS (") : sql.index(
            "SELECT listing_id, price_at, first AS first_ask"
        )
    ]
    db.sql("create schema analysis")
    for extra, root, choice, change in [
        (False, ROOT, 935815684, 442309837),
        (True, TRIAL, 1215772791, 85288134),
    ]:
        db.sql(
            f"attach '{root}/pipeline/state/pipeline.duckdb' as pipeline (read_only)"
        )
        db.sql(
            f"create or replace view analysis.latest_change as from pipeline.sqlmesh__analysis.analysis__latest_change__{change}"
        )
        assert (
            db.sql(f"""with peer as (select listing_id,price_at,first_ask as first,null::double as peer
             from pipeline.sqlmesh__analysis.analysis__latest_ask__{choice}
             semi join (from roles where extra={extra}) using(listing_id)),{sql}
             select count(*)=(select count(*) from roles where extra={extra}),countif(
                peer_screen is distinct from (s1.price>2*s1.first or 2*s1.price<s1.first or
                   coalesce(s3.last and (s3.digit_page between s3.price*9 and s3.price*11 or
                        s3.price between s3.digit_page*9 and s3.digit_page*11),false)))
             from s1 join s3 using(listing_id) join roles using(listing_id)""").fetchone()
            == (True, 0)
        )
        db.sql("drop view analysis.latest_change")
        db.sql("detach pipeline")
    db.sql("""create temp table neighbors as select a.listing_id,a.open,a.building,r.extra,r.review
           from tests a join items b using(building,split_unit)
           join roles r on r.listing_id=b.listing_id where r.role='train'""")
    for row in meta["exposure"]:
        omit = "and not review" if row["variant"] == "strict_gained" else ""
        n = db.sql(f"""with impact as (select listing_id,building,bool_or(not extra) as has_prior
                 from neighbors where open={row["open"]} {omit} group by all having bool_or(extra)),
             sites as (select building,count(*) n,countif(not has_prior) f from impact group by building)
             select sum(n),sum(f),count(*),max(n) from sites""").fetchone()
        assert n == tuple(
            row[k] for k in ("ads", "first_prior", "buildings", "largest")
        )
    print("Test IDs, cutoffs, price paths and exposure verified", digest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config=dict(
                threads=2,
                temp_directory=tmp,
                memory_limit="1750MB",
                preserve_insertion_order=False,
            )
        ) as db,
    ):
        replay(db, args.folder)
