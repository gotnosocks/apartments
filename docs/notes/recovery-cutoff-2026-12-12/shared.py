"""What does conservative withholding across pages do to the membership study?"""

import argparse
import json
import tempfile

from pathlib import Path

from cohort import ARCHIVE, BASE, sha
import duckdb


def summarize(db, folder):
    meta = json.loads((folder / "counts.json").read_text())
    assert sha(folder / "roles.parquet") == meta["roles"]
    assert all(sha(p) == meta["inputs"][str(p)] for p in [ARCHIVE, BASE])
    db.sql("set timezone='UTC'")
    db.read_parquet(str(folder / "roles.parquet")).create_view("roles")
    db.sql(f"""create temp table cohort as
      select a.listing_id,a.building,a.split_unit,a.page,a.unit_id,a.label_unit,
        a.price_at::date posted,a.bedrooms,a.full_baths,a.half_baths,a.square_feet,
        a.months_free,a.lease_term,r.role,r.open,r.peer_screen
      from '{ARCHIVE}' a join roles r using(listing_id)
      where not r.extra and r.role in ('test','other_identity')""")
    db.sql(f"""create temp table skipped as
        select c.*,m.latest_day from cohort c join '{BASE}' m using(listing_id)
        where role='other_identity'""")
    db.sql("create temp table tests as from cohort where role='test'")
    db.sql("""create temp table pairs as
        with witnesses as (select s.listing_id src,t.listing_id dst
          from skipped s join tests t using(building,page)
          union
          select s.listing_id,t.listing_id from skipped s join tests t using(building,unit_id)
          union
          select s.listing_id,t.listing_id from skipped s join tests t using(building,label_unit))
        select src,dst,t.building,t.open,t.page=s.page same_page,t.unit_id=s.unit_id same_unit,
          t.label_unit=s.label_unit same_label,t.split_unit=s.split_unit same_piece,
          s.posted-t.posted gap_days,s.latest_day-t.posted price_lag,
          abs(t.bedrooms-s.bedrooms) delta,
          t.full_baths=s.full_baths and t.half_baths=s.half_baths same_baths,
          t.square_feet=s.square_feet same_size,s.months_free>0 and s.lease_term>0 discount
        from witnesses join skipped s on src=s.listing_id join tests t on dst=t.listing_id
        where s.latest_day>=t.posted""")
    assert db.sql("""select count(distinct src),countif(same_piece),count(*)-count(distinct(src,dst))
         from pairs""").fetchone() == (27467, 0, 0)
    # A skipped ad might be a legitimate earlier observation for a
    # different test ad in its own history. Check for these directly.
    db.sql(f"""create temp table effect as
      with histories as (select a.building,a.split_unit,
               count(*) filter (role='train') old_n,
               count(*) filter (role='other_identity' and not peer_screen) extra_n
          from '{ARCHIVE}' a join roles r using(listing_id) where not extra group by all)
      select t.listing_id,t.building,t.open,old_n,extra_n from tests t join histories using(building,split_unit)""")

    def rows(sql):
        return db.sql(sql).to_arrow_table().to_pylist()

    common = """count(*) pairs,count(distinct src) skipped,count(distinct dst) tests,
              count(distinct building) buildings,count(*) filter (delta=0) same_beds,
              count(*) filter (delta=1) one_bed_change,count(*) filter (same_baths) same_baths,
              count(*) filter (same_size is not null) size_known,
              count(*) filter (same_size) same_size,count(*) filter (discount) discount"""
    return dict(
        roles=meta["roles"],
        total=rows(f"select {common} from pairs"),
        matching=rows(f"""select same_page,same_unit,same_label,{common}
                      from pairs group by all order by 1,2,3"""),
        timing=rows(f"""select open,case when gap_days<0 then 'prior' when gap_days=0 then 'same_day'
                      when gap_days<=365 then 'within_year' else 'later' end posting,
                      {common} from pairs group by all order by 1,2"""),
        lost=rows("""select open,count(*) targets,count(*) filter (extra_n>0) loses_prior,
                 count(*) filter (extra_n>0 and old_n=0) loses_last,
                 count(distinct building) filter (extra_n>0) buildings from effect group by 1 order by 1"""),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config=dict(
                threads=1,
                memory_limit="1200MB",
                temp_directory=tmp,
                preserve_insertion_order=False,
            )
        ) as db,
    ):
        print(json.dumps(summarize(db, args.folder), sort_keys=True, indent=2))
