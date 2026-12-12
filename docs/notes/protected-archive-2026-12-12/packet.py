"""Check all new concurrent listings and a comparison group in the same buildings."""

import sys
import tempfile

import duckdb
import pyarrow as pa

from links import HERE, PIPE, SAMPLE, study

sys.path.insert(0, str(HERE.parent / "identity-quality-2026-12-11"))
import evidence

OUT = SAMPLE.parent.parent


def packet(db):
    study(db, queue=False)
    cases = (
        db.sql("""with high as (from evidence where recovered<>'neither' and overlaps_week),
        other as (select * from evidence semi join high using(building)
          where recovered<>'neither' and within_two and known_time and not overlaps_week),
        selected as (from high union all (from other order by md5('overlap:'||id1||':'||id2) limit 46))
        select if(e.overlaps_week,'overlap','control') stratum,e.building,
          a.listing_id prior_id,b.listing_id,a.price_at prior_at,b.price_at,
          split_part(a.page,'/',-1) prior_label,split_part(b.page,'/',-1) as label,
          a.bedrooms beds0,b.bedrooms,a.full_baths full0,b.full_baths,
          a.half_baths half0,b.half_baths,a.square_feet size0,b.square_feet,
          a.listed_floor floor0,b.listed_floor,
          if(e.overlaps_week,46,(select count(*) from other)) population
        from selected e join study a on a.listing_id in (e.id1,e.id2)
        join study b on b.listing_id in (e.id1,e.id2)
        where (a.price_at,a.listing_id)<(b.price_at,b.listing_id)
        order by e.id1,e.id2""")
        .to_arrow_table()
        .to_pylist()
    )
    assert len(cases) == 92
    ids = sorted({int(r[k]) for r in cases for k in ("listing_id", "prior_id")})
    db.register("panel", pa.table({"id": ids}))
    records = PIPE / "datasets/records-8a255525ad4ad399.parquet"
    dest = OUT / "captures.parquet"
    db.sql(f"""copy (with chosen as (
        select a.listing_id,a.record_sha256 from v_answers a semi join panel on a.listing_id=panel.id
        where outcome='record' qualify row_number() over(partition by a.listing_id order by fetched desc,response_id desc)=1
      ), t as (
        select r.listing_id::varchar listing_id,
           json_extract_string(raw_listing_json,['$.description','$.propertyId',
             '$.propertyDetails.address.displayUnit','$.propertyDetails.roomCount',
             '$.media.photos','$.media.floorPlans','$.propertyDetails.features']) j
           from '{records}' r semi join chosen using(listing_id,record_sha256))
        select listing_id,j[1] txt,j[2] property_id,j[3] display_unit,try_cast(j[4] as float) rooms,
          json_extract_string(j[5],'$[*].key') photos,json_extract_string(j[6],'$[*].key') as plans,
          j[7] features from t) to '{dest}' (format parquet,compression zstd)""")
    evidence.OUT = OUT
    evidence.packet(db, cases, "overlap", 100, tag="captures")


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            str(PIPE / "state/pipeline.duckdb"),
            read_only=True,
            config={
                "memory_limit": "700MB",
                "threads": 1,
                "temp_directory": tmp,
                "preserve_insertion_order": False,
            },
        ) as db,
    ):
        packet(db)
