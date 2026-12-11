"""Independent candidate screen for ads whose copy states fractional bedrooms."""

from sample import DB, OUT, DATA, BASE
import duckdb
import json
import numpy as np

if __name__ == "__main__":
    db = duckdb.connect(config=DB)
    db.sql("set timezone='UTC'")
    db.sql(f"set temp_directory='{OUT}/spill'")
    fit = json.loads((BASE / "result.json").read_text())["dataset"]
    path = DATA / "records-70586b3678ef518d.parquet"
    db.sql(f"""create temp table latest as select listing_id,arg_max(response_id,greatest(collected_at,last_collected_at)) as chosen
          from '{path}' group by listing_id""")
    db.sql(rf"""copy (with selected as (select listing_id::varchar as listing_id,json_extract_string(raw_listing_json,'$.description') txt
          from '{path}' r semi join latest l on l.listing_id=r.listing_id and r.response_id=l.chosen)
          select listing_id,txt,bedrooms,bed_text,bed_flex_at,bed_text_fewer,bed_text_more,md5_number_lower(building)%2 as fold
          from selected join '{fit}/rows.parquet' using(listing_id)
          where regexp_matches(txt,'(?i)\b[0-5]\s*(?:\.5|1/2|½)\s*[- ]?(?:bed|br|bd)'))
          to '{OUT}/fractional.parquet' (format parquet)""")
    z = np.load(BASE / "pred_scores.npz")
    db.register(
        "h", dict(listing_id=z["listing"], cdf=z["cdf"], err=z["y"] - z["pred"])
    )
    print(
        db.sql(rf"""with bits as (select *,try_cast(regexp_extract(txt,'(?i)\b([0-5])\s*(?:\.5|1/2|½)\s*[- ]?(?:bed|br|bd)',1) as int)+1 as coded
    from '{OUT}/fractional.parquet' where fold=0)
    select coded=bedrooms, bed_flex_at or bed_text_fewer,count(*),count(cdf),countif(cdf<.01 or cdf>.99),median(err),median(abs(err)) from bits left join h using(listing_id) group by all""").fetchall()
    )
