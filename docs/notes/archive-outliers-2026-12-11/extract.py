"""Capture the text of a listing once. Restrict the local audit cache to text signals."""

from pathlib import Path
import duckdb
from sample import DATA, OUT, DB


def extract(tag, rows, records):
    out = OUT / f"{tag}-signals.parquet"
    if out.exists():
        raise FileExistsError(out)
    with duckdb.connect(config=DB) as c:
        c.sql("set timezone='UTC'")
        c.sql(f"set temp_directory='{OUT}/spill'")
        # Select a capture before filtering its words. The record file is large, so avoid
        # sorting descriptions for millions of listings by reducing each id to one record.
        c.sql(f"""create temp table latest as select listing_id,
            arg_max(response_id,struct_pack(active:=coalesce(json_extract_string(raw_listing_json,'$.status')='ACTIVE',false),
                fetched:=last_collected_at,id:=response_id)) chosen
            from '{DATA}/records-{records}.parquet' group by listing_id""")
        c.sql(rf"""copy (with selected as (
            select r.listing_id::varchar listing_id,r.response_id,
                json_extract_string(raw_listing_json,'$.description') as txt
            from '{DATA}/records-{records}.parquet' r semi join latest l
            on l.listing_id=r.listing_id and l.chosen=r.response_id)
        select listing_id,response_id,txt,md5_number_lower(building)%2 as fold,
        square_feet,bedrooms,full_baths,half_baths,months_free,lease_term,building,split_unit,
        strftime(price_at,'%Y-%m') as ym,split_part(page,'/',-1) as unit
        from selected join '{DATA}/rows-{rows}.parquet' using(listing_id)
        where regexp_matches(txt,'(?i)(sq[. ]*f|square[ ]*f|[0-9 ]sf\b|ft²|ft2\b|furnish|private room|room for rent|roommate|room only|single room|short.term|months? free|free month|lease takeover|net effective|per week|sublet|shared apartment|commercial use)')
        ) to '{out}' (format parquet,compression zstd)""")
        print(
            tag,
            c.sql(
                f"select count(*),count(distinct listing_id) from '{out}'"
            ).fetchone(),
            flush=True,
        )


if __name__ == "__main__":
    extract("fit", "46c28a792e87f72e", "70586b3678ef518d")
    extract("archive", "909cb2223723d2e6", "8a255525ad4ad399")
