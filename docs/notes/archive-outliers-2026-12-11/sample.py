"""Freeze a discovery-only audit, with archive and model sampling frames kept separate."""

import csv
import html
import json
from pathlib import Path
import random
import re
import duckdb
import numpy as np

ROOT = Path("/data1/apartments")
DATA = ROOT / "pipeline/datasets"
BASE = (
    ROOT
    / "frontier/runs/drift-building-phase-unitkn-ablate-b0-onefit-be73acf1-mbq-live-1205"
)
OUT = Path("output/archive-audit")
DB = dict(threads=3, memory_limit="2GB")


def masked(txt):
    txt = html.unescape(re.sub("<[^>]*>", " ", txt or ""))
    txt = re.sub(
        r"(?i)(?:\$\s*|USD\s*)[\d.,]+|\b\d{1,3},\d{3}\b|\b\d{3,}(?:\.\d+)?(?:k|/mo)?\b|\b\d+(?:\.\d+)?k\b",
        "[masked]",
        txt,
    )
    return " ".join(txt.split())


def evidence(c, ids, record):
    c.register("picked", {"listing_id": np.array(sorted(map(int, ids)))})
    captures = c.sql(f"""with r as (select * from '{DATA}/records-{record}.parquet' semi join picked using(listing_id))
    select listing_id,json_extract_string(raw_listing_json,'$.description'),
      json_extract_string(raw_listing_json,'$.propertyDetails.bedroomCount'),
      json_extract_string(raw_listing_json,'$.propertyDetails.fullBathroomCount'),
      json_extract_string(raw_listing_json,'$.propertyDetails.halfBathroomCount'),
      json_extract_string(raw_listing_json,'$.pricing.monthsFree'),
      json_extract_string(raw_listing_json,'$.pricing.leaseTermMonths')
    from r qualify row_number() over(partition by listing_id order by (json_extract_string(raw_listing_json,'$.status')='ACTIVE') desc,last_collected_at desc,response_id desc)=1""").fetchall()
    return {str(k): (masked(t), v) for k, t, *v in captures}


def draw(c):
    with np.load(BASE / "pred_scores.npz") as z:
        c.register("h", {"listing_id": z["listing"], "cdf": z["cdf"]})
    c.sql(f"""create temp table pool as
    select p.listing_id,p.building,case when l.pct<.01 then 'low' when l.pct>.99 then 'high' when s.listing_id is not null then 'sparse' else 'ordinary' end stratum
    from '{DATA}/rows-909cb2223723d2e6.parquet' p left join '{OUT}/review-pool.parquet' l using(listing_id) left join '{OUT}/sparse.parquet' s using(listing_id)
    where md5_number_lower(p.building)%2=0""")
    c.sql(f"""create temp table hold as select p.listing_id,p.building,
    case when cdf<.01 then 'model_low' when cdf>.99 then 'model_high' else 'model_middle' end stratum
    from '{DATA}/rows-46c28a792e87f72e.parquet' p join h using(listing_id)
    where md5_number_lower(p.building)%2=0 and (cdf<.01 or cdf>.99 or cdf between .25 and .75)""")
    packets = []
    for source, n, raw, record in [
        ("pool", 30, "909cb2223723d2e6", "8a255525ad4ad399"),
        ("hold", 20, "46c28a792e87f72e", "70586b3678ef518d"),
    ]:
        samp = c.sql(f"""select *,count(*) over(partition by stratum) as population from {source}
           qualify row_number() over(partition by stratum order by md5('20261211a:{source}:'||listing_id))<={n} order by listing_id""").to_arrow_table()
        c.register("samp", samp)
        prior_filter = "anti join h using(listing_id)" if source == "hold" else ""
        cases = (
            c.sql(f"""with p as (select * from '{DATA}/rows-{raw}.parquet' semi join samp using(building)),
        later as (select p.*,stratum,population from p join samp using(building,listing_id)),
        older as (select * from p {prior_filter})
        select a.listing_id,a.stratum,a.population,a.building,a.neighbourhood,split_part(a.page,'/',-1) as unit,
        strftime(a.price_at,'%Y-%m') as month,a.bedrooms,a.full_baths,a.half_baths,a.square_feet,a.months_free,a.lease_term,
        b.listing_id as prior_id,split_part(b.page,'/',-1) as prior_unit,strftime(b.price_at,'%Y-%m') prior_month,
        b.bedrooms prior_bed,b.full_baths prior_full,b.half_baths prior_half,b.square_feet prior_area,
        case when a.latest_ask<2000 then 'under2' when a.latest_ask<4000 then '2to4' else '4plus' end price_band
        from later a left join older b on a.building=b.building and a.split_unit=b.split_unit and b.price_at<a.price_at
        qualify row_number() over(partition by a.listing_id order by b.price_at desc,b.listing_id desc)=1 order by a.listing_id""")
            .to_arrow_table()
            .to_pylist()
        )
        texts = evidence(c, [r["listing_id"] for r in cases], record)
        for row in cases:
            row["description"], row["capture_bed_full_half_free_term"] = texts[
                row["listing_id"]
            ]
        packets += cases
    print(len(packets), len({r["listing_id"] for r in packets}))
    assert len(packets) == len({r["listing_id"] for r in packets}) == 180
    random.Random(12112026).shuffle(packets)
    with (
        (OUT / "blind/discovery.jsonl").open("w") as f,
        (OUT / "key.csv").open("w") as k,
    ):
        w = csv.writer(k, lineterminator="\n")
        w.writerow(["listing_id", "stratum", "population", "price_band"])
        for r in packets:
            w.writerow(
                [
                    r["listing_id"],
                    r.pop("stratum"),
                    r.pop("population"),
                    r.pop("price_band"),
                ]
            )
            f.write(
                json.dumps(
                    {a: b for a, b in r.items() if b is not None}, ensure_ascii=False
                )
                + "\n"
            )


if __name__ == "__main__":
    with duckdb.connect(config=DB) as c:
        c.sql("set timezone='UTC'")
        draw(c)
