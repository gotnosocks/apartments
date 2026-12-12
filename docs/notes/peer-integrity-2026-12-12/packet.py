"""Show competing source amounts while hiding policies, membership and every model output."""

import json
import random
import re

import duckdb
from replay import DB, OUT, RECORDS, ADS


def packet(c):
    rng = random.Random(2026121208)
    c.sql("set timezone='UTC'")
    c.sql(f"""create temp table x as select distinct listing_id,prior,corrected
            from read_parquet('{OUT}/*-choices.parquet') where changed""")
    rows = (
        c.sql(f"""select x.*,p.neighbourhood,p.bedrooms,p.full_baths,p.half_baths,p.square_feet,
                p.first_day,p.off_day,p.status,p.first_ask,t.response_id
        from x join '{ADS}' p using(listing_id)
        join 'output/identity/fit.parquet' t using(listing_id) order by listing_id""")
        .to_arrow_table()
        .to_pylist()
    )
    raw = c.sql(f"""select r.listing_id,r.raw_listing_json from '{RECORDS}' r
        semi join (select x.listing_id::bigint lid,t.response_id from x join 'output/identity/fit.parquet' t using(listing_id)) q
        on r.listing_id=q.lid and r.response_id=q.response_id""").fetchall()
    source = {str(k): json.loads(v) for k, v in raw}
    assert len(source) == len(rows) == 52
    rng.shuffle(rows)
    blind = OUT / "blind"
    blind.mkdir(exist_ok=True)
    key = {}
    with (blind / "ads.jsonl").open("w") as f:
        for i, r in enumerate(rows, 1):
            k = f"p{i:02d}"
            lid = r.pop("listing_id")
            r.pop("response_id")
            r["id"] = k
            alt = rng.choice("AB")
            key[k] = dict(listing_id=lid, proposal=alt)
            r[alt] = r.pop("corrected")
            r["B" if alt == "A" else "A"] = r.pop("prior")
            doc = source[lid]
            r["events"] = [
                (e["changedAt"][:10], e.get("price"))
                for e in doc["pricing"]["priceChanges"]
            ]
            r["page"] = doc["pricing"].get("price")
            r["description"] = re.sub(
                r"(?i)https?://\S+|[\w.+-]+@[\w.-]+|\b(?:\+?1[ -.])?\(?\d{3}\)?[ -.]*\d{3}[ -.]*\d{4}\b",
                "[contact]",
                doc.get("description") or "",
            )
            f.write(
                json.dumps(r, ensure_ascii=False, sort_keys=True, default=str) + "\n"
            )
    (OUT / "key.json").write_text(json.dumps(key, indent=2))


if __name__ == "__main__":
    with duckdb.connect(config=DB) as db:
        packet(db)
