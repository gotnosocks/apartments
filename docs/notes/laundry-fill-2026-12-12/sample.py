"""Draw unique buildings outside the earlier review. Use the same record for all fields."""

from pathlib import Path
import sys
import duckdb
import pyarrow as pa
import json
import random
from rentfrontier.private_laundry import candidate as placement

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "laundry-evidence-2026-12-12"))
from inventory import DATA, FILES, DB, OUT as PRIOR, CACHE

sys.path.insert(0, str(HERE.parent / "product-integrity-2026-12-12"))
from packets import mask

OUT = Path("output/wash")
BLIND = OUT / "blind"


def candidates(c, tag):
    r, ads, rec = FILES[tag]
    c.sql(f"""create or replace temp table candidate as select m.listing_id,m.fold,m.building
       from '{PRIOR}/{tag}.parquet' m join '{DATA}/ads-{ads}.parquet' a using(listing_id)
       where m.laundry_type is null and not m.conflicting and m.placed and a.records=1""")
    c.sql(f"""create or replace temp table only_record as
      select listing_id::varchar listing_id from '{DATA}/records-{rec}.parquet' r
      semi join candidate x on r.listing_id=x.listing_id::bigint group by 1 having count(*)=1""")
    c.sql(f"""create or replace temp table records as
       select r.listing_id::varchar listing_id,
        json_extract_string(r.raw_listing_json,['$.description','$.propertyDetails.features.list','$.propertyDetails.amenities.list','$.id']) j
        from '{DATA}/records-{rec}.parquet' r semi join only_record s on r.listing_id=s.listing_id::bigint""")
    c.sql("""create or replace temp table raw as
       select m.*,r.j[1] txt from candidate m join records r using(listing_id)
       where r.j[4]=m.listing_id and not contains(coalesce(j[2],''),'WASHER_DRYER')
          and not contains(coalesce(j[3],''),'LAUNDRY')""")
    c.sql("create or replace temp table coded(listing_id varchar, phrase varchar)")
    labels = [
        (i, placement(t))
        for i, t in c.sql("select listing_id,txt from raw order by 1").fetchall()
    ]
    c.executemany("insert into coded values(?,?)", labels)
    c.sql(f"""copy (select r.* exclude(txt),d.phrase from raw r join coded d using(listing_id)
       order by listing_id) to '{OUT}/{tag}.parquet' (format parquet)""")
    print(
        tag,
        c.sql(f"""select fold,count(*),count(phrase),count(distinct building) filter(where phrase is not null)
      from '{OUT}/{tag}.parquet' group by 1 order by 1""").fetchall(),
        flush=True,
    )


def draw(c):
    decisions = json.loads((PRIOR / "key.json").read_text())
    old = set()
    for j in range(1, 4):
        for row in (PRIOR / "blind" / f"ads-{j}.jsonl").read_text().splitlines():
            old.add(json.loads(row)["description"].lower())
    ids = [d["listing_id"] for d in decisions.values()]
    c.register("exclude_ids", pa.table({"listing_id": ids}))
    c.sql(
        f"""create temp table used as select distinct building from '{PRIOR}/archive.parquet' semi join exclude_ids using(listing_id)"""
    )
    assert c.sql("select count(*) from used").fetchone() == (300,)
    rows = c.sql("""select listing_id,building,phrase,txt from raw join coded using(listing_id)
        anti join used using(building) where fold=1 order by md5('machine:'||building),md5('ad:'||listing_id)""").fetchall()
    seen = set()
    sample = []
    for keep, n in [(True, 200), (False, 40)]:
        for i, b, p, t in rows:
            if b in seen or bool(p) != keep:
                continue
            ad = mask(t)
            if not ad or ad.lower() in old:
                continue
            sample.append((i, ad, "accepted" if keep else "blocked"))
            seen.add(b)
            old.add(ad.lower())
            n -= 1
            if n == 0:
                break
        assert n == 0
    assert len(seen) == 240
    random.Random(2026121220).shuffle(sample)
    BLIND.mkdir(exist_ok=True, parents=True)
    key = {}
    for j in range(3):
        with (BLIND / f"ads-{j + 1}.jsonl").open("w") as f:
            for index, (i, ad, g) in enumerate(
                sample[j * 80 : j * 80 + 80], j * 80 + 1
            ):
                ref = f"m{index:03d}"
                key[ref] = dict(listing_id=i, group=g)
                print(
                    json.dumps(dict(id=ref, description=ad), ensure_ascii=False), file=f
                )
    (OUT / "key.json").write_text(json.dumps(key, indent=2) + "\n")
    for ref in ("w047", "w107", "w058", "w130"):
        t = next(
            json.loads(line)["description"]
            for line in (PRIOR / "blind" / f"ads-{(int(ref[1:]) - 1) // 100 + 1}.jsonl")
            .read_text()
            .splitlines()
            if json.loads(line)["id"] == ref
        )
        assert placement(t) is None, ref


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with duckdb.connect(config=DB) as c:
        c.sql(f"set temp_directory='{OUT}/spill'")
        for tag in ["archive", "fit"]:
            candidates(c, tag)
            if tag == "archive":
                draw(c)
