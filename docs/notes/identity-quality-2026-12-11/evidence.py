"""Build masked unit-history packets with the separation key stored elsewhere."""

import csv
import html
import json
import random
import re

import pyarrow as pa
import duckdb
from snapshot import DB, OUT, ROOT, setup

DISCOVERY = {
    "exception": 120,
    "floor": 45,
    "alias": 25,
    "other_flip": 15,
    "area": 25,
    "split": 35,
    "control": 35,
}


def mask(text):
    t = html.unescape(re.sub(r"<[^>]*>", " ", text or ""))
    t = re.sub(
        r"(?i)https?://\S+|[\w.+-]+@[\w.-]+|\b(?:\+?1[ -.])?\(?\d{3}\)?[ -.]*\d{3}[ -.]*\d{4}\b",
        "[contact]",
        t,
    )
    t = re.sub(
        r"(?i)(?:\$\s*|USD\s*)[\d.,]+(?:[kK])?|\b\d{1,3},\d{3}\b|\b\d{3,}(?:\.\d+)?(?:k|/mo)?\b|\b\d+(?:\.\d+)?k\b",
        "[masked]",
        t,
    )
    return " ".join(t.split())


def draw(c):
    c.register(
        "quota", pa.table({"stratum": list(DISCOVERY), "n": list(DISCOVERY.values())})
    )
    # Sample uniformly by pair within stratum. Price and model errors are never projected.
    return (
        c.sql(f"""select a.*,count(*) over(partition by stratum) as population
       from '{OUT}/archive-pairs.parquet' a join quota using(stratum)
       where fold=0 and prior_at<price_at
       qualify row_number() over (partition by stratum order by md5('audit12:'||listing_id))<=n
       order by listing_id""")
        .to_arrow_table()
        .to_pylist()
    )


def packet(c, cases, name, width, tag="archive"):
    ids = sorted(set(k for r in cases for k in (r["listing_id"], r["prior_id"])))
    c.register("wanted", pa.table({"listing_id": ids}))
    captures = {
        r["listing_id"]: r
        for r in c.sql(f"""select listing_id,txt,display_unit,property_id,rooms,photos,plans,features
        from '{OUT}/{tag}.parquet' semi join wanted using(listing_id)""")
        .to_arrow_table()
        .to_pylist()
    }
    assert len(captures) == len(ids)
    random.Random(12002026).shuffle(cases)
    rows = []
    assets = []
    key = []
    for number, r in enumerate(cases, 1):
        ref = f"{name[0]}{number:04d}"
        before, after = [captures[r[x]] for x in ("prior_id", "listing_id")]

        def ad(a, old):
            def get(prev, new):
                return r[prev if old else new]

            features = json.loads(a["features"] or "{}")
            fields = dict(
                date=get("prior_at", "price_at").strftime("%Y-%m-%d"),
                unit=get("prior_label", "label"),
                display=a["display_unit"],
                beds=get("beds0", "bedrooms"),
                full=get("full0", "full_baths"),
                half=get("half0", "half_baths"),
                area=get("size0", "square_feet"),
                floor=get("floor0", "listed_floor"),
                rooms=a["rooms"],
                features=features.get("list"),
                outdoor=features.get("privateOutdoorSpaceTypes"),
                views=features.get("views"),
                photos=len(a["photos"] or []),
                plans=len(a["plans"] or []),
                text=mask(a["txt"]),
            )
            for sub in ("floor-plans", "photos"):
                folder = ROOT / "archive" / sub / a["listing_id"]
                if folder.is_dir():
                    assets.extend(
                        (ref, "old" if old else "new", str(file))
                        for file in sorted(folder.iterdir())
                        if file.is_file()
                    )
            return {k: v for k, v in fields.items() if v not in (None, [], "")}

        shared = {
            k: len(set(before[k] or []) & set(after[k] or []))
            for k in ("photos", "plans")
        }
        rows.append(
            dict(
                pair=ref,
                building=r["building"],
                older=ad(before, True),
                later=ad(after, False),
                shared_keys=shared,
                same_property=before["property_id"] == after["property_id"]
                if before["property_id"] and after["property_id"]
                else None,
            )
        )
        key.append(
            dict(
                pair=ref,
                listing_id=r["listing_id"],
                prior_id=r["prior_id"],
                stratum=r["stratum"],
                population=r["population"],
            )
        )
    (OUT / "blind").mkdir(exist_ok=True)
    for i in range(0, len(rows), width):
        with (OUT / "blind" / f"{name}-{1 + i // width}.jsonl").open("w") as f:
            for row in rows[i : i + width]:
                f.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
    with (OUT / f"{name}-key.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=key[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(key)
    (OUT / f"{name}-assets.json").write_text(json.dumps(assets, indent=2))
    print(
        name,
        len(rows),
        len(ids),
        len(assets),
        "stored images",
        len(set(x[0] for x in assets)),
        "pairs with images",
    )


if __name__ == "__main__":
    with duckdb.connect(config=DB) as c:
        setup(c)
        cases = draw(c)
        assert len(cases) == sum(DISCOVERY.values())
        packet(c, cases, "discovery", 100)
