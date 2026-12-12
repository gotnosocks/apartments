"""Prioritize direct product evidence. Do not use any price, score or rank."""

import json
import random
import re
import html
from screen import DB, OUT, DATA, ROWS

import duckdb

START = r"^(?:.{0,65}\b)?(?:(?:professional|medical|dental|commercial|retail|office|doctor'?s?|law|restaurant|warehouse|industrial) (?:space|suite|condo|office|storefront|practice|clinic|lease|premises)|storefront|parking (?:space|spot) (?:for |only)|storage (?:space|unit) (?:for |only))\b"
FOCUSED = r"\b(?:office|retail|commercial|showroom|medical|warehouse|restaurant|storefront) (?:space|suite|condo|unit) (?:for (?:rent|lease|leasing|sublease)|available (?:now|for (?:rent|lease)))|\b(?:commercial|office|professional|retail|business) use only\b|\b(?:exam|examination|consultation) rooms?\b|\bnot (?:a |for )?residential\b"
ANCHORS = {"3226610", "1222726", "2858639"}


def candidates(c, tag):
    c.sql(f"""create or replace temp table sample as
       select x.*,t.display_unit,t.txt as description, r.bedrooms,r.full_baths,r.half_baths,r.square_feet,
        r.period, r.building,t.rooms, regexp_replace(lower(coalesce(t.txt,'')),'[[:space:]]+',' ','g') txt
       from '{OUT}/{tag}.parquet' x join 'output/identity/{tag}.parquet' t using(listing_id)
       join '{DATA}/rows-{ROWS[tag]}.parquet' r using(listing_id)""")
    c.execute(
        """create or replace temp table priority as
        select *,case when unit_label then 'label' when room then 'room'
            when workplace then 'workplace'
            when regexp_matches(txt,?) then 'opening'
            when regexp_matches(txt,?) then 'explicit' end as reason
        from sample""",
        [START, FOCUSED],
    )
    print(
        c.sql(
            "select reason,count(*),count(distinct building) from priority group by reason order by 1"
        ).fetchall()
    )


def mask(t):
    t = html.unescape(re.sub(r"<[^>]*>", " ", t or ""))
    t = re.sub(
        r"(?i)https?://\S+|[\w.+-]+@[\w.-]+|\b(?:\+?1[ -.])?\(?\d{3}\)?[ -.]*\d{3}[ -.]*\d{4}\b",
        "[contact]",
        t,
    )
    t = re.sub(
        r"(?i)(?:\$\s*|USD\s*)[\d.,]+[kK]?|\b\d{1,3},\d{3}\b|\b\d{3,}(?:\.\d+)?(?:k|/mo)?\b|\b\d+(?:\.\d+)?k\b",
        "[masked]",
        t,
    )
    return " ".join(t.split())


def draw(c):
    todo = (
        c.sql("""select listing_id,reason,fold,display_unit,bedrooms,full_baths,half_baths,square_feet,rooms,description
        from priority where reason is not null order by listing_id""")
        .to_arrow_table()
        .to_pylist()
    )
    assert ANCHORS <= {r["listing_id"] for r in todo}
    rng = random.Random(202612129)
    rng.shuffle(todo)
    blind = OUT / "blind"
    blind.mkdir(exist_ok=True)
    key = {}
    batches = (len(todo) + 89) // 90
    size = (len(todo) + batches - 1) // batches
    for j in range(batches):
        with (blind / f"offers-{j + 1}.jsonl").open("w") as f:
            for i, r in enumerate(todo[size * j : size * (j + 1)], size * j + 1):
                k = f"h{i:04d}"
                key[k] = {
                    field: r.pop(field) for field in ("listing_id", "reason", "fold")
                }
                r["description"] = mask(r["description"])
                f.write(json.dumps(dict(id=k, **r), ensure_ascii=False) + "\n")
    (OUT / "key.json").write_text(json.dumps(key, indent=2) + "\n")


if __name__ == "__main__":
    with duckdb.connect(config=DB) as c:
        candidates(c, "archive")
        draw(c)
