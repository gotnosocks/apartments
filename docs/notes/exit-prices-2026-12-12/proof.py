"""Check both gross amounts against actual captures, then mask the earlier ad."""

import csv
from datetime import datetime
from decimal import Decimal
from pathlib import Path
import json
import random
import re
import tempfile

import duckdb
import pyarrow.parquet as pq

from timing import extract, PIPE, source

OUT = Path("output/exit-prices")
CONTACT = re.compile(
    r"(?i)https?://\S+|[\w.+-]+@[\w.-]+|\b(?:\+?1[ -.])?\(?\d{3}\)?[ -.]*\d{3}[ -.]*\d{4}\b"
)
AMOUNT = re.compile(r"(?<![\d.,])(?:\$\s*)?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d)")


def mask(text, labels):
    def sub(m):
        s = m[0]
        value = Decimal(s.replace("$", "").replace(",", "").strip())
        return labels.get(value, "[other]" if "$" in s or value >= 500 else s)

    return " ".join(AMOUNT.sub(sub, CONTACT.sub("[contact]", text or "")).split())


def select(db):
    source(db)
    extract(db)
    return (
        db.sql("""with active as (
        select listing_id::varchar listing_id, fetched, record_sha256, page_price
        from v_answers where outcome='record' and status='ACTIVE'
        qualify row_number() over(partition by listing_id order by fetched desc,response_id desc)=1
    )
    select t.listing_id::bigint listing_id, epoch(t.ts) edit, epoch(t.closed_at) closed, t.status,
      t.previous_price, t.price,t.revision,epoch(a.fetched) captured,a.record_sha256,
      case when (epoch_us(t.closed_at)-epoch_us(t.ts))/1000000<=60 then 'minute' else 'earlier' end cohort
    from timing t join active a using(listing_id)
    where t.timing in ('at_exit','earlier_same_day') and t.revision in ('raise','cut')
      and ((epoch_us(t.closed_at)-epoch_us(t.ts))/1000000<=60 or (epoch_us(t.closed_at)-epoch_us(t.ts))/1000000>3600)
      and a.fetched<t.ts and a.page_price=t.previous_price order by 1""")
        .to_arrow_table()
        .to_pylist()
    )


def verify(r, d):
    assert d["active_sha"] == r["record_sha256"] and d["active_at"] == r["captured"]
    a = json.loads(d["active_raw"])
    b = json.loads(d["last_raw"])
    assert a["status"] == "ACTIVE" and b["status"] == r["status"]
    assert a["pricing"]["price"] == r["previous_price"]
    events = sorted(
        (datetime.fromisoformat(e["changedAt"]).timestamp(), i, e["status"])
        for i, e in enumerate(b["statusChanges"])
    )
    leaving = [
        t
        for (_, _, prev), (t, _, next_status) in zip(events, events[1:])
        if prev in ("ACTIVE", "IN_CONTRACT")
        and next_status not in ("ACTIVE", "IN_CONTRACT")
    ]
    assert leaving[-1] == r["closed"] and events[-1][-1] == r["status"]
    prices = [
        (datetime.fromisoformat(e["changedAt"]).timestamp(), e["price"])
        for e in b["pricing"]["priceChanges"]
    ]
    assert (r["edit"], r["price"]) in prices
    assert any(t < r["edit"] and amount == r["previous_price"] for t, amount in prices)
    return a.get("description")


def build(rows):
    rng = random.Random(20261212)
    chosen = {r["listing_id"]: r for r in rows}
    assert len(rows) == len(chosen)
    for batch in pq.ParquetFile(
        "output/active/archive.parquet", pre_buffer=False
    ).iter_batches(batch_size=256):
        for d in batch.to_pylist():
            r = chosen.get(d["listing_id"])
            if r:
                assert "description" not in r
                r["description"] = verify(r, d)
    hit, miss = [], []
    for r in rows:
        a, b = r["previous_price"], r["price"]
        if rng.randrange(2):
            a, b = b, a
        text = mask(r.pop("description"), {a: "[A]", b: "[B]"})
        r.update(
            previous="A" if a == r["previous_price"] else "B",
            a_seen=int("[A]" in text),
            b_seen=int("[B]" in text),
            text=text,
        )
        (hit if r["a_seen"] or r["b_seen"] else miss).append(r)
    sample = hit + rng.sample(miss, min(30, len(miss)))
    rng.shuffle(sample)
    for i, r in enumerate(sample, 1):
        r.update(id=f"p{i:03}")
    blind = OUT / "blind"
    blind.mkdir(exist_ok=True)
    with (blind / "prices.jsonl").open("w") as f:
        for r in sample:
            f.write(
                json.dumps(dict(id=r["id"], description=r["text"]), ensure_ascii=False)
                + "\n"
            )
    with (OUT / "evidence.csv").open("w") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "listing_id",
                "cohort",
                "revision",
                "previous",
                "a_seen",
                "b_seen",
            ],
            extrasaction="ignore",
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)
    print("verified", len(rows), "hit", len(hit), "sample", len(sample))


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            str(PIPE / "state/pipeline.duckdb"),
            read_only=True,
            config={
                "memory_limit": "750MB",
                "threads": 1,
                "temp_directory": tmp,
                "preserve_insertion_order": False,
            },
        ) as db,
    ):
        rows = select(db)
    build(rows)
