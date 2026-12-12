"""Pin the two review queues to records identical across both frozen exports.

Run from the repo root in the pipeline environment. Writes no ledger entries.
"""

import argparse
import json
from pathlib import Path
import sys
import duckdb
from models.ledger.entries import COLUMNS, read

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "product-integrity-2026-12-12"))
from validate import body, PROPOSALS, DATA, check_histories

OTHER = HERE.parent / "alternative-uses-2026-12-12" / PROPOSALS.name
VERSIONS = {"archive": "8a255525ad4ad399", "fit": "70586b3678ef518d"}


def pins(c, tag):
    # Compacted records carry the export's original record hash. The local
    # evidence cache retains the first response id for that exact record.
    rows = c.sql(f"""select e.listing_id,r.record_sha256,contains(t.txt,e.quote) exact_span
        from review e join 'output/identity/{tag}.parquet' t using(listing_id)
        join '{DATA}/records-{VERSIONS[tag]}.parquet' r using(listing_id,response_id)""").fetchall()
    assert len(rows) == len(set(k for k, _, _ in rows)) == 328
    assert all(valid for _, _, valid in rows)
    return {k: digest for k, digest, _ in rows}


def run(snapshot, output):
    raw = [
        json.loads(line)
        for path in (PROPOSALS, OTHER)
        for line in path.read_text().splitlines()
    ]
    assert len(raw) == 328 and all(
        r["change"] == "exclude" and r["evidence"][0]["kind"] == "ad_text" for r in raw
    )
    if output.exists() or Path("pipeline/ledger").resolve() in output.resolve().parents:
        raise ValueError("Use a new path outside the active ledger")
    tmp = output.with_suffix(".tmp")
    report = output.with_suffix(".csv")
    if report.exists() or output.suffix != ".ndjson":
        raise ValueError("Choose a fresh .ndjson path and companion .csv")
    with duckdb.connect(
        str(snapshot), read_only=True, config={"threads": 2, "memory_limit": "1200MB"}
    ) as c:
        c.sql("set timezone='UTC'")
        c.sql(
            "create temp table review (listing_id varchar primary key, quote varchar)"
        )
        c.executemany(
            "insert into review values(?,?)",
            [(r["listing_id"], r["evidence"][0]["quote"]) for r in raw],
        )
        a, b = [pins(c, tag) for tag in VERSIONS]
        kept = [r for r in raw if a[r["listing_id"]] == b[r["listing_id"]]]
        print("reviewed", len(raw), "both exports identical", len(kept), flush=True)
        for r in kept:
            r["when"]["record_sha256"] = a[r["listing_id"]]
        with tmp.open("x") as f:
            for r in kept:
                print(json.dumps(r, ensure_ascii=False), file=f)
        try:
            rows = read([tmp])
            assert len(rows) == len(kept)
            schema = ",".join(f"{k} {v}" for k, v in COLUMNS.items())
            c.sql(f"create temp table proposed ({schema})")
            c.executemany(
                "insert into proposed values (" + ",".join("?" for _ in COLUMNS) + ")",
                [[r[k] for k in COLUMNS] for r in rows],
            )
            assert c.sql(
                "select count(*) from ledger.entries semi join proposed using(listing_id)"
            ).fetchone() == (0,)
            query = body("ledger/status").replace("ledger.entries", "proposed")
            print(
                c.sql(
                    f"select status,differs,count(*) from ({query}) group by all"
                ).fetchall(),
                flush=True,
            )
            assert c.sql(
                f"select count(*) from ({query}) where status='live'"
            ).fetchone() == (len(rows),)
            c.sql("create temp table accepted as " + query)
            c.sql("update proposed set when_record_sha256=repeat('0',64)")
            assert c.sql(
                f"select count(*) from ({query}) where status='stale' and differs='record_sha256'"
            ).fetchone() == (len(rows),)
            print("perturbed records rejected", len(rows))
            check_histories(c, report)
            tmp.rename(output)
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("snapshot", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.snapshot, args.output)
