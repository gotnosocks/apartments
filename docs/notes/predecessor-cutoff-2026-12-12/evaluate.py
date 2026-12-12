"""Reconcile the two earlier-history alternatives and the original timing study."""

import argparse
import csv
import json
from pathlib import Path
import sys
import duckdb
import numpy as np
import pyarrow.parquet as pq

from events import PIN, TRIAL, BASE, HERE, DB, OUT, sha256, price_prefix
from build import CHOICES

sys.path.insert(0, str(HERE.parent / "opening-ask-2026-12-12"))
from check import timing, DIGEST, FIRST
from compare import load, compare

HASH = "457945136a2390778d536181130fe497c34bcd6545b5cec4df65c3867ba61c92"


def verify():
    meta = json.loads((TRIAL / "manifest.json").read_text())
    assert PIN == DIGEST == sha256(BASE / "rows.parquet") and BASE == FIRST
    assert sha256(OUT / "choices.csv") == CHOICES == meta["price_prefix"]["choices"]
    assert sha256(Path(price_prefix.__file__)) == meta["price_prefix"]["parser"]
    assert sha256(TRIAL / "rows.parquet") == meta["rows_sha256"] == HASH
    assert (TRIAL / "inputs.json").read_bytes() == (BASE / "inputs.json").read_bytes()
    a, b = [pq.ParquetFile(p / "rows.parquet") for p in (BASE, TRIAL)]
    assert a.schema_arrow == b.schema_arrow
    replacements = {
        "latest_ask",
        "latest_day",
        "final_day",
        "latest_day_how",
        "latest_ask_how",
    }
    subset = [n for n in a.schema_arrow.names if n not in replacements]
    for x, y in zip(
        a.iter_batches(columns=subset), b.iter_batches(columns=subset), strict=True
    ):
        assert x.equals(y)
    frame = b.read(columns=["listing_id", "carried_heldout"])
    mask = frame["carried_heldout"].to_numpy()
    held = frame["listing_id"].to_numpy()[mask]
    assert len(mask) == 2719137 and len(held) == 226320
    with duckdb.connect(config=DB) as c:
        c.sql("set timezone='UTC'")
        c.sql(f"set temp_directory='{OUT}/spill'")
        c.sql(f"create view trial as select * from '{TRIAL}/rows.parquet'")
        c.sql(f"create view old as select * from '{BASE}/rows.parquet'")
        c.sql(
            f"create temp table updates as select * from read_csv('{OUT}/choices.csv',types={{'listing_id':'varchar'}})"
        )
        assert (
            c.sql("""select count(*),countif(t.latest_ask<>o.latest_ask),countif(t.latest_day<>o.latest_day),
              countif(t.latest_ask is distinct from coalesce(u.price,o.latest_ask)
                  or t.latest_day is distinct from coalesce(u.day,o.latest_day)
                  or t.final_day is distinct from coalesce(u.day,o.final_day)
                  or t.latest_day_how is distinct from if(u.route='change','change, before test',o.latest_day_how)
                  or t.latest_ask_how is distinct from if(u.route='change','change, before test',o.latest_ask_how)
                  or (u.listing_id is not null and (t.carried_heldout or t.open or u.day>=u.cutoff)))
              from trial t join old o using(listing_id) left join updates u using(listing_id)""").fetchone()
            == (len(mask), 685, 698, 0)
        )
        assert (
            c.sql("""select count(*) from trial a join trial b using(building,unit_id)
                        where not a.carried_heldout and b.carried_heldout and a.latest_day>=b.price_at::date""").fetchone()
            == (0,)
        )
        c.register("held_ids", dict(listing_id=held, pos=np.arange(len(held))))
        d = c.sql("""with pairs as (select h.listing_id, bool_or(u.changed) as changed,
                  bool_or(u.price<t.first_ask) as cut,bool_or(u.price>t.first_ask) as raised
              from trial t join updates u using(listing_id) join trial h using(building,unit_id)
              where h.carried_heldout group by 1)
            select coalesce(changed,false) as changed,coalesce(cut,false) as cut,coalesce(raised,false) as raised
                  from held_ids left join pairs using(listing_id) order by pos""").fetchnumpy()
    groups = timing.groups(held)
    assert not (d["changed"] & ~groups["affected"]).any()
    groups.update(
        revised=d["changed"],
        cut=d["cut"],
        raised=d["raised"],
        other_affected=groups["affected"] & ~d["changed"],
    )
    print({k: int(v.sum()) for k, v in groups.items()}, flush=True)
    return held, mask, groups


def score(paths):
    held, mask, groups = verify()
    if not paths:
        return
    arms = []
    for path, digest in zip(paths, [*timing.HASHES, PIN, HASH], strict=True):
        r, s = load(path)
        assert r["split"] == "carried" and r["dataset_observations_sha256"] == digest
        d = r["diagnostics"]
        assert d["passes"] and d["max_rhat"] <= 1.01 and d["min_ess"] > 400
        assert np.array_equal(held, s["listing"])
        assert all(np.isfinite(s[k]).all() for k in ("elpd", "cdf", "pred", "y"))
        if digest in (PIN, HASH):
            assert np.array_equal(mask, s["heldout"])
        arms.append((r, s))
    b, y = arms[-1]
    for label, (a, x) in zip(("later", "strict", "opening"), arms[:-1], strict=True):
        for k in (
            "split_seed",
            "ablate_variant",
            "model",
            "registry",
            "sampler_settings",
        ):
            assert a[k] == b[k], k
        assert a["kitchen_sink"]["groups"] == b["kitchen_sink"]["groups"]
        for k in ("y", "day", "building"):
            assert np.array_equal(x[k], y[k]), k
        rows = [compare(m, x, y, k) for k, m in groups.items()]
        with (HERE / f"against-{label}.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(label, rows[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path, nargs="*")
    score(p.parse_args().runs)
