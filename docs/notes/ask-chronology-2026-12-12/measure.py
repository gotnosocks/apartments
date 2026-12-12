"""Verify both arms and every held-out target before reporting timing sensitivity."""

import argparse
import csv
import json
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from census import SAFE, DB, OUT
from compare import compare, load
from rentfrontier.b0data import sha256

CUT = "da50834dcb755f377d5ed44ab964226f8ce4d485f42ced2e7f4364d705ace767"
TRIAL = SAFE.parent / "b0-46c28a792e87f72e-mbq-clock-split-1212"
HASHES = [
    "37918afbd508e32d35a09a00fd2cf3f36e33f0cbc6e857297e85c3e43bac991c",
    "2d2eb47afcfa22e018da2af202d908569cc0211667b5cfa998ee9fece641db32",
]


def inputs():
    cut = OUT / "cut.csv"
    assert sha256(cut) == CUT
    with cut.open() as f:
        drop = [r["listing_id"] for r in csv.DictReader(f)]
    assert len(set(drop)) == len(drop) == 1514
    assert sha256(SAFE / "inputs.json") == sha256(TRIAL / "inputs.json")
    masks = []
    files = []
    for source, digest in zip((SAFE, TRIAL), HASHES, strict=True):
        raw = source / "rows.parquet"
        assert (
            sha256(raw)
            == digest
            == json.loads((source / "manifest.json").read_text())["rows_sha256"]
        )
        files.append(pq.ParquetFile(raw))
        masks.append(
            pq.read_table(raw, columns=["carried_heldout"])[
                "carried_heldout"
            ].to_numpy()
        )
    assert files[0].schema_arrow == files[1].schema_arrow
    # Check concatenated order separately from the full null-safe field comparison.
    with duckdb.connect(config=DB) as db:
        db.sql("set timezone='UTC'")
        db.sql(f"""create view retained as select * from '{SAFE}/rows.parquet'
             anti join read_csv('{cut}',all_varchar=true) using(listing_id)""")
        db.sql(f"create view trial as select * from '{TRIAL}/rows.parquet'")
        assert db.sql("""select count(*) from retained a full join trial b using(listing_id)
                   where a is distinct from b""").fetchone() == (0,)
        assert db.sql("""select count(*) from trial a join trial b using(building,unit_id)
                   where not a.carried_heldout and b.carried_heldout
                      and a.latest_day>=b.price_at::date""").fetchone() == (0,)
    ids = [file.read(columns=["listing_id"])["listing_id"] for file in files]
    keep = pc.invert(pc.is_in(ids[0], value_set=pa.array(drop, type=ids[0].type)))
    assert ids[0].filter(keep).equals(ids[1])
    assert np.array_equal(masks[0][keep.to_numpy()], masks[1])
    assert all(m.sum() == 226320 for m in masks)
    assert [len(m) for m in masks] == [2719204, 2717690]
    return masks, ids[0].to_numpy()[masks[0]]


def groups(listing):
    with duckdb.connect(config=DB) as db:
        db.register("held", dict(listing_id=listing, pos=np.arange(len(listing))))
        x = db.sql(
            f"""select * from held join '{OUT}/strata.parquet' using(listing_id) order by pos"""
        ).fetchnumpy()
    assert np.array_equal(x["pos"], np.arange(len(listing)))
    closed = ~x["open"]
    a = x["removed"] > 0
    all_gone = a & (x["removed"] == x["prior"])
    out = dict(
        affected=a,
        closed=closed,
        unaffected=closed & ~a,
        open=x["open"],
        lost_all=all_gone,
        retained_some=a & ~all_gone,
        crosses_price=a & (x["crosses"] > 0),
        late_week=a & (x["late_week"] > 0),
        before_price=a & (x["crosses"] == 0),
        same_day=a & (x["lead_days"] == 0),
        discovery=a & (x["fold"] == 0),
        confirmation=a & (x["fold"] == 1),
        through_2019=a & (x["yr"] < 2020),
        pandemic=a & (x["yr"] >= 2020) & (x["yr"] <= 2022),
        recent=a & (x["yr"] >= 2023),
        short_gap_control=closed & ~a & (x["gap"] <= 90).filled(False),
        all_rows=np.ones_like(a),
    )
    assert not (a & ~closed).any()
    assert [int(m.sum()) for m in list(out.values())[:8]] == [
        1500,
        216339,
        214839,
        9981,
        788,
        712,
        1163,
        609,
    ]
    return out


def checked(path, index, masks, listing):
    r, s = load(path)
    d = r["diagnostics"]
    assert d["passes"] and d["max_rhat"] <= 1.01 and d["min_ess"] > 400
    assert r["split"] == "carried" and r["dataset_observations_sha256"] == HASHES[index]
    assert np.array_equal(s["heldout"], masks[index]) and np.array_equal(
        s["listing"], listing
    )
    assert r["sizes"]["train"] == len(masks[index]) - len(listing)
    assert all(np.isfinite(s[k]).all() for k in ("pred", "cdf", "elpd", "y"))
    return r, s


def main(base, trial):
    masks, listing = inputs()
    strata = groups(listing)
    print({key: int(m.sum()) for key, m in strata.items()}, flush=True)
    if not base:
        return
    a, x = checked(base, 0, masks, listing)
    b, y = checked(trial, 1, masks, listing) if trial else (a, x)
    for k in ("split_seed", "ablate_variant", "registry", "model", "sampler_settings"):
        assert a[k] == b[k], k
    assert a["kitchen_sink"]["groups"] == b["kitchen_sink"]["groups"]
    for k in ("listing", "building", "day", "y"):
        assert np.array_equal(x[k], y[k]), k
    rows = [compare(mask, x, y, name) for name, mask in strata.items()]
    with (OUT / ("paired.csv" if trial else "control.csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows[:4]:
        print(
            r["group"],
            r["n"],
            r["elpd_delta"],
            r["se"],
            r["after_median_abs_log_error"],
            r["after_coverage80"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", nargs="?", type=Path)
    p.add_argument("trial", nargs="?", type=Path)
    args = p.parse_args()
    main(args.base, args.trial)
