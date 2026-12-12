"""Verify exact agreement with the discovery screen and score only like-for-like fits."""

import argparse
import csv
import json
from pathlib import Path
import sys

import duckdb
import numpy as np
import pyarrow.parquet as pq
from rentfrontier.b0data import sha256

from inventory import DB, MODEL, OUT
from verify import table

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "identity-quality-2026-12-11")
)
from compare import compare, load

BASE = MODEL.parent / "b0-46c28a792e87f72e-mbq-clock-split-1212"
TRIAL = MODEL.parent / "b0-46c28a792e87f72e-mbq-direct-floor-1212"
HASHES = (
    "2d2eb47afcfa22e018da2af202d908569cc0211667b5cfa998ee9fece641db32",
    "b3745bb2670a1254c32afb67a51e131f4e68d811c31b8f164fe6216b53102b5a",
)


def verify():
    assert sha256(BASE / "inputs.json") == sha256(TRIAL / "inputs.json")
    files = []
    for p, h in zip((BASE, TRIAL), HASHES, strict=True):
        path = p / "rows.parquet"
        assert (
            sha256(path)
            == h
            == json.loads((p / "manifest.json").read_text())["rows_sha256"]
        )
        files.append(pq.ParquetFile(path))
    names = files[0].schema_arrow.names
    assert files[1].schema_arrow.names == names + ["text_floor"]
    for a, b in zip(*(f.iter_batches(columns=names) for f in files), strict=True):
        assert a.equals(b)
    with duckdb.connect(config=DB) as db:
        table(db, "fit")
        db.sql(f"create view model as select * from '{TRIAL}/rows.parquet'")
        assert db.sql("""with expected as (select listing_id,level from cohort
           where candidate and route='direct')
           select count(*) from model left join expected using(listing_id)
           where text_floor is distinct from level""").fetchone() == (0,)
        print(
            db.sql("""select count(*) as additions,count(distinct building) buildings,
        countif(carried_heldout) held,countif(open) active from model
        where text_floor is not null""").fetchall()
        )
    raw = files[1].read(
        columns=[
            "listing_id",
            "carried_heldout",
            "building",
            "text_floor",
            "open",
            "price_at",
        ]
    )
    mask = raw["carried_heldout"].to_numpy()
    assert len(mask) == 2717690 and mask.sum() == 226320
    test = raw.filter(mask)
    with duckdb.connect(config=DB) as db:
        db.register("held", test)
        v = db.sql("""select listing_id,open,text_floor,year(price_at) yr,
             md5_number_lower(building)%2=1 reserved from held""").fetchnumpy()
    assert np.array_equal(v["listing_id"], test["listing_id"].to_numpy())
    level = v["text_floor"].filled(-1)
    changed = level > 0
    affected = changed & ~v["open"]
    assert affected.sum() == 958 and (affected & v["reserved"]).sum() == 473
    groups = dict(
        affected=affected,
        reserved=affected & v["reserved"],
        discovery=affected & ~v["reserved"],
        ground=affected & (level == 1),
        middle=affected & (level >= 2) & (level <= 4),
        upper=affected & (level >= 5),
        through_2019=affected & (v["yr"] <= 2019),
        pandemic=affected & (v["yr"] >= 2020) & (v["yr"] < 2023),
        recent=affected & (v["yr"] >= 2023),
        affected_open=changed & v["open"],
        unchanged_closed=~changed & ~v["open"],
        closed=~v["open"],
        open=v["open"],
        overall=np.ones(len(level), bool),
    )
    return mask, v["listing_id"], groups


def main(control, trial):
    mask, ids, groups = verify()
    print({k: int(v.sum()) for k, v in groups.items()}, flush=True)
    if control is None:
        return
    pairs = []
    for path, h in zip((control, trial), HASHES, strict=True):
        info, s = load(path)
        d = info["diagnostics"]
        assert d["passes"] and d["max_rhat"] <= 1.01 and d["min_ess"] > 400
        assert info["split"] == "carried" and info["dataset_observations_sha256"] == h
        assert np.array_equal(s["heldout"], mask) and np.array_equal(s["listing"], ids)
        assert all(np.isfinite(s[k]).all() for k in ("pred", "cdf", "elpd", "y"))
        pairs.append((info, s))
    (a, x), (b, y) = pairs
    for k in (
        "split_seed",
        "ablate_variant",
        "registry",
        "model",
        "sampler_settings",
        "sizes",
    ):
        assert a[k] == b[k], k
    assert a["kitchen_sink"]["groups"] == b["kitchen_sink"]["groups"]
    for k in ("listing", "building", "day", "y"):
        assert np.array_equal(x[k], y[k]), k
    rows = [compare(m, x, y, n) for n, m in groups.items()]
    with (OUT / "paired.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(rows[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path, nargs="?")
    p.add_argument("trial", type=Path, nargs="?")
    args = p.parse_args()
    assert bool(args.control) == bool(args.trial)
    main(args.control, args.trial)
