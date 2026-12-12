"""Check one extra mean column against the protected observation and test sequence."""

import argparse
import csv
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pyarrow.parquet as pq
from rentfrontier import b0heat, heat_claims
from inventory import OUT, DB

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "identity-quality-2026-12-11")
)
from compare import load, compare

BASE = Path(
    "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-clock-split-1212"
)
TRIAL = Path(
    "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-heat-text-1212"
)
SOURCE = "2d2eb47afcfa22e018da2af202d908569cc0211667b5cfa998ee9fece641db32"


def verify():
    files = []
    hashes = []
    for src in (BASE, TRIAL):
        meta = json.loads((src / "manifest.json").read_text())
        path = src / "rows.parquet"
        hashes.append(b0heat.sha256(path))
        assert hashes[-1] == meta["rows_sha256"]
        files.append(pq.ParquetFile(path))
    assert hashes[0] == SOURCE == meta[b0heat.FIELD]["source_rows"]
    assert b0heat.sha256(Path(heat_claims.__file__)) == meta[b0heat.FIELD]["parser"]
    assert b0heat.sha256(Path(b0heat.__file__)) == meta[b0heat.FIELD]["builder"]
    assert (BASE / "inputs.json").read_bytes() == (TRIAL / "inputs.json").read_bytes()
    names = files[0].schema_arrow.names
    assert files[1].schema_arrow.names == names + [b0heat.FIELD]
    for x, y in zip(*(f.iter_batches(columns=names) for f in files), strict=True):
        assert x.equals(y)
    with duckdb.connect(config=DB) as db:
        assert (
            db.sql(f"""with expected as (select listing_id,route from
             read_csv('{OUT}/fit-[01].csv',types={{'listing_id':'varchar'}}))
             select count(*) from '{TRIAL}/rows.parquet' m left join expected using(listing_id)
             where ad_includes_heat is distinct from coalesce(route='heat',false)""").fetchone()
            == (0,)
        )
        db.sql("set timezone='UTC'")
        data = files[1].read(
            columns=[
                "listing_id",
                "open",
                "building",
                "carried_heldout",
                "price_at",
                b0heat.FIELD,
            ]
        )
        held = data["carried_heldout"].to_numpy()
        test = data.filter(held)
        db.register("test", test)
        x = db.sql("""select listing_id,md5_number_lower(building)%2 as fold,ad_includes_heat as heat,
                    year(price_at) yr,open from test""").fetchnumpy()
    assert np.array_equal(x["listing_id"], test["listing_id"].to_numpy())
    assert len(held) == 2717690 and held.sum() == 226320 and x["open"].sum() == 9981
    a = x["heat"] & ~x["open"]
    groups = dict(
        marked_closed=a,
        even=a & (x["fold"] == 0),
        odd=a & (x["fold"] == 1),
        through_2019=a & (x["yr"] <= 2019),
        pandemic=a & (x["yr"] >= 2020) & (x["yr"] < 2023),
        recent=a & (x["yr"] >= 2023),
        marked_open=x["open"] & x["heat"],
        unmarked_closed=~x["open"] & ~a,
        closed=~x["open"],
        open=x["open"],
        overall=np.ones(held.sum(), dtype=bool),
    )
    print(
        "sha",
        hashes[-1],
        "marked",
        int(data[b0heat.FIELD].to_numpy().sum()),
        flush=True,
    )
    print({k: int(m.sum()) for k, m in groups.items()}, flush=True)
    return hashes, held, x["listing_id"], groups


def evaluate(paths):
    hashes, held, ids, groups = verify()
    if not paths:
        return
    arms = []
    for p, h in zip(paths, hashes, strict=True):
        info, s = load(p)
        d = info["diagnostics"]
        assert d["passes"] and d["max_rhat"] <= 1.01 and d["min_ess"] > 400
        assert info["split"] == "carried" and info["dataset_observations_sha256"] == h
        assert np.array_equal(s["listing"], ids) and np.array_equal(s["heldout"], held)
        assert all(np.isfinite(s[k]).all() for k in ("pred", "cdf", "elpd", "y"))
        with np.load(p / "posterior.npz") as z:
            names = z["names"].tolist()
            if "ad:includes_heat" in names:
                coef = z["trace/beta"][..., names.index("ad:includes_heat")]
                print(
                    "heat log coefficient mean, sd",
                    float(coef.mean()),
                    float(coef.std()),
                )
        arms.append((info, s, names))
    (a, x, n), (b, y, m) = arms
    assert m == [*n, "ad:includes_heat"] and len(n) == 443
    assert b["ablate_variant"] == [*a["ablate_variant"], "heat_text"]
    for k in ("split_seed", "model", "registry", "sampler_settings"):
        assert a[k] == b[k], k
    original = a["kitchen_sink"]["groups"]
    assert (
        original | {"ad": [*original["ad"], "ad:includes_heat"]}
        == b["kitchen_sink"]["groups"]
    )
    assert a["phase"]["free_factors"] == b["phase"]["free_factors"]
    for k in ("y", "listing", "building", "day"):
        assert np.array_equal(x[k], y[k]), k
    rows = [compare(mask, x, y, name) for name, mask in groups.items()]
    with (OUT / "paired.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(rows[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="*", type=Path)
    evaluate(p.parse_args().paths)
