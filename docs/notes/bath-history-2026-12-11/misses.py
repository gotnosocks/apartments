"""Prepare the blinded read of extreme errors and controls after the convergence gate.

Run in the frontier environment. Pass the fit directory and an unused output path.
Only a reader's file contains text. Keep the key and outcome groups separate.
"""

import argparse
import json
import random
import re
from pathlib import Path

import duckdb
import numpy as np

from rentfrontier import descriptions


def draw(run, out, seed=20261211, discovery_only=False):
    result = json.loads((run / "result.json").read_text())
    if result["diagnostics"]["passes"] is not True:
        raise ValueError("convergence gate failed")
    dataset = Path(result["dataset"])
    manifest = json.loads((dataset / "manifest.json").read_text())
    files = manifest["build"]
    with np.load(run / "pred_scores.npz") as z:
        lids, buildings, cdf = z["listing"], z["building"], z["cdf"]
    rng = random.Random(seed)
    pool = sorted(set(buildings))
    rng.shuffle(pool)
    read = set(pool[: len(pool) // 2])
    with duckdb.connect(config={"threads": 2, "memory_limit": "1GB"}) as con:
        if discovery_only:
            con.register("pool", dict(building=np.array(pool)))
            read = set(
                con.sql(
                    "select building from pool where md5_number_lower(building)%2=0"
                ).fetchnumpy()["building"]
            )
        con.register("held", dict(listing_id=lids))
        # Leave marked concessions, nonstandard products and known size conflicts
        # out of the candidate pool before drawing the three groups.
        eligible = con.sql(f"""
            select f.listing_id from '{dataset}/rows.parquet' f
                semi join held using(listing_id)
                join '{files["rows"]["path"]}' r using(listing_id)
            where not f.open and not coalesce(f.income_restricted_v2,false)
                and not coalesce(f.shared_space_v2,false) and not coalesce(f.short_term,false)
                and not coalesce(f.bed_text_fewer,false) and not coalesce(f.bed_text_more,false)
                and coalesce(r.months_free,0)=0
        """).fetchnumpy()["listing_id"]
        ok = np.isin(lids, eligible.astype(str)) & np.isin(buildings, list(read))
        key = {}
        picked = set()
        groups = {
            "low": cdf < 0.01,
            "high": cdf > 0.99,
            "control": (cdf >= 0.25) & (cdf <= 0.75),
        }
        for label, mask in groups.items():
            candidates = np.flatnonzero(ok & mask).tolist()
            rng.shuffle(candidates)
            n = 0
            for i in candidates:
                if buildings[i] in picked:
                    continue
                key[str(lids[i])] = label
                picked.add(buildings[i])
                n += 1
                if n == 20:
                    break
            assert n == 20
        con.register("chosen", dict(listing_id=np.array(list(key))))
        data = (
            con.sql(f"""select listing_id, building, page, neighbourhood, bedrooms,
                 full_baths, half_baths, square_feet, listed_floor, floors_above_ground,
                 elevator, laundry_type, doorman_type, hvac_type, pet_policy, view_exposures,
                 window_exposures, lease_term
            from '{files["rows"]["path"]}' semi join chosen using(listing_id)
            order by listing_id""")
            .to_arrow_table()
            .to_pylist()
        )
    assert len(data) == len(key)
    rng.shuffle(data)
    records = dict(files["records"], ads=files["ads"])
    texts = descriptions.record_descriptions(records, set(key)).to_dict(orient="index")
    for r in data:
        lid = r["listing_id"]
        text = texts.get(lid, {}).get("description") or ""
        r["description"] = re.sub(
            r"\s+", " ", re.sub(r"\$\s*[\d.,]+|\b\d{1,2},\d{3}\b", "[masked]", text)
        )
        r["stored_images"] = [
            str(file)
            for name in ("floor-plans", "photos")
            for file in sorted(
                (Path("/data1/apartments/archive") / name / lid).glob("*")
            )
            if file.is_file()
        ]
    out.mkdir(parents=True)
    (out / "key.json").write_text(json.dumps(key, indent=2))
    with (out / "ads.jsonl").open("w") as f:
        for r in data:
            f.write(json.dumps(r, default=str, ensure_ascii=False) + "\n")
    print(
        len(data),
        "ads;",
        sum(bool(r["stored_images"]) for r in data),
        "with archived images",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--discovery-only", action="store_true")
    args = parser.parse_args()
    draw(args.run, args.out, args.seed, args.discovery_only)
