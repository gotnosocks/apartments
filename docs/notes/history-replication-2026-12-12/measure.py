"""Reproduce subgroup definitions from the original draw and verify paired held-out outcomes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import duckdb
import numpy as np
import pyarrow.parquet as pq

from draw import DB, FIRST, OUT, PAIR, sha256
from protect import HERE, SAFE, MASK

sys.path.insert(0, str(HERE.parent / "identity-quality-2026-12-11"))
from compare import compare, history_fields, load


def groups(scored):
    original = json.loads((FIRST / "result.json").read_text())
    # Freeze primary membership before withholding the 14 training labels.
    row = history_fields(scored, dict(original, dataset=str(PAIR[0])))
    closed = ~row["open"]
    primary = closed & row["exception"]
    changed = closed & row["edited"]
    sets = dict(
        primary=primary,
        closed=closed,
        open=row["open"],
        changed=changed,
        unaffected=closed & ~changed,
        open_changed=row["open"] & row["edited"],
        all_rows=np.ones_like(primary),
        stable_control=closed & row["control"],
    )
    for name, sub in [
        ("discovery", row["fold"] == 0),
        ("confirmation", row["fold"] == 1),
        ("manhattan", row["borough"] == "1"),
        ("brooklyn", row["borough"] == "3"),
        ("queens", row["borough"] == "4"),
        ("through_2019", row["yr"] < 2020),
        ("2020_2022", (row["yr"] >= 2020) & (row["yr"] <= 2022)),
        ("since_2023", row["yr"] >= 2023),
    ]:
        sets["primary_" + name] = primary & sub
        sets["closed_" + name] = closed & sub
    with duckdb.connect(config=DB) as db:
        lost = db.sql(f"""with changed_units as (
            select distinct building,unit_id from '{PAIR[0]}/rows.parquet'
            semi join read_csv('{MASK}',all_varchar=true) using(listing_id)),
          relevant as (
            select r.listing_id,r.building,r.unit_id,r.carried_heldout,
               countif(not r.carried_heldout and q.listing_id is null) over(partition by building,unit_id) as retained
            from '{PAIR[0]}/rows.parquet' r semi join changed_units using(building,unit_id)
            left join read_csv('{MASK}',all_varchar=true) q using(listing_id))
            select listing_id,retained from relevant where carried_heldout""").fetchnumpy()
    sets["removed_neighbor"] = np.isin(scored["listing"], lost["listing_id"])
    sets["lost_all_history"] = np.isin(
        scored["listing"], lost["listing_id"][lost["retained"] == 0]
    )
    assert [
        sets[k].sum()
        for k in [
            "primary",
            "primary_discovery",
            "primary_confirmation",
            "changed",
            "open_changed",
            "removed_neighbor",
            "lost_all_history",
        ]
    ] == [2849, 1420, 1429, 5502, 141, 11, 9]
    return sets


def expected():
    record = json.loads((HERE / "protected.json").read_text())
    for source, digest in zip(SAFE, record["rows"], strict=True):
        assert sha256(source / "rows.parquet") == digest
    table = pq.read_table(
        SAFE[0] / "rows.parquet", columns=["listing_id", "carried_heldout"]
    )
    held = table["carried_heldout"].to_numpy()
    assert hashlib.sha256(held.tobytes()).hexdigest() == record["mask_sha256"]
    return dict(heldout=held, listing=table["listing_id"].to_numpy()[held])


def verify(path, arm, reference):
    result, scores = load(path)
    hashes = json.loads((HERE / "protected.json").read_text())["rows"]
    assert result["split"] == "carried"
    assert result["dataset_observations_sha256"] == hashes[arm]
    assert result["sizes"]["train"] == 2492884 and result["sizes"]["heldout"] == 226320
    diag = result["diagnostics"]
    assert diag["passes"] and diag["max_rhat"] <= 1.01 and diag["min_ess"] > 400
    for key in ("listing", "heldout"):
        assert np.array_equal(scores[key], reference[key])
    return result, scores


def main(control, candidate):
    sample = expected()
    strata = groups(sample)
    if not control:
        print({k: int(v.sum()) for k, v in strata.items()})
        return
    a, base = verify(control, 0, sample)
    b, trial = verify(candidate, 1, sample) if candidate else (a, base)
    for key in (
        "model",
        "sampler_settings",
        "split_seed",
        "ablate_variant",
        "registry",
        "sizes",
    ):
        assert a[key] == b[key], key
    assert a["kitchen_sink"]["groups"] == b["kitchen_sink"]["groups"]
    assert (
        a["phase"]["factor_rows"]["mark:changed_counts"]
        == b["phase"]["factor_rows"]["mark:changed_counts"]
    )
    for key in ("day", "building", "y"):
        assert np.array_equal(base[key], trial[key]), key
    rows = [compare(mask, base, trial, key) for key, mask in strata.items()]
    out = OUT / ("paired.csv" if candidate else "control.csv")
    with out.open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(out)
    for r in rows[:3]:
        print(
            r["group"],
            r["n"],
            r["elpd_delta"],
            r["se"],
            r["after_median_abs_log_error"],
            r["after_coverage80"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("control", type=Path, nargs="?")
    parser.add_argument("candidate", type=Path, nargs="?")
    args = parser.parse_args()
    main(args.control, args.candidate)
