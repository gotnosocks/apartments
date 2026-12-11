"""Reproduce the fixed-outcome comparison. Use --baseline to test the masks."""

import argparse
import csv
import json
from pathlib import Path
import duckdb
import numpy as np
from sample import BASE, DB, OUT

FIT = (
    BASE.parent / "drift-building-phase-unitkn-ablate-b0-onefit-bc41e4b1-mbq-frac-1211b"
)


def load(run):
    result = json.loads((run / "result.json").read_text())
    with np.load(run / "pred_scores.npz") as z:
        scores = {
            k: z[k]
            for k in (
                "heldout",
                "listing",
                "building",
                "day",
                "elpd",
                "pred",
                "cdf",
                "y",
            )
        }
    return result, scores


def strata(a, result):
    c = duckdb.connect(config=DB)
    c.sql("set timezone='UTC'")
    c.register(
        "scored", {"listing_id": a["listing"], "pos": np.arange(len(a["listing"]))}
    )
    rows = c.sql(f"""select pos, f.open, year(f.price_at) yr, md5_number_lower(f.building)%2 as fold,
        left(cast(reg.bbl as varchar),1) as borough, f.bedrooms as beds,
        edits.listing_id is not null as edited
        from scored s join '{result["dataset"]}/rows.parquet' f using(listing_id)
        left join (select listing_id::varchar as listing_id from '{OUT}/changes.csv') edits using(listing_id)
        left join '{result["registry"]}' reg using(building)
        order by pos""").fetchnumpy()
    c.close()
    assert np.array_equal(rows["pos"], np.arange(226320))
    mask = rows["edited"]
    confirm = rows["fold"] == 1
    assert mask.sum() == 354 and (mask & confirm).sum() == 185
    assert rows["open"].sum() == 9981
    groups = {
        "primary": mask & confirm,
        "discovery": mask & ~confirm,
        "edited": mask,
        "unedited": ~mask,
        "overall": np.ones(len(mask), dtype=bool),
        "closed": ~rows["open"],
        "open": rows["open"],
        "confirm_all": confirm,
    }
    for name, group in {
        "through_2019": rows["yr"] < 2020,
        "2020_2022": (rows["yr"] >= 2020) & (rows["yr"] <= 2022),
        "since_2023": rows["yr"] >= 2023,
        "manhattan": np.asarray(rows["borough"]) == "1",
        "brooklyn": np.asarray(rows["borough"]) == "3",
        "queens": np.asarray(rows["borough"]) == "4",
        "studio_1": rows["beds"] <= 1,
        "two_beds": rows["beds"] == 2,
        "larger": rows["beds"] > 2,
    }.items():
        groups[name] = group
        if (mask & group).any():
            groups["edited_" + name] = mask & group
    return groups


def metrics(s, mask):
    e = s["y"][mask] - s["pred"][mask]
    p = s["cdf"][mask]
    return dict(
        elpd=float(s["elpd"][mask].sum()),
        median_abs_log_error=float(np.median(abs(e))),
        median_error=float(np.median(e)),
        coverage80=float(np.mean((p >= 0.1) & (p <= 0.9))),
        low=int((p < 0.01).sum()),
        high=int((p > 0.99).sum()),
    )


def compare(mask, a, b, name):
    n = int(mask.sum())
    if n == 0:
        return dict(group=name, n=0)
    _, index = np.unique(a["building"][mask], return_inverse=True)
    delta = b["elpd"][mask] - a["elpd"][mask]
    centered = np.bincount(index, weights=delta - delta.mean())
    g = len(centered)
    se = float(np.sqrt((g / (g - 1)) * np.sum(centered**2))) if g > 1 else None
    row = dict(
        group=name,
        n=n,
        buildings=g,
        elpd_delta=float(delta.sum()),
        se=se,
        improved=int((delta > 0).sum()),
    )
    for label, sc in [("before", a), ("after", b)]:
        row.update({f"{label}_{k}": v for k, v in metrics(sc, mask).items()})
    return row


def main(path, baseline):
    control, a = load(BASE)
    treatment, b = (control, a) if baseline else load(FIT)
    for k in (
        "split",
        "split_seed",
        "model",
        "sampler_settings",
        "ablate_variant",
        "sizes",
        "registry",
    ):
        assert control[k] == treatment[k], k
    for k in ("heldout", "listing", "building", "day", "y"):
        assert np.array_equal(a[k], b[k]), k
    assert a["heldout"].sum() == len(a["listing"]) == len(np.unique(a["listing"]))
    if not baseline:
        assert (
            treatment["dataset_observations_sha256"]
            == "55c73ef319c422d42dc66ed6faa5f615bdfa10d0445c2a35c49d75cda8672b75"
        )
    labels = strata(a, control)
    output = [compare(v, a, b, k) for k, v in labels.items()]
    # Post-fit sensitivity only. The original criterion uses all primary buildings.
    mask = labels["primary"]
    _, idx = np.unique(a["building"][mask], return_inverse=True)
    gains = np.bincount(idx, weights=(b["elpd"] - a["elpd"])[mask])
    print("Primary buildings with gains", int((gains > 0).sum()), "of", len(gains))
    print("Total excluding five largest gains", np.sort(gains)[:-5].sum())
    for label, before, after in (
        ("low", a["cdf"] < 0.01, b["cdf"] < 0.01),
        ("high", a["cdf"] > 0.99, b["cdf"] > 0.99),
    ):
        print(
            label,
            "entered",
            int((~before & after).sum()),
            "left",
            int((before & ~after).sum()),
        )
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=output[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(output)
    print({x["group"]: x["n"] for x in output})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    main(args.out, args.baseline)
