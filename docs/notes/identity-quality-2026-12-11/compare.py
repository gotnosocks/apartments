"""Reproduce the fixed-outcome comparison. Use --baseline to test the masks."""

import argparse
import csv
import json
from pathlib import Path
import duckdb
import numpy as np
from snapshot import BASE, DB, DATA, FILES, setup

FIT = (
    BASE.parent / "drift-building-phase-unitkn-ablate-b0-onefit-56930cef-mbq-hist-1212"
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


def history_fields(a, result):
    with duckdb.connect(config=DB) as c:
        setup(c)
        c.register(
            "scored", {"listing_id": a["listing"], "pos": np.arange(len(a["listing"]))}
        )
        c.sql(f"""create temp table allrows as
            select f.listing_id, f.open, f.building, f.unit_id, f.price_at, f.bedrooms,
            p.square_feet, s.pos
            from '{result["dataset"]}/rows.parquet' f
            join '{DATA}/rows-{FILES["fit"][0]}.parquet' p using(listing_id)
            left join scored s using(listing_id)""")
        assert c.sql("select count(*),count(pos) from allrows").fetchone() == (
            2719218,
            226320,
        )
        rows = c.sql(f"""with previous as (
            select h.pos, bool_or(t.bedrooms<>h.bedrooms) as affected,
            first(t.bedrooms order by t.price_at desc,t.listing_id desc) as beds0,
            first(t.square_feet order by t.price_at desc,t.listing_id desc) as size0
            from allrows h join allrows t on t.building=h.building and t.unit_id=h.unit_id
                and t.price_at<h.price_at and t.pos is null where h.pos is not null group by h.pos)
            select f.pos, f.open, year(f.price_at) yr, md5_number_lower(f.building)%2 as fold,
            left(cast(reg.bbl as varchar),1) as borough, f.bedrooms as beds,
            coalesce(affected,false) as edited,
            coalesce(beds0<>f.bedrooms,false) as latest,
            coalesce(abs(beds0-f.bedrooms)=1 and size0 is null and f.square_feet is not null,false) as exception,
            coalesce(beds0=f.bedrooms and size0 is null and f.square_feet is not null,false) as control
            from allrows f left join previous using(pos)
            left join '{result["registry"]}' reg using(building)
            where f.pos is not null order by f.pos""").fetchnumpy()
    assert np.array_equal(rows["pos"], np.arange(226320))
    return rows


def strata(a, result):
    rows = history_fields(a, result)
    mask = rows["edited"]
    confirm = rows["fold"] == 1
    primary = rows["exception"]
    assert mask.sum() == 5612 and (mask & confirm).sum() == 2749
    assert primary.sum() == 2868 and (primary & confirm).sum() == 1409
    assert rows["open"].sum() == 9981
    groups = {
        "primary": primary & confirm,
        "discovery": primary & ~confirm,
        "changed_confirmation": mask & confirm,
        "changed_discovery": mask & ~confirm,
        "latest_different": rows["latest"] & confirm,
        "control": rows["control"] & confirm,
        "changed_open": mask & rows["open"],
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
        "bronx": np.asarray(rows["borough"]) == "2",
        "staten_island": np.asarray(rows["borough"]) == "5",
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


def main(path, baseline, fit=FIT, *, layout=False):
    control, a = load(BASE)
    treatment, b = (control, a) if baseline else load(fit)
    for k in (
        "split",
        "split_seed",
        "model",
        "sampler_settings",
        "ablate_variant",
        "registry",
    ):
        assert control[k] == treatment[k], k
    # These four indicators are identically zero in a history that has a
    # single bedroom count. The design drops them. Check the exact difference
    # before comparing any scores, including all other monitored quantities.
    absent = (
        set()
        if baseline or layout
        else {
            "ad:beds_up_prev",
            "ad:beds_down_prev",
            "ad:beds_above_low",
            "ad:beds_below_high",
        }
    )
    groups = control["kitchen_sink"]["groups"].copy()
    groups["ad"] = [k for k in groups["ad"] if k not in absent]
    assert groups == treatment["kitchen_sink"]["groups"]
    assert (
        control["sizes"]
        | {"coefficients": control["sizes"]["coefficients"] - len(absent)}
        == treatment["sizes"]
    )
    assert set(control["diagnostics"]["per_quantity"]) - {
        f"beta[{k}]" for k in absent
    } == set(treatment["diagnostics"]["per_quantity"])
    for k in ("heldout", "listing", "building", "day", "y"):
        assert np.array_equal(a[k], b[k]), k
    assert a["heldout"].sum() == len(a["listing"]) == len(np.unique(a["listing"]))
    if not baseline:
        expected = "e6b082718f0c25af6b2faf2309527a6208cfc08eae5c001f7ec287626a62bd59"
        if layout:
            expected = (
                "3ee106433e1f6c9c2fa3df1d4942b8bb646e430539eba260347ac1718bcddd5b"
            )
            for run in (control, treatment):
                assert run["phase"]["factor_rows"]["mark:changed_counts"] == 313681
        assert treatment["dataset_observations_sha256"] == expected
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
