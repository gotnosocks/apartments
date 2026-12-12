"""Reproduce the preregistered comparison from the two runs' pred_scores.npz.

Run from the repo root with .venv/bin/python. Use --baseline to inspect the
prespecified masks without a treatment score file.
"""

import argparse
import csv
import json
from pathlib import Path

import duckdb
import numpy as np

RUNS = Path("/data1/apartments/frontier/runs")
BASE = RUNS / "drift-building-phase-unitkn-ablate-b0-onefit-be73acf1-mbq-live-1205"
FIT = RUNS / "drift-building-phase-unitkn-ablate-b0-onefit-11bcb306-mbq-bath-1211"
REVIEW = Path(__file__).with_name("review.csv")


def masks(dataset, scores):
    """Use only the control history. A corrected predecessor need not be the last ad."""
    ids = scores["listing"]
    assert len(ids) == len(np.unique(ids)) == int(scores["heldout"].sum()) == 226320
    with duckdb.connect(config={"threads": 3, "memory_limit": "2GB"}) as db:
        db.register("held", dict(listing_id=ids, pos=np.arange(len(ids))))
        db.register(
            "edits",
            dict(
                listing_id=np.array(
                    [
                        row["listing_id"]
                        for row in csv.DictReader(REVIEW.read_text().splitlines())
                        if row["decision"] == "correct"
                    ]
                )
            ),
        )
        db.execute(f"""create view f as select building, unit_id, listing_id, bedrooms,
                      full_baths, price_at, open from '{dataset}/rows.parquet'""")
        assert (
            db.sql(
                "select count(*) from f semi join edits using(listing_id) anti join held using(listing_id)"
            ).fetchone()[0]
            == 110
        )
        edited_buildings = (
            db.sql("select distinct building from f semi join edits using(listing_id)")
            .fetchnumpy()["building"]
            .astype(str)
        )
        rows = db.sql("""
            with h as (select * from f join held using(listing_id)),
            training as (
                select f.*, edits.listing_id is not null as corrected
                from f anti join held using(listing_id) left join edits using(listing_id)
            ),
            history as (
                select h.pos, h.open,
                    coalesce(h.bedrooms = t.bedrooms and h.full_baths in (1, 2)
                       and t.full_baths in (1, 2) and h.full_baths <> t.full_baths, false) as flip,
                    coalesce(bool_or(t.corrected) over (partition by h.pos), false) as affected
                from h left join training t on h.building=t.building and h.unit_id=t.unit_id
                   and t.price_at < h.price_at
                qualify row_number() over (partition by h.pos order by t.price_at desc, t.listing_id desc) = 1
            )
            select * from history order by pos
        """).fetchnumpy()
    assert np.array_equal(rows["pos"], np.arange(len(ids)))
    closed = ~rows["open"]
    assert closed.sum() == 216339
    flips = closed & rows["flip"]
    assert flips.sum() == 3537
    return {
        "closed": closed,
        "open": ~closed,
        "closed_flip": flips,
        "affected": rows["affected"],
        "affected_closed": closed & rows["affected"],
        "affected_open": ~closed & rows["affected"],
        "posthoc_flips_elsewhere": flips
        & ~np.isin(scores["building"], edited_buildings),
    }


def metrics(scores, mask):
    err = np.abs(scores["y"][mask] - scores["pred"][mask])
    cdf = scores["cdf"][mask]
    return {
        "elpd": float(scores["elpd"][mask].sum()),
        "median_abs_log_error": float(np.median(err)),
        "coverage80": float(np.mean((cdf >= 0.1) & (cdf <= 0.9))),
    }


def compare(a, b, mask):
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    names, index = np.unique(a["building"][mask], return_inverse=True)
    g = len(names)
    delta = b["elpd"][mask] - a["elpd"][mask]
    centered = np.bincount(index, weights=delta - delta.mean())
    se = float(np.sqrt((g / (g - 1)) * (centered @ centered))) if g > 1 else None
    return dict(
        n=n,
        buildings=g,
        before=metrics(a, mask),
        after=metrics(b, mask),
        delta_elpd=float(delta.sum()),
        delta_per_ad=float(delta.mean()),
        se_total_by_building=se,
        positive=int((delta > 0).sum()),
    )


def load(run):
    result = json.loads((run / "result.json").read_text())
    with np.load(run / "pred_scores.npz") as z:
        scores = {
            k: z[k]
            for k in (
                "listing",
                "heldout",
                "day",
                "building",
                "y",
                "pred",
                "cdf",
                "elpd",
            )
        }
    return result, scores


def main(baseline):
    control, a = load(BASE)
    treatment, b = (control, a) if baseline else load(FIT)
    for k in (
        "split",
        "split_seed",
        "model",
        "ablate_variant",
        "sizes",
        "sampler_settings",
    ):
        assert control[k] == treatment[k], k
    for k in ("listing", "heldout", "day", "building", "y"):
        assert np.array_equal(a[k], b[k]), k
    slices = masks(control["dataset"], a)
    print(
        json.dumps(
            {name: compare(a, b, mask) for name, mask in slices.items()},
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true")
    main(parser.parse_args().baseline)
