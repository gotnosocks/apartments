"""Where the frozen combined fit misses, with denominators and price-blind descriptors."""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .distribution import apply, breakdown, metrics
from .evaluate import dump, fingerprint, load
from .prepare import WORK
from .train import TEST_END, TEST_START

FLAGS = """regulated sublet flex basement duplex penthouse loft reno outside view
         space_house space_floor_through space_shared space_cellar space_private_lift
         space_fixer space_chef space_appliance space_custom space_private_roof
         space_terrace space_entrance space_railroad space_parlor space_corner""".split()


def audit(d: pd.DataFrame, pred: pd.DataFrame, flags: pd.DataFrame) -> dict:
    """Track the same fraction in both tails, using log ratio and ID tie-breaking."""
    err = np.log(pred.mid / pred.actual)
    order = np.lexsort((d.listing_id, err))
    count = len(d) // 100
    if count < 10 or not d.index.equals(flags.index) or not pred.index.equals(d.index):
        raise ValueError("Need enough aligned predictions and measurements")
    obj = {}
    for name, idx in (
        ("under", order[:count]),
        ("over", order[-count:]),
        ("all", order),
    ):
        h = flags.iloc[idx].fillna(False).astype(float)
        g = d.iloc[idx]
        obj[name] = dict(
            n=len(g),
            median_log_ratio=float(err.iloc[idx].median()),
            median_absolute_dollars=float(
                (pred.mid.iloc[idx] - pred.actual.iloc[idx]).abs().median()
            ),
            repeat=float(g.gap.notna().mean()),
            no_building=float(g.property_n3650.eq(0).mean()),
            closing_unknown=float(g.end_day.isna().mean()),
            recorded_concession=float((g.net < g.gross).mean()),
            flags=h.mean().to_dict(),
        )
    obj["by_trait"] = {
        key: metrics(pred.loc[flags[key].eq(True).fillna(False)])
        for key in FLAGS
        if flags[key].sum() >= 50
    }
    return obj


def run(work: Path) -> dict:
    folder = work / "blend"
    if fingerprint(folder) != load(work / "blend_fit.json")["hashes"]["blend"]:
        raise ValueError("Use the frozen combination")
    raw = pd.read_parquet(folder / "predictions.parquet")
    d = (
        raw[raw.day.between(TEST_START, TEST_END, inclusive="left")]
        .sort_values("listing_id")
        .reset_index(drop=True)
    )
    with duckdb.connect(config={"threads": 2, "memory_limit": "700MB"}) as db:
        db.read_parquet(str(work / "panel.parquet")).create_view("p")
        db.read_parquet(str(work / "interior.parquet")).create_view("i")
        db.register("scored", d[["listing_id"]])
        flags = db.sql(f"""
        select listing_id,{",".join(FLAGS)}
        from scored join p using(listing_id) join i using(listing_id) order by listing_id
        """).df()
    if not flags.pop("listing_id").equals(d.listing_id):
        raise ValueError("Misaligned measurements")
    cal = load(folder / "calibration.json")
    result = {}
    for t in ("net", "rent"):
        pred = apply(d, t, cal[t])
        recap = audit(d, pred, flags)
        recap["slices"] = breakdown(d, pred)
        recap["predicted_spread"] = {}
        # Sort only on the model's own predicted uncertainty, never on the label.
        for j, idx in enumerate(
            np.array_split(np.argsort((pred.hi80 / pred.lo80).to_numpy()), 5)
        ):
            recap["predicted_spread"][j + 1] = metrics(pred.iloc[idx])
        result[t] = recap
    dump(work / "misses.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    table = run(args.work)
    for name in ("under", "over", "all"):
        a = table["net"][name]
        print(
            name,
            a["n"],
            {
                k: round(100 * a["flags"][k], 2)
                for k in ("regulated", "duplex", "space_house", "space_shared")
            },
        )
