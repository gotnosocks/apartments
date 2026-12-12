"""Score one unlabeled day and verify replay against a genuinely truncated event stream."""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .distribution import group, quantile
from .joint import common
from .prepare import WORK
from .train import TEST_START, replay

# The forecast accepts exactly the non-price columns used by the state model.
INPUTS = (
    "listing_id bid uid day boro area beds baths sqft floor floors floor_status elevator laundry "
    "doorman hvac pets lat lon built units kind transit rooms described private_out dish gym pool "
    "reno luxury outside loft duplex basement flex sublet regulated dishwasher view walkup penthouse furnish line ph"
).split()


def mask(archive: Path, ads: Path | None, out: Path) -> str:
    """Hide all target-day outcomes, older unavailable revisions and future rows.

    With no external file, use the first test day's ads as the unlabeled batch.
    """
    db = duckdb.connect(config={"threads": 2, "memory_limit": "1100MB"})
    db.read_parquet(str(archive)).create_view("archive")
    if ads:
        db.read_parquet(str(ads)).create_view("batch")
    else:
        db.sql(
            f"create view batch as select * from archive where day=date '{TEST_START}'"
        )
    date, n, nu, nd = db.sql(
        "select min(day),count(*),count(distinct listing_id),count(distinct day) from batch"
    ).fetchone()
    if (
        not n
        or n != nu
        or nd != 1
        or db.sql("select count(*) from batch where day is null").fetchone()[0]
    ):
        raise ValueError("Pass exactly one non-empty day with unique listing IDs")
    date = str(pd.Timestamp(date).date())
    if date < TEST_START:
        raise ValueError("This forecast requires a day after calibration")
    cols = ", ".join(INPUTS)
    # The feature builder updates states *after* each day. Use a neutral finite
    # sentinel in place of the withheld opening and never release its later ask.
    db.execute(
        f"""
        copy (
           select {cols},rent,if(end_day::date+7<date '{date}',net,rent) as net,
             if(end_day::date+7<date '{date}',end_day,NULL) as end_day,
             NULL::date as captured,NULL::double as gross
           from archive where day<date '{date}'
           union all
           select {cols},1.0,1.0,NULL::date,NULL::date,NULL::double from batch
        ) to ? (format parquet, compression zstd)
    """,
        [str(out)],
    )
    return date


def prepare_batch(archive: Path, ads: Path | None, model: Path, output: Path) -> str:
    """Attach approved measurement side tables after stripping prices from the stream."""
    from .attach import enrich

    variant = json.loads((model / "fit.json").read_text())["variant"]
    if variant == "blend":
        variant = "peers"
    if variant == "state":
        return mask(archive, ads, output)
    if variant not in ("parcel", "interior", "peers"):
        raise ValueError("Use a fitted joint price model")
    slim = output.with_suffix(".slim")
    date = mask(archive, ads, slim)
    enrich(archive.parent, slim, output, variant, ads)
    slim.unlink()
    return date


def check_augmented(work: Path, model: Path, cloud: bool) -> dict:
    """Reprice the first test day with all target and future outcomes removed."""
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        masked = Path(tmp) / "stream.parquet"
        date = prepare_batch(work / "panel.parquet", None, model, masked)
        if cloud:
            from .remote import pack, submit

            submit(work, model, masked, "masked", pack(model, weights=True))
        else:
            forecast(masked, model, date).to_parquet(
                model / "batch.parquet", index=False
            )
    result = verify(model, model / "batch.parquet")
    (work / "verification_extended.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    return result


def forecast(masked: Path, model: Path, date: str) -> pd.DataFrame:
    spec = json.loads((model / "fit.json").read_text())
    if spec["variant"] == "blend":
        from .blend import mix

        folders = model if (model / "state").is_dir() else model.parent
        state = replay(masked, folders / "state", date)
        peers = replay(masked, folders / "complete_peers", date)
        records = mix(state, peers, spec["weight"])
    else:
        records = replay(masked, model, date)
    records = records.drop(columns=["rent", "net", "gross", "end_day", "captured"])
    if "p_change" not in records:
        raise ValueError("Use the fitted state model")
    cal, joint = [
        json.loads((model / (file + ".json")).read_text())
        for file in ("calibration", "joint")
    ]
    for target in ("net", "rent"):
        labels = group(records, cal[target])
        for p in (10, 50, 90):
            q = {
                k: float(quantile(np.array(v["q"]), p / 100))
                for k, v in cal[target].items()
            }
            z = pd.Series(labels, index=records.index).map(q)
            records[f"{target}_p{p}"] = np.exp(
                records[target + "_mu"] + records[target + "_scale"] * z
            )
    records["p_stay"] = common(records, cal, joint["offset"])[4]
    return records


def verify(folder: Path, batch: Path) -> dict:
    actual = pd.read_parquet(batch).set_index("listing_id").sort_index()
    archive = pd.read_parquet(folder / "predictions.parquet")
    expected = archive[archive.day == TEST_START].set_index("listing_id").sort_index()
    if actual.empty or not expected.index.equals(actual.index):
        raise AssertionError("Batch membership mismatch")
    cols = ["net_mu", "net_scale", "rent_mu", "rent_scale", "p_change"]
    delta = (actual[cols] - expected[cols]).abs()
    np.testing.assert_allclose(actual[cols], expected[cols], atol=2e-6, rtol=0.0)
    return dict(date=TEST_START, rows=len(actual), max_difference=delta.max().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=WORK / "panel.parquet")
    parser.add_argument("--ads", type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        default=WORK / "blend"
        if (WORK / "blend" / "fit.json").is_file()
        else WORK / "state",
    )
    parser.add_argument("--out", type=Path, default=WORK / "batch.parquet")
    args = parser.parse_args()
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        masked = Path(tmp) / "stream.parquet"
        day = prepare_batch(args.archive, args.ads, args.model, masked)
        forecast(masked, args.model, day).to_parquet(args.out, index=False)
    if args.ads is None:
        print(verify(args.model, args.out))
