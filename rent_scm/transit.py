"""Measure the local rent gradient around the opening of the Second Avenue Subway."""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .effects import absorb
from .prepare import WORK

# MTA GTFS stops.txt 2026-10-06, parent stations only.
# File SHA-256 423036143d340315590054c138b76692010886527ea0b3693dabe74fc1b55162
# Coordinates only. The opening date comes from the MTA disclosure in the report.
STOPS = {
    "B08": (40.764629, -73.966113),
    "628": (40.768141, -73.963870),
    "627": (40.773620, -73.959874),
    "626": (40.779492, -73.955589),
    "625": (40.785672, -73.951070),
    "624": (40.790600, -73.947478),
    "623": (40.795020, -73.944250),
    "Q03": (40.768799, -73.958424),
    "Q04": (40.777891, -73.951787),
    "Q05": (40.784318, -73.947152),
}


def coordinates(points: np.ndarray) -> np.ndarray:
    """Rotate north/east meters into along-avenue and cross-avenue axes, centered at Q04."""
    meters = (np.asarray(points, dtype=float) - STOPS["Q04"]) * [111100, 84400]
    angle = np.radians(29)
    return meters @ np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )


def distance(points: np.ndarray) -> pd.DataFrame:
    xy = coordinates(points)
    old = coordinates(np.array([v for k, v in STOPS.items() if not k.startswith("Q")]))
    stations = coordinates(np.array([v for k, v in STOPS.items() if k.startswith("Q")]))
    before = cdist(xy, old).min(axis=1)
    new = cdist(xy, stations).min(axis=1)
    gain = np.maximum(before - new, 0.0)
    return pd.DataFrame(
        dict(
            along=xy[:, 0],
            across=xy[:, 1],
            new=new,
            old=before,
            gain=gain,
            stop=cdist(xy, stations).argmin(axis=1),
        )
    )


def study(work: Path) -> dict:
    db = duckdb.connect(config={"threads": 3, "memory_limit": "1500MB"})
    db.read_parquet(str(work / "panel.parquet")).create_view("p")
    f = db.sql("""
      select uid,bid,lat,lon,year(day) as yr,(year(day)-2014)*4+quarter(day) as q,
        beds,baths,ln(rent) as y,ln(net) as net,ln(gross) as gross,
        (sqft is not null)::int as sized,reno::int as renovation,
        (laundry='in_unit') is true as wd,kind='RENTAL' as rental
      from p where boro='manhattan' and lat between 40.74 and 40.82
        and day between '2014-01-01' and '2019-12-31'
      order by day,listing_id
    """).df()
    f = pd.concat([f, distance(f[["lat", "lon"]].to_numpy())], axis=1)
    f = f[f.along.between(-1450, 1220)].copy()
    f["band"] = np.floor(f.along / 400).astype(int) * 100 + f.q
    f["layout"] = f.beds.clip(upper=3) * 100 + f.q
    f["tile"] = np.floor(f.along / 200) * 100 + np.floor(f.across / 200)
    f["large_tile"] = np.floor(f.along / 400) * 100 + np.floor(f.across / 400)
    f["post"] = (f.yr >= 2017) * f.gain / 400
    f["rental_q"] = f.rental.astype(int) * 100 + f.q
    sample = f[f.across.abs() <= 750].copy()
    fixed = ["uid", "band", "layout"]
    targets = ["net", "y", "gross", "sized", "renovation", "wd"]
    clusters = ["bid", "tile", "large_tile"]
    result = {}
    for name, g in [
        ("main", sample),
        ("away", sample[(sample.new > 200) & (sample.across.abs() > 100)]),
        ("narrow", sample[sample.across.abs() <= 500]),
        ("short", sample[sample.yr.isin([2016, 2017])]),
        (
            "balanced",
            sample[
                (sample.groupby("uid").beds.transform("nunique") == 1)
                & (sample.groupby("uid").baths.transform("nunique") == 1)
            ],
        ),
        ("type", sample),
        ("no72", sample[sample.stop != 0]),
        ("no86", sample[sample.stop != 1]),
        ("no96", sample[sample.stop != 2]),
    ]:
        result[name] = absorb(
            g,
            targets,
            ["post"],
            fixed + (["rental_q"] if name == "type" else []),
            clusters,
        )
    years = [2014, 2015, 2017, 2018, 2019]
    for yr in years:
        sample[str(yr)] = (sample.yr == yr) * sample.gain / 400
    result["path"] = absorb(
        sample, ["net", "y"], [str(y) for y in years], fixed, clusters
    )
    # Allow a differential linear trend across the six years instead of imposing parallel trends.
    sample["trend"] = (sample.q - 12.5) / 4 * sample.gain / 400
    result["trend"] = absorb(sample, ["net", "y"], ["post", "trend"], fixed, clusters)
    # Falsification: translate the configuration across Central Park. The original 3 km
    # shift has very little support. The center of the populated band is about 2.2 km west.
    for label, offset in (("west", 3000), ("west_center", 2200)):
        west = f[(f.across + offset).abs() <= 750].copy()
        fake = np.stack([west.along, west.across + offset], axis=1)
        old = coordinates(
            np.array([v for k, v in STOPS.items() if not k.startswith("Q")])
        )
        new = coordinates(np.array([v for k, v in STOPS.items() if k.startswith("Q")]))
        west["post"] = (
            (west.yr >= 2017)
            * np.maximum(
                cdist(fake, old).min(axis=1) - cdist(fake, new).min(axis=1), 0.0
            )
            / 400
        )
        result[label] = absorb(west, ["net", "y"], ["post"], fixed, clusters)
    sample["distance_group"] = np.where(
        sample.gain >= 300, "300m+", np.where(sample.gain > 0, "0–300m", "none")
    )
    result["counts"] = (
        sample.groupby(["yr", "distance_group"])
        .agg(
            rows=("bid", "size"),
            buildings=("bid", "nunique"),
            gain=("gain", "mean"),
            beds=("beds", "mean"),
        )
        .reset_index()
        .to_dict("records")
    )
    (work / "transit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    result = study(parser.parse_args().work)
    for k, r in result.items():
        if k != "counts":
            for term, item in r["terms"].items():
                v = item["outcomes"]["net"]
                print(
                    k,
                    term,
                    r["used"],
                    r["groups"],
                    *(
                        round(j * 100, 3)
                        for j in [
                            v["beta"],
                            v["bid"]["se"],
                            v["tile"]["se"],
                            v["large_tile"]["se"],
                        ]
                    ),
                )
