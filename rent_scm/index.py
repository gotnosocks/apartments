"""Build the prior-day index and verify it against the original sequential forecasts."""

import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd

from .chain import PRICE
from .evaluate import dump, fingerprint, load
from .forecast import INPUTS
from .nowcast import score
from .prepare import WORK, verify
from .snapshot import build
from .transition import STATIC

HERE = Path(__file__).with_name("results")
DATE = "2026-12-12"


def source(db: duckdb.DuckDBPyConnection, work: Path, out: Path, date: str) -> None:
    db.read_parquet(str(work / "panel.parquet")).create_view("p")
    db.read_parquet(str(work / "parcel.parquet")).create_view("lots")
    columns = ", ".join(f"p.{k}" for k in INPUTS)
    db.execute(
        f"""
        copy (select {columns},if(day<$date::date,rent,1.)::double as rent,
            if(end_day+7<$date::date,net,if(day<$date::date,rent,1.))::double as net,
            if(end_day+7<$date::date,end_day,NULL) as end_day
            from p where day<=$date::date)
            to $out (format parquet, compression zstd)
    """,
        dict(date=date, out=str(out)),
    )


def supplement(db: duckdb.DuckDBPyConnection, work: Path, out: Path, date: str) -> None:
    db.read_parquet(str(work / "interior.parquet")).create_view("interior")
    db.execute(
        """copy (select listing_id from p where day<$date::date order by listing_id)
                   to $out (format parquet, compression zstd)""",
        dict(date=date, out=str(out / "known.parquet")),
    )
    db.execute(
        """copy (select * from lots semi join (select bid from p where day<$date::date) using(bid))
                to $out (format parquet,compression zstd)""",
        dict(date=date, out=str(out / "lots.parquet")),
    )
    columns = ", ".join(f"p.{k}" for k in INPUTS)
    db.execute(
        f"""copy (select {columns},i.* exclude(listing_id),l.* exclude(bid) from p
                join interior i using(listing_id) join lots l using(bid)
                where p.day=$date::date order by p.listing_id)
                to $out (format parquet,compression zstd)""",
        dict(date=date, out=str(out / "examples.parquet")),
    )


def launch(work: Path, date: str, cloud: bool) -> None:
    out = work / "index"
    if out.exists():
        raise FileExistsError("Use a fresh index location")
    if pd.Timestamp(date) < pd.Timestamp("2026-07-01"):
        raise ValueError("Index day must follow calibration and model selection")
    for key, expected in load(HERE / "blend_fit.json")["hashes"].items():
        if fingerprint(work / key) != expected:
            raise ValueError("Pricing weights changed")
    with TemporaryDirectory(dir=work) as tmp:
        directory = Path(tmp)
        src = directory / "history.parquet"
        narrow = directory / "narrow.parquet"
        from .attach import enrich

        model = directory / "model"
        model.mkdir()
        trajectory = load(HERE / "trajectory_frozen.json")
        for name in ("reference.txt", "pressure.txt"):
            verify(work / "trajectory" / name, trajectory[name])
            shutil.copy(work / "trajectory" / name, model / name)
        dump(
            model / "fit.json",
            dict(date=date, weight=load(work / "blend" / "fit.json")["weight"]),
        )
        for name in ("state", "complete_peers"):
            (model / name).mkdir()
            for member in (work / name).glob("*.txt"):
                shutil.copy(member, model / name)
        config = {
            "memory_limit": "550MB",
            "threads": 2,
            "preserve_insertion_order": False,
            "temp_directory": str(directory / "tmp"),
        }
        with duckdb.connect(config=config) as db:
            source(db, work, narrow, date)
        enrich(work, narrow, src, "peers")
        if cloud:
            from .remote import pack, submit

            submit(work, out, src, "history_index", pack(model, weights=True))
        else:
            out.mkdir()
            build(src, model, out, date)
        with duckdb.connect(config=config) as db:
            db.read_parquet(str(work / "panel.parquet")).create_view("p")
            db.read_parquet(str(work / "parcel.parquet")).create_view("lots")
            supplement(db, work, out, date)


def compare(actual: pd.DataFrame, expected: pd.DataFrame, keys: list[str]) -> dict:
    x = actual.sort_values("listing_id", ignore_index=True)
    y = expected.sort_values("listing_id", ignore_index=True)
    if (
        len(x) == 0
        or not x.listing_id.is_unique
        or not np.array_equal(x.listing_id, y.listing_id)
    ):
        raise ValueError("Missing or duplicated day records")
    np.testing.assert_allclose(x[keys], y[keys], rtol=0.0, atol=2.0e-6, equal_nan=True)
    delta = (x[keys] - y[keys]).abs().fillna(0.0)
    return dict(
        n=len(x),
        fields=len(keys),
        max_absolute=float(delta.to_numpy().max()),
        unequal=int((delta > 0).to_numpy().sum()),
    )


def check(work: Path) -> dict:
    out = work / "index"
    cfg = load(out / "index.json")
    date = cfg["date"]
    public = [
        "index.json",
        *[key + ".parquet" for key in cfg["sizes"]],
        "neighbors.parquet",
        "known.parquet",
        "lots.parquet",
        "examples.parquet",
    ]
    index_hashes = {}
    for item in public:
        with (out / item).open("rb") as file:
            index_hashes[item] = hashlib.file_digest(file, "sha256").hexdigest()
    ads = pd.read_parquet(out / "examples.parquet")
    a = score(work, out, ads)
    b = pd.read_parquet(out / "sequential.parquet")
    result = dict(
        date=date,
        history=cfg["rows"],
        sizes=cfg["sizes"],
        comparables=cfg["neighbors"],
        replay=compare(a, b[b.day == date], PRICE + STATIC),
        index=index_hashes,
    )
    c = pd.read_parquet(out / "contexts.parquet")
    result["context"] = compare(c, b[b.day < date], STATIC)
    dump(work / "index_check.json", result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["build", "check"])
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--date", default=DATE)
    ap.add_argument("--modal", action="store_true")
    args = ap.parse_args()
    if args.command == "build":
        launch(args.work, args.date, args.modal)
    else:
        print(check(args.work)["replay"])
