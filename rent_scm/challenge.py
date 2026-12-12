"""Building-disjoint challenge. Mask entire histories before feature construction."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .attach import enrich
from .prepare import WORK
from .train import DEV_START, TEST_END, TEST_START, fit_model, replay

ARMS = ("state", "parcel", "interior", "peers")


def stream(work: Path, out: Path, arm: str, stage: str, complete: bool = False) -> dict:
    """Physically remove the held buildings and reintroduce only a first day in a window."""
    if stage not in ("fit", "test", "december") or arm not in ARMS:
        raise ValueError("Unknown experiment")
    if stage == "december" and not complete:
        raise ValueError("Use the fresh dates only for the full model")
    db = duckdb.connect(
        config={
            "threads": 2,
            "memory_limit": "1100MB",
            "temp_directory": str(out.parent / "tmp"),
            "preserve_insertion_order": False,
        }
    )
    db.read_parquet(str(work / "panel.parquet")).create_view("p")
    cutoff = (
        TEST_START
        if stage == "fit"
        else (TEST_END if stage == "test" else "2027-01-01")
    )
    start = DEV_START if stage == "fit" else TEST_START
    fold = 8 if stage == "fit" else 9
    db.sql(f"""create temp table ids as
             select listing_id,bid,day,hash(bid)%10 as fold
             from p where day<'{cutoff}'""")
    if complete:
        db.sql("create temp view keep as select * from ids")
    else:
        db.sql(f"""create temp view keep as
              select * from ids where fold<8
              union all select * from ids where fold={fold} and day>='{start}'
              qualify day=min(day) over(partition by bid)""")
    slim = out if arm == "state" else out.with_suffix(".slim")
    db.execute(
        """copy (
            select * exclude(no_fee,fee,washer,class)
            from p semi join keep using(listing_id)
            order by day,listing_id
         ) to ? (format parquet,compression zstd)""",
        [str(slim)],
    )
    db.read_parquet(str(slim)).create_view("actual")
    rows, unique = db.sql(
        "select count(*), count(distinct listing_id) from actual"
    ).fetchone()
    expected = db.sql("select count(*) from keep").fetchone()[0]
    if rows != unique or rows != expected:
        raise ValueError("Input key mismatch")
    db.close()
    if arm != "state":
        enrich(work, slim, out, arm)
        slim.unlink()
    return dict(stage=stage, arm=arm, complete=complete, rows=rows)


def launch(work: Path, arm: str, stage: str, complete: bool, cloud: bool) -> None:
    folder = work / (("complete_" if complete else "challenge_") + arm)
    fit = stage == "fit"
    destination = "predictions.parquet" if stage != "december" else "december.parquet"
    if (fit and folder.exists()) or (not fit and (folder / destination).exists()):
        raise FileExistsError(folder / destination)
    with TemporaryDirectory(dir=work) as tmp:
        base = Path(tmp)
        path = base / "panel.parquet"
        print(stream(work, path, arm, stage, complete), flush=True)
        if cloud:
            from .remote import pack, submit

            weights = None if fit else pack(folder, weights=True)
            submit(work, base / "output", path, arm, weights)
            if fit:
                (base / "output").rename(folder)
            else:
                (base / "output" / "predictions.parquet").rename(folder / destination)
        elif fit:
            fit_model(path, folder, arm)
        else:
            replay(path, folder, TEST_START).to_parquet(
                folder / destination, index=False
            )

    # The December replay also contains every July–November prediction. Share
    # it with the scenario API unless a separately scored file already exists.
    if stage == "december" and not (folder / "predictions.parquet").exists():
        (folder / "predictions.parquet").hardlink_to(folder / destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "test", "december"])
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--complete", action="store_true")
    parser.add_argument("--modal", action="store_true")
    args = parser.parse_args()
    launch(args.work, args.arm, args.stage, args.complete, args.modal)
