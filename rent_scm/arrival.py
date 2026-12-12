"""Price newly appearing ads in a later export and seal predictions before joining labels."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd

from . import interior, parcel, program
from .distribution import apply, metrics
from .evaluate import bootstrap, dump, fingerprint, load
from .forecast import INPUTS, run_batch
from .precision import transform
from .prepare import ROOT, SNAPSHOT, WORK, attributes, build, manifest, verify

HERE = Path(__file__).resolve().parent / "results"
DAY = "2026-12-12"
PREVIOUS = "909cb2223723d2e6"


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_plan(audit: dict) -> None:
    """Bind the prospective evaluation to the precommitted forecast and history."""
    plan = load(HERE / "arrival_plan.json")
    if not (
        audit["day"] == plan["day"]
        and audit["previous"]["sha256"].startswith(plan["snapshot"])
        and pd.Timestamp(plan["first_complete_after_utc"])
        <= pd.Timestamp(audit["built"])
        < pd.Timestamp(plan["before_utc"])
        and audit["history_sha256"] == plan["history_sha256"]
    ):
        raise ValueError("Prospective cohort or history changed")
    verify(HERE / "blend_fit.json", plan["weights_sha256"])
    verify(HERE / "precision.json", plan["calibration_sha256"])


def next_export(root: Path, day: str) -> dict | None:
    """First complete morning build after 09:00 UTC, with no choice on sample or price."""
    dates = pd.Timestamp(day, tz="UTC")
    start = dates + pd.Timedelta(days=1, hours=9)
    end = dates + pd.Timedelta(days=2)
    choices = []
    for line in (root / "catalog.ndjson").read_text().splitlines():
        d = json.loads(line)
        if (
            all(d.get(k) for k in ("records", "rows", "ads_file", "buildings"))
            and start <= pd.Timestamp(d["built"]) < end
        ):
            choices.append(d)
    return min(choices, key=lambda d: pd.Timestamp(d["built"]), default=None)


def check_sources(root: Path, prev: dict, meta: dict) -> list[str]:
    verify(root / prev["rows"]["path"], prev["rows"]["sha256"])
    for key in ("rows", "ads_file", "records"):
        verify(root / meta[key]["path"], meta[key]["sha256"])
    paths = []
    for name, digest in meta["buildings"]["files"].items():
        path = Path(meta["export"]) / name
        verify(path, digest)
        paths.append(str(path))
    return paths


def identities(db: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Stable IDs through the archived unit key. Never renumber historical units."""
    mapping = db.sql("""
        with keys as (select distinct split_unit from new_rows),
        links as (select h.split_unit,min(p.uid) as uid,count(distinct p.uid) as n
            from old_rows h semi join keys using(split_unit)
            join prior p on p.listing_id=h.listing_id::bigint group by 1)
        select r.listing_id::bigint as listing_id, coalesce(n,0) as prior_keys,
          coalesce(uid,(select max(uid) from prior)+dense_rank() over(order by r.split_unit))::int as uid
        from new_rows r left join links using(split_unit)
        order by listing_id
    """).df()
    if (
        mapping.prior_keys.gt(1).any()
        or mapping.uid.isna().any()
        or mapping.listing_id.duplicated().any()
    ):
        raise ValueError("Ambiguous prior unit mapping")
    return mapping


def inputs(
    db: duckdb.DuckDBPyConnection,
    work: Path,
    root: Path,
    day: str,
    prev: dict,
    meta: dict,
    tmp: Path,
    paths: list[str],
) -> dict:
    db.read_parquet(str(root / prev["rows"]["path"])).create_view("old_rows")
    db.read_parquet(str(root / meta["rows"]["path"])).create_view("new_export")
    db.read_parquet(str(work / "panel.parquet")).create_view("prior")
    # Explicit projection. No opening, net, gross, end status or time-on-market
    # values in this table. Use finite sentinels only to reuse the panel parser.
    db.execute(
        """
        create temp table new_rows as
        select r.listing_id,building_id,split_unit,price_at,regions,neighbourhood,
            1000.::double as asking_rent,1000.::double as latest_ask,1000.::double as latest_gross,
            bedrooms,full_baths,half_baths,bathrooms,square_feet,listed_floor,building_floor_count,
            floor_status,elevator,laundry_type,doorman_type,hvac_type,pet_policy,page
        from new_export r anti join old_rows h using(listing_id)
        where price_at::date=?::date and split_part(regions[1],'-',1) in ('manhattan','brooklyn','queens')
    """,
        [day],
    )
    mapping = identities(db)
    if mapping.empty:
        raise ValueError("No newly observed three-borough ads for this day")
    mapping.to_parquet(tmp / "mapping.parquet", index=False)
    db.table("new_rows").write_parquet(str(tmp / "rows.parquet"))
    db.sql("""select listing_id,true as in_rows,price_at::date as first_day,NULL::date as off_day
              from new_rows""").write_parquet(str(tmp / "ads.parquet"))
    db.read_parquet(str(root / meta["records"]["path"])).create_view("fresh_records")
    db.read_parquet(paths).create_view("fresh_buildings")
    ids = ",".join(str(int(v)) for v in mapping.listing_id)
    db.sql(f"""select listing_id,listing_type,collected_at,response_id,raw_listing_json
                from fresh_records where listing_id in ({ids}) and listing_type='rental'""").write_parquet(
        str(tmp / "records.parquet")
    )
    db.sql("""select building_id,fetched,response_id,outcome,record from fresh_buildings b
               semi join new_rows r on b.building_id::bigint=r.building_id::bigint""").write_parquet(
        str(tmp / "buildings.parquet")
    )
    records = tmp / "records.parquet"
    attributes(db, records, tmp / "features.parquet")
    db.read_parquet(str(records)).create_view("r")
    interior.enrich(db, tmp / "interior.parquet")
    program.identify(db).to_parquet(tmp / "marked.parquet", index=False)
    db.sql("drop view r")
    sample = build(
        db,
        tmp / "rows.parquet",
        tmp / "ads.parquet",
        [tmp / "buildings.parquet"],
        tmp / "features.parquet",
        tmp / "panel.parquet",
    )
    after = db.sql(
        """select countif(captured<=day+1),count(captured),countif(lat is not null and lon is not null) from panel"""
    ).fetchone()
    return dict(
        n=len(mapping),
        previous_unit_key=int(mapping.prior_keys.sum()),
        captured_by_next_day=after[0],
        recorded=after[1],
        geocoded=after[2],
        source=sample["source"],
    )


def prepare(
    work: Path, root: Path, day: str, prev: dict, meta: dict, folder: Path, pluto: Path
) -> dict:
    paths = check_sources(root, prev, meta)
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as t:
        tmp = Path(t)
        with duckdb.connect(
            config={
                "TimeZone": "UTC",
                "memory_limit": "850MB",
                "threads": 2,
                "preserve_insertion_order": False,
                "temp_directory": str(tmp / "tmp"),
            }
        ) as db:
            audit = inputs(db, work, root, day, prev, meta, tmp, paths)
        parcel.build(tmp, root, pluto, None, tmp / "buildings.parquet")
        # Retain only the forecast contract. The temporary parser sentinels,
        # source descriptions, raw addresses, end dates and capture dates go away.
        x = pd.read_parquet(tmp / "panel.parquet", columns=INPUTS).drop(columns="uid")
        for name, key in (
            ("mapping", "listing_id"),
            ("interior", "listing_id"),
            ("parcel", "bid"),
        ):
            f = pd.read_parquet(tmp / (name + ".parquet")).drop(
                columns="prior_keys", errors="ignore"
            )
            x = x.merge(f, on=key, how="left", validate="m:1")
        x["program"] = x.listing_id.isin(
            pd.read_parquet(tmp / "marked.parquet").listing_id
        )
        x = x.sort_values("listing_id").reset_index(drop=True)
        if (
            x.uid.isna().any()
            or len(x) != audit["n"]
            or not pd.to_datetime(x.day).eq(day).all()
        ):
            raise ValueError("Batch assembly failed")
        if any(
            k not in INPUTS + ["program"] and not k.startswith(("lot_", "space_"))
            for k in x
        ):
            raise ValueError("Unapproved forecast field")
        x.to_parquet(folder / "incoming.parquet", index=False)
    audit.update(
        day=day,
        previous=prev["rows"],
        snapshot=meta["rows"],
        records=meta["records"],
        built=meta["built"],
        code=meta["code"],
        buildings=meta["buildings"]["version"],
        incoming_sha256=sha(folder / "incoming.parquet"),
        program=int(x.program.sum()),
        history_sha256={
            name: sha(work / name)
            for name in ("panel.parquet", "interior.parquet", "parcel.parquet")
        },
    )
    dump(folder / "batch.json", audit)
    return audit


def predict(work: Path, folder: Path, cloud: bool) -> dict:
    audit = load(folder / "batch.json")
    validate_plan(audit)
    out = folder / "forecasts.parquet"
    if (folder / "seal.json").exists() or out.exists():
        raise FileExistsError("Never overwrite a prospective forecast")
    for name, expected in audit["history_sha256"].items():
        verify(work / name, expected)
    verify(folder / "incoming.parquet", audit["incoming_sha256"])
    locked = load(HERE / "blend_fit.json")["hashes"]
    for key, spec in locked.items():
        if fingerprint(work / key) != spec:
            raise ValueError("Forecast weights changed")
    actual = run_batch(
        work / "panel.parquet",
        folder / "incoming.parquet",
        work / "blend",
        out,
        cloud,
        True,
    )
    if actual != audit["day"]:
        raise ValueError("Unexpected forecast date")
    seal = dict(
        day=actual,
        forecast_sha256=sha(out),
        batch_sha256=sha(folder / "batch.json"),
        timestamp=datetime.now(UTC).isoformat(),
        weights_sha256=sha(HERE / "blend_fit.json"),
        calibration_sha256=sha(HERE / "precision.json"),
    )
    dump(folder / "seal.json", seal)
    return seal


def score(root: Path, folder: Path) -> dict:
    """Only this step reads opening labels. It requires an existing prediction seal."""
    seal = load(folder / "seal.json")
    verify(folder / "forecasts.parquet", seal["forecast_sha256"])
    verify(folder / "batch.json", seal["batch_sha256"])
    verify(HERE / "blend_fit.json", seal["weights_sha256"])
    verify(HERE / "precision.json", seal["calibration_sha256"])
    audit = load(folder / "batch.json")
    validate_plan(audit)
    verify(folder / "incoming.parquet", audit["incoming_sha256"])
    if seal["day"] != audit["day"]:
        raise ValueError("Wrong prediction day")
    entry = audit["snapshot"]
    verify(root / entry["path"], entry["sha256"])
    p = pd.read_parquet(folder / "forecasts.parquet")
    ids = pd.read_parquet(folder / "incoming.parquet", columns=["listing_id"])
    if (
        len(p) != audit["n"]
        or not p.listing_id.is_unique
        or set(p.listing_id) != set(ids.listing_id)
        or not pd.to_datetime(p.day).eq(audit["day"]).all()
        or any(c in p for c in ("rent", "gross", "net"))
    ):
        raise ValueError("Invalid unlabelled predictions")
    with duckdb.connect(config={"threads": 1, "memory_limit": "512MB"}) as db:
        db.read_parquet(str(root / entry["path"])).create_view("exported")
        db.register("forecast_ids", p[["listing_id"]])
        labels = db.sql("""select listing_id::bigint as listing_id,asking_rent as rent
                from exported a semi join forecast_ids f on a.listing_id::bigint=f.listing_id""").df()
    d = p.merge(labels, on="listing_id", how="left", validate="1:1")
    if d.rent.isna().any() or not d.rent.gt(0).all():
        raise ValueError("Unmatched opening price")
    model = folder.parent / "blend"
    if fingerprint(model) != load(HERE / "blend_fit.json")["hashes"]["blend"]:
        raise ValueError("Forecast calibration changed")
    cal = load(model / "calibration.json")["rent"]
    a = apply(d, "rent", cal)
    b = apply(
        transform(d, "rent", cal, load(HERE / "precision.json")["rent"]["spec"]),
        "rent",
        cal,
    )
    for level in (10, 90):
        col = "lo80" if level == 10 else "hi80"
        np.testing.assert_allclose(a[col], p[f"rent_p{level}"])
        np.testing.assert_allclose(b[col], p[f"rent_adjusted_p{level}"])
    np.testing.assert_allclose(a.mid, p.rent_p50)
    ci = bootstrap(d, a, b)
    result = dict(
        sample=audit,
        seal=seal,
        buildings=int(d.bid.nunique()),
        opening=metrics(a),
        optional=metrics(b),
        primary_ci={k: ci[k] for k in ("mdape", "cover80")},
        by_borough={k: metrics(a.loc[g.index]) for k, g in d.groupby("boro")},
    )
    dump(folder.parent / "arrival.json", result)
    return result


def rehearse(work: Path, root: Path, pluto: Path) -> dict:
    """Check a previous batch's nonprice measurements against the archived panel."""
    day = "2026-12-11"
    prev = manifest(root, PREVIOUS)
    latest = next_export(root, day)
    if latest is None or not latest["rows"]["sha256"].startswith(SNAPSHOT):
        raise ValueError("Unexpected rehearsal export")
    with TemporaryDirectory(dir=work) as t:
        folder = Path(t)
        audit = prepare(work, root, day, prev, latest, folder, pluto)
        x = pd.read_parquet(folder / "incoming.parquet")
        cols = [k for k in INPUTS if k != "uid"]
        with duckdb.connect(config={"threads": 2, "memory_limit": "750MB"}) as db:
            db.read_parquet(str(folder / "incoming.parquet")).create_view("incoming")
            db.sql("create temp view batch as select listing_id from incoming")
            joined = []
            for name, prefix in (
                ("panel", ""),
                ("interior", "space_"),
                ("parcel", "lot_"),
            ):
                db.read_parquet(str(work / (name + ".parquet"))).create_view(name)
                extra = [k for k in x if k.startswith(prefix)] if prefix else cols
                joined.extend(extra if prefix else [])
            db.sql(f"""create temp view expected as select {",".join(cols + joined)},uid from batch join panel using(listing_id)
                join interior using(listing_id) join parcel using(bid)""")
            counts = ",".join(
                f"countif(i.{k} is distinct from e.{k})" for k in cols + joined
            )
            n, known_diff, *differences = db.sql(f"""
                select count(*),countif(i.uid<=(select max(uid) from panel) and i.uid<>e.uid),{counts}
                from incoming i full join expected e on i.listing_id=e.listing_id
            """).fetchone()
            if n != len(x) or known_diff or any(differences):
                fail = {
                    k: v for k, v in zip(cols + joined, differences, strict=True) if v
                }
                raise AssertionError(f"Batch mismatch {n=}, {known_diff=}, {fail=}")
        check = dict(
            n=len(x),
            matched_fields=len(cols + joined),
            previous_keys=audit["previous_unit_key"],
            prior_uid_mismatches=known_diff,
            excluded="Unseen units receive new IDs outside historical range",
        )
        dump(work / "arrival_rehearsal.json", check)
        return check


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["rehearse", "prepare", "predict", "score"])
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--pluto", type=Path, default=parcel.PLUTO)
    parser.add_argument("--modal", action="store_true")
    args = parser.parse_args()
    folder = args.work / "arrival"
    if args.stage == "rehearse":
        print(rehearse(args.work, args.root, args.pluto))
    elif args.stage == "prepare":
        if (folder / "batch.json").exists():
            raise FileExistsError("An arrival cohort is already recorded")
        meta = next_export(args.root, DAY)
        if meta is None:
            parser.error("Next-morning snapshot not available")
        print(
            prepare(
                args.work,
                args.root,
                DAY,
                manifest(args.root, SNAPSHOT),
                meta,
                folder,
                args.pluto,
            )
        )
    elif args.stage == "predict":
        print(predict(args.work, folder, args.modal))
    else:
        print(score(args.root, folder)["opening"])
