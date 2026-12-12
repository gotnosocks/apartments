"""Link to pre-2026 physical lot characteristics, without sales or assessment values."""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .prepare import ROOT, SNAPSHOT, WORK, manifest, verify

PLUTO = Path(
    "/data1/apartments/pipeline/city/ccb72ad2839debbe/ef88d1ce03700afe/pluto-0.parquet"
)
DIGEST = "0720baa74002a5c43b76b09938177b98475ba0420f740646a7423a2befa44faa"
FIELDS = "numfloors unitsres numbldgs bldgfront bldgdepth lotfront lotdepth lotarea resarea bldgarea comarea retailarea yearbuilt yearalter1 yearalter2 builtfar".split()


def address(series: pd.Series) -> pd.Series:
    """Remove numeric ordinals, preserving Queens address hyphens."""
    return (
        series.str.upper()
        .str.replace(r"(\d)(ST|ND|RD|TH)\b", r"\1", regex=True)
        .str.replace(r"[^A-Z\d-]", "", regex=True)
        .fillna("")
    )


def coordinates(df: pd.DataFrame) -> np.ndarray:
    return np.stack([(df.lon + 74) * 84400, (df.lat - 40.75) * 111100], axis=1).astype(
        float
    )


def link(source: pd.DataFrame, lots: pd.DataFrame) -> pd.DataFrame:
    """Match within borough only. The nearest point alone never assigns a lot."""
    counts = len(source)
    if not counts or len(lots) < 64:
        raise ValueError("Insufficient buildings")
    dist, index = cKDTree(coordinates(lots)).query(coordinates(source), k=64, workers=2)
    lot_code = pd.factorize(pd.concat([address(source.street), address(lots.street)]))[
        0
    ]
    exact = lot_code[:counts, None] == lot_code[counts:][index[:, :16]]
    exact &= address(source.street).ne("").to_numpy()[:, None]
    accept = exact & (dist[:, :16] <= 110)
    best = accept.argmax(1)
    position = np.arange(counts)
    found = accept.any(1)
    matched = lots.iloc[index[position, best]].reset_index(drop=True)
    matched.loc[~found, :] = np.nan
    out = pd.DataFrame({"bid": source.bid.to_numpy()})
    out["lot_match"] = found
    out["lot_distance"] = np.where(found, dist[position, best], np.nan)
    for col in FIELDS:
        v = matched[col]
        if col in ("yearbuilt", "yearalter1", "yearalter2"):
            v = v.where(v.between(1700, 2025))
        out["lot_" + col] = v
    out["lot_historic"] = matched.historic
    out["lot_unit_area"] = (matched.resarea / matched.unitsres).where(
        matched.resarea > 0
    )
    out["lot_front_area"] = matched.bldgfront * matched.bldgdepth / matched.unitsres
    out["lot_per_floor"] = matched.unitsres / matched.numfloors.replace(0, np.nan)
    out["lot_res_share"] = matched.resarea / matched.bldgarea.replace(0, np.nan)
    out["lot_area_floor"] = matched.resarea / matched.numfloors.replace(0, np.nan)
    out["lot_units_per_structure"] = matched.unitsres / matched.numbldgs.replace(
        0, np.nan
    )
    # Context summaries exclude any candidate match and use no advertised prices.
    for k in (12, 64):
        ix = index[:, 1:k]
        keep = (ix != index[position, best, None]) | ~found[:, None]
        out[f"lot_distance{k}"] = dist[:, k - 1]
        for key, values in {
            "small": (lots.unitsres <= 3),
            "units": np.log(lots.unitsres),
            "recent": lots.yearbuilt >= 2000,
            "retail": lots.retailarea > 0,
            "area": (lots.resarea / lots.unitsres)
            .clip(250, 4000)
            .where(lots.resarea > 0),
            "historic": lots.historic,
        }.items():
            x = values.to_numpy(dtype=float)[ix]
            sel = np.isfinite(x) & keep
            n = sel.sum(axis=1)
            out[f"lot_{key}_near{k}"] = np.where(
                n, np.where(sel, x, 0).sum(axis=1) / np.maximum(n, 1), np.nan
            )
    for key in out.columns[1:]:
        out[key] = out[key].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    return out


def build(
    work: Path,
    root: Path,
    pluto: Path,
    export: Path | None,
    vintage: Path | None = None,
) -> None:
    meta = manifest(root, SNAPSHOT)
    paths = [(export or Path(meta["export"])) / p for p in meta["buildings"]["files"]]
    for p, h in zip(paths, meta["buildings"]["files"].values(), strict=True):
        verify(p, h)
    verify(pluto, DIGEST)
    db = duckdb.connect(
        config={
            "memory_limit": "950MB",
            "threads": 2,
            "temp_directory": str(work / "tmp"),
        }
    )
    db.read_parquet(
        [str(p) for p in paths] if vintage is None else str(vintage)
    ).create_view("buildings")
    db.read_parquet(str(work / "panel.parquet")).create_view("p")
    db.read_parquet(str(pluto)).create_view("pluto")
    # Strip all addresses locally. Retain no identifiers from the land-use source.
    db.sql("""
        create temp table base as
        with a as (
           select building_id::bigint as bid, arg_max(record->>'$.address.street',(fetched,response_id)) as street
           from buildings where outcome='record' group by 1
        ), loc as (
           select bid,arg_min(boro,(day,listing_id)) as boro,min(lat)::double as lat,
                  min(lon)::double as lon, count(*) as n
           from p group by bid
        )
        select * from loc left join a using(bid)
    """)
    info = {"source": "NYC PLUTO 25v3", "sha256": DIGEST, "groups": {}}
    blocks = []
    for name, code in [("manhattan", "MN"), ("brooklyn", "BK"), ("queens", "QN")]:
        group = db.sql(f"select * from base where boro='{name}' order by bid").df()
        group["street"] = group.street.astype("string[python]")
        cols = ",".join(f"try_cast({col} as double) as {col}" for col in FIELDS)
        lots = db.sql(f"""
            select * from (
            select address as street,try_cast(longitude as double) as lon,
             try_cast(latitude as double) as lat, (nullif(histdist,'') is not null)::double as historic,
             bbl,{cols}
             from pluto where borough='{code}'
            ) where unitsres>0 and lat between 40.4 and 41 and lon between -74.3 and -73.6
            order by bbl
        """).df()
        lots["street"] = lots.street.astype("string[python]")
        geocoded = group.lat.notna() & group.lon.notna()
        out = link(group[geocoded].reset_index(drop=True), lots)
        if not geocoded.all():
            out = group[["bid"]].merge(out, how="left", on="bid", validate="1:1")
            out["lot_match"] = out.lot_match.fillna(0)
        info["groups"][name] = {
            "buildings": len(group),
            "linked": int(out.lot_match.sum()),
            "rows": int(group.n.sum()),
            "linked_rows": int(group.n[out.lot_match == 1].sum()),
            "distance_median": float(out.lot_distance.median()),
            "distance_p95": float(out.lot_distance.quantile(0.95)),
            "observed_mean_area": int(out.lot_unit_area.notna().sum()),
        }
        blocks.append(out)
    result = pd.concat(blocks, ignore_index=True)
    if (
        result.bid.duplicated().any()
        or len(result) != db.sql("select count(distinct bid) from p").fetchone()[0]
    ):
        raise ValueError("Duplicate or missing parcel row")
    result.to_parquet(work / "parcel.parquet", index=False, compression="zstd")
    (work / "parcel.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--pluto", type=Path, default=PLUTO)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    build(args.work, args.root, args.pluto, args.export)
