#!/usr/bin/env python3
"""Build ``public/data/buildings_detail.json`` for the NYC Causal Rent Atlas.

The 3D atlas draws one instanced box per building, so this extractor samples a
dramatic but honest set of ~4,500 buildings from the 143k-building panel and
gives each one its measured rent premium over its own neighbourhood.

Every number comes from two read-only parquet files:

* ``mbq_buildings_enriched.parquet`` -- one row per building (PLUTO attributes,
  amenity shares, subway/park distances, stabilization and landmark flags).
* ``mbq_scm_panel_v4.parquet`` -- 2.7M listing episodes (net asking rents).

Rent statistics use 2022-2026 observations where a building has them and fall
back to 2021-2026 otherwise, so medians stay comparable across buildings.

World coordinates follow the shared atlas projection (see
``src/types/atlas.ts``) so this layer lines up with every other layer:

    km_east  = (lon - ORIGIN_LON) * 111.32 * cos(radians(ORIGIN_LAT))
    km_north = (lat - ORIGIN_LAT) * 111.132
    wx =  km_east  * SCALE_PER_KM
    wz = -km_north * SCALE_PER_KM

Run with a Python that has duckdb and numpy, from anywhere:

    python web/causal-atlas/scripts/extract_buildings.py
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ORIGIN_LAT = 40.730
ORIGIN_LON = -73.960
SCALE_PER_KM = 2.4
KM_PER_DEG_LAT = 111.132
KM_PER_DEG_LON = 111.320 * math.cos(math.radians(ORIGIN_LAT))

DEFAULT_DATA_DIR = Path(
    "/home/ben/.t3/worktrees/apartments/t3-a539167e-0d360ad55845a810/"
    "scm_nyc/outputs/data"
)
BUILDINGS_PARQUET = "mbq_buildings_enriched.parquet"
PANEL_PARQUET = "mbq_scm_panel_v4.parquet"
DEFAULT_OUT = (
    Path(__file__).resolve().parents[1]
    / "public"
    / "data"
    / "buildings_detail.json"
)

# Plausible monthly net asks; the panel is already clean but guard anyway.
NET_MIN = 500.0
NET_MAX = 40_000.0
SQFT_MIN = 120.0
SQFT_MAX = 12_000.0

RESIDUAL_CLIP = (-65.0, 140.0)

SPOTLIGHT_SPOTLIGHT_QUOTA = 215
CITYWIDE_QUOTA = 1490
# How many of a spotlight's most extreme buildings get a paired mid-market
# neighbour, so zooming in shows a cheap building right beside an expensive one.
NEIGHBOUR_PAIRS = 12
NEIGHBOUR_RADIUS_KM = 0.20

# Tier mix inside each spotlight zone, summing to just under the zone quota.
SPOTLIGHT_TIER_QUOTAS: tuple[tuple[str, int], ...] = (
    ("expensive_outlier", 46),
    ("deep_value", 38),
    ("market", 56),
    ("above_market", 26),
    ("value", 28),
)

# Spotlight zones keyed by the neighbourhood names in the panel. A zone pools
# sub-neighbourhoods only where the headline name alone is too small to fill a
# quota (the Upper East Side is mostly Lenox Hill/Carnegie Hill in the panel).
SPOTLIGHT_ZONES: dict[str, list[str]] = {
    "West Village": ["West Village"],
    "Upper East Side": [
        "Upper East Side",
        "Lenox Hill",
        "Carnegie Hill",
        "Yorkville",
        "Upper Carnegie Hill",
    ],
    "Upper West Side": ["Upper West Side", "Lincoln Square", "Manhattan Valley"],
    "Chelsea": ["Chelsea", "West Chelsea", "Hudson Yards", "Hudson Square"],
    "Financial District": [
        "Financial District",
        "Battery Park City",
        "Fulton/Seaport",
        "Civic Center",
    ],
    "Lower East Side": ["Lower East Side", "Two Bridges"],
    "East Harlem": ["East Harlem"],
    "Williamsburg": ["Williamsburg", "East Williamsburg"],
    "Park Slope": ["Park Slope"],
    "Brooklyn Heights": ["Brooklyn Heights"],
    "Bushwick": ["Bushwick"],
    "Crown Heights": ["Crown Heights"],
    "Long Island City": ["Long Island City"],
    "Astoria": ["Astoria"],
}

BORO_SUFFIXES = ("new_york", "brooklyn", "queens", "bronx", "staten_island")


def slugify_hood(hood: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", hood.lower()).strip("_")


def clean_name(slug: str, hood_slugs: set[str]) -> str:
    """Turn ``61_15-229-street-oakland_gardens`` into ``61-15 229 Street``.

    Queens and some outer-Brooklyn slugs end with a neighbourhood name (which
    can differ from the row's own neighbourhood when the source geocoder used a
    neighbour label), and ``_`` marks the hyphen inside a hyphenated house
    number.
    """
    base = slug
    # Longest suffix first so ``east_williamsburg`` wins over ``williamsburg``.
    for hood_slug in sorted(hood_slugs, key=len, reverse=True):
        suffix = "-" + hood_slug
        if base.endswith(suffix) and len(base) > len(suffix):
            base = base[: -len(suffix)]
            break
    for boro in BORO_SUFFIXES:
        tail = "-" + boro
        if base.endswith(tail) and len(base) > len(tail):
            base = base[: -len(tail)]
            break
    # Only a house number like 61_15 keeps its hyphen.
    base = re.sub(r"(?<=\d)_(?=\d)", "\x00", base).replace("_", " ")
    words = [w for w in base.replace("-", " ").split() if w]
    out: list[str] = []
    for word in words:
        word = word.replace("\x00", "-")
        if word.isupper() and 2 <= len(word) <= 3:
            out.append(word)
        elif word.lower() in {"of", "the", "and", "by"} and out:
            out.append(word.lower())
        else:
            out.append(word.capitalize())
    return " ".join(out)


def q(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return con.execute(sql).fetch_df()


def build_stats(con: duckdb.DuckDBPyConnection, data_dir: Path) -> None:
    """Materialise the temp tables the extraction needs, one pass at a time."""
    buildings = (data_dir / BUILDINGS_PARQUET).as_posix()
    panel = (data_dir / PANEL_PARQUET).as_posix()

    con.execute("SET memory_limit='900MB'")
    con.execute("SET threads=2")
    con.execute("SET preserve_insertion_order=false")

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE bldg AS
        SELECT * FROM read_parquet('{buildings}')
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE episodes AS
        SELECT building,
               neighbourhood,
               boro_code,
               year,
               least(coalesce(bedrooms, 0), 3) AS bed_b,
               latest_net AS net
        FROM read_parquet('{panel}')
        WHERE latest_net IS NOT NULL
          AND latest_net BETWEEN {NET_MIN} AND {NET_MAX}
        """
    )

    # Per-building rent, unit rents, size and laundry share.
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE bldg_rent AS
        SELECT building,
               count(*) AS n_listings,
               median(net) FILTER (WHERE year >= 2022) AS med_22,
               median(net) FILTER (WHERE year >= 2021) AS med_21,
               median(net) FILTER (WHERE year >= 2022 AND bed_b = 0) AS u0_22,
               median(net) FILTER (WHERE year >= 2022 AND bed_b = 1) AS u1_22,
               median(net) FILTER (WHERE year >= 2022 AND bed_b = 2) AS u2_22,
               median(net) FILTER (WHERE year >= 2022 AND bed_b = 3) AS u3_22,
               median(net) FILTER (WHERE year >= 2021 AND bed_b = 0) AS u0_21,
               median(net) FILTER (WHERE year >= 2021 AND bed_b = 1) AS u1_21,
               median(net) FILTER (WHERE year >= 2021 AND bed_b = 2) AS u2_21,
               median(net) FILTER (WHERE year >= 2021 AND bed_b = 3) AS u3_21
        FROM episodes
        GROUP BY 1
        """
    )
    # Square footage and in-unit laundry are unit-level, so they come from the
    # raw panel rows rather than the rent-filtered episodes.
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE bldg_unit AS
        SELECT building,
               avg(square_feet) FILTER (
                   WHERE year >= 2022
                     AND square_feet BETWEEN {SQFT_MIN} AND {SQFT_MAX}
               ) AS sqft_22,
               avg(square_feet) FILTER (
                   WHERE year >= 2021
                     AND square_feet BETWEEN {SQFT_MIN} AND {SQFT_MAX}
               ) AS sqft_21,
               avg(in_unit_laundry) FILTER (WHERE year >= 2021) AS laundry_share
        FROM read_parquet('{panel}')
        GROUP BY 1
        """
    )

    # Dominant borough per neighbourhood, needed for the fallback chain below.
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE boro_map AS
        SELECT neighbourhood, arg_max(boro_code, n) AS boro_code
        FROM (
            SELECT neighbourhood, boro_code, count(*) AS n
            FROM bldg GROUP BY 1, 2
        )
        GROUP BY 1
        """
    )

    # Neighbourhood x bedroom medians: the neighbourhood expectation each
    # building is judged against, computed on both windows.
    for tag, floor_year in (("22", 2022), ("21", 2021)):
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE hb_{tag} AS
            SELECT neighbourhood, bed_b, median(net) AS med, count(*) AS n
            FROM episodes WHERE year >= {floor_year}
            GROUP BY 1, 2
            """
        )
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE hood_{tag} AS
            SELECT neighbourhood, median(net) AS med, count(*) AS n
            FROM episodes WHERE year >= {floor_year}
            GROUP BY 1
            """
        )
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE boro_bed_{tag} AS
            SELECT boro_code, bed_b, median(net) AS med, count(*) AS n
            FROM episodes WHERE year >= {floor_year}
            GROUP BY 1, 2
            """
        )
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE city_bed_{tag} AS
            SELECT bed_b, median(net) AS med, count(*) AS n
            FROM episodes WHERE year >= {floor_year}
            GROUP BY 1
            """
        )
        # Fallback chain: hood x bed -> hood -> boro x bed -> city x bed. This
        # keeps small neighbourhoods with no 3-bedroom listings from dropping
        # out of the residual instead of silently comparing against nothing.
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE grid_{tag} AS
            SELECT hoods.neighbourhood,
                   beds.bed_b,
                   coalesce(
                       hb.med, hood.med, boro.med, city.med
                   ) AS med
            FROM (SELECT DISTINCT neighbourhood FROM hood_{tag}) hoods
            CROSS JOIN (VALUES (0), (1), (2), (3)) beds(bed_b)
            LEFT JOIN hb_{tag} hb
                   ON hb.neighbourhood = hoods.neighbourhood
                  AND hb.bed_b = beds.bed_b
            LEFT JOIN hood_{tag} hood ON hood.neighbourhood = hoods.neighbourhood
            LEFT JOIN boro_map bm ON bm.neighbourhood = hoods.neighbourhood
            LEFT JOIN boro_bed_{tag} boro
                   ON boro.boro_code = bm.boro_code
                  AND boro.bed_b = beds.bed_b
            LEFT JOIN city_bed_{tag} city ON city.bed_b = beds.bed_b
            """
        )
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE bldg_res_{tag} AS
            SELECT e.building,
                   avg(e.net / g.med) AS ratio,
                   count(*) AS n
            FROM episodes e
            JOIN grid_{tag} g
              ON g.neighbourhood = e.neighbourhood
             AND g.bed_b = e.bed_b
            WHERE e.year >= {floor_year}
              AND g.med IS NOT NULL
              AND g.med > 0
            GROUP BY 1
            """
        )


def build_frame(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    df = q(
        con,
        """
        SELECT b.building,
               b.neighbourhood,
               b.boro_code,
               b.latitude,
               b.longitude,
               b.x_km,
               b.y_km,
               b.pluto_floors,
               b.pluto_floors_clean,
               b.height_roof_ft,
               b.year_built,
               b.pluto_year_built,
               b.bldg_elevator,
               b.bldg_doorman_full,
               b.bldg_concierge,
               b.statutory_rs_eligible,
               b.rs_share_2024_mn,
               b.bldg_rs_text_share,
               b.in_historic_district,
               b.is_individual_landmark,
               b.dist_subway_km,
               b.dist_any_park_km,
               coalesce(r.med_22, r.med_21) AS median_rent,
               r.n_listings,
               coalesce(r.u0_22, r.u0_21) AS unit_studio,
               coalesce(r.u1_22, r.u1_21) AS unit_br1,
               coalesce(r.u2_22, r.u2_21) AS unit_br2,
               coalesce(r.u3_22, r.u3_21) AS unit_br3,
               coalesce(u.sqft_22, u.sqft_21) AS avg_sqft,
               u.laundry_share,
               coalesce(res22.ratio, res21.ratio) AS resid_ratio,
               h22.med AS hood_med_22,
               h21.med AS hood_med_21
        FROM bldg b
        JOIN bldg_rent r ON r.building = b.building
        LEFT JOIN bldg_unit u ON u.building = b.building
        LEFT JOIN bldg_res_22 res22 ON res22.building = b.building
        LEFT JOIN bldg_res_21 res21 ON res21.building = b.building
        LEFT JOIN hood_22 h22 ON h22.neighbourhood = b.neighbourhood
        LEFT JOIN hood_21 h21 ON h21.neighbourhood = b.neighbourhood
        WHERE b.latitude IS NOT NULL
          AND b.longitude IS NOT NULL
          AND b.latitude BETWEEN 40.4 AND 41.0
          AND b.longitude BETWEEN -74.3 AND -73.6
        """
    )
    return df


def tier_of(residual: float) -> str:
    if residual >= 22:
        return "expensive_outlier"
    if residual >= 8:
        return "above_market"
    if residual > -8:
        return "market"
    if residual > -22:
        return "value"
    return "deep_value"


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Derive world coordinates, tiers, flags and the rounded display fields."""
    df = df.copy()
    # DuckDB hands nullable join columns back as objects; make them numeric.
    for col in (
        "median_rent",
        "hood_med_22",
        "hood_med_21",
        "resid_ratio",
        "avg_sqft",
        "laundry_share",
        "dist_subway_km",
        "dist_any_park_km",
        "height_roof_ft",
        "pluto_floors",
        "pluto_floors_clean",
        "year_built",
        "pluto_year_built",
        "bldg_elevator",
        "bldg_doorman_full",
        "bldg_concierge",
        "statutory_rs_eligible",
        "rs_share_2024_mn",
        "bldg_rs_text_share",
        "in_historic_district",
        "is_individual_landmark",
        "unit_studio",
        "unit_br1",
        "unit_br2",
        "unit_br3",
    ):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["lat"] = df["latitude"].round(4)
    df["lon"] = df["longitude"].round(4)
    df["wx"] = (
        (df["lon"] - ORIGIN_LON) * KM_PER_DEG_LON * SCALE_PER_KM
    ).round(2)
    df["wz"] = (
        -(df["lat"] - ORIGIN_LAT) * KM_PER_DEG_LAT * SCALE_PER_KM
    ).round(2)

    df["floors"] = (
        df["pluto_floors_clean"]
        .where(df["pluto_floors_clean"] > 0, df["pluto_floors"])
        .clip(1, 95)
        .fillna(5)
        .round()
        .astype(int)
    )
    height = df["height_roof_ft"].where(df["height_roof_ft"] > 0)
    df["heightFt"] = (
        height.fillna(df["floors"] * 11.5).clip(12, 1400).round().astype(int)
    )
    df["yearBuilt"] = (
        df["year_built"]
        .where(df["year_built"] > 0, df["pluto_year_built"])
        .clip(1800, 2027)
        .fillna(1930)
        .round()
        .astype(int)
    )

    df["elevator"] = df["bldg_elevator"].fillna(0) > 0.5
    df["doorman"] = (df["bldg_doorman_full"].fillna(0) > 0.5) | (
        df["bldg_concierge"].fillna(0) > 0.5
    )
    df["stabilized"] = (
        (df["statutory_rs_eligible"].fillna(0) > 0.5)
        | (df["rs_share_2024_mn"].fillna(0) > 0.2)
        | (df["bldg_rs_text_share"].fillna(0) > 0.2)
    )
    df["landmark"] = (df["in_historic_district"].fillna(0) > 0.5) | (
        df["is_individual_landmark"].fillna(0) > 0.5
    )

    resid = ((df["resid_ratio"] - 1.0) * 100.0).clip(*RESIDUAL_CLIP)
    df["residualPct"] = resid.fillna(0.0).round(2)
    df["tier"] = df["residualPct"].map(tier_of)

    df["medianRent"] = df["median_rent"].fillna(0).round().astype(int)
    df["hoodMedianRent"] = (
        df["hood_med_22"].fillna(df["hood_med_21"]).fillna(df["median_rent"]).round()
    ).astype("Int64")
    df["nListings"] = df["n_listings"].fillna(0).astype(int)
    df["avgSqft"] = df["avg_sqft"].round().astype("Int64")
    df["inUnitLaundryShare"] = df["laundry_share"].fillna(0.0).clip(0, 1).round(2)
    # 80 m/min walking pace to the nearest subway entrance, and straight-line
    # park distance; both are building properties rather than neighbourhood ones.
    df["subwayMin"] = (df["dist_subway_km"] * 12.5).round(1)
    df["parkKm"] = df["dist_any_park_km"].round(2)
    for src in ("unit_studio", "unit_br1", "unit_br2", "unit_br3"):
        df[src] = df[src].round().astype("Int64")

    hood_slugs = {slugify_hood(h) for h in df["neighbourhood"].dropna().unique()}

    df["name"] = [clean_name(slug, hood_slugs) for slug in df["building"]]
    return df


def pick_neighbours(
    pool: pd.DataFrame, anchors: pd.DataFrame, taken: set[str], limit: int
) -> list[str]:
    """Mid-market buildings within a couple of blocks of a dramatic anchor."""
    if pool.empty or anchors.empty:
        return []
    market = pool[pool["tier"] == "market"]
    if market.empty:
        return []
    mx = market["x_km"].to_numpy()
    my = market["y_km"].to_numpy()
    names = market["building"].to_numpy()
    picked: list[str] = []
    for _, anchor in anchors.iterrows():
        dist = np.hypot(mx - anchor["x_km"], my - anchor["y_km"])
        dist[~np.isfinite(dist)] = np.inf
        for idx in np.argsort(dist)[:4]:
            if dist[idx] > NEIGHBOUR_RADIUS_KM:
                break
            name = names[idx]
            if name in taken or name in picked:
                continue
            picked.append(str(name))
            if len(picked) >= limit:
                return picked
    return picked


def sample(df: pd.DataFrame) -> pd.DataFrame:
    chosen: list[str] = []
    seen: set[str] = set()
    zone_start = 0
    zone_cap: int | None = None

    def add(frame: pd.DataFrame, limit: int) -> None:
        """Append up to ``limit`` unseen buildings, preserving frame order."""
        if zone_cap is not None:
            limit = min(limit, zone_cap - (len(chosen) - zone_start))
        if limit <= 0:
            return
        added = 0
        for name in frame["building"].to_numpy():
            name = str(name)
            if name in seen:
                continue
            seen.add(name)
            chosen.append(name)
            added += 1
            if added >= limit:
                return

    df = df[df["medianRent"] > 0].copy()
    spotlight_member = np.zeros(len(df), dtype=bool)

    for zone, hoods in SPOTLIGHT_ZONES.items():
        mask = df["neighbourhood"].isin(hoods).to_numpy()
        spotlight_member |= mask
        pool = df[mask]
        pool = pool[pool["nListings"] >= 2]
        if pool.empty:
            continue
        zone_start = len(chosen)
        zone_cap = SPOTLIGHT_SPOTLIGHT_QUOTA

        extremes = pool[pool["nListings"] >= 3]
        if len(extremes) < 90:
            extremes = pool
        expensive = extremes.sort_values("residualPct", ascending=False)
        cheap = extremes.sort_values("residualPct")

        # Mid-market buildings physically next to the extremes: the pairs that
        # show how much rent can differ between neighbours.
        anchors = pd.concat(
            [expensive.head(NEIGHBOUR_PAIRS), cheap.head(NEIGHBOUR_PAIRS)]
        )
        neighbour_names = pick_neighbours(pool, anchors, seen, 55)
        neighbours = pool[pool["building"].isin(neighbour_names)]

        # A fixed tier mix per neighbourhood keeps the 3D shot readable: the
        # outliers that make the market legible, plus the ordinary buildings
        # that surround them.
        for tier, quota in SPOTLIGHT_TIER_QUOTAS:
            sub = pool[pool["tier"] == tier]
            if sub.empty:
                continue
            by_obs = sub.sort_values("nListings", ascending=False)
            tier_start = len(chosen)
            if tier == "market" and not neighbours.empty:
                add(neighbours, quota)
            if tier in {"expensive_outlier", "deep_value"}:
                ranked = sub[sub["nListings"] >= 3]
                if len(ranked) < quota:
                    ranked = sub
                ordered = pd.concat(
                    [
                        ranked.sort_values(
                            "residualPct", ascending=tier == "deep_value"
                        ),
                        by_obs,
                    ]
                )
            else:
                ordered = by_obs
            add(ordered, quota - (len(chosen) - tier_start))

        add(pool.sort_values("heightFt", ascending=False), 10)
        add(pool.sort_values("nListings", ascending=False), SPOTLIGHT_SPOTLIGHT_QUOTA)

    zone_cap = None

    # Citywide fill: every remaining neighbourhood contributes its most
    # observed buildings, plus the tallest towers and the strongest residuals.
    spotlight_total = len(chosen)
    zone_start = spotlight_total
    zone_cap = CITYWIDE_QUOTA
    rest = df[~spotlight_member]
    rest_pool = rest[rest["nListings"] >= 2]
    if rest_pool.empty:
        rest_pool = rest
    rest_pool = rest_pool.sort_values("nListings", ascending=False)
    rest_extremes = rest_pool[rest_pool["nListings"] >= 3]
    if rest_extremes.empty:
        rest_extremes = rest_pool

    per_hood = rest_pool.groupby("neighbourhood", sort=False).head(3)
    add(per_hood, 640)
    add(rest_pool.sort_values("heightFt", ascending=False), 200)
    add(rest_extremes.sort_values("residualPct", ascending=False), 230)
    add(rest_extremes.sort_values("residualPct"), 230)
    add(rest_pool[rest_pool["tier"] == "above_market"], 60)
    add(rest_pool[rest_pool["tier"] == "value"], 60)
    add(rest_pool, CITYWIDE_QUOTA)

    out = df[df["building"].isin(seen)].copy()
    order = {name: i for i, name in enumerate(chosen)}
    out["_order"] = out["building"].map(order)
    return out.sort_values("_order").drop(columns=["_order"])


def to_json_rows(df: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []
    for rec in df.itertuples(index=False):
        unit = {
            "studio": none_or_int(rec.unit_studio),
            "br1": none_or_int(rec.unit_br1),
            "br2": none_or_int(rec.unit_br2),
            "br3": none_or_int(rec.unit_br3),
        }
        rows.append(
            {
                "id": rec.building,
                "name": rec.name,
                "hood": rec.neighbourhood,
                "boro": {"1": "MN", "3": "BK", "4": "QN"}[str(rec.boro_code)],
                "lat": round(float(rec.lat), 4),
                "lon": round(float(rec.lon), 4),
                "wx": round(float(rec.wx), 2),
                "wz": round(float(rec.wz), 2),
                "floors": int(rec.floors),
                "heightFt": int(rec.heightFt),
                "yearBuilt": int(rec.yearBuilt),
                "medianRent": int(rec.medianRent),
                "hoodMedianRent": int(rec.hoodMedianRent),
                "residualPct": round(float(rec.residualPct), 2),
                "tier": rec.tier,
                "elevator": bool(rec.elevator),
                "doorman": bool(rec.doorman),
                "stabilized": bool(rec.stabilized),
                "landmark": bool(rec.landmark),
                "inUnitLaundryShare": round(float(rec.inUnitLaundryShare), 2),
                "nListings": int(rec.nListings),
                "avgSqft": none_or_int(rec.avgSqft),
                "subwayMin": none_or_float(rec.subwayMin, 1),
                "parkKm": none_or_float(rec.parkKm, 2),
                "unitRents": unit,
            }
        )
    return rows


def none_or_int(value) -> int | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    return int(round(float(value)))


def none_or_float(value, digits: int) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
        out = round(float(value), digits)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    con = duckdb.connect()
    build_stats(con, args.data_dir)
    frame = build_frame(con)
    total_in_panel = int(q(con, "SELECT count(*) AS n FROM bldg")["n"].iloc[0])

    df = prepare(frame)
    sampled = sample(df)
    rows = to_json_rows(sampled)
    rows.sort(key=lambda r: (r["boro"], r["hood"], r["id"]))

    payload = {
        "totalBuildingsInPanel": total_in_panel,
        "sampledCount": len(rows),
        "buildings": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if "NaN" in text or "Infinity" in text:
        raise SystemExit("refusing to write NaN/Infinity into the atlas data")
    args.out.write_text(text, encoding="utf-8")

    tiers = pd.Series([r["tier"] for r in rows]).value_counts()
    print(f"total buildings in panel: {total_in_panel}")
    print(f"sampled: {len(rows)}  ({args.out.stat().st_size / 1e6:.2f} MB)")
    print("tiers: " + ", ".join(f"{k}={v}" for k, v in tiers.items()))
    print(
        "spotlight coverage: "
        + ", ".join(
            f"{zone}={int(sampled['neighbourhood'].isin(hoods).sum())}"
            for zone, hoods in SPOTLIGHT_ZONES.items()
        )
    )
    top = sorted(rows, key=lambda r: -r["residualPct"])[:5]
    cheap = sorted(rows, key=lambda r: r["residualPct"])[:5]
    print("top expensive:")
    for r in top:
        print(
            f"  {r['residualPct']:7.1f}%  ${r['medianRent']:5d}  "
            f"{r['name']} ({r['hood']})  {r['floors']}f {r['yearBuilt']}"
        )
    print("deep value:")
    for r in cheap:
        print(
            f"  {r['residualPct']:7.1f}%  ${r['medianRent']:5d}  "
            f"{r['name']} ({r['hood']})  {r['floors']}f {r['yearBuilt']}"
        )


if __name__ == "__main__":
    main()
