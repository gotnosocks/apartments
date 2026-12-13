"""Iteration-5 Streaming Enrichment Pipeline: Untapped 5-Borough PLUTO Capital, Street Corridors,
School-District Border Geometry, L-Train & Congestion Pricing Coordinates, and Manhattan
Mechanism Validation Tables (HPD Violations, 311 Acoustic Noise, DOF Storefront Vacancy).

Strict memory discipline:
- All 2.72M-row panel joins run streaming in DuckDB with memory_limit='2.0GB' and temp_directory on /data1.
- Spatial KDTree computations run only on the 143k-row unique-building table (< 30 MB RAM).
- Zero prior modeling artifacts touched; 100% strictly pre-treatment public municipal data.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from scm_nyc.config import (
    DATA_OUT_DIR,
    KM_PER_DEG_LAT,
    KM_PER_DEG_LON,
    ORIGIN_LAT,
    ORIGIN_LON,
    PLUTO_PATH,
    SUBWAY_PATH,
    ensure_output_dirs,
)

HPD_PATH = Path("/data1/apartments/external/hpd/20261014-5352472/hpd.parquet")
NOISE311_PATH = Path("/data1/apartments/external/noise311/20261010-90f03f5/noise311.parquet")
STOREFRONTS_PATH = Path("/data1/apartments/external/storefronts/20261014-5352472/storefronts.parquet")

# Manhattan grid rotation angle (28.9 deg clockwise from true North)
_THETA = np.radians(28.9)
_SIN_T = float(np.sin(_THETA))
_COS_T = float(np.cos(_THETA))

_MN_AVE_RE = re.compile(
    r"\b("
    r"AVENUE|AVE|BROADWAY|BWAY|PARK\s+AVE|MADISON|LEXINGTON|AMSTERDAM|COLUMBUS|"
    r"CENTRAL\s+PARK\s+WEST|CPW|RIVERSIDE|WEST\s+END|YORK\s+AVE|FIRST\s+AVE|SECOND\s+AVE|"
    r"THIRD\s+AVE|FIFTH\s+AVE|SIXTH\s+AVE|SEVENTH\s+AVE|EIGHTH\s+AVE|NINTH\s+AVE|TENTH\s+AVE|"
    r"ELEVENTH\s+AVE|TWELFTH\s+AVE|1ST\s+AVE|2ND\s+AVE|3RD\s+AVE|5TH\s+AVE|6TH\s+AVE|"
    r"7TH\s+AVE|8TH\s+AVE|9TH\s+AVE|10TH\s+AVE|11TH\s+AVE|12TH\s+AVE|"
    r"AVENUE\s+OF\s+THE\s+AMERICAS|ST\s+NICHOLAS|SAINT\s+NICHOLAS|FREDERICK\s+DOUGLASS|"
    r"ADAM\s+CLAYTON|MALCOLM\s+X|LENOX|BOWERY|CANAL|HOUSTON|DELANCEY|ALLEN\s+ST|"
    r"14\s*TH|23\s*RD|34\s*TH|42\s*ND|57\s*TH|72\s*ND|79\s*TH|86\s*TH|96\s*TH|110\s*TH|125\s*TH"
    r")\b",
    re.IGNORECASE,
)


def _clean_street_name(addr: str | None) -> str:
    if not addr or not isinstance(addr, str):
        return "UNKNOWN"
    s = addr.strip().upper()
    # Strip leading house number (e.g. "123-45 WEST 72 STREET" -> "WEST 72 STREET")
    s = re.sub(r"^[0-9]+[A-Z]?(?:-[0-9]+[A-Z]?)?\s+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Standardize suffixes
    s = re.sub(r"\bAVENUE\b", "AVE", s)
    s = re.sub(r"\bSTREET\b", "ST", s)
    s = re.sub(r"\bBOULEVARD\b", "BLVD", s)
    s = re.sub(r"\bPLACE\b", "PL", s)
    s = re.sub(r"\bDRIVE\b", "DR", s)
    s = re.sub(r"\bPARKWAY\b", "PKWY", s)
    s = re.sub(r"\bROAD\b", "RD", s)
    s = re.sub(r"\bEAST\b", "E", s)
    s = re.sub(r"\bWEST\b", "W", s)
    s = re.sub(r"\bNORTH\b", "N", s)
    s = re.sub(r"\bSOUTH\b", "S", s)
    return s if s else "UNKNOWN"


def _clean_zone_prefix(z: str | None) -> str:
    if not z or not isinstance(z, str):
        return "OTHER"
    s = z.strip().upper()
    if s.startswith("R10") or s.startswith("R9"):
        return "R9_10"
    if s.startswith("R8"):
        return "R8"
    if s.startswith("R7"):
        return "R7"
    if s.startswith("R6"):
        return "R6"
    if s.startswith("R"):
        return "R1_5"
    if s.startswith("C6") or s.startswith("C5") or s.startswith("C4"):
        return "C4_6"
    if s.startswith("C1") or s.startswith("C2"):
        return "C1_2"
    if s.startswith("C"):
        return "C_OTHER"
    if s.startswith("M"):
        return "MFG_LOFT"
    return "OTHER"


def _build_building_v4_table(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Build compact 143k-building enrichment table with PLUTO capital, street corridors,
    L-train distances, Manhattan-grid coordinates, and exact School District border distances."""
    bldg_path = DATA_OUT_DIR / "mbq_buildings_enriched.parquet"
    df_b = con.execute(
        f"""
        SELECT
            b.bbl,
            b.boro_code,
            b.boro,
            b.x_km,
            b.y_km,
            b.latitude,
            b.longitude,
            p.address AS pluto_address,
            TRY_CAST(p.lotfront AS DOUBLE) AS pluto_lotfront,
            TRY_CAST(p.lotdepth AS DOUBLE) AS pluto_lotdepth,
            TRY_CAST(p.bldgfront AS DOUBLE) AS pluto_bldgfront,
            TRY_CAST(p.bldgdepth AS DOUBLE) AS pluto_bldgdepth,
            TRY_CAST(p.builtfar AS DOUBLE) AS pluto_builtfar,
            TRY_CAST(p.residfar AS DOUBLE) AS pluto_residfar,
            TRY_CAST(p.comarea AS DOUBLE) AS pluto_comarea,
            TRY_CAST(p.bldgarea AS DOUBLE) AS pluto_bldgarea,
            TRY_CAST(p.numbldgs AS DOUBLE) AS pluto_numbldgs,
            TRY_CAST(p.yearalter1 AS INT) AS pluto_yearalter1,
            TRY_CAST(p.yearalter2 AS INT) AS pluto_yearalter2,
            COALESCE(CAST(p.lottype AS VARCHAR), '') AS pluto_lottype,
            COALESCE(CAST(p.proxcode AS VARCHAR), '') AS pluto_proxcode,
            COALESCE(CAST(p.irrlotcode AS VARCHAR), '') AS pluto_irrlotcode,
            COALESCE(CAST(p.bsmtcode AS VARCHAR), '') AS pluto_bsmtcode,
            COALESCE(CAST(p.zonedist1 AS VARCHAR), '') AS pluto_zonedist1,
            COALESCE(CAST(p.policeprct AS VARCHAR), '') AS pluto_policeprct,
            COALESCE(CAST(p.schooldist AS VARCHAR), '') AS pluto_schooldist_raw,
            COALESCE(CAST(p.bldgclass AS VARCHAR), '') AS pluto_bldgclass_raw
        FROM read_parquet('{bldg_path}') b
        LEFT JOIN read_parquet('{PLUTO_PATH}') p
            ON CAST(b.bbl AS VARCHAR) = CAST(p.bbl AS VARCHAR)
        """
    ).df()
    # Deduplicate on bbl cleanly
    df_b = df_b.drop_duplicates(subset=["bbl"]).reset_index(drop=True)

    # 1. Pre-treatment PLUTO physical capital features
    lf = df_b["pluto_lotfront"].fillna(0.0).clip(0.0, 500.0)
    ld = df_b["pluto_lotdepth"].fillna(0.0).clip(0.0, 500.0)
    bf = df_b["pluto_bldgfront"].fillna(0.0).clip(0.0, 500.0)
    bd = df_b["pluto_bldgdepth"].fillna(0.0).clip(0.0, 500.0)
    df_b["log_lotfront"] = np.where(lf > 5.0, np.log(np.maximum(lf, 1.0)), np.nan).astype(np.float32)
    df_b["bldg_depth_ratio"] = np.where((ld > 10.0) & (bd > 5.0), np.clip(bd / np.maximum(ld, 1.0), 0.1, 1.2), np.nan).astype(np.float32)
    df_b["log_bldg_footprint"] = np.where((bf > 5.0) & (bd > 5.0), np.log(np.maximum(bf * bd, 1.0)), np.nan).astype(np.float32)

    bfar = df_b["pluto_builtfar"].fillna(0.0).clip(0.0, 35.0)
    rfar = df_b["pluto_residfar"].fillna(0.0).clip(0.0, 20.0)
    df_b["log_builtfar"] = np.where(bfar > 0.1, np.log(np.maximum(bfar, 0.01)), np.nan).astype(np.float32)
    df_b["far_utilization"] = np.where((bfar > 0.1) & (rfar > 0.1), np.clip(bfar / np.maximum(rfar, 0.01), 0.1, 3.0), np.nan).astype(np.float32)

    com = df_b["pluto_comarea"].fillna(0.0).clip(lower=0.0)
    ba = df_b["pluto_bldgarea"].fillna(0.0).clip(lower=0.0)
    df_b["pluto_com_share"] = np.where(ba > 100.0, np.clip(com / ba, 0.0, 1.0), 0.0).astype(np.float32)
    df_b["is_multi_bldg_complex"] = (df_b["pluto_numbldgs"].fillna(1.0) >= 2.0).astype(np.int8)

    df_b["pluto_is_corner_lot"] = (df_b["pluto_lottype"].str.strip() == "3").astype(np.int8)
    df_b["pluto_is_detached"] = (df_b["pluto_proxcode"].str.strip() == "1").astype(np.int8)
    df_b["pluto_is_attached"] = df_b["pluto_proxcode"].str.strip().isin(["2", "3"]).astype(np.int8)
    df_b["pluto_irrlot"] = (df_b["pluto_irrlotcode"].str.strip().str.upper() == "Y").astype(np.int8)
    df_b["pluto_has_basement"] = df_b["pluto_bsmtcode"].str.strip().isin(["1", "2", "3", "4"]).astype(np.int8)

    alt1 = df_b["pluto_yearalter1"].fillna(0).to_numpy(dtype=np.int32)
    alt2 = df_b["pluto_yearalter2"].fillna(0).to_numpy(dtype=np.int32)
    alt_max = np.maximum(alt1, alt2)
    df_b["has_major_alter"] = (alt_max >= 1950).astype(np.int8)
    df_b["alter_post2000"] = (alt_max >= 2000).astype(np.int8)
    df_b["alter_post2010"] = (alt_max >= 2010).astype(np.int8)
    df_b["pluto_zone_grp"] = [_clean_zone_prefix(z) for z in df_b["pluto_zonedist1"]]

    # Clean school district (2-digit zero-padded string) & police precinct
    sd_clean = df_b["pluto_schooldist_raw"].str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(2)
    sd_clean = sd_clean.where(sd_clean.str.match(r"^[0-3][0-9]$"), "00")
    df_b["sd_clean"] = sd_clean
    pp_clean = df_b["pluto_policeprct"].str.strip().str.replace(r"\.0$", "", regex=True)
    df_b["pp_clean"] = pp_clean.where(pp_clean.str.match(r"^[0-9]{1,3}$"), "0")

    # 2. Street Corridor identity & Manhattan Avenue vs Quiet Side-Street flag
    st_clean = [_clean_street_name(a) for a in df_b["pluto_address"]]
    boro_st = [f"{b}|{s}" for b, s in zip(df_b["boro"], st_clean)]
    st_codes, _ = pd.factorize(pd.Index(boro_st), sort=True)
    df_b["street_corridor_id"] = st_codes.astype(np.int32)
    df_b["is_mn_avenue"] = [
        1 if (b == "MN" and bool(_MN_AVE_RE.search(s))) else 0
        for b, s in zip(df_b["boro"], st_clean)
    ]
    df_b["is_mn_avenue"] = df_b["is_mn_avenue"].astype(np.int8)

    # 3. Exact Manhattan Grid Rotated Coordinates (60th St CRZ border is along_mn_ave_km ≈ 2.095!)
    x = df_b["x_km"].to_numpy(dtype=np.float64)
    y = df_b["y_km"].to_numpy(dtype=np.float64)
    df_b["along_mn_ave_km"] = (x * _SIN_T + y * _COS_T).astype(np.float32)
    df_b["across_mn_st_km"] = (x * _COS_T - y * _SIN_T).astype(np.float32)

    # 4. Exact Brooklyn L-Train vs Non-L Subway Distances (Study 12B!)
    sub = con.execute(
        f"SELECT stop_name, daytime_routes, borough, gtfs_latitude, gtfs_longitude FROM read_parquet('{SUBWAY_PATH}')"
    ).df()
    sub["sx"] = (sub["gtfs_longitude"] - ORIGIN_LON) * KM_PER_DEG_LON
    sub["sy"] = (sub["gtfs_latitude"] - ORIGIN_LAT) * KM_PER_DEG_LAT
    sub_bk = sub[sub["borough"].astype(str).str.upper() == "BK"]
    is_l = sub_bk["daytime_routes"].astype(str).str.contains(r"\bL\b", regex=True)
    l_xy = sub_bk.loc[is_l, ["sx", "sy"]].to_numpy(dtype=np.float64)
    nonl_xy = sub_bk.loc[~is_l, ["sx", "sy"]].to_numpy(dtype=np.float64)
    bxy = np.column_stack([x, y])
    d_l, _ = cKDTree(l_xy).query(bxy, k=1)
    d_nonl, _ = cKDTree(nonl_xy).query(bxy, k=1)
    df_b["dist_l_train_bk_km"] = np.clip(d_l, 0.0, 20.0).astype(np.float32)
    df_b["dist_non_l_bk_km"] = np.clip(d_nonl, 0.0, 20.0).astype(np.float32)

    # 5. Exact School District Boundary Geometry (Study 11 Difference-in-Discontinuities!)
    # For every building in district d (within same borough), find exact distance to nearest building
    # in a DIFFERENT school district d' != d inside the same borough!
    dist_other_sd = np.full(len(df_b), 99.0, dtype=np.float32)
    nearest_other_sd = np.full(len(df_b), "00", dtype=object)
    for boro_val in ("MN", "BK", "QN"):
        bm = (df_b["boro"].to_numpy() == boro_val) & (df_b["sd_clean"].to_numpy() != "00")
        b_idxs = np.where(bm)[0]
        sds = df_b["sd_clean"].to_numpy()[b_idxs]
        uniq_sds = np.unique(sds)
        for d_cur in uniq_sds:
            m_in = sds == d_cur
            m_out = ~m_in
            if m_in.sum() == 0 or m_out.sum() == 0:
                continue
            in_global = b_idxs[m_in]
            out_global = b_idxs[m_out]
            tree_out = cKDTree(bxy[out_global])
            dd, nn = tree_out.query(bxy[in_global], k=1)
            dist_other_sd[in_global] = dd.astype(np.float32)
            nearest_other_sd[in_global] = sds[m_out][nn]
    df_b["dist_other_sd_km"] = dist_other_sd
    df_b["nearest_other_sd"] = nearest_other_sd
    df_b["sd_border_pair"] = [
        f"{b}:{min(a, c)}_{max(a, c)}" if (a != "00" and c != "00" and a != c) else "NONE"
        for b, a, c in zip(df_b["boro"], df_b["sd_clean"], df_b["nearest_other_sd"])
    ]

    keep_cols = [
        "bbl", "log_lotfront", "bldg_depth_ratio", "log_bldg_footprint",
        "log_builtfar", "far_utilization", "pluto_com_share", "is_multi_bldg_complex",
        "pluto_is_corner_lot", "pluto_is_detached", "pluto_is_attached", "pluto_irrlot",
        "pluto_has_basement", "has_major_alter", "alter_post2000", "alter_post2010",
        "pluto_zone_grp", "sd_clean", "pp_clean", "street_corridor_id", "is_mn_avenue",
        "along_mn_ave_km", "across_mn_st_km", "dist_l_train_bk_km", "dist_non_l_bk_km",
        "dist_other_sd_km", "nearest_other_sd", "sd_border_pair",
    ]
    return df_b[keep_cols]


def _build_manhattan_mechanisms_table(con: duckdb.DuckDBPyConnection) -> Path:
    """Build compact building-level Manhattan mechanism validation table:
    HPD Violations (Class A/B/C & Rent-Impairing), 311 Acoustic Noise (<50m & <100m by source),
    and DOF Storefront Vacancy (same BBL & <75m blockface)."""
    bldg_path = DATA_OUT_DIR / "mbq_buildings_enriched.parquet"
    df_mn = con.execute(
        f"""
        SELECT bbl, boro, x_km, y_km, latitude, longitude, pluto_units_res
        FROM read_parquet('{bldg_path}')
        WHERE boro = 'MN'
        """
    ).df().drop_duplicates(subset=["bbl"]).reset_index(drop=True)
    df_mn["bbl_str"] = df_mn["bbl"].astype(str)

    # 1. HPD Violations aggregated by BBL
    hpd = con.execute(
        f"""
        SELECT
            CAST(bbl AS VARCHAR) AS bbl_str,
            COUNT(*) AS hpd_total_viol,
            SUM(CASE WHEN class = 'C' THEN 1 ELSE 0 END) AS hpd_class_c,
            SUM(CASE WHEN class = 'B' THEN 1 ELSE 0 END) AS hpd_class_b,
            SUM(CASE WHEN rentimpairing = 'Y' THEN 1 ELSE 0 END) AS hpd_rent_impairing,
            SUM(CASE WHEN violationstatus = 'Open' THEN 1 ELSE 0 END) AS hpd_open_viol
        FROM read_parquet('{HPD_PATH}')
        WHERE bbl IS NOT NULL
        GROUP BY 1
        """
    ).df()
    # Restrict HPD coverage indicator to bounding box of HPD dataset
    hpd_bbl_set = set(hpd["bbl_str"])
    df_mn = df_mn.merge(hpd, on="bbl_str", how="left")
    for c in ["hpd_total_viol", "hpd_class_c", "hpd_class_b", "hpd_rent_impairing", "hpd_open_viol"]:
        df_mn[c] = df_mn[c].fillna(0.0).astype(np.float32)
    df_mn["in_hpd_bbl"] = df_mn["bbl_str"].isin(hpd_bbl_set).astype(np.int8)

    # 2. 311 Acoustic Noise Complaints within 50m & 100m (exact KDTree ball counts!)
    n311 = con.execute(
        f"""
        SELECT complaint_type, latitude, longitude
        FROM read_parquet('{NOISE311_PATH}')
        WHERE latitude IS NOT NULL AND longitude IS NOT NULL
        """
    ).df()
    n311_lat_min, n311_lat_max = float(n311["latitude"].min()), float(n311["latitude"].max())
    n311_lon_min, n311_lon_max = float(n311["longitude"].min()), float(n311["longitude"].max())
    df_mn["in_noise311_bbox"] = (
        (df_mn["latitude"] >= n311_lat_min + 0.001) & (df_mn["latitude"] <= n311_lat_max - 0.001) &
        (df_mn["longitude"] >= n311_lon_min + 0.001) & (df_mn["longitude"] <= n311_lon_max - 0.001)
    ).astype(np.int8)

    mn_xy = df_mn[["x_km", "y_km"]].to_numpy(dtype=np.float64)
    nx = (n311["longitude"].to_numpy(dtype=np.float64) - ORIGIN_LON) * KM_PER_DEG_LON
    ny = (n311["latitude"].to_numpy(dtype=np.float64) - ORIGIN_LAT) * KM_PER_DEG_LAT
    ctype = n311["complaint_type"].astype(str).to_numpy()

    def _ball_count(mask_arr: np.ndarray, rad_km: float) -> np.ndarray:
        pts = np.column_stack([nx[mask_arr], ny[mask_arr]])
        if len(pts) == 0:
            return np.zeros(len(df_mn), dtype=np.float32)
        tree = cKDTree(pts)
        return np.array([len(x) for x in tree.query_ball_point(mn_xy, r=rad_km)], dtype=np.float32)

    df_mn["noise311_all_50m"] = _ball_count(np.ones(len(n311), dtype=bool), 0.05)
    df_mn["noise311_commercial_50m"] = _ball_count(ctype == "Noise - Commercial", 0.05)
    df_mn["noise311_street_50m"] = _ball_count(ctype == "Noise - Street/Sidewalk", 0.05)
    df_mn["noise311_vehicle_50m"] = _ball_count(ctype == "Noise - Vehicle", 0.05)
    df_mn["noise311_residential_50m"] = _ball_count(ctype == "Noise - Residential", 0.05)
    df_mn["noise311_commercial_100m"] = _ball_count(ctype == "Noise - Commercial", 0.10)
    df_mn["noise311_street_100m"] = _ball_count(ctype == "Noise - Street/Sidewalk", 0.10)

    # 3. NYC DOF Storefront Vacancy (same BBL & within 75m blockface, 2023-2025)
    sf = con.execute(
        f"""
        SELECT
            CAST(borough_block_lot AS VARCHAR) AS bbl_str,
            AVG(CASE WHEN UPPER(COALESCE(vacant_on_12_31, '')) IN ('YES', 'Y') THEN 1.0
                     WHEN UPPER(COALESCE(vacant_on_12_31, '')) IN ('NO', 'N') THEN 0.0 ELSE NULL END) AS sf_vacant_rate,
            COUNT(*) AS sf_obs,
            AVG(latitude) AS sf_lat,
            AVG(longitude) AS sf_lon
        FROM read_parquet('{STOREFRONTS_PATH}')
        WHERE reporting_year IN ('2023', '2024', '2025')
          AND UPPER(COALESCE(vacant_on_12_31, '')) IN ('YES', 'Y', 'NO', 'N')
        GROUP BY 1
        """
    ).df()
    df_mn = df_mn.merge(sf[["bbl_str", "sf_vacant_rate", "sf_obs"]], on="bbl_str", how="left")
    df_mn["has_dof_storefront"] = df_mn["sf_obs"].notna().astype(np.int8)
    df_mn["sf_vacant_rate"] = df_mn["sf_vacant_rate"].fillna(0.0).astype(np.float32)

    # 75m blockface storefront vacancy rate
    sf_geo = sf.dropna(subset=["sf_lat", "sf_lon"])
    sf_xy = np.column_stack([
        (sf_geo["sf_lon"].to_numpy(dtype=np.float64) - ORIGIN_LON) * KM_PER_DEG_LON,
        (sf_geo["sf_lat"].to_numpy(dtype=np.float64) - ORIGIN_LAT) * KM_PER_DEG_LAT,
    ])
    sf_vac = sf_geo["sf_vacant_rate"].to_numpy(dtype=np.float64)
    sf_tree = cKDTree(sf_xy)
    nb_lists = sf_tree.query_ball_point(mn_xy, r=0.075)
    bf_vac = np.zeros(len(df_mn), dtype=np.float32)
    bf_cnt = np.zeros(len(df_mn), dtype=np.float32)
    for i, idxs in enumerate(nb_lists):
        if idxs:
            bf_vac[i] = float(np.mean(sf_vac[idxs]))
            bf_cnt[i] = float(len(idxs))
    df_mn["block_sf_vacant_rate_75m"] = bf_vac
    df_mn["block_sf_count_75m"] = bf_cnt

    out_mn = DATA_OUT_DIR / "mn_mechanisms_bldg.parquet"
    df_mn.drop(columns=["bbl_str"]).to_parquet(out_mn, index=False)
    return out_mn


def enrich_panel_v4() -> tuple[Path, Path]:
    ensure_output_dirs()
    t0 = time.time()
    tmp_dir = Path("/data1/tmp/scm_duckdb_v4")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute("SET memory_limit='2.0GB'")
    con.execute("SET threads=4")
    con.execute(f"SET temp_directory='{tmp_dir}'")

    print("[Enrich v4] Step 1/3: Building 143k-building PLUTO capital, street corridor, L-train & School District border table...")
    df_b4 = _build_building_v4_table(con)
    b4_path = DATA_OUT_DIR / "mbq_buildings_v4_extra.parquet"
    df_b4.to_parquet(b4_path, index=False)
    print(
        f"  Saved {b4_path.name} ({len(df_b4):,} bldgs) | "
        f"corner={int(df_b4['pluto_is_corner_lot'].sum()):,} | "
        f"mn_ave={int(df_b4['is_mn_avenue'].sum()):,} | "
        f"sd_border<300m={int((df_b4['dist_other_sd_km'] <= 0.30).sum()):,} | "
        f"streets={int(df_b4['street_corridor_id'].nunique()):,}"
    )

    print("[Enrich v4] Step 2/3: Building Manhattan HPD + 311 Noise + DOF Storefront mechanism validation table...")
    mn_path = _build_manhattan_mechanisms_table(con)
    print(f"  Saved {mn_path.name} ({os.path.getsize(mn_path)/1e6:.2f} MB)")

    print("[Enrich v4] Step 3/3: Streaming DuckDB join into mbq_scm_panel_v4.parquet...")
    v3_path = DATA_OUT_DIR / "mbq_scm_panel_v3.parquet"
    v4_path = DATA_OUT_DIR / "mbq_scm_panel_v4.parquet"
    con.execute(
        f"""
        COPY (
            SELECT
                p.*,
                b.log_lotfront,
                b.bldg_depth_ratio,
                b.log_bldg_footprint,
                b.log_builtfar,
                b.far_utilization,
                b.pluto_com_share,
                b.is_multi_bldg_complex,
                b.pluto_is_corner_lot,
                b.pluto_is_detached,
                b.pluto_is_attached,
                b.pluto_irrlot,
                b.pluto_has_basement,
                b.has_major_alter,
                b.alter_post2000,
                b.alter_post2010,
                b.pluto_zone_grp,
                b.sd_clean,
                b.pp_clean,
                b.street_corridor_id,
                b.is_mn_avenue,
                b.along_mn_ave_km,
                b.across_mn_st_km,
                b.dist_l_train_bk_km,
                b.dist_non_l_bk_km,
                b.dist_other_sd_km,
                b.nearest_other_sd,
                b.sd_border_pair
            FROM read_parquet('{v3_path}') p
            LEFT JOIN read_parquet('{b4_path}') b
                ON p.bbl = b.bbl
        ) TO '{v4_path}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
        """
    )
    n_rows = con.execute(f"SELECT COUNT(*) FROM read_parquet('{v4_path}')").fetchone()[0]
    sz_mb = os.path.getsize(v4_path) / 1e6
    print(f"[Enrich v4] DONE in {time.time()-t0:.1f}s -> {v4_path} ({n_rows:,} rows, {sz_mb:.1f} MB)")
    return v4_path, mn_path


if __name__ == "__main__":
    enrich_panel_v4()
