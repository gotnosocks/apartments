"""Incremental streaming enrichment of MBQ SCM panel -> mbq_scm_panel_v3.parquet.

Memory-safe DuckDB streaming pipeline (memory_limit=2.0GB, temp_directory=/data1/tmp/scm_duckdb_v3):
Adds strictly pre-treatment physical & structural features not extracted in v2:
  1. Exact Architectural Stack / Line (`arch_line`, `line_idx` strictly nested inside `bldg_idx`)
     from `propertyDetails.address.displayUnit` (e.g. #4B/#12B -> line B, #1204/#1804 -> line N04),
     enabling:
       - Exact 3-Level Collapsed Hierarchical SCM: Building -> Architectural Line -> Physical Unit
       - Within-Line (identical floorplan!) Floor x Elevator natural experiment
       - Explicit Front (#3F) vs Rear (#3R) exposure & street-noise natural experiment
  2. Cardinal Window Sunlight Exposures from `rows.window_exposures` (North/South/East/West + Corner)
  3. Pet Policy (`pet_not_allowed`, `pet_approval_req`, `bldg_no_pets_share`) & HVAC detail (`mini_split`, `ptac`, `room_ac`) & `doorman_part_time`
  4. Furnished / Short-Term / Sublet / Utilities-Included / Floor-Through / Corner / Walk-In Closet / Keyed-Elevator / Finishes text indicators
  5. 5th Evaluation Split: Contiguous 1.5 km x 1.5 km Spatial Block Holdout (`is_oob_spatial_block`)

Preserves 100% of v2 rows (2,722,210) and exact v2 holdout splits for strict apples-to-apples benchmarking.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import duckdb

from scm_nyc.config import (
    DATA_OUT_DIR,
    GLOBAL_SEED,
    RAW_ADS_PATH,
    RAW_RECORDS_PATH,
    RAW_ROWS_PATH,
    ensure_output_dirs,
)


def enrich_panel_v3() -> Path:
    t0 = time.time()
    ensure_output_dirs()
    v2_panel = DATA_OUT_DIR / "mbq_scm_panel.parquet"
    v2_bldg = DATA_OUT_DIR / "mbq_buildings_enriched.parquet"
    if not v2_panel.exists():
        raise FileNotFoundError(f"Missing {v2_panel}")

    out_v3 = DATA_OUT_DIR / "mbq_scm_panel_v3.parquet"
    tmp_dir = Path("/data1/tmp/scm_duckdb_v3")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_extra = tmp_dir / "v3_records_extra.parquet"

    con = duckdb.connect()
    con.execute("PRAGMA disable_progress_bar")
    con.execute("SET memory_limit = '2.0GB'")
    con.execute("SET threads = 4")
    con.execute("SET preserve_insertion_order = false")
    con.execute(f"SET temp_directory = '{tmp_dir}'")

    print("[1/3] Selecting exact winning record keys for all 2.72M MBQ listings (metadata only)...")
    t1 = time.time()
    con.execute(f"""
        CREATE TEMP TABLE winning_keys AS
        WITH mbq_ids AS (
            SELECT
                CAST(p.listing_id AS BIGINT) AS listing_id,
                a.response_id AS target_response_id
            FROM read_parquet('{v2_panel}') p
            JOIN read_parquet('{RAW_ADS_PATH}') a ON p.listing_id = a.listing_id
        ),
        ranked AS (
            SELECT
                rec.listing_id,
                rec.response_id,
                rec.last_collected_at,
                rec.record_sha256,
                row_number() OVER (
                    PARTITION BY rec.listing_id
                    ORDER BY (rec.response_id = m.target_response_id) DESC, rec.last_collected_at DESC, rec.record_sha256 DESC
                ) AS rn
            FROM read_parquet('{RAW_RECORDS_PATH}') rec
            JOIN mbq_ids m ON rec.listing_id = m.listing_id
        )
        SELECT listing_id, response_id, last_collected_at, record_sha256
        FROM ranked
        WHERE rn = 1;
    """)
    nk = con.execute("SELECT count(*) FROM winning_keys").fetchone()[0]
    print(f"    Selected {nk:,} keys in {time.time() - t1:.1f}s")

    print("[2/3] Streaming raw_listing_json to extract displayUnit architectural lines & new physical traits...")
    t2 = time.time()
    con.execute(rf"""
        COPY (
            WITH raw_ext AS (
                SELECT
                    CAST(rec.listing_id AS VARCHAR) AS listing_id,
                    upper(trim(regexp_replace(
                        coalesce(json_extract_string(rec.raw_listing_json, '$.propertyDetails.address.displayUnit'), ''),
                        '^[#\s]*(?:APT\.?|UNIT|NO\.?)?[\s\-]*', ''
                    ))) AS u_clean,
                    lower(coalesce(json_extract_string(rec.raw_listing_json, '$.description'), '')) AS desc_l
                FROM read_parquet('{RAW_RECORDS_PATH}') rec
                SEMI JOIN winning_keys k
                  ON rec.listing_id = k.listing_id
                 AND rec.response_id = k.response_id
                 AND rec.last_collected_at = k.last_collected_at
                 AND rec.record_sha256 = k.record_sha256
            ),
            parsed AS (
                SELECT
                    listing_id,
                    u_clean AS display_unit_clean,
                    CASE
                        -- Classic NYC floor+letter stack: 4A, 12B, 3F, 3R, 10AB (exclude ordinal floor suffixes!)
                        WHEN regexp_matches(u_clean, '^[0-9]{{1,2}}[- ]?([A-Z]{{1,2}})$')
                             AND regexp_extract(u_clean, '^[0-9]{{1,2}}[- ]?([A-Z]{{1,2}})$', 1)
                                 NOT IN ('ST','ND','RD','TH','FL','PH')
                            THEN regexp_extract(u_clean, '^[0-9]{{1,2}}[- ]?([A-Z]{{1,2}})$', 1)
                        -- Classic tower 3-4 digit numbering: 405 -> N05, 1204 -> N04
                        WHEN regexp_matches(u_clean, '^([1-9][0-9]?)([0-9]{{2}})$')
                            THEN 'N' || regexp_extract(u_clean, '^([1-9][0-9]?)([0-9]{{2}})$', 2)
                        ELSE NULL
                    END AS raw_arch_line,
                    -- Negation-aware new physical / lease-regime features
                    (regexp_matches(desc_l, '\bfurnished\b')
                     AND NOT regexp_matches(desc_l, '\bunfurnished\b|\bnot[\s\-]*furnished\b|\bfurnished[\s\-]*(?:or|/)[\s\-]*unfurnished\b|\boption(?:ally)?[\s\-]*furnished\b|\bcan be furnished\b'))::TINYINT AS desc_furnished,
                    regexp_matches(desc_l, '\bshort[\s\-]*term\b|\bmonth[\s\-]*to[\s\-]*month\b|\bsublet\b|\blease[\s\-]*(?:assignment|takeover)\b|\b(?:3|4|5|6)[\s\-]*month[\s\-]*lease\b')::TINYINT AS desc_short_term,
                    (regexp_matches(desc_l, '\ball[\s\-]*utilities[\s\-]*included\b|\butilities[\s\-]*(?:are[\s\-]*)?included\b|\belectric(?:ity)?[\s\-]*(?:is[\s\-]*)?included\b')
                     AND NOT regexp_matches(desc_l, '\bno[\s\-]*utilities\b|\btenant pays (?:all )?utilities\b'))::TINYINT AS desc_utilities_incl,
                    regexp_matches(desc_l, '\bkeyed[\s\-]*elevator\b|\bprivate[\s\-]*elevator\b|\bdirect[\s\-]*elevator\b')::TINYINT AS desc_keyed_elevator,
                    regexp_matches(desc_l, '\bfloor[\s\-]*through\b|\bfull[\s\-]*floor\b|\bentire[\s\-]*floor\b')::TINYINT AS desc_floor_through,
                    regexp_matches(desc_l, '\bcorner[\s\-]*(?:unit|apt|apartment|residence|home|loft|1|2|3)\b')::TINYINT AS desc_corner_unit,
                    regexp_matches(desc_l, '\bwalk[\s\-]*in[\s\-]*closet|\bwic\b')::TINYINT AS desc_walkin_closet,
                    regexp_matches(desc_l, '\bstainless[\s\-]*steel\b|\b(?:granite|quartz|marble|caesarstone)[\s\-]*(?:counter|kitchen|bath)')::TINYINT AS desc_stainless_stone
                FROM raw_ext
            )
            SELECT * FROM parsed
        ) TO '{tmp_extra}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """)
    print(f"    Extracted v3 record features in {time.time() - t2:.1f}s")

    print("[3/3] Joining v2 panel + rows exposures/pets/HVAC + v3 record features & building 3-level line_idx...")
    t3 = time.time()
    con.execute(f"""
        COPY (
            WITH joined AS (
                SELECT
                    p.*,
                    -- New building consensus cols from mbq_buildings_enriched
                    coalesce(b.share_amen_storage, 0.0)::FLOAT AS bldg_share_storage,
                    coalesce(b.share_amen_playroom, 0.0)::FLOAT AS bldg_share_playroom,
                    coalesce(b.share_no_pets, 0.0)::FLOAT AS bldg_share_no_pets,
                    coalesce(b.share_doorman_part, 0.0)::FLOAT AS bldg_share_doorman_part,
                    -- From raw rows: cardinal sunlight exposures, pet policy, HVAC detail, doorman_type
                    (r.window_exposures IS NOT NULL AND contains(CAST(r.window_exposures AS VARCHAR), '"north":true'))::TINYINT AS exp_north,
                    (r.window_exposures IS NOT NULL AND contains(CAST(r.window_exposures AS VARCHAR), '"south":true'))::TINYINT AS exp_south,
                    (r.window_exposures IS NOT NULL AND contains(CAST(r.window_exposures AS VARCHAR), '"east":true'))::TINYINT AS exp_east,
                    (r.window_exposures IS NOT NULL AND contains(CAST(r.window_exposures AS VARCHAR), '"west":true'))::TINYINT AS exp_west,
                    (r.pet_policy = 'not_allowed')::TINYINT AS pet_not_allowed,
                    (r.pet_policy = 'approval_required')::TINYINT AS pet_approval_req,
                    (r.pet_policy = 'allowed_restrictions_unknown')::TINYINT AS pet_allowed,
                    (r.hvac_type = 'mini_split')::TINYINT AS hvac_mini_split,
                    (r.hvac_type = 'ptac')::TINYINT AS hvac_ptac,
                    (r.hvac_type = 'room_ac')::TINYINT AS hvac_room_ac,
                    (r.doorman_type = 'part_time')::TINYINT AS doorman_part_time,
                    -- From v3 streaming records extraction
                    e.display_unit_clean,
                    -- Only keep numeric Nxx lines in multi-unit buildings (>= 6 res units or >= 4 stories)
                    CASE
                        WHEN e.raw_arch_line IS NULL THEN NULL
                        WHEN starts_with(e.raw_arch_line, 'N') AND coalesce(p.pluto_units_res, 0) < 6 AND coalesce(p.total_floors, 0) < 4 THEN NULL
                        ELSE e.raw_arch_line
                    END AS listing_arch_line,
                    coalesce(e.desc_furnished, 0)::TINYINT AS desc_furnished,
                    coalesce(e.desc_short_term, 0)::TINYINT AS desc_short_term,
                    coalesce(e.desc_utilities_incl, 0)::TINYINT AS desc_utilities_incl,
                    coalesce(e.desc_keyed_elevator, 0)::TINYINT AS desc_keyed_elevator,
                    coalesce(e.desc_floor_through, 0)::TINYINT AS desc_floor_through,
                    coalesce(e.desc_corner_unit, 0)::TINYINT AS desc_corner_unit,
                    coalesce(e.desc_walkin_closet, 0)::TINYINT AS desc_walkin_closet,
                    coalesce(e.desc_stainless_stone, 0)::TINYINT AS desc_stainless_stone
                FROM read_parquet('{v2_panel}') p
                JOIN read_parquet('{v2_bldg}') b ON p.building = b.building
                JOIN read_parquet('{RAW_ROWS_PATH}') r ON p.listing_id = r.listing_id
                LEFT JOIN read_parquet('{tmp_extra}') e ON p.listing_id = e.listing_id
            ),
            -- Canonical unit architectural line (mode of non-null listing_arch_line per physical unit)
            unit_line_counts AS (
                SELECT
                    unit_idx,
                    listing_arch_line,
                    count(*) AS cnt,
                    row_number() OVER (PARTITION BY unit_idx ORDER BY count(*) DESC, listing_arch_line ASC) AS rn
                FROM joined
                WHERE listing_arch_line IS NOT NULL
                GROUP BY unit_idx, listing_arch_line
            ),
            unit_canon_line AS (
                SELECT unit_idx, listing_arch_line AS arch_line
                FROM unit_line_counts
                WHERE rn = 1
            ),
            with_line_key AS (
                SELECT
                    j.*,
                    u.arch_line,
                    (u.arch_line IN ('F', 'FR'))::TINYINT AS is_front_unit,
                    (u.arch_line IN ('R', 'RE'))::TINYINT AS is_rear_unit,
                    (j.exp_north + j.exp_south + j.exp_east + j.exp_west)::TINYINT AS exp_count,
                    ((j.exp_north + j.exp_south + j.exp_east + j.exp_west) >= 1)::TINYINT AS has_exposure,
                    ((j.exp_north + j.exp_south + j.exp_east + j.exp_west) >= 2)::TINYINT AS exp_multi_corner,
                    -- Strictly nested key: every line belongs to exactly one building; units without a parsed line get their own singleton line
                    CASE
                        WHEN u.arch_line IS NOT NULL THEN CAST(j.bldg_idx AS VARCHAR) || '::L::' || u.arch_line
                        ELSE CAST(j.bldg_idx AS VARCHAR) || '::U::' || CAST(j.unit_idx AS VARCHAR)
                    END AS bldg_line_key,
                    -- 5th Evaluation Split: Contiguous 1.5 km x 1.5 km Spatial Block Holdout (~10% of NYC geographic tiles!)
                    (CAST(floor(j.x_km / 1.5) AS INT) * 1000 + CAST(floor(j.y_km / 1.5) AS INT))::INTEGER AS spatial_tile_id,
                    ((abs(hash(CAST(floor(j.x_km / 1.5) AS VARCHAR) || ',' || CAST(floor(j.y_km / 1.5) AS VARCHAR) || ':{GLOBAL_SEED}:sp_block')) % 100) < 10)::TINYINT AS is_oob_spatial_block
                FROM joined j
                LEFT JOIN unit_canon_line u ON j.unit_idx = u.unit_idx
            ),
            line_unit_counts AS (
                SELECT bldg_line_key, count(DISTINCT unit_idx)::INTEGER AS line_n_units
                FROM with_line_key
                GROUP BY bldg_line_key
            )
            SELECT
                w.* EXCLUDE (bldg_line_key, listing_arch_line),
                lc.line_n_units,
                (w.arch_line IS NOT NULL AND lc.line_n_units >= 2)::TINYINT AS has_shared_arch_line,
                -- Contiguous integer line_idx strictly nested inside bldg_idx!
                (dense_rank() OVER (ORDER BY w.bldg_idx, w.bldg_line_key) - 1)::INTEGER AS line_idx
            FROM with_line_key w
            JOIN line_unit_counts lc ON w.bldg_line_key = lc.bldg_line_key
        ) TO '{out_v3}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """)
    print(f"    Wrote {out_v3} in {time.time() - t3:.1f}s")

    # Clean temp file
    if tmp_extra.exists():
        tmp_extra.unlink()

    # Print rich audit summary
    stats = con.execute(f"""
        SELECT
            count(*) AS n_rows,
            count(DISTINCT bldg_idx) AS n_bldgs,
            count(DISTINCT line_idx) AS n_lines_total,
            count(DISTINCT line_idx) FILTER (WHERE has_shared_arch_line = 1) AS n_shared_lines,
            sum(has_shared_arch_line) AS obs_in_shared_lines,
            count(DISTINCT unit_idx) FILTER (WHERE has_shared_arch_line = 1) AS units_in_shared_lines,
            sum(is_front_unit) AS n_front,
            sum(is_rear_unit) AS n_rear,
            sum(has_exposure) AS n_has_exp,
            sum(exp_south) AS n_exp_south,
            sum(exp_north) AS n_exp_north,
            sum(exp_multi_corner) AS n_exp_multi,
            sum(desc_furnished) AS n_furnished,
            sum(desc_short_term) AS n_short_term,
            sum(desc_floor_through) AS n_floor_through,
            sum(desc_keyed_elevator) AS n_keyed_elev,
            sum(desc_stainless_stone) AS n_stainless,
            sum(is_oob_spatial_block) AS n_oob_sp_block,
            count(DISTINCT spatial_tile_id) FILTER (WHERE is_oob_spatial_block = 1) AS n_sp_tiles_holdout
        FROM read_parquet('{out_v3}')
    """).fetchone()
    keys = [
        "n_rows", "n_bldgs", "n_lines_total", "n_shared_lines",
        "obs_in_shared_lines", "units_in_shared_lines",
        "n_front", "n_rear", "n_has_exp", "n_exp_south", "n_exp_north", "n_exp_multi",
        "n_furnished", "n_short_term", "n_floor_through", "n_keyed_elev", "n_stainless",
        "n_oob_sp_block", "n_sp_tiles_holdout",
    ]
    print("=== Panel v3 Audit ===")
    for k, v in zip(keys, stats):
        print(f"    {k:24s}: {v:,}")
    print(f"    File size: {out_v3.stat().st_size / 1e6:.1f} MB | Total elapsed: {time.time() - t0:.1f}s")
    return out_v3


if __name__ == "__main__":
    enrich_panel_v3()
