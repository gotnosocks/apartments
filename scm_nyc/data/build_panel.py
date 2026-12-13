"""From-scratch MBQ listing panel builder (2.72M observed asking rents, 2010-2026).

Joins:
  - Raw pipeline fit-ready rows (`rows-e6deb79ae55ebdd2.parquet`)
  - Raw pipeline ads metadata (`ads-06d8226c85ba9323.parquet`)
  - Raw StreetEasy listing JSON records (`records-1b8bab22e813c4a6.parquet`) parsed directly via DuckDB C++
  - From-scratch MBQ building geospatial & municipal capital table (`mbq_buildings.parquet`)

Produces:
  - `scm_nyc/outputs/data/mbq_scm_panel.parquet` (~350-450 MB zstd-compressed, 2,722,210 rows)
  - `scm_nyc/outputs/data/mbq_buildings_enriched.parquet` (143,151 buildings with consensus amenities & pre-FARE fee shares)
"""
from __future__ import annotations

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


def build_panel() -> tuple[Path, Path]:
    t0 = time.time()
    ensure_output_dirs()
    bldg_geo_path = DATA_OUT_DIR / "mbq_buildings.parquet"
    if not bldg_geo_path.exists():
        raise FileNotFoundError(f"Missing {bldg_geo_path}; run build_geospatial first.")

    out_panel_path = DATA_OUT_DIR / "mbq_scm_panel.parquet"
    out_bldg_path = DATA_OUT_DIR / "mbq_buildings_enriched.parquet"
    tmp_parsed_path = DATA_OUT_DIR / "_tmp_parsed_records.parquet"

    con = duckdb.connect()
    con.execute("PRAGMA disable_progress_bar")
    con.execute("SET memory_limit = '6GB'")
    con.execute("SET threads = 8")
    con.execute(f"SET temp_directory = '{DATA_OUT_DIR / '_duckdb_tmp'}'")

    print("[1/4] Parsing raw StreetEasy JSON records for all 2.72M MBQ listings (streaming zero-spill)...")
    t1 = time.time()
    # Step 1a: Pick exact single winning (listing_id, response_id, last_collected_at) key per MBQ listing
    # WITHOUT reading raw_listing_json (tiny ~80 MB metadata join -> <1 second, zero spill!).
    con.execute(f"""
        CREATE TEMP TABLE winning_rec_keys AS
        WITH mbq_ids AS (
            SELECT
                CAST(r.listing_id AS BIGINT) AS listing_id,
                a.response_id AS target_response_id
            FROM read_parquet('{RAW_ROWS_PATH}') r
            SEMI JOIN read_parquet('{bldg_geo_path}') b ON r.building = b.building
            JOIN read_parquet('{RAW_ADS_PATH}') a ON r.listing_id = a.listing_id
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
    n_keys = con.execute("SELECT count(*) FROM winning_rec_keys").fetchone()[0]
    print(f"    Selected {n_keys:,} exact winning record keys in {time.time() - t1:.1f}s")

    # Step 1b: Pure streaming scan of records SEMI JOIN winning_rec_keys (ZERO sorting of JSON!)
    con.execute(rf"""
        COPY (
            WITH parsed AS (
                SELECT
                    CAST(rec.listing_id AS VARCHAR) AS listing_id,
                    -- Structured listing metadata
                    TRY_CAST(json_extract_string(rec.raw_listing_json, '$.propertyDetails.roomCount') AS DOUBLE) AS room_count,
                    json_extract_string(rec.raw_listing_json, '$.listingSource.sourceType') AS source_type,
                    json_extract_string(rec.raw_listing_json, '$.legacy.license.businessName') AS business_name,
                    coalesce(json_array_length(json_extract(rec.raw_listing_json, '$.pricing.priceChanges')), 0)::SMALLINT AS n_price_changes,
                    coalesce(json_array_length(json_extract(rec.raw_listing_json, '$.statusChanges')), 0)::SMALLINT AS n_status_changes,
                    -- Raw JSON string arrays for ultra-fast substring checks
                    coalesce(CAST(json_extract(rec.raw_listing_json, '$.propertyDetails.amenities.list') AS VARCHAR), '') AS amen_str,
                    coalesce(CAST(json_extract(rec.raw_listing_json, '$.propertyDetails.amenities.sharedOutdoorSpaceTypes') AS VARCHAR), '') AS shared_out_str,
                    coalesce(CAST(json_extract(rec.raw_listing_json, '$.propertyDetails.features.list') AS VARCHAR), '') AS feat_str,
                    coalesce(CAST(json_extract(rec.raw_listing_json, '$.propertyDetails.features.privateOutdoorSpaceTypes') AS VARCHAR), '') AS priv_out_str,
                    coalesce(CAST(json_extract(rec.raw_listing_json, '$.propertyDetails.features.views') AS VARCHAR), '') AS views_str,
                    lower(coalesce(json_extract_string(rec.raw_listing_json, '$.description'), '')) AS desc_l
                FROM read_parquet('{RAW_RECORDS_PATH}') rec
                SEMI JOIN winning_rec_keys k
                  ON rec.listing_id = k.listing_id
                 AND rec.response_id = k.response_id
                 AND rec.last_collected_at = k.last_collected_at
                 AND rec.record_sha256 = k.record_sha256
            )
            SELECT
                listing_id,
                CASE WHEN room_count > 0 AND room_count <= 20 THEN room_count END::FLOAT AS room_count,
                source_type,
                business_name,
                n_price_changes,
                n_status_changes,
                length(desc_l)::INTEGER AS desc_len,
                -- Structured building amenities (raw listing report)
                contains(amen_str, '"ELEVATOR"')::TINYINT AS raw_amen_elevator,
                contains(amen_str, '"DOORMAN"')::TINYINT AS raw_amen_doorman,
                contains(amen_str, '"CONCIERGE"')::TINYINT AS raw_amen_concierge,
                contains(amen_str, '"GYM"')::TINYINT AS raw_amen_gym,
                contains(amen_str, '"POOL"')::TINYINT AS raw_amen_pool,
                contains(amen_str, '"SHARED_OUTDOOR_SPACE"')::TINYINT AS raw_amen_shared_outdoor,
                contains(shared_out_str, '"ROOF_DECK"')::TINYINT AS raw_amen_roof_deck,
                contains(shared_out_str, '"COURTYARD"')::TINYINT AS raw_amen_courtyard,
                contains(amen_str, '"LAUNDRY"')::TINYINT AS raw_amen_bldg_laundry,
                contains(amen_str, '"LIVE_IN_SUPER"')::TINYINT AS raw_amen_live_in_super,
                contains(amen_str, '"BIKE_ROOM"')::TINYINT AS raw_amen_bike_room,
                contains(amen_str, '"PARKING"')::TINYINT AS raw_amen_parking,
                contains(amen_str, '"PACKAGE_ROOM"')::TINYINT AS raw_amen_package_room,
                contains(amen_str, '"STORAGE_SPACE"')::TINYINT AS raw_amen_storage,
                contains(amen_str, '"CHILDRENS_PLAYROOM"')::TINYINT AS raw_amen_playroom,
                contains(amen_str, '"MEDIA_ROOM"')::TINYINT AS raw_amen_media_room,
                -- Structured unit features
                contains(feat_str, '"DISHWASHER"')::TINYINT AS feat_dishwasher,
                contains(feat_str, '"WASHER_DRYER"')::TINYINT AS feat_washer_dryer,
                contains(feat_str, '"CENTRAL_AC"')::TINYINT AS feat_central_ac,
                contains(feat_str, '"HARDWOOD_FLOORS"')::TINYINT AS feat_hardwood,
                contains(feat_str, '"FIREPLACE"')::TINYINT AS feat_fireplace,
                contains(feat_str, '"LOFT"')::TINYINT AS feat_loft,
                contains(feat_str, '"PRIVATE_OUTDOOR_SPACE"')::TINYINT AS feat_private_outdoor,
                contains(priv_out_str, '"BALCONY"')::TINYINT AS feat_balcony,
                contains(priv_out_str, '"TERRACE"')::TINYINT AS feat_terrace,
                contains(priv_out_str, '"GARDEN"')::TINYINT AS feat_private_garden,
                (contains(priv_out_str, '"PRIVATE_ROOF_DECK"') OR contains(priv_out_str, '"ROOF_RIGHTS"'))::TINYINT AS feat_private_roof,
                contains(priv_out_str, '"PATIO"')::TINYINT AS feat_patio,
                contains(feat_str, '"VIEW"')::TINYINT AS feat_any_view,
                contains(views_str, '"PARK"')::TINYINT AS feat_view_park,
                contains(views_str, '"WATER"')::TINYINT AS feat_view_water,
                contains(views_str, '"SKYLINE"')::TINYINT AS feat_view_skyline,
                contains(views_str, '"CITY"')::TINYINT AS feat_view_city,
                contains(views_str, '"GARDEN"')::TINYINT AS feat_view_garden,
                -- Negation-aware description text indicators
                (regexp_matches(desc_l, '\bno[\s\-]*(broker[\s\-]*)?fee\b|\bzero[\s\-]*fee\b|\bowner pays( the)?( broker)? fee\b')
                 AND NOT regexp_matches(desc_l, '\bnot a? ?no[\s\-]*fee\b'))::TINYINT AS desc_no_fee,
                (regexp_matches(desc_l, '\bbroker(?:''s)?[\s\-]*fee\b|\b15%[\s\-]*(?:broker)?[\s\-]*fee\b|\bone month(?:''s)?[\s\-]*fee\b')
                 AND NOT regexp_matches(desc_l, '\bno[\s\-]*(?:broker[\s\-]*)?fee\b'))::TINYINT AS desc_broker_fee,
                regexp_matches(desc_l, '\brent[\s\-]*stabiliz')::TINYINT AS desc_rent_stabilized,
                regexp_matches(desc_l, '\bincome[\s\-]*restrict|\bhousing[\s\-]*lottery|\bmitchell[\s\-]*lama|\bhdfc\b|\bmax(?:imum)?[\s\-]*income|\baffordable[\s\-]*housing')::TINYINT AS desc_income_restricted,
                regexp_matches(desc_l, '\bgut[\s\-]*renovat')::TINYINT AS desc_gut_renovated,
                regexp_matches(desc_l, '\b(?:newly|brand[\s\-]*new|recently|fully|completely|just)[\s\-]*renovat')::TINYINT AS desc_newly_renovated,
                regexp_matches(desc_l, '\brenovat|\bremodeled\b')::TINYINT AS desc_renovated,
                regexp_matches(desc_l, '\bduplex\b|\btriplex\b')::TINYINT AS desc_duplex_triplex,
                regexp_matches(desc_l, '\bpenthouse\b')::TINYINT AS desc_penthouse,
                (regexp_matches(desc_l, '\bloft\b') AND NOT regexp_matches(desc_l, '\b(?:sleeping|storage|bed)[\s\-]*loft\b'))::TINYINT AS desc_loft,
                regexp_matches(desc_l, '\brailroad\b')::TINYINT AS desc_railroad,
                regexp_matches(desc_l, '\bbasement\b|\bcellar\b|\bgarden[\s\-]*(?:level|floor|apt|apartment|unit)\b')::TINYINT AS desc_basement_garden,
                regexp_matches(desc_l, '\bflex[\s\-]*[1-4]|\bconvertible\b|\bpressurized[\s\-]*wall')::TINYINT AS desc_flex_conv,
                regexp_matches(desc_l, '\balcove\b')::TINYINT AS desc_alcove,
                regexp_matches(desc_l, '(?:high|soaring|tall|10|11|12|13|14)[\s''\-]*(?:ft|foot|feet)?[\s\-]*ceiling')::TINYINT AS desc_high_ceilings,
                regexp_matches(desc_l, '\bexposed[\s\-]*brick\b')::TINYINT AS desc_exposed_brick,
                regexp_matches(desc_l, '\bwalk[\s\-]*up\b')::TINYINT AS desc_walkup,
                (regexp_matches(desc_l, '\bdishwasher\b') AND NOT regexp_matches(desc_l, '\bno[\s\-]*dishwasher\b'))::TINYINT AS desc_dishwasher,
                (regexp_matches(desc_l, '\bwasher[\s/\-]*dryer[\s\-]*in[\s\-]*unit\b|\bin[\s\-]*unit[\s\-]*(?:washer|laundry|w/?d)\b|\bprivate[\s\-]*laundry\b')
                 AND NOT regexp_matches(desc_l, '\bno[\s\-]*(?:washer|laundry)\b'))::TINYINT AS desc_in_unit_laundry
            FROM parsed
        ) TO '{tmp_parsed_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """)
    n_parsed = con.execute(f"SELECT count(*) FROM read_parquet('{tmp_parsed_path}')").fetchone()[0]
    print(f"    Parsed {n_parsed:,} MBQ records in {time.time() - t1:.1f}s")

    print("[2/4] Building enriched building consensus table (physical amenities + pre-FARE fee regime)...")
    t2 = time.time()
    con.execute(f"""
        COPY (
            WITH bldg_obs AS (
                SELECT
                    r.building,
                    count(*) AS bldg_n_obs,
                    count(DISTINCT r.split_unit) AS bldg_n_units_obs,
                    -- Elevator consensus: combine structured rows.elevator + raw_amen_elevator + desc_walkup
                    avg(CASE WHEN r.elevator IS TRUE THEN 1.0 WHEN r.elevator IS FALSE THEN 0.0 END) AS row_elev_mean,
                    count(r.elevator) AS row_elev_n,
                    avg(p.raw_amen_elevator::DOUBLE) AS amen_elev_share,
                    avg(p.desc_walkup::DOUBLE) AS desc_walkup_share,
                    -- Building amenities consensus (observed listing report shares)
                    avg(CASE WHEN r.doorman_type = 'full_time' THEN 1.0 ELSE 0.0 END) AS share_doorman_full,
                    avg(CASE WHEN r.doorman_type = 'part_time' THEN 1.0 ELSE 0.0 END) AS share_doorman_part,
                    avg(CASE WHEN r.doorman_type = 'virtual' THEN 1.0 ELSE 0.0 END) AS share_doorman_virtual,
                    avg(p.raw_amen_doorman::DOUBLE) AS share_amen_doorman,
                    avg(p.raw_amen_concierge::DOUBLE) AS share_amen_concierge,
                    avg(p.raw_amen_gym::DOUBLE) AS share_amen_gym,
                    avg(p.raw_amen_pool::DOUBLE) AS share_amen_pool,
                    avg(p.raw_amen_roof_deck::DOUBLE) AS share_amen_roof_deck,
                    avg(p.raw_amen_shared_outdoor::DOUBLE) AS share_amen_shared_outdoor,
                    avg(p.raw_amen_bldg_laundry::DOUBLE) AS share_amen_bldg_laundry,
                    avg(p.raw_amen_live_in_super::DOUBLE) AS share_amen_live_in_super,
                    avg(p.raw_amen_bike_room::DOUBLE) AS share_amen_bike_room,
                    avg(p.raw_amen_parking::DOUBLE) AS share_amen_parking,
                    avg(p.raw_amen_package_room::DOUBLE) AS share_amen_package_room,
                    avg(p.raw_amen_storage::DOUBLE) AS share_amen_storage,
                    avg(p.raw_amen_playroom::DOUBLE) AS share_amen_playroom,
                    avg(CASE WHEN r.pet_policy = 'not_allowed' THEN 1.0 WHEN r.pet_policy IS NOT NULL THEN 0.0 END) AS share_no_pets,
                    -- Strictly pre-FARE Act (2022-01-01 to 2025-05-31) fee regime for FARE Act DiD!
                    count(*) FILTER (WHERE r.period >= DATE '2022-01-01' AND r.period <= DATE '2025-05-31') AS pre_fare_n,
                    avg(p.desc_no_fee::DOUBLE) FILTER (WHERE r.period >= DATE '2022-01-01' AND r.period <= DATE '2025-05-31') AS pre_fare_nofee_desc_share,
                    avg(p.desc_broker_fee::DOUBLE) FILTER (WHERE r.period >= DATE '2022-01-01' AND r.period <= DATE '2025-05-31') AS pre_fare_brokerfee_desc_share,
                    avg(CASE WHEN p.source_type = 'FEED' THEN 1.0 ELSE 0.0 END) FILTER (WHERE r.period >= DATE '2022-01-01' AND r.period <= DATE '2025-05-31') AS pre_fare_feed_share,
                    avg(CASE WHEN p.source_type = 'OWNER' THEN 1.0 ELSE 0.0 END) FILTER (WHERE r.period >= DATE '2022-01-01' AND r.period <= DATE '2025-05-31') AS pre_fare_owner_share,
                    avg(CASE WHEN p.desc_no_fee = 1 OR p.source_type IN ('FEED', 'OWNER') THEN 1.0 ELSE 0.0 END) FILTER (WHERE r.period >= DATE '2022-01-01' AND r.period <= DATE '2025-05-31') AS pre_fare_nofee_combined_share,
                    -- Rent stabilization text mention rate
                    avg(p.desc_rent_stabilized::DOUBLE) AS bldg_rs_text_share,
                    avg(p.desc_income_restricted::DOUBLE) AS bldg_income_restricted_share
                FROM read_parquet('{RAW_ROWS_PATH}') r
                JOIN read_parquet('{tmp_parsed_path}') p ON r.listing_id = p.listing_id
                GROUP BY r.building
            )
            SELECT
                g.*,
                o.* EXCLUDE (building),
                -- Clean consensus physical elevator indicator combining PLUTO class, floors, and listing consensus:
                -- PLUTO 'D%' = Elevator Apartment; 'C%' = Walk-up Apartment; floors >= 7 almost always elevator
                CASE
                    WHEN o.amen_elev_share >= 0.35 OR coalesce(o.row_elev_mean, 0) >= 0.5 THEN 1
                    WHEN g.pluto_bldg_class_prefix = 'D' AND coalesce(o.desc_walkup_share, 0) < 0.25 THEN 1
                    WHEN g.pluto_floors_clean >= 7 AND coalesce(o.desc_walkup_share, 0) < 0.15 THEN 1
                    ELSE 0
                END::TINYINT AS bldg_elevator,
                -- Clean consensus physical building amenities (thresholded / smoothed so single missing ads don't attenuate)
                (o.share_doorman_full >= 0.25 OR (o.share_amen_doorman >= 0.35 AND o.share_doorman_virtual < 0.35))::TINYINT AS bldg_doorman_full,
                (o.share_doorman_virtual >= 0.25 AND o.share_doorman_full < 0.25)::TINYINT AS bldg_doorman_virtual,
                (o.share_amen_concierge >= 0.25)::TINYINT AS bldg_concierge,
                (o.share_amen_gym >= 0.25)::TINYINT AS bldg_gym,
                (o.share_amen_pool >= 0.25)::TINYINT AS bldg_pool,
                (o.share_amen_roof_deck >= 0.25)::TINYINT AS bldg_roof_deck,
                (o.share_amen_shared_outdoor >= 0.25)::TINYINT AS bldg_shared_outdoor,
                (o.share_amen_bldg_laundry >= 0.25)::TINYINT AS bldg_laundry,
                (o.share_amen_live_in_super >= 0.25)::TINYINT AS bldg_live_in_super,
                (o.share_amen_parking >= 0.25)::TINYINT AS bldg_parking,
                (o.share_amen_package_room >= 0.25)::TINYINT AS bldg_package_room,
                (o.share_amen_bike_room >= 0.25)::TINYINT AS bldg_bike_room,
                -- Deterministic 10% Out-of-Building Holdout at the TAX LOT (BBL) level!
                ((abs(hash(g.bbl || ':{GLOBAL_SEED}:oob_lot')) % 100) < 10)::TINYINT AS is_oob_lot
            FROM read_parquet('{bldg_geo_path}') g
            JOIN bldg_obs o ON g.building = o.building
        ) TO '{out_bldg_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """)
    print(f"    Saved enriched buildings table in {time.time() - t2:.1f}s")

    print("[3/4] Assembling full 2.72M MBQ Structural Causal Panel with 4 leak-free evaluation splits...")
    t3 = time.time()
    con.execute(f"""
        COPY (
            WITH base AS (
                SELECT
                    r.listing_id,
                    r.building,
                    r.split_unit,
                    r.label_unit,
                    r.unit_id,
                    r.neighbourhood,
                    b.boro_code,
                    b.boro,
                    b.bbl,
                    b.x_km,
                    b.y_km,
                    b.is_oob_lot,
                    -- Temporal fields
                    r.period,
                    extract(year FROM r.period)::SMALLINT AS year,
                    extract(month FROM r.period)::TINYINT AS month,
                    ((extract(year FROM r.period)::INT - 2014) * 12 + extract(month FROM r.period)::INT - 1)::SMALLINT AS month_idx,
                    (epoch(a.on_day::TIMESTAMP) / 86400.0 - 16071.0)::FLOAT AS day_since_2014,
                    extract(doy FROM coalesce(a.on_day, r.period))::SMALLINT AS doy,
                    a.on_day,
                    a.off_day,
                    -- Outcomes: asking price lifecycle (strictly distinguished in the SCM!)
                    r.asking_rent::FLOAT AS initial_ask,
                    r.latest_gross::FLOAT AS latest_gross,
                    r.latest_ask::FLOAT AS latest_net,
                    ln(r.asking_rent)::FLOAT AS log_initial_ask,
                    ln(r.latest_gross)::FLOAT AS log_latest_gross,
                    ln(r.latest_ask)::FLOAT AS log_latest_net,
                    (r.months_free IS NOT NULL AND r.months_free > 0)::TINYINT AS has_concession,
                    coalesce(r.months_free, 0.0)::FLOAT AS months_free,
                    coalesce(r.lease_term, 12.0)::FLOAT AS lease_term,
                    (r.latest_gross < r.asking_rent)::TINYINT AS had_price_cut,
                    (r.latest_gross > r.asking_rent)::TINYINT AS had_price_raise,
                    ln(r.latest_gross / r.asking_rent)::FLOAT AS log_ask_revision,
                    ln(r.latest_ask / r.latest_gross)::FLOAT AS log_concession_wedge,
                    a.days_on_market::INTEGER AS days_on_market,
                    a.status,
                    (a.status = 'RENTED')::TINYINT AS is_rented,
                    (a.status = 'DELISTED')::TINYINT AS is_delisted,
                    (a.status IN ('ACTIVE', 'IN_CONTRACT', 'TEMPORARILY_OFF_MARKET'))::TINYINT AS is_right_censored,
                    -- Core unit physical structure
                    r.bedrooms::TINYINT AS bedrooms,
                    r.bathrooms::FLOAT AS bathrooms,
                    coalesce(r.full_baths, floor(r.bathrooms)::BIGINT)::TINYINT AS full_baths,
                    coalesce(r.half_baths, CASE WHEN (r.bathrooms - floor(r.bathrooms)) >= 0.4 THEN 1 ELSE 0 END)::TINYINT AS half_baths,
                    r.square_feet::FLOAT AS square_feet,
                    (r.square_feet IS NOT NULL AND r.square_feet BETWEEN 150 AND 10000)::TINYINT AS has_sqft,
                    CASE WHEN r.square_feet BETWEEN 150 AND 10000 THEN ln(r.square_feet) END::FLOAT AS log_sqft,
                    p.room_count,
                    -- Floor information (best available physical/listed floor + total building floors)
                    coalesce(r.advertised_floor, r.listed_floor, r.label_derived_floor::DOUBLE)::FLOAT AS floor_num,
                    (coalesce(r.advertised_floor, r.listed_floor, r.label_derived_floor::DOUBLE) IS NOT NULL)::TINYINT AS has_floor,
                    r.floor_status,
                    coalesce(b.pluto_floors_clean, r.building_floor_count::DOUBLE)::FLOAT AS total_floors,
                    -- Listing-level / time-varying unit amenities & condition (coalesce guards SQL NULL OR FALSE -> NULL!)
                    coalesce(r.laundry_type = 'in_unit' OR p.feat_washer_dryer = 1 OR p.desc_in_unit_laundry = 1, false)::TINYINT AS in_unit_laundry,
                    coalesce(r.laundry_type = 'in_building' OR p.raw_amen_bldg_laundry = 1, false)::TINYINT AS in_bldg_laundry,
                    coalesce(p.feat_dishwasher = 1 OR p.desc_dishwasher = 1, false)::TINYINT AS dishwasher,
                    coalesce(r.hvac_type = 'central_ac' OR p.feat_central_ac = 1, false)::TINYINT AS central_ac,
                    p.feat_hardwood AS hardwood,
                    p.feat_fireplace AS fireplace,
                    p.feat_private_outdoor AS private_outdoor,
                    p.feat_balcony AS balcony,
                    p.feat_terrace AS terrace,
                    p.feat_private_garden AS private_garden,
                    p.feat_private_roof AS private_roof,
                    p.feat_patio AS patio,
                    p.feat_any_view AS has_view,
                    p.feat_view_park AS view_park,
                    p.feat_view_water AS view_water,
                    p.feat_view_skyline AS view_skyline,
                    p.feat_view_city AS view_city,
                    p.feat_view_garden AS view_garden,
                    p.desc_gut_renovated AS gut_renovated,
                    p.desc_newly_renovated AS newly_renovated,
                    p.desc_renovated AS renovated,
                    p.desc_duplex_triplex AS duplex_triplex,
                    p.desc_penthouse AS penthouse,
                    (p.feat_loft = 1 OR p.desc_loft = 1)::TINYINT AS is_loft,
                    p.desc_railroad AS railroad,
                    p.desc_basement_garden AS basement_garden,
                    p.desc_flex_conv AS flex_convertible,
                    p.desc_alcove AS alcove,
                    p.desc_high_ceilings AS high_ceilings,
                    p.desc_exposed_brick AS exposed_brick,
                    p.desc_no_fee AS no_fee_text,
                    p.desc_broker_fee AS broker_fee_text,
                    p.desc_rent_stabilized AS rent_stabilized_text,
                    p.desc_income_restricted AS income_restricted_text,
                    -- Raw listing-level building amenity flags (preserved for single-listing OOB tests!)
                    p.raw_amen_elevator,
                    p.raw_amen_doorman,
                    p.raw_amen_gym,
                    p.raw_amen_roof_deck,
                    p.raw_amen_shared_outdoor,
                    p.source_type,
                    p.n_price_changes,
                    p.desc_len,
                    -- Building structural & urban covariates (joined from enriched building table)
                    b.bldg_elevator,
                    b.bldg_doorman_full,
                    b.bldg_doorman_virtual,
                    b.bldg_concierge,
                    b.bldg_gym,
                    b.bldg_pool,
                    b.bldg_roof_deck,
                    b.bldg_shared_outdoor,
                    b.bldg_laundry,
                    b.bldg_live_in_super,
                    b.bldg_parking,
                    b.bldg_package_room,
                    b.bldg_bike_room,
                    b.year_built,
                    b.last_alter_year,
                    b.pluto_units_res,
                    b.pluto_bldg_class_prefix,
                    b.pluto_bldg_class,
                    b.pluto_flood_zone,
                    b.pluto_school_dist,
                    b.height_roof_ft,
                    b.avg_floor_height_ft,
                    b.res_area_per_unit,
                    b.retail_share,
                    b.has_ground_retail,
                    b.lot_coverage,
                    b.in_historic_district,
                    b.is_individual_landmark,
                    b.hd_signed_dist_m,
                    b.statutory_rs_eligible,
                    b.rs_share_2018_mn,
                    b.rs_share_2024_mn,
                    b.bldg_rs_text_share,
                    b.bldg_income_restricted_share,
                    b.pre_fare_n,
                    b.pre_fare_nofee_desc_share,
                    b.pre_fare_feed_share,
                    b.pre_fare_nofee_combined_share,
                    -- Geospatial & transit causal exposures
                    b.dist_midtown_km,
                    b.dist_fidi_km,
                    b.dist_cbd_km,
                    b.dist_subway_km,
                    b.subway_routes_400m,
                    b.subway_routes_800m,
                    b.dist_subway_pre_sas_km,
                    b.sas_dist_reduction_km,
                    b.dist_sas_station_km,
                    b.dist_elevated_station_m,
                    b.dist_elevated_track_m,
                    b.gtfs_midtown_min,
                    b.gtfs_fidi_min,
                    b.gtfs_cbd_min,
                    b.dist_central_park_km,
                    b.dist_prospect_park_km,
                    b.dist_major_park_km,
                    b.dist_any_park_km,
                    b.dist_river_park_km,
                    b.major_park_front_50m,
                    b.any_park_front_50m,
                    b.dist_waterfront_km,
                    b.dist_through_truck_m,
                    b.dist_local_truck_m,
                    b.on_through_truck_35m,
                    b.on_local_truck_35m,
                    b.log_jobs_access_3km_2019,
                    b.log_jobs_access_3km_2023,
                    b.log_jobs_access_1km_2019,
                    b.jobs_growth_19_23,
                    -- Unit episode sequence metadata for panel splits & event studies
                    count(*) OVER (PARTITION BY r.split_unit) AS unit_n_obs,
                    row_number() OVER (PARTITION BY r.split_unit ORDER BY r.period, a.on_day, r.listing_id) AS unit_obs_rank,
                    min(r.period) OVER (PARTITION BY r.split_unit) AS unit_first_period,
                    max(r.period) OVER (PARTITION BY r.split_unit) AS unit_last_period,
                    b.bldg_n_units_obs
                FROM read_parquet('{RAW_ROWS_PATH}') r
                JOIN read_parquet('{out_bldg_path}') b ON r.building = b.building
                JOIN read_parquet('{RAW_ADS_PATH}') a ON r.listing_id = a.listing_id
                JOIN read_parquet('{tmp_parsed_path}') p ON r.listing_id = p.listing_id
            ),
            with_splits AS (
                SELECT
                    *,
                    -- Split 1: Out-of-time 2026 forward holdout
                    (period >= DATE '2026-01-01')::TINYINT AS is_oot_2026,
                    -- Split 3: Out-of-unit within seen buildings (10% of units in non-OOB buildings with >=2 units)
                    (is_oob_lot = 0 AND bldg_n_units_obs >= 2
                     AND (abs(hash(split_unit || ':{GLOBAL_SEED}:oou_unit')) % 100) < 10)::TINYINT AS is_oou_within_bldg
                FROM base
            )
            SELECT
                *,
                -- Split 4: Within-unit future holdout (latest obs of multi-obs seen unit, period >= 2024-01-01, prior obs >= 180d earlier)
                (is_oob_lot = 0 AND is_oou_within_bldg = 0 AND unit_n_obs >= 2
                 AND unit_obs_rank = unit_n_obs
                 AND period >= DATE '2024-01-01'
                 AND datediff('day', unit_first_period, period) >= 180
                 AND (abs(hash(split_unit || ':{GLOBAL_SEED}:wu_fut')) % 100) < 25)::TINYINT AS is_within_unit_future,
                -- Integer IDs for fast GPU indexing (contiguous 0..B-1 and 0..U-1)
                (dense_rank() OVER (ORDER BY building) - 1)::INTEGER AS bldg_idx,
                (dense_rank() OVER (ORDER BY split_unit) - 1)::INTEGER AS unit_idx,
                (dense_rank() OVER (ORDER BY neighbourhood) - 1)::SMALLINT AS hood_idx
            FROM with_splits
        ) TO '{out_panel_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """)
    print(f"    Saved master panel {out_panel_path} in {time.time() - t3:.1f}s")

    # Clean up temporary parsed records file
    if tmp_parsed_path.exists():
        tmp_parsed_path.unlink()

    print("[4/4] Running post-build data integrity & split audit...")
    summary = con.execute(f"""
        SELECT
            count(*) AS n_rows,
            count(DISTINCT bldg_idx) AS n_bldgs,
            count(DISTINCT unit_idx) AS n_units,
            count(DISTINCT hood_idx) AS n_hoods,
            sum(is_oot_2026) AS n_oot_2026,
            sum(is_oob_lot) AS n_oob_lot,
            sum(is_oou_within_bldg) AS n_oou,
            sum(is_within_unit_future) AS n_wu_fut,
            round(100*avg(bldg_elevator), 1) AS pct_elev,
            round(100*avg(in_unit_laundry), 1) AS pct_iu_laun,
            round(100*avg(dishwasher), 1) AS pct_dw,
            round(100*avg(central_ac), 1) AS pct_ac,
            round(100*avg(private_outdoor), 1) AS pct_priv_out,
            round(100*avg(renovated), 1) AS pct_renov,
            round(100*avg(no_fee_text), 1) AS pct_nofee_txt,
            round(100*avg(rent_stabilized_text), 1) AS pct_rs_txt,
            round(100*avg(income_restricted_text), 1) AS pct_inc_restr
        FROM read_parquet('{out_panel_path}')
    """).fetchone()
    cols = [
        "n_rows", "n_bldgs", "n_units", "n_hoods",
        "n_oot_2026", "n_oob_lot", "n_oou", "n_wu_fut",
        "pct_elev", "pct_iu_laun", "pct_dw", "pct_ac",
        "pct_priv_out", "pct_renov", "pct_nofee_txt", "pct_rs_txt", "pct_inc_restr",
    ]
    for k, v in zip(cols, summary):
        print(f"    {k:22s}: {v:,}" if isinstance(v, int) else f"    {k:22s}: {v}")
    sz_mb = out_panel_path.stat().st_size / 1e6
    print(f"    File size: {sz_mb:.1f} MB | Total build time: {time.time() - t0:.1f}s")
    return out_panel_path, out_bldg_path


if __name__ == "__main__":
    build_panel()
