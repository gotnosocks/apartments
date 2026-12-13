"""Strictly leak-free Unified MBQ v5 Panel Builder + Blind Dec 13 Prospective Arrival Batch.

Zero-leakage guarantees:
  - All dates normalized strictly in UTC (`TimeZone = 'UTC'`), matching `b0data` & `rent_scm`.
  - Text/record features extracted from the EARLIEST captured response per listing (`collected_at, response_id`).
  - Building amenity consensus (`asof_bldg_*`), unit size imputation (`asof_sqft`, `same_bed_first=True`),
    layout-change/range marks (`layrng`), attribute-change counts (`attr_changes`), lease phase,
    and unit-mean `bed_text_smaller` read ONLY strictly earlier days (`day_prev < day_i`) + own row
    (never future days, never target rents!).
  - Lagged nominal/RGB prior ask features read ONLY strictly released predecessors (`end_day + 7 < first_day`).
  - Static MapPLUTO alteration flags are strictly gated as-of (`alter_year <= listing_year`).
  - Verifies exact SHA-256 hashes of GPT's 81,050 Jul-Nov 2026 & 2,660 Fold-9 Masked-Building benchmarks
    and Gemini's exact 2,722,210-row MBQ universe.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE_ROOT / "frontier" / "src"))

from rentfrontier import b0bedtext, b0textflags  # noqa: E402

PIPELINE_DIR = Path("/data1/apartments/pipeline/datasets")
ROWS_DEC12 = PIPELINE_DIR / "rows-e6deb79ae55ebdd2.parquet"
ADS_DEC12 = PIPELINE_DIR / "ads-06d8226c85ba9323.parquet"
RECORDS_DEC12 = PIPELINE_DIR / "records-1b8bab22e813c4a6.parquet"

ROWS_DEC13 = PIPELINE_DIR / "rows-22a197588c1a90b0.parquet"
ADS_DEC13 = PIPELINE_DIR / "ads-aa75c486575ea04e.parquet"
RECORDS_DEC13 = PIPELINE_DIR / "records-65220ecd055c78f7.parquet"

V4_PANEL_PATH = WORKSPACE_ROOT / "scm_nyc" / "outputs" / "data" / "mbq_scm_panel_v4.parquet"
OUT_DIR = WORKSPACE_ROOT / "scm_nyc" / "outputs" / "v2"
OUT_PANEL_PATH = OUT_DIR / "mbq_unified_v5.parquet"
OUT_DEC13_PATH = OUT_DIR / "dec13_blind_arrivals.parquet"
OUT_AUDIT_PATH = OUT_DIR / "unified_v5_audit.json"

# Exact verified benchmark SHA-256 digests (sorted int64 listing_id bytes)
GPT_JUL_NOV_SHA256 = "e552c550199bfa38c763cac85c8e50bae07a583648d10a30e389714e9374ecc0"
GPT_FOLD9_SHA256 = "f79875f131cfe6404c37ada2355f6d45631b907b8c888c1f7eb3ed57d79db487"

# High-signal price-blind interior/space/finish cues (aligned with rent_scm/interior.py)
INTERIOR_CUES: dict[str, str] = {
    "house": r"\b(?:single[ -]?family|(?:private|entire|whole|full) (?:home|house|townhouse|brownstone|building)|stand[ -]?alone house)",
    "floor_through": r"\b(?:floor[ -]?(?:through|thru)|full[ -]floor|entire (?:[a-z]+ )?floor|whole (?:[a-z]+ )?floor)",
    "car": r"\b(?:driveway|private (?:car|parking|garage)|dedicated parking|parking (?:spot|space)|two[ -]car)",
    "yard": r"\b(?:back[ -]?yard|private (?:rear |outdoor )?(?:garden|yard|patio)|fenced[ -]in|garden access)",
    "terrace": r"\b(?:private (?:terrace|deck|outdoor|roof)|wrap[ -]?around (?:deck|terrace)|oversized terrace)",
    "stairs": r"\b(?:[3-9]|three|four|five|six|seven) flights?\b|\b(?:[4-9](?:th)?|fourth|fifth|sixth) floor walk",
    "entrance": r"\b(?:separate|private|own) (?:street )?(?:entrance|entry)",
    "cellar": r"\b(?:cellar|rec(?:reation)? (?:room|space)|lower (?:level|duplex)|finished basement)",
    "parlor": r"\b(?:parlo[u]?r (?:level|floor)|upper duplex|owners?['’]? duplex|maisonette)",
    "office": r"\b(?:home office|office space|den|alcove|bonus (?:room|space)|study|nursery|work from home|additional room)\b",
    "open": r"\b(?:open (?:plan|kitchen|floor plan|concept|layout)|great room)",
    "formal": r"\b(?:formal (?:living|dining)|separate dining|dining room|eat[ -]?in kitchen|entry foyer)",
    "bedroom_small": r"\b(?:twin[ -]size|full[ -]size(?:d)? bed|no living room|small (?:bedroom|second)|cozy (?:room|studio)|compact (?:studio|room))",
    "king": r"\bking[ -]?(?:size|bed|bedroom)|\bfits? (?:a )?king\b",
    "queen": r"\bqueen[ -]?(?:size|bed|bedroom)|\bfits? (?:a )?queen\b",
    "ensuite": r"\b(?:en[ -]?suite|primary suite|master suite|primary bedroom)",
    "classic": r"\b(?:classic (?:six|seven|eight|[6-8])|pre[ -]?war (?:detail|charm|elegance))",
    "ceiling": r"\b(?:(?:double|extra|soaring|loft)[ -](?:height|high|like|ceiling)|1[1-9][ -]?(?:foot|ft|['’])|beamed ceiling)",
    "glass": r"\b(?:floor[ -]to[ -]ceiling (?:glass|windows)|walls? of (?:glass|windows)|curtain wall|wall[ -]to[ -]wall windows)",
    "corner": r"\b(?:corner (?:unit|apartment|living|residence)|dual exposure|double exposure|triple exposure|three exposures?)",
    "light": r"\b(?:sunny|bright|sunlight|natural light|sun[ -](?:drenched|filled|flooded)|southern exposure)",
    "brick": r"\b(?:exposed brick|original detail|decorative fireplace|crown moldings?|wainscoting)",
    "closet": r"\b(?:walk[ -]?in closets?|custom closets?|dressing room|built[ -]?in closets?)",
    "appliance": r"\b(?:sub[ -]?zero|miele|viking|gaggenau|wolf (?:range|stove|oven)|bertazzoni|lacanche|thermador|fisher (?:and|&) paykel|liebherr)\b",
    "chef": r"\b(?:chef['’]?s|gourmet|custom (?:kitchen|cabinet)|integrated appliances|wine (?:fridge|cooler|refrigerator)|vented hood)",
    "island": r"\b(?:breakfast bar|kitchen island|center island|waterfall island|island kitchen)",
    "stone": r"\b(?:marble|quartz|caesarstone|carrera|carrara|calacatta|granite)",
    "spa": r"\b(?:rain(?:fall)? shower|spa[ -]like|soaking tub|steam shower|heated floors?|radiant heat|double vanity|soaker tub)",
    "custom": r"\b(?:bespoke|white oak|herringbone|designer finishes|designer fixtures|architect[ -]designed|wide[ -]plank|custom millwork)",
    "new_cond": r"\b(?:never (?:been )?lived in|first (?:to|one to) (?:live|occupy)|brand[ -]new (?:construction|building|development)|newly constructed|ground[ -]up)",
    "fixer": r"\b(?:as[ -]is|original condition|needs work|dated (?:kitchen|bath)|no stove|no oven|kitchenette|mini[ -]fridge)",
    "private_lift": r"\b(?:key(?:ed)?[ -]?(?:elevator|lift)|private elevator|elevator opens|direct elevator)",
    "heat_incl": r"\b(?:heat(?: and| &)?(?: hot)? water(?: is| are)? included|includes? heat(?: and| &)?(?: hot)? water|free heat)\b",
}

# Narrow advertised income-ceiling program marker (aligned with rent_scm/program.py)
PROGRAM_POS = (
    r"\b(?:income[ -]*(?:restrict|cap|limit|ceiling|eligib|based (?:housing|rent|apt|unit|program|apartment)|bracket|maximum)"
    r"|(?:max(?:imum)?\.?|upper) (?:allowable |permitted |gross |total |annual |combined |household |family )*income\b"
    r"|(?:income|earnings) (?:may not|cannot|can not|must not|not to|must be (?:below|under)) (?:exceed|be over|be above)?"
    r"|area median income|ami (?:unit|income|limit|bracket|band|apartment)"
    r"|(?:nyc )?housing (?:lottery|connect)|affordable housing (?:unit|program|lottery|eligib|initiative|application|apartment)"
    r"|hpd (?:special |affordable |household )?income|mitchell[ -]lama|inclusionary housing)"
)
PROGRAM_NEG = r"\b(?:no|without|not an|not|not subject to|no maximum) (?:any )?(?:income[ -]*(?:restrict|cap|limit|ceiling|maximum)|maximum income)"

# Explicit affirmative rent-stabilized language (for RGB mechanism check)
RS_POS = r"\brent[ -]*stabili[sz](?:ed|ation)\b"
RS_NEG = r"\b(?:not|non|no longer|never|un)[ -]*rent[ -]*stabili[sz]"

AREA_RE = r"(?:^|[\s(])([1-9][0-9]{2}|[1-9],?[0-9]{3})\s*(?:sf|sq(?:uare)?[. ]*(?:ft|feet))\b"

# NYC RGB 1-Year Guideline Orders 54-58 (effective Oct 1 each year)
RGB_SCHEDULE = {2022: 325, 2023: 300, 2024: 275, 2025: 300, 2026: 0}


def _sha256_i64_sorted(arr: np.ndarray) -> str:
    return hashlib.sha256(np.sort(np.asarray(arr, dtype=np.int64)).tobytes()).hexdigest()


def _parse_text_batch(args: tuple[list[str], list[float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Worker: run exact rentfrontier `b0bedtext` + `b0textflags` on a batch of earliest descriptions."""
    texts, beds = args
    n = len(texts)
    bed_fewer = np.zeros(n, dtype=np.int8)
    bed_more = np.zeros(n, dtype=np.int8)
    bed_flex = np.zeros(n, dtype=np.int8)
    desc_known = np.zeros(n, dtype=np.int8)
    inc_v2 = np.zeros(n, dtype=np.int8)
    shr_v2 = np.zeros(n, dtype=np.int8)

    bed_read = b0bedtext.read
    bed_code = b0bedtext.code
    tf_flags = b0textflags.flags
    min_len = 20

    for i, (txt, b) in enumerate(zip(texts, beds)):
        if not txt or len(txt) <= min_len:
            continue
        k, iv2, sv2 = tf_flags(txt)
        desc_known[i] = 1 if k else 0
        inc_v2[i] = 1 if iv2 else 0
        shr_v2[i] = 1 if sv2 else 0
        if b == b:  # finite
            own, flex, found = bed_read(txt)
            c = bed_code(own, flex, found, float(b))
            bed_fewer[i] = 1 if c["bed_text_fewer"] else 0
            bed_more[i] = 1 if c["bed_text_more"] else 0
            bed_flex[i] = 1 if c["bed_flex_at"] else 0
    return bed_fewer, bed_more, bed_flex, desc_known, inc_v2, shr_v2


def _extract_earliest_record_features(
    records_path: Path,
    ids_parquet_path: Path,
    out_path: Path,
    tmp_dir: Path,
) -> None:
    """Extract earliest-captured structured metadata, interior cues, program/RS flags, and exact b0bedtext/b0textflags."""
    t0 = time.time()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(
        config={
            "TimeZone": "UTC",
            "memory_limit": "4GB",
            "threads": 6,
            "preserve_insertion_order": False,
            "temp_directory": str(tmp_dir),
        }
    )

    duck_feats_path = tmp_dir / "duck_earliest_feats.parquet"
    texts_tmp_path = tmp_dir / "earliest_texts_tmp.parquet"

    if not (duck_feats_path.exists() and texts_tmp_path.exists()):
        # Step 1: Select exact earliest captured key per listing_id WITHOUT touching JSON blobs!
        con.execute(f"""
            CREATE TEMP TABLE earliest_keys AS
            SELECT listing_id, collected_at, response_id, record_sha256
            FROM (
                SELECT rec.listing_id, rec.collected_at, rec.response_id, rec.record_sha256,
                       row_number() OVER (
                           PARTITION BY rec.listing_id
                           ORDER BY rec.collected_at ASC, rec.response_id ASC, rec.record_sha256 ASC
                       ) AS rn
                FROM read_parquet('{records_path}') rec
                SEMI JOIN read_parquet('{ids_parquet_path}') ids ON rec.listing_id = ids.listing_id
                WHERE rec.listing_type = 'rental'
            )
            WHERE rn = 1;
        """)
        n_keys = con.execute("SELECT count(*) FROM earliest_keys").fetchone()[0]
        print(f"  [records] Selected {n_keys:,} earliest record keys in {time.time() - t0:.1f}s", flush=True)

        # Step 2: Single streaming pass extracting DuckDB-native cues + writing compact temp table for Python b0bedtext/b0textflags
        cue_sql = ",\n                    ".join(
            f"regexp_matches(txt, '{pat.replace(chr(39), chr(39)*2)}')::TINYINT AS space_{nm}"
            for nm, pat in INTERIOR_CUES.items()
        )
        prog_pos_sql = PROGRAM_POS.replace("'", "''")
        prog_neg_sql = PROGRAM_NEG.replace("'", "''")
        rs_pos_sql = RS_POS.replace("'", "''")
        rs_neg_sql = RS_NEG.replace("'", "''")
        area_sql = AREA_RE.replace("'", "''")

        con.execute(f"""
            COPY (
                WITH raw AS (
                    SELECT
                        rec.listing_id::BIGINT AS listing_id,
                        to_timestamp(rec.collected_at)::DATE AS first_captured_day,
                        coalesce(json_extract_string(rec.raw_listing_json, '$.description'), '') AS desc_raw,
                        lower(coalesce(json_extract_string(rec.raw_listing_json, '$.description'), '')) AS txt,
                        coalesce(json_array_length(json_extract(rec.raw_listing_json, '$.media.photos')), 0)::SMALLINT AS n_photos,
                        (coalesce(json_array_length(json_extract(rec.raw_listing_json, '$.media.floorPlans')), 0) > 0)::TINYINT AS has_floorplan,
                        (coalesce(json_array_length(json_extract(rec.raw_listing_json, '$.media.videos')), 0) > 0)::TINYINT AS has_video,
                        (coalesce(json_array_length(json_extract(rec.raw_listing_json, '$.media.tour3dUrls')), 0) > 0)::TINYINT AS has_tour3d,
                        coalesce(CAST(json_extract(rec.raw_listing_json, '$.propertyDetails.features.list') AS VARCHAR), '') AS feat_str,
                        coalesce(CAST(json_extract(rec.raw_listing_json, '$.propertyDetails.amenities.list') AS VARCHAR), '') AS amen_str
                    FROM read_parquet('{records_path}') rec
                    SEMI JOIN earliest_keys k
                      ON rec.listing_id = k.listing_id
                     AND rec.collected_at = k.collected_at
                     AND rec.response_id = k.response_id
                     AND rec.record_sha256 = k.record_sha256
                    WHERE rec.listing_type = 'rental'
                )
                SELECT
                    listing_id,
                    first_captured_day,
                    n_photos,
                    has_floorplan,
                    has_video,
                    has_tour3d,
                    (len(feat_str) <= 2)::TINYINT AS features_unstated,
                    (len(amen_str) <= 2)::TINYINT AS amenities_unstated,
                    try_cast(replace(regexp_extract(txt, '{area_sql}', 1), ',', '') AS SMALLINT) AS space_area,
                    (regexp_matches(txt, '{prog_pos_sql}') AND NOT regexp_matches(txt, '{prog_neg_sql}'))::TINYINT AS program_ceiling,
                    (regexp_matches(txt, '{rs_pos_sql}') AND NOT regexp_matches(txt, '{rs_neg_sql}'))::TINYINT AS rs_affirm_text,
                    {cue_sql}
                FROM raw
            ) TO '{duck_feats_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)
        print(f"  [records] Extracted 33 interior cues + media/program/RS flags in {time.time() - t0:.1f}s", flush=True)

        con.execute(f"""
            COPY (
                SELECT
                    rec.listing_id::BIGINT AS listing_id,
                    ids.bedrooms::FLOAT AS bedrooms,
                    coalesce(json_extract_string(rec.raw_listing_json, '$.description'), '') AS desc_raw
                FROM read_parquet('{records_path}') rec
                SEMI JOIN earliest_keys k
                  ON rec.listing_id = k.listing_id
                 AND rec.collected_at = k.collected_at
                 AND rec.response_id = k.response_id
                 AND rec.record_sha256 = k.record_sha256
                JOIN read_parquet('{ids_parquet_path}') ids ON rec.listing_id = ids.listing_id
                WHERE rec.listing_type = 'rental'
            ) TO '{texts_tmp_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)
    else:
        print("  [records] Reusing cached duck_earliest_feats.parquet & earliest_texts_tmp.parquet", flush=True)
    con.close()

    # Step 3: Run exact rentfrontier b0bedtext + b0textflags in parallel batches over earliest descriptions
    t_bt = time.time()

    pf = pq.ParquetFile(texts_tmp_path)
    out_lids: list[np.ndarray] = []
    out_bf, out_bm, out_bfl, out_dk, out_iv2, out_sv2 = [], [], [], [], [], []
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    batch_size = 25000

    with mp.Pool(processes=n_workers) as pool:
        chunk_buf: list[tuple[np.ndarray, list[str], list[float]]] = []
        for batch in pf.iter_batches(batch_size=batch_size, columns=["listing_id", "bedrooms", "desc_raw"]):
            lids = batch.column(0).to_numpy(zero_copy_only=False).astype(np.int64)
            beds = batch.column(1).to_numpy(zero_copy_only=False).astype(np.float64).tolist()
            txts = batch.column(2).to_pylist()
            chunk_buf.append((lids, txts, beds))
            if len(chunk_buf) >= n_workers * 2:
                res = pool.map(_parse_text_batch, [(t, b) for _, t, b in chunk_buf])
                for (l_arr, _, _), (bf, bm, bfl, dk, iv2, sv2) in zip(chunk_buf, res):
                    out_lids.append(l_arr)
                    out_bf.append(bf)
                    out_bm.append(bm)
                    out_bfl.append(bfl)
                    out_dk.append(dk)
                    out_iv2.append(iv2)
                    out_sv2.append(sv2)
                chunk_buf.clear()
        if chunk_buf:
            res = pool.map(_parse_text_batch, [(t, b) for _, t, b in chunk_buf])
            for (l_arr, _, _), (bf, bm, bfl, dk, iv2, sv2) in zip(chunk_buf, res):
                out_lids.append(l_arr)
                out_bf.append(bf)
                out_bm.append(bm)
                out_bfl.append(bfl)
                out_dk.append(dk)
                out_iv2.append(iv2)
                out_sv2.append(sv2)

    bt_tbl = pa.table({
        "listing_id": pa.array(np.concatenate(out_lids), type=pa.int64()),
        "bed_text_fewer": pa.array(np.concatenate(out_bf), type=pa.int8()),
        "bed_text_more": pa.array(np.concatenate(out_bm), type=pa.int8()),
        "bed_flex_at": pa.array(np.concatenate(out_bfl), type=pa.int8()),
        "bed_text_smaller": pa.array(np.maximum(np.concatenate(out_bf), np.concatenate(out_bfl)), type=pa.int8()),
        "description_known_v2": pa.array(np.concatenate(out_dk), type=pa.int8()),
        "income_restricted_v2": pa.array(np.concatenate(out_iv2), type=pa.int8()),
        "shared_space_v2": pa.array(np.concatenate(out_sv2), type=pa.int8()),
    })
    bt_path = tmp_dir / "bedtext_textflags_v2.parquet"
    pq.write_table(bt_tbl, bt_path, compression="zstd")
    texts_tmp_path.unlink(missing_ok=True)
    print(f"  [records] Computed exact b0bedtext + b0textflags_v2 in {time.time() - t_bt:.1f}s", flush=True)

    # Join duck_feats + bt_path cleanly
    con2 = duckdb.connect(config={"TimeZone": "UTC", "memory_limit": "3GB", "threads": 6})
    con2.execute(f"""
        COPY (
            SELECT d.*, b.* EXCLUDE (listing_id)
            FROM read_parquet('{duck_feats_path}') d
            LEFT JOIN read_parquet('{bt_path}') b USING (listing_id)
        ) TO '{out_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """)
    con2.close()
    duck_feats_path.unlink(missing_ok=True)
    bt_path.unlink(missing_ok=True)


def _compute_strictly_asof_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly leak-free as-of features (`day_prev < day_i`, NEVER reading future days or target rents!).

    Computes:
      1. `asof_bldg_*` (14 strictly causal building amenity consensus indicators, replacing future-leaking all-time means!)
      2. `asof_sqft`, `asof_size_source`, `asof_size_imputed`, `asof_size_unknown`, `asof_log_size_rel`, `asof_large_01br`
         using exact `sizefill.asof_size(..., same_bed_first=True)` hierarchy (`own -> unit same-bed -> line -> unit other -> bldg`)
      3. `layrng` 8 exact layout-change & range marks (`beds_up_prev`, `beds_down_prev`, `baths_up_prev`, `baths_down_prev`,
         `beds_above_low`, `beds_below_high`, `baths_above_low`, `baths_below_high`, `changed_counts`)
      4. `lease_phase` (0=none, 1=<2m, 2=2-6m, 3=6-10m, 4=10-13m, 5=13-24m, 6=24m+) & `days_since_prev_unit`
      5. `attr_changes_cnt` (0, 1, 2, 3+ changed binary unit/ad traits since strictly earlier unit ad)
      6. `umean_bed_text_smaller` (strictly as-of unit mean including own row + strictly earlier days)
      7. `bldg_prev_n_same_bed` (strictly earlier building listings with same bedroom count)
      8. Strictly released (`end_day + 7 < first_day`) prior stable-layout unit gross ask for copy/RGB mechanism:
         `prev_avail_gross`, `prev_avail_gap_days`, `prev_avail_off5`, `prev_avail_rs_marked`, `rgb_eligible_1yr`, `rgb_rate_bp`
    """
    t0 = time.time()
    n = len(df)
    day_int = df["first_day_int"].to_numpy(dtype=np.int32)
    bldg = df["bldg_idx"].to_numpy(dtype=np.int64)
    line = df["line_idx"].to_numpy(dtype=np.int64)
    uid = df["unit_idx"].to_numpy(dtype=np.int64)
    whole_uid = df["whole_unit_idx"].to_numpy(dtype=np.int64)
    beds = df["bedrooms"].to_numpy(dtype=np.float64)
    baths_tot = (
        df["full_baths"].fillna(df["bathrooms"]).fillna(1.0).to_numpy(dtype=np.float64)
        + 0.5 * df["half_baths"].fillna(0.0).to_numpy(dtype=np.float64)
    )
    full_b = df["full_baths"].fillna(np.floor(df["bathrooms"].fillna(1.0))).to_numpy(dtype=np.float64)

    def _earlier_group_sum(keys: np.ndarray, vals: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact O(N log N) strictly-earlier-day (`day_prev < day_i`) sum & count per integer key."""
        ord_idx = np.lexsort((day_int, keys))
        k_s = keys[ord_idx]
        d_s = day_int[ord_idx]
        v_s = np.where(valid[ord_idx], vals[ord_idx], 0.0)
        c_s = valid[ord_idx].astype(np.float64)

        # Group-level cumulative sums, then shift across identical (key, day) boundaries so same-day rows NEVER leak!
        # Find starts of each (key, day) block
        new_kd = np.empty(n, dtype=bool)
        new_kd[0] = True
        new_kd[1:] = (k_s[1:] != k_s[:-1]) | (d_s[1:] != d_s[:-1])
        kd_starts = np.flatnonzero(new_kd)
        kd_k = k_s[kd_starts]

        # Sum v_s and c_s within each (key, day) block
        blk_v = np.add.reduceat(v_s, kd_starts)
        blk_c = np.add.reduceat(c_s, kd_starts)

        # Exclusive prefix sum within each key across blocks
        new_k_blk = np.empty(len(kd_starts), dtype=bool)
        new_k_blk[0] = True
        new_k_blk[1:] = kd_k[1:] != kd_k[:-1]
        k_blk_starts = np.flatnonzero(new_k_blk)

        # Compute cumulative sum inside each key group of blocks
        cs_v = np.cumsum(blk_v)
        cs_c = np.cumsum(blk_c)
        base_v = np.repeat(np.where(k_blk_starts > 0, cs_v[np.maximum(k_blk_starts - 1, 0)], 0.0), np.diff(np.append(k_blk_starts, len(kd_starts))))
        base_c = np.repeat(np.where(k_blk_starts > 0, cs_c[np.maximum(k_blk_starts - 1, 0)], 0.0), np.diff(np.append(k_blk_starts, len(kd_starts))))
        # Strictly earlier = inclusive cumsum minus current block
        excl_v_blk = (cs_v - base_v) - blk_v
        excl_c_blk = (cs_c - base_c) - blk_c

        blk_sizes = np.diff(np.append(kd_starts, n))
        excl_v_s = np.repeat(excl_v_blk, blk_sizes)
        excl_c_s = np.repeat(excl_c_blk, blk_sizes)

        out_v = np.empty(n, dtype=np.float64)
        out_c = np.empty(n, dtype=np.float64)
        out_v[ord_idx] = excl_v_s
        out_c[ord_idx] = excl_c_s
        return out_v, out_c

    out = pd.DataFrame(index=df.index)

    # 1. Strictly As-Of Building Amenity Consensus (own row + strictly earlier days in same building!)
    print("  [asof 1/6] Computing strictly causal as-of building amenity consensus...", flush=True)
    raw_el_stated = df["raw_amen_elevator"].fillna(0).to_numpy(dtype=np.float64)
    row_el = df["row_elevator_num"].to_numpy(dtype=np.float64)  # 1.0, 0.0, or NaN
    row_el_ok = np.isfinite(row_el)
    walkup_txt = df["space_stairs"].fillna(0).to_numpy(dtype=np.float64)
    ones = np.ones(n, dtype=bool)

    s_re, c_re = _earlier_group_sum(bldg, np.nan_to_num(row_el, nan=0.0), row_el_ok)
    s_ae, c_ae = _earlier_group_sum(bldg, raw_el_stated, ones)
    s_wu, c_wu = _earlier_group_sum(bldg, walkup_txt, ones)
    row_el_mean_asof = np.where(c_re + row_el_ok > 0, (s_re + np.where(row_el_ok, row_el, 0.0)) / np.maximum(c_re + row_el_ok, 1.0), np.nan)
    amen_el_mean_asof = (s_ae + raw_el_stated) / (c_ae + 1.0)
    wu_mean_asof = (s_wu + walkup_txt) / (c_wu + 1.0)
    pluto_d = (df["pluto_bldg_class_prefix"].fillna("") == "D").to_numpy()
    pluto_fl = df["total_floors"].fillna(0).to_numpy(dtype=np.float64)
    asof_elev = np.where(
        (amen_el_mean_asof >= 0.35) | (np.nan_to_num(row_el_mean_asof, nan=0.0) >= 0.50),
        1,
        np.where((pluto_d & (wu_mean_asof < 0.25)) | ((pluto_fl >= 7) & (wu_mean_asof < 0.15)), 1, 0),
    ).astype(np.int8)
    out["asof_bldg_elevator"] = asof_elev

    bldg_amen_specs = [
        ("asof_bldg_doorman_full", "raw_doorman_full", 0.25),
        ("asof_bldg_doorman_part", "raw_doorman_part", 0.25),
        ("asof_bldg_doorman_virtual", "raw_doorman_virtual", 0.25),
        ("asof_bldg_doorman_any", "raw_amen_doorman", 0.25),
        ("asof_bldg_gym", "raw_amen_gym", 0.25),
        ("asof_bldg_roof_deck", "raw_amen_roof_deck", 0.25),
        ("asof_bldg_shared_outdoor", "raw_amen_shared_outdoor", 0.25),
        ("asof_bldg_laundry", "in_bldg_laundry", 0.25),
        ("asof_bldg_rs_text_share", "rs_affirm_text", -1.0),
        ("asof_bldg_prog_ceil_share", "program_ceiling", -1.0),
        ("asof_bldg_inc_v2_share", "income_restricted_v2", -1.0),
    ]
    for dst_col, src_col, thr in bldg_amen_specs:
        v = df[src_col].fillna(0).to_numpy(dtype=np.float64)
        sv, cv = _earlier_group_sum(bldg, v, ones)
        mean_v = (sv + v) / (cv + 1.0)
        if thr < 0.0:
            out[dst_col] = mean_v.astype(np.float32)
        else:
            out[dst_col] = (mean_v >= thr).astype(np.int8)
    out["asof_bldg_doorman_virtual"] = ((out["asof_bldg_doorman_virtual"] == 1) & (out["asof_bldg_doorman_full"] == 0)).astype(np.int8)

    # Strictly earlier building same-bedroom listing count (for mark_thin_first_ad!)
    bed_clip = np.clip(np.round(np.nan_to_num(beds, nan=1.0)).astype(np.int64), 0, 5)
    bldg_bed_key = bldg * 8 + bed_clip
    _, prev_bb_cnt = _earlier_group_sum(bldg_bed_key, np.ones(n), ones)
    out["bldg_prev_n_same_bed"] = np.minimum(prev_bb_cnt, 32767).astype(np.int16)

    # 2. Strictly As-Of Size Imputation (`same_bed_first=True` matching `sizefill.py`!)
    print("  [asof 2/6] Computing exact same_bed_first as-of size imputation...", flush=True)
    raw_sq = df["square_feet"].to_numpy(dtype=np.float64)
    txt_sq = df["space_area"].to_numpy(dtype=np.float64)
    own_ok = np.isfinite(raw_sq) & (raw_sq >= 150.0) & (raw_sq <= 8000.0)
    txt_ok = (~own_ok) & np.isfinite(txt_sq) & (txt_sq >= 150.0) & (txt_sq <= 8000.0)
    lsq = np.where(own_ok, np.log(np.where(own_ok, raw_sq, 1.0)), np.nan)

    # Layer 1: unit same-bed strictly earlier
    u_bed_key = uid * 8 + bed_clip
    su_sb, cu_sb = _earlier_group_sum(u_bed_key, np.nan_to_num(lsq, nan=0.0), own_ok)
    fill_u_sb = np.where(cu_sb > 0, su_sb / np.maximum(cu_sb, 1.0), np.nan)

    # Layer 2: arch line (other units, same bed & full bath, strictly earlier) — strictly ZERO future lookahead!
    fb_clip = np.clip(np.round(np.nan_to_num(full_b, nan=1.0)).astype(np.int64), 0, 6)
    room_code = bed_clip * 8 + fb_clip
    has_line = line >= 0
    line_rm_key = np.where(has_line, line * 64 + room_code, -1 - np.arange(n, dtype=np.int64))
    sl_all, cl_all = _earlier_group_sum(line_rm_key, np.nan_to_num(lsq, nan=0.0), own_ok & has_line)
    # Also compute strictly as-of shared-line count (number of earlier OTHER-unit rows in same line_idx)
    line_key_any = np.where(has_line, line, -1 - np.arange(n, dtype=np.int64))
    _, cl_any_all = _earlier_group_sum(line_key_any, np.ones(n), has_line)
    _, cu_any_rows = _earlier_group_sum(uid, np.ones(n), ones)
    out["asof_line_prev_other_rows"] = np.where(has_line, np.maximum(cl_any_all - cu_any_rows, 0.0), 0.0).astype(np.int16)
    out["asof_has_shared_line"] = (out["asof_line_prev_other_rows"].to_numpy() > 0).astype(np.int8)
    # Subtract own unit's earlier observations so line fill strictly uses OTHER units!
    u_rm_key = uid * 64 + room_code
    su_rm, cu_rm = _earlier_group_sum(u_rm_key, np.nan_to_num(lsq, nan=0.0), own_ok)
    sl_oth = np.where(has_line, sl_all - su_rm, 0.0)
    cl_oth = np.where(has_line, cl_all - cu_rm, 0.0)
    fill_line = np.where(cl_oth > 0, sl_oth / np.maximum(cl_oth, 1.0), np.nan)

    # Layer 3: unit any-bed strictly earlier
    su_any, cu_any = _earlier_group_sum(uid, np.nan_to_num(lsq, nan=0.0), own_ok)
    fill_u_any = np.where(cu_any > 0, su_any / np.maximum(cu_any, 1.0), np.nan)

    # Layer 4: building other units same bed & full bath strictly earlier
    b_rm_key = bldg * 64 + room_code
    sb_all, cb_all = _earlier_group_sum(b_rm_key, np.nan_to_num(lsq, nan=0.0), own_ok)
    sb_oth = sb_all - su_rm
    cb_oth = cb_all - cu_rm
    fill_bldg = np.where(cb_oth > 0, sb_oth / np.maximum(cb_oth, 1.0), np.nan)

    # Cascade: 0=own, 1=unit_same_bed, 2=line, 3=unit_other_bed, 4=building, 5=text_area, 6=none
    asof_lsq = np.full(n, np.nan, dtype=np.float64)
    asof_src = np.full(n, 6, dtype=np.int8)
    for code_i, arr_i in [
        (0, lsq),
        (1, fill_u_sb),
        (2, fill_line),
        (3, fill_u_any),
        (4, fill_bldg),
        (5, np.where(txt_ok, np.log(np.where(txt_ok, txt_sq, 1.0)), np.nan)),
    ]:
        take = np.isnan(asof_lsq) & np.isfinite(arr_i)
        asof_lsq[take] = arr_i[take]
        asof_src[take] = code_i

    # Relative to bedroom median (computed on <=2025 training prefix to avoid any future distribution peek)
    ref_mask = (df["year"].to_numpy() <= 2025) & np.isfinite(asof_lsq)
    bed_med_lsq = {}
    for b_val in range(6):
        m = ref_mask & (bed_clip == b_val)
        bed_med_lsq[b_val] = float(np.median(asof_lsq[m])) if m.any() else math.log(750.0)
    med_vec = np.array([bed_med_lsq[int(b)] for b in bed_clip], dtype=np.float64)
    out["asof_sqft"] = np.where(np.isfinite(asof_lsq), np.exp(asof_lsq), np.nan).astype(np.float32)
    out["asof_size_source"] = asof_src
    out["asof_size_imputed"] = ((asof_src >= 1) & (asof_src <= 5)).astype(np.int8)
    out["asof_size_unknown"] = (asof_src == 6).astype(np.int8)
    out["asof_log_size_rel"] = np.where(np.isfinite(asof_lsq), np.clip(asof_lsq - med_vec, -1.5, 1.8), 0.0).astype(np.float32)
    out["asof_large_01br"] = ((bed_clip <= 1) & np.isfinite(asof_lsq) & (asof_lsq > math.log(1000.0))).astype(np.int8)

    # 3. Exact As-Of Unit Mean of `bed_text_smaller` (own + strictly earlier days)
    print("  [asof 3/6] Computing strictly as-of umean_bed_text_smaller...", flush=True)
    bts = df["bed_text_smaller"].fillna(0).to_numpy(dtype=np.float64)
    s_bts, c_bts = _earlier_group_sum(uid, bts, ones)
    out["umean_bed_text_smaller"] = ((s_bts + bts) / (c_bts + 1.0)).astype(np.float32)

    # 4. Strictly Earlier Unit Lease Phase + Layout Change/Range Marks (`layrng`) + `attr_changes`!
    print("  [asof 4/6] Computing lease_phase, layrng (8 cols), and attr_changes...", flush=True)
    # Sort by (whole_unit_idx, first_day_int, listing_id) for exact previous-day & cumulative min/max!
    lid_arr = df["listing_id"].to_numpy(dtype=np.int64)
    ord_w = np.lexsort((lid_arr, day_int, whole_uid))
    w_s = whole_uid[ord_w]
    d_s = day_int[ord_w]
    b_s = beds[ord_w]
    ba_s = baths_tot[ord_w]

    # Build day-level blocks per whole_unit so same-day listings never peek at each other!
    new_wd = np.empty(n, dtype=bool)
    new_wd[0] = True
    new_wd[1:] = (w_s[1:] != w_s[:-1]) | (d_s[1:] != d_s[:-1])
    wd_starts = np.flatnonzero(new_wd)
    wd_ends = np.append(wd_starts[1:], n)
    n_blk = len(wd_starts)
    wd_w = w_s[wd_starts]
    wd_d = d_s[wd_starts]

    # Per-block min/max/last of beds and baths
    blk_min_b = np.minimum.reduceat(np.where(np.isfinite(b_s), b_s, np.inf), wd_starts)
    blk_max_b = np.maximum.reduceat(np.where(np.isfinite(b_s), b_s, -np.inf), wd_starts)
    blk_min_ba = np.minimum.reduceat(np.where(np.isfinite(ba_s), ba_s, np.inf), wd_starts)
    blk_max_ba = np.maximum.reduceat(np.where(np.isfinite(ba_s), ba_s, -np.inf), wd_starts)
    blk_last_b = b_s[wd_ends - 1]
    blk_last_ba = ba_s[wd_ends - 1]

    # Scan across blocks in O(n_blk) pure numpy/loop-free or fast vector scan
    same_w_prev = np.zeros(n_blk, dtype=bool)
    same_w_prev[1:] = wd_w[1:] == wd_w[:-1]

    # Previous block day/beds/baths (strictly earlier day in same whole unit)
    prev_day_blk = np.where(same_w_prev, np.r_[0, wd_d[:-1]], -1)
    prev_b_blk = np.where(same_w_prev, np.r_[np.nan, blk_last_b[:-1]], np.nan)
    prev_ba_blk = np.where(same_w_prev, np.r_[np.nan, blk_last_ba[:-1]], np.nan)

    # Strictly earlier running min/max across blocks of same whole_unit (using pandas groupby cummin/cummax -> C speed!)
    blk_df = pd.DataFrame({
        "w": wd_w,
        "min_b": blk_min_b,
        "max_b": blk_max_b,
        "min_ba": blk_min_ba,
        "max_ba": blk_max_ba,
    })
    gb = blk_df.groupby("w", sort=False)
    # Shift by 1 within each group so strictly earlier!
    low_b_blk = gb["min_b"].cummin().groupby(blk_df["w"], sort=False).shift(1).to_numpy(dtype=np.float64)
    high_b_blk = gb["max_b"].cummax().groupby(blk_df["w"], sort=False).shift(1).to_numpy(dtype=np.float64)
    low_ba_blk = gb["min_ba"].cummin().groupby(blk_df["w"], sort=False).shift(1).to_numpy(dtype=np.float64)
    high_ba_blk = gb["max_ba"].cummax().groupby(blk_df["w"], sort=False).shift(1).to_numpy(dtype=np.float64)

    blk_lens = wd_ends - wd_starts
    prev_b_s = np.repeat(prev_b_blk, blk_lens)
    prev_ba_s = np.repeat(prev_ba_blk, blk_lens)
    low_b_s = np.repeat(low_b_blk, blk_lens)
    high_b_s = np.repeat(high_b_blk, blk_lens)
    low_ba_s = np.repeat(low_ba_blk, blk_lens)
    high_ba_s = np.repeat(high_ba_blk, blk_lens)

    def _unsort(arr_s: np.ndarray, dtype=np.int8) -> np.ndarray:
        res = np.empty(n, dtype=dtype)
        res[ord_w] = arr_s.astype(dtype)
        return res

    with np.errstate(invalid="ignore"):
        out["ad_beds_up_prev"] = _unsort(b_s > prev_b_s)
        out["ad_beds_down_prev"] = _unsort(b_s < prev_b_s)
        out["ad_baths_up_prev"] = _unsort(ba_s > prev_ba_s)
        out["ad_baths_down_prev"] = _unsort(ba_s < prev_ba_s)
        out["ad_beds_above_low"] = _unsort(b_s > low_b_s)
        out["ad_beds_below_high"] = _unsort(b_s < high_b_s)
        out["ad_baths_above_low"] = _unsort(ba_s > low_ba_s)
        out["ad_baths_below_high"] = _unsort(ba_s < high_ba_s)
        out["ad_changed_counts"] = np.maximum.reduce([
            out["ad_beds_up_prev"].to_numpy(),
            out["ad_beds_down_prev"].to_numpy(),
            out["ad_baths_up_prev"].to_numpy(),
            out["ad_baths_down_prev"].to_numpy(),
        ]).astype(np.int8)

    # Lease phase + attr_changes strictly on `unit_idx` (split_unit!)
    ord_u = np.lexsort((lid_arr, day_int, uid))
    u_s = uid[ord_u]
    du_s = day_int[ord_u]
    new_ud = np.empty(n, dtype=bool)
    new_ud[0] = True
    new_ud[1:] = (u_s[1:] != u_s[:-1]) | (du_s[1:] != du_s[:-1])
    ud_starts = np.flatnonzero(new_ud)
    ud_ends = np.append(ud_starts[1:], n)
    ud_u = u_s[ud_starts]
    ud_d = du_s[ud_starts]
    same_u_prev = np.zeros(len(ud_starts), dtype=bool)
    same_u_prev[1:] = ud_u[1:] == ud_u[:-1]
    prev_ud_blk = np.where(same_u_prev, np.r_[-99999, ud_d[:-1]], -99999)
    ud_lens = ud_ends - ud_starts
    prev_ud_s = np.repeat(prev_ud_blk, ud_lens)
    gap_u_s = np.where(prev_ud_s > -99990, du_s - prev_ud_s, -1)

    # Lease phases (exact rentfrontier bins: 0=none, 1=<2m, 2=2-6m, 3=6-10m, 4=10-13m[ref], 5=13-24m, 6=24m+)
    months_u = gap_u_s / 30.4375
    phase_s = np.where(
        gap_u_s < 0, 0,
        np.where(months_u < 2.0, 1,
        np.where(months_u < 6.0, 2,
        np.where(months_u < 10.0, 3,
        np.where(months_u < 13.0, 4,
        np.where(months_u < 24.0, 5, 6)))))
    ).astype(np.int8)

    days_since_u = np.empty(n, dtype=np.int32)
    days_since_u[ord_u] = gap_u_s.astype(np.int32)
    lease_phase = np.empty(n, dtype=np.int8)
    lease_phase[ord_u] = phase_s
    out["days_since_prev_unit"] = days_since_u
    out["lease_phase"] = lease_phase

    # `attr_changes_cnt`: number of binary unit/ad attributes that changed since strictly earlier ad of same unit!
    attr_cols = [
        "in_unit_laundry", "dishwasher", "central_ac", "balcony", "terrace",
        "private_garden", "fireplace", "hardwood", "view_water", "view_park",
        "gut_renovated", "newly_renovated", "desc_furnished", "desc_short_term",
        "bed_text_smaller", "income_restricted_v2",
    ]
    A_mat = np.column_stack([df[c].fillna(0).to_numpy(dtype=np.int8) for c in attr_cols])
    A_s = A_mat[ord_u]
    # Previous block's last row state
    A_blk_last = A_s[ud_ends - 1]
    A_prev_blk = np.zeros_like(A_blk_last)
    A_prev_blk[1:] = A_blk_last[:-1]
    A_prev_s = np.repeat(A_prev_blk, ud_lens, axis=0)
    has_prev_u_s = np.repeat(same_u_prev, ud_lens)
    diff_cnt_s = np.where(has_prev_u_s, np.sum(A_s != A_prev_s, axis=1), 0).astype(np.int8)
    attr_chg = np.empty(n, dtype=np.int8)
    attr_chg[ord_u] = np.minimum(diff_cnt_s, 3)
    out["attr_changes_cnt"] = attr_chg

    # 5. Strictly Released Prior Stable-Layout Unit Gross Ask (`end_day + 7 < first_day`) for Nominal Copy & RGB 1-Year Rule!
    print("  [asof 5/6] Computing strictly released prior stable-layout gross ask (copy & RGB 1-yr rule)...", flush=True)
    rel_int = df["release_day_int"].to_numpy(dtype=np.int32)  # end_day + 7 (or 999999 if open/unreleased)
    open_gross = df["opening_gross"].to_numpy(dtype=np.float64)
    rs_aff = (df["rs_affirm_text"].fillna(0).to_numpy(dtype=np.int8) == 1) & (df["program_ceiling"].fillna(0).to_numpy(dtype=np.int8) == 0)

    # Vectorized per-unit scan (sorted by uid, day_int, lid) — only units with >= 2 listings!
    u_starts = np.r_[0, np.flatnonzero(u_s[1:] != u_s[:-1]) + 1]
    u_ends = np.append(u_starts[1:], n)
    u_counts = u_ends - u_starts
    multi_idx = np.flatnonzero(u_counts >= 2)

    prev_gross_s = np.full(n, np.nan, dtype=np.float64)
    prev_gap_s = np.full(n, -1, dtype=np.int32)
    prev_rs_s = np.zeros(n, dtype=np.int8)
    prev_open_only_s = np.full(n, np.nan, dtype=np.float64)  # most recent earlier opening ask (always observable on first_day!)

    rel_s = rel_int[ord_u]
    og_s = open_gross[ord_u]
    bu_s = beds[ord_u]
    bau_s = baths_tot[ord_u]
    rsu_s = rs_aff[ord_u]

    for mi in multi_idx:
        st, en = int(u_starts[mi]), int(u_ends[mi])
        for j in range(st + 1, en):
            dj = du_s[j]
            bj = bu_s[j]
            baj = bau_s[j]
            # Walk backward to find most recent strictly earlier opening & strictly released stable-layout gross
            found_rel = False
            found_open = False
            for k in range(j - 1, st - 1, -1):
                if du_s[k] >= dj:
                    continue
                if not found_open:
                    prev_open_only_s[j] = og_s[k]
                    found_open = True
                if not found_rel and rel_s[k] < dj:
                    # Stable layout check (same beds and baths) and within 4 years (1461 days)
                    if (dj - du_s[k]) <= 1461 and (bu_s[k] == bj) and (bau_s[k] == baj):
                        prev_gross_s[j] = og_s[k]
                        prev_gap_s[j] = dj - du_s[k]
                        prev_rs_s[j] = 1 if rsu_s[k] else 0
                        found_rel = True
                if found_rel and found_open:
                    break

    prev_gross = np.empty(n, dtype=np.float64)
    prev_gross[ord_u] = prev_gross_s
    prev_gap = np.empty(n, dtype=np.int32)
    prev_gap[ord_u] = prev_gap_s
    prev_rs = np.empty(n, dtype=np.int8)
    prev_rs[ord_u] = prev_rs_s
    prev_open_only = np.empty(n, dtype=np.float64)
    prev_open_only[ord_u] = prev_open_only_s

    out["prev_avail_gross"] = prev_gross.astype(np.float32)
    out["prev_avail_gap_days"] = prev_gap
    out["prev_avail_off5"] = (
        np.isfinite(prev_gross) & ((np.round(np.nan_to_num(prev_gross, nan=0.0)).astype(np.int64) % 5) != 0)
    ).astype(np.int8)
    out["prev_avail_rs_marked"] = prev_rs
    out["prev_open_gross_any"] = prev_open_only.astype(np.float32)

    # Exact NYC RGB 1-Year eligibility & applicable order rate (bp)
    fdt = pd.to_datetime(df["first_day"])
    order_yr = (fdt.dt.year - (fdt.dt.month < 10).astype(int)).to_numpy(dtype=np.int32)
    rgb_bp = np.array([RGB_SCHEDULE.get(int(y), -1) for y in order_yr], dtype=np.int16)
    out["rgb_rate_bp"] = rgb_bp
    out["rgb_eligible_1yr"] = (
        np.isfinite(prev_gross)
        & (prev_gross >= 1200.0)
        & (prev_gap >= 305)
        & (prev_gap <= 425)
        & (rgb_bp >= 0)
    ).astype(np.int8)

    # 6. Strictly As-Of MapPLUTO alteration flags (gate alteration year <= listing year!)
    print("  [asof 6/6] Computing as-of gated PLUTO alteration indicators...", flush=True)
    ly = df["year"].to_numpy(dtype=np.int32)
    ay = df["major_alter_year"].fillna(0).to_numpy(dtype=np.int32)
    out["asof_has_major_alter"] = ((ay >= 1900) & (ay <= ly)).astype(np.int8)
    out["asof_alter_post2000"] = ((ay >= 2000) & (ay <= ly)).astype(np.int8)
    out["asof_alter_post2010"] = ((ay >= 2010) & (ay <= ly)).astype(np.int8)

    print(f"  [asof] Completed all strictly causal as-of features in {time.time() - t0:.1f}s", flush=True)
    return out


def build_unified_panel() -> dict[str, Any]:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = OUT_DIR / "_tmp_build"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Preparing canonical MBQ UTC core from Dec 12 export + v4 geospatial/PLUTO...", flush=True)
    con = duckdb.connect(
        config={
            "TimeZone": "UTC",
            "memory_limit": "5GB",
            "threads": 6,
            "preserve_insertion_order": False,
            "temp_directory": str(tmp_dir),
        }
    )

    ids_path = tmp_dir / "mbq_ids_beds.parquet"
    con.execute(f"""
        COPY (
            SELECT listing_id::BIGINT AS listing_id, bedrooms
            FROM read_parquet('{ROWS_DEC12}')
            WHERE split_part(regions[1], '-', 1) IN ('manhattan', 'brooklyn', 'queens')
        ) TO '{ids_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """)

    earliest_feats_path = tmp_dir / "earliest_record_feats_v5.parquet"
    if not earliest_feats_path.exists():
        print("[2/5] Extracting earliest-captured record features + exact b0bedtext/b0textflags_v2...", flush=True)
        _extract_earliest_record_features(RECORDS_DEC12, ids_path, earliest_feats_path, tmp_dir)
    else:
        print("[2/5] Reusing cached earliest_record_feats_v5.parquet...", flush=True)

    print("[3/5] Joining Dec 12 UTC core + v4 geospatial/PLUTO/splits + earliest record features...", flush=True)
    core_path = tmp_dir / "unified_core_pre_asof.parquet"
    con.execute(f"""
        COPY (
            WITH r AS (
                SELECT
                    listing_id::BIGINT AS listing_id,
                    building_id::BIGINT AS bid,
                    building,
                    split_unit,
                    regexp_replace(coalesce(split_unit, ''), '~[0-9]+$', '') AS whole_unit_key,
                    price_at::DATE AS first_day,
                    (price_at::DATE - DATE '2014-01-01')::INTEGER AS first_day_int,
                    extract(year FROM price_at::DATE)::SMALLINT AS year,
                    ((extract(year FROM price_at::DATE) - 2014) * 12 + extract(month FROM price_at::DATE) - 1)::SMALLINT AS month_idx,
                    floor((price_at::DATE - DATE '2013-12-02') / 7.0)::SMALLINT AS week_idx,
                    extract(doy FROM price_at::DATE)::SMALLINT AS doy,
                    split_part(regions[1], '-', 1) AS boro_full,
                    CASE split_part(regions[1], '-', 1)
                        WHEN 'manhattan' THEN 'MN'
                        WHEN 'brooklyn' THEN 'BK'
                        WHEN 'queens' THEN 'QN'
                    END AS boro,
                    split_part(regions[1], '-', 1) || '/' || coalesce(neighbourhood, 'Unknown') AS area,
                    asking_rent::DOUBLE AS opening_gross,
                    ln(asking_rent::DOUBLE) AS log_opening_gross,
                    latest_gross::DOUBLE AS latest_gross,
                    ln(latest_gross::DOUBLE) AS log_latest_gross,
                    latest_ask::DOUBLE AS latest_net,
                    ln(latest_ask::DOUBLE) AS log_latest_net,
                    bedrooms::FLOAT AS bedrooms,
                    bathrooms::FLOAT AS bathrooms,
                    full_baths::FLOAT AS full_baths,
                    half_baths::FLOAT AS half_baths,
                    square_feet::FLOAT AS square_feet,
                    CASE WHEN elevator IS TRUE THEN 1.0 WHEN elevator IS FALSE THEN 0.0 ELSE NULL END::FLOAT AS row_elevator_num,
                    (doorman_type = 'full_time')::TINYINT AS raw_doorman_full,
                    (doorman_type = 'part_time')::TINYINT AS raw_doorman_part,
                    (doorman_type = 'virtual')::TINYINT AS raw_doorman_virtual,
                    coalesce(months_free, 0.0)::FLOAT AS months_free,
                    lease_term::FLOAT AS lease_term,
                    (latest_ask < latest_gross - 0.5)::TINYINT AS has_concession,
                    (hash(building_id::BIGINT) % 10)::TINYINT AS fold_bid10
                FROM read_parquet('{ROWS_DEC12}')
                WHERE split_part(regions[1], '-', 1) IN ('manhattan', 'brooklyn', 'queens')
            ),
            a AS (
                SELECT
                    listing_id::BIGINT AS listing_id,
                    status,
                    (status IN ('ACTIVE', 'TEMPORARILY_OFF_MARKET'))::TINYINT AS is_open,
                    (status = 'DRAFT')::TINYINT AS is_draft,
                    CASE WHEN off_day >= first_day THEN off_day END AS end_day,
                    days_on_market::FLOAT AS days_on_market,
                    coalesce(furnished, false)::TINYINT AS desc_furnished,
                    coalesce(short_term, false)::TINYINT AS desc_short_term
                FROM read_parquet('{ADS_DEC12}')
                WHERE in_rows
            ),
            v4 AS (
                SELECT
                    CAST(listing_id AS BIGINT) AS listing_id,
                    bbl,
                    bldg_idx, line_idx, arch_line, unit_idx, hood_idx,
                    x_km, y_km,
                    pluto_bldg_class, pluto_bldg_class_prefix, pluto_zone_grp,
                    year_built, last_alter_year::SMALLINT AS major_alter_year,
                    pluto_units_res, total_floors, avg_floor_height_ft,
                    res_area_per_unit, lot_coverage, log_lotfront, bldg_depth_ratio,
                    log_bldg_footprint, log_builtfar, far_utilization, pluto_com_share,
                    pluto_is_corner_lot, pluto_is_detached, pluto_is_attached, pluto_irrlot,
                    pluto_has_basement, is_multi_bldg_complex, is_mn_avenue,
                    has_ground_retail, retail_share,
                    gtfs_midtown_min, gtfs_fidi_min, dist_subway_km,
                    subway_routes_400m, subway_routes_800m,
                    dist_subway_pre_sas_km, sas_dist_reduction_km, dist_sas_station_km,
                    dist_l_train_bk_km, dist_non_l_bk_km,
                    dist_major_park_km, dist_central_park_km, dist_prospect_park_km,
                    dist_waterfront_km, dist_elevated_track_m, dist_through_truck_m, dist_local_truck_m,
                    major_park_front_50m, any_park_front_50m, on_through_truck_35m, on_local_truck_35m,
                    in_historic_district, is_individual_landmark, hd_signed_dist_m, pluto_flood_zone,
                    log_jobs_access_3km_2019, jobs_growth_19_23,
                    sd_clean, dist_other_sd_km, nearest_other_sd, sd_border_pair,
                    pp_clean, street_corridor_id,
                    statutory_rs_eligible, rs_share_2018_mn, rs_share_2024_mn,
                    pre_fare_n, pre_fare_nofee_desc_share, pre_fare_feed_share, pre_fare_nofee_combined_share,
                    floor_num, penthouse, is_front_unit, is_rear_unit,
                    exp_north, exp_south, exp_east, exp_west, exp_multi_corner, has_exposure,
                    room_count, source_type,
                    raw_amen_elevator, raw_amen_doorman, raw_amen_gym, raw_amen_roof_deck, raw_amen_shared_outdoor,
                    in_unit_laundry, in_bldg_laundry, dishwasher, central_ac, hardwood, fireplace,
                    private_outdoor, balcony, terrace, private_garden, private_roof, patio,
                    view_park, view_water, view_skyline, view_city, view_garden,
                    gut_renovated, newly_renovated, renovated,
                    duplex_triplex, is_loft, railroad, basement_garden, flex_convertible,
                    alcove, high_ceilings, exposed_brick,
                    no_fee_text, broker_fee_text, rent_stabilized_text, income_restricted_text,
                    pet_not_allowed, pet_approval_req, hvac_mini_split, hvac_ptac,
                    desc_floor_through, desc_corner_unit, desc_walkin_closet, desc_keyed_elevator,
                    spatial_tile_id, is_oob_lot, is_oou_within_bldg, is_within_unit_future,
                    is_oob_spatial_block, is_oot_2026
                FROM read_parquet('{V4_PANEL_PATH}')
            ),
            joined AS (
                SELECT
                    r.*,
                    dense_rank() OVER (ORDER BY r.building, r.whole_unit_key)::INTEGER AS whole_unit_idx,
                    a.status, a.is_open, a.is_draft, a.end_day,
                    CASE
                        WHEN abs(r.latest_net - r.opening_gross) > 0.5 AND a.end_day IS NOT NULL THEN greatest(r.first_day, a.end_day)
                        ELSE r.first_day
                    END AS latest_day,
                    (CASE
                        WHEN abs(r.latest_net - r.opening_gross) > 0.5 AND a.end_day IS NOT NULL THEN greatest(r.first_day, a.end_day)
                        ELSE r.first_day
                    END - DATE '2014-01-01')::INTEGER AS latest_day_int,
                    CASE WHEN a.end_day IS NOT NULL THEN (a.end_day + INTERVAL 7 DAY)::DATE ELSE NULL END AS release_day,
                    CASE WHEN a.end_day IS NOT NULL THEN ((a.end_day + INTERVAL 7 DAY)::DATE - DATE '2014-01-01')::INTEGER ELSE 999999 END AS release_day_int,
                    a.days_on_market, a.desc_furnished, a.desc_short_term,
                    v4.* EXCLUDE (listing_id),
                    e.* EXCLUDE (listing_id)
                FROM r
                JOIN a USING (listing_id)
                JOIN v4 USING (listing_id)
                LEFT JOIN read_parquet('{earliest_feats_path}') e USING (listing_id)
            ),
            fold9_first AS (
                SELECT bid, min(first_day) AS f9_day
                FROM joined
                WHERE fold_bid10 = 9 AND first_day >= DATE '2026-07-01' AND first_day <= DATE '2026-11-30'
                GROUP BY bid
            ),
            fold8_first AS (
                SELECT bid, min(first_day) AS f8_day
                FROM joined
                WHERE fold_bid10 = 8 AND first_day >= DATE '2026-05-01' AND first_day <= DATE '2026-06-30'
                GROUP BY bid
            )
            SELECT
                j.*,
                (j.first_day >= DATE '2026-07-01' AND j.first_day <= DATE '2026-11-30')::TINYINT AS is_gpt_jul_nov_2026,
                (j.first_day >= DATE '2026-12-01')::TINYINT AS is_gpt_dec_2026,
                (j.fold_bid10 = 9 AND f9.f9_day IS NOT NULL AND j.first_day = f9.f9_day)::TINYINT AS is_gpt_fold9_test,
                (j.fold_bid10 = 8 AND f8.f8_day IS NOT NULL AND j.first_day = f8.f8_day)::TINYINT AS is_gpt_fold8_dev
            FROM joined j
            LEFT JOIN fold9_first f9 ON j.bid = f9.bid
            LEFT JOIN fold8_first f8 ON j.bid = f8.bid
            ORDER BY j.first_day, j.listing_id
        ) TO '{core_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """)
    con.close()
    print(f"  [join] Wrote unified_core_pre_asof.parquet in {time.time() - t0:.1f}s", flush=True)

    print("[4/5] Computing strictly causal as-of features & verifying exact benchmark hashes...", flush=True)
    # Read only needed columns for as-of computation to keep peak RAM < 4 GB!
    asof_need_cols = [
        "listing_id", "bid", "bldg_idx", "line_idx", "unit_idx", "whole_unit_idx",
        "first_day", "first_day_int", "release_day_int", "year",
        "opening_gross", "bedrooms", "bathrooms", "full_baths", "half_baths", "square_feet", "space_area",
        "row_elevator_num", "raw_amen_elevator", "space_stairs", "pluto_bldg_class_prefix", "total_floors",
        "raw_doorman_full", "raw_doorman_part", "raw_doorman_virtual", "raw_amen_doorman",
        "raw_amen_gym", "raw_amen_roof_deck", "raw_amen_shared_outdoor", "in_bldg_laundry",
        "in_unit_laundry", "dishwasher", "central_ac", "balcony", "terrace",
        "private_garden", "fireplace", "hardwood", "view_water", "view_park",
        "gut_renovated", "newly_renovated", "desc_furnished", "desc_short_term",
        "bed_text_smaller", "income_restricted_v2", "shared_space_v2", "program_ceiling", "rs_affirm_text",
        "major_alter_year",
        "is_gpt_jul_nov_2026", "is_gpt_fold9_test", "is_gpt_fold8_dev", "is_gpt_dec_2026",
    ]
    df_slim = pd.read_parquet(core_path, columns=asof_need_cols)
    assert len(df_slim) == 2_722_210, f"Expected 2,722,210 rows, got {len(df_slim)}"

    # Exact SHA-256 verification of GPT benchmark ID sets!
    jn_ids = df_slim.loc[df_slim["is_gpt_jul_nov_2026"] == 1, "listing_id"].to_numpy()
    f9_ids = df_slim.loc[df_slim["is_gpt_fold9_test"] == 1, "listing_id"].to_numpy()
    jn_sha = _sha256_i64_sorted(jn_ids)
    f9_sha = _sha256_i64_sorted(f9_ids)
    assert len(jn_ids) == 81_050 and jn_sha == GPT_JUL_NOV_SHA256, f"Jul-Nov mismatch: {len(jn_ids)} {jn_sha}"
    assert len(f9_ids) == 2_660 and f9_sha == GPT_FOLD9_SHA256, f"Fold-9 mismatch: {len(f9_ids)} {f9_sha}"
    print(f"  [verify] EXACT SHA-256 MATCH on Jul-Nov 2026 (81,050) and Fold-9 Transfer (2,660)!", flush=True)

    asof_df = _compute_strictly_asof_features(df_slim)
    asof_df["listing_id"] = df_slim["listing_id"].to_numpy(dtype=np.int64)
    asof_path = tmp_dir / "asof_features_v5.parquet"
    asof_df.to_parquet(asof_path, index=False, compression="zstd")

    # Summary audit stats
    audit: dict[str, Any] = {
        "n_rows": int(len(df_slim)),
        "n_buildings": int(df_slim["bid"].nunique()),
        "n_units": int(df_slim["unit_idx"].nunique()),
        "jul_nov_2026_n": int(len(jn_ids)),
        "jul_nov_2026_sha256": jn_sha,
        "fold9_test_n": int(len(f9_ids)),
        "fold9_test_sha256": f9_sha,
        "fold8_dev_n": int((df_slim["is_gpt_fold8_dev"] == 1).sum()),
        "dec_2026_n": int((df_slim["is_gpt_dec_2026"] == 1).sum()),
        "bed_text_smaller_n": int((df_slim["bed_text_smaller"] == 1).sum()),
        "income_restricted_v2_n": int((df_slim["income_restricted_v2"] == 1).sum()),
        "program_ceiling_n": int((df_slim["program_ceiling"] == 1).sum()),
        "shared_space_v2_n": int((df_slim["shared_space_v2"] == 1).sum()),
        "asof_size_source_counts": {str(k): int(v) for k, v in asof_df["asof_size_source"].value_counts().sort_index().items()},
        "lease_phase_counts": {str(k): int(v) for k, v in asof_df["lease_phase"].value_counts().sort_index().items()},
        "attr_changes_counts": {str(k): int(v) for k, v in asof_df["attr_changes_cnt"].value_counts().sort_index().items()},
        "rgb_eligible_1yr_n": int((asof_df["rgb_eligible_1yr"] == 1).sum()),
        "prev_avail_gross_n": int(asof_df["prev_avail_gross"].notna().sum()),
    }
    del df_slim, asof_df

    print("[5/5] Merging final mbq_unified_v5.parquet & building sealed Dec 13 blind arrival batch...", flush=True)
    con3 = duckdb.connect(
        config={
            "TimeZone": "UTC",
            "memory_limit": "4GB",
            "threads": 6,
            "preserve_insertion_order": False,
            "temp_directory": str(tmp_dir),
        }
    )
    con3.execute(f"""
        COPY (
            SELECT c.*, a.* EXCLUDE (listing_id)
            FROM read_parquet('{core_path}') c
            JOIN read_parquet('{asof_path}') a USING (listing_id)
            ORDER BY c.first_day, c.listing_id
        ) TO '{OUT_PANEL_PATH}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """)
    n_final = con3.execute(f"SELECT count(*) FROM read_parquet('{OUT_PANEL_PATH}')").fetchone()[0]
    assert n_final == 2_722_210

    # Build sealed Dec 13 prospective arrival batch (new MBQ listings absent from Dec 12 rows!)
    dec13_ids_path = tmp_dir / "dec13_new_ids.parquet"
    con3.execute(f"""
        COPY (
            SELECT r13.listing_id::BIGINT AS listing_id, r13.bedrooms::FLOAT AS bedrooms
            FROM read_parquet('{ROWS_DEC13}') r13
            ANTI JOIN read_parquet('{ROWS_DEC12}') r12 USING (listing_id)
            WHERE split_part(r13.regions[1], '-', 1) IN ('manhattan', 'brooklyn', 'queens')
        ) TO '{dec13_ids_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """)
    n_dec13_new = con3.execute(f"SELECT count(*) FROM read_parquet('{dec13_ids_path}')").fetchone()[0]
    dec13_rec_path = tmp_dir / "dec13_rec_feats.parquet"
    _extract_earliest_record_features(RECORDS_DEC13, dec13_ids_path, dec13_rec_path, tmp_dir / "dec13_tmp")

    con3.execute(f"""
        COPY (
            WITH new_r AS (
                SELECT
                    r13.listing_id::BIGINT AS listing_id,
                    r13.building_id::BIGINT AS bid,
                    r13.building,
                    r13.split_unit,
                    r13.price_at::DATE AS first_day,
                    (r13.price_at::DATE - DATE '2014-01-01')::INTEGER AS first_day_int,
                    split_part(r13.regions[1], '-', 1) AS boro_full,
                    CASE split_part(r13.regions[1], '-', 1)
                        WHEN 'manhattan' THEN 'MN'
                        WHEN 'brooklyn' THEN 'BK'
                        WHEN 'queens' THEN 'QN'
                    END AS boro,
                    split_part(r13.regions[1], '-', 1) || '/' || coalesce(r13.neighbourhood, 'Unknown') AS area,
                    r13.asking_rent::DOUBLE AS opening_gross,
                    ln(r13.asking_rent::DOUBLE) AS log_opening_gross,
                    r13.bedrooms::FLOAT AS bedrooms,
                    r13.bathrooms::FLOAT AS bathrooms,
                    r13.full_baths::FLOAT AS full_baths,
                    r13.half_baths::FLOAT AS half_baths,
                    r13.square_feet::FLOAT AS square_feet,
                    r13.listed_floor::FLOAT AS listed_floor,
                    r13.building_floor_count::FLOAT AS building_floor_count,
                    CASE WHEN r13.elevator IS TRUE THEN 1.0 WHEN r13.elevator IS FALSE THEN 0.0 ELSE NULL END::FLOAT AS row_elevator_num,
                    (r13.doorman_type = 'full_time')::TINYINT AS raw_doorman_full,
                    (r13.doorman_type = 'part_time')::TINYINT AS raw_doorman_part,
                    (r13.doorman_type = 'virtual')::TINYINT AS raw_doorman_virtual
                FROM read_parquet('{ROWS_DEC13}') r13
                ANTI JOIN read_parquet('{ROWS_DEC12}') r12 USING (listing_id)
                WHERE split_part(r13.regions[1], '-', 1) IN ('manhattan', 'brooklyn', 'queens')
            ),
            unit_map AS (
                SELECT split_unit, min(unit_idx) AS prior_unit_idx, count(DISTINCT unit_idx) AS n_u
                FROM read_parquet('{OUT_PANEL_PATH}')
                WHERE first_day < DATE '2026-12-12'
                GROUP BY split_unit
            ),
            bldg_map AS (
                SELECT bid, min(bldg_idx) AS prior_bldg_idx, any_value(x_km) AS x_km, any_value(y_km) AS y_km,
                       any_value(hood_idx) AS hood_idx, any_value(pluto_bldg_class) AS pluto_bldg_class,
                       any_value(year_built) AS year_built, any_value(total_floors) AS total_floors,
                       any_value(gtfs_midtown_min) AS gtfs_midtown_min
                FROM read_parquet('{OUT_PANEL_PATH}')
                WHERE first_day < DATE '2026-12-12'
                GROUP BY bid
            )
            SELECT
                nr.*,
                um.prior_unit_idx,
                bm.prior_bldg_idx, bm.x_km, bm.y_km, bm.hood_idx, bm.pluto_bldg_class,
                bm.year_built, bm.total_floors, bm.gtfs_midtown_min,
                e.* EXCLUDE (listing_id)
            FROM new_r nr
            LEFT JOIN unit_map um USING (split_unit)
            LEFT JOIN bldg_map bm USING (bid)
            LEFT JOIN read_parquet('{dec13_rec_path}') e USING (listing_id)
            ORDER BY nr.first_day, nr.listing_id
        ) TO '{OUT_DEC13_PATH}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """)
    dec13_stats = con3.execute(f"""
        SELECT count(*) AS n_all,
               count(*) FILTER (WHERE first_day = DATE '2026-12-12') AS n_dec12,
               count(*) FILTER (WHERE prior_bldg_idx IS NOT NULL) AS n_seen_bldg,
               count(*) FILTER (WHERE prior_unit_idx IS NOT NULL) AS n_seen_unit
        FROM read_parquet('{OUT_DEC13_PATH}')
    """).fetchone()
    con3.close()

    audit["dec13_blind_arrivals"] = {
        "n_all_new_mbq": int(dec13_stats[0]),
        "n_opened_dec12": int(dec13_stats[1]),
        "n_seen_bldg": int(dec13_stats[2]),
        "n_seen_unit": int(dec13_stats[3]),
    }
    audit["panel_size_mb"] = round(OUT_PANEL_PATH.stat().st_size / (1024 * 1024), 2)
    audit["wall_sec"] = round(time.time() - t0, 1)

    OUT_AUDIT_PATH.write_text(json.dumps(audit, indent=2) + "\n")
    # Clean up large temp files
    for p in (core_path, asof_path, ids_path, dec13_ids_path, dec13_rec_path):
        p.unlink(missing_ok=True)
    print(f"DONE! Built {OUT_PANEL_PATH} ({audit['panel_size_mb']} MB) in {audit['wall_sec']}s", flush=True)
    print(json.dumps(audit, indent=2))
    return audit


if __name__ == "__main__":
    build_unified_panel()
