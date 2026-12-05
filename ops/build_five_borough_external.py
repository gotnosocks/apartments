#!/usr/bin/env python3
"""Build 5-borough NYC external snapshots (registry, pluto, footprints, lpc) from the
local pipeline DuckDB database (`buildings.lots`, `city.pluto`, `city.footprints`,
`city.landmarks`), preserving every existing base-registry row unchanged.

Usage:
    .venv/bin/python ops/build_five_borough_external.py --tag 5boro
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import duckdb

EXTERNAL_ROOT = Path("/data1/apartments/external")
PIPELINE_DB = Path("/data1/apartments/pipeline/state/pipeline.duckdb")

PLUTO_COLS = (
    "bbl",
    "address",
    "version",
    "yearbuilt",
    "yearalter1",
    "yearalter2",
    "numfloors",
    "numbldgs",
    "unitsres",
    "unitstotal",
    "lotarea",
    "bldgarea",
    "resarea",
    "comarea",
    "retailarea",
    "lotfront",
    "lotdepth",
    "bldgfront",
    "bldgdepth",
    "bldgclass",
    "landuse",
    "landmark",
    "histdist",
    "zonedist1",
    "builtfar",
    "residfar",
    "proxcode",
    "irrlotcode",
    "lottype",
    "bsmtcode",
    "pfirm15_flag",
    "firm07_flag",
    "schooldist",
    "policeprct",
    "latitude",
    "longitude",
)
LPC_COLS = (
    "bbl",
    "bin_number",
    "lp_number",
    "lm_name",
    "lm_type",
    "hist_distr",
    "status",
    "last_actio",
    "most_curre",
    "desdate",
    "caldate",
)

_RING_RE = re.compile(r"\(([^()]+)\)")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=7", "HEAD"], text=True
        ).strip()
        return out or "nogit"
    except subprocess.SubprocessError:
        return "nogit"


def _newest(subdir: str, filename: str) -> Path:
    root = EXTERNAL_ROOT / subdir
    paths = sorted(root.glob(f"*/{filename}"), key=lambda p: p.stat().st_mtime)
    if not paths:
        raise SystemExit(f"no {filename} under {root}")
    return paths[-1]


def _parse_wkt_ring(ring_str: str) -> list[list[float]]:
    coords = []
    for pt in ring_str.split(","):
        parts = pt.strip().split()
        if len(parts) >= 2:
            coords.append([float(parts[0]), float(parts[1])])
    return coords


def _extract_paren_groups(text: str) -> list[str]:
    """Return top-level parenthesized substrings (without outer parens) from `text`."""
    groups: list[str] = []
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "(":
            if depth == 0:
                start = i + 1
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and start >= 0:
                groups.append(text[start:i])
                start = -1
    return groups


def _wkt_to_geojson(wkt: str | None) -> str | None:
    """Convert a WKT Polygon/MultiPolygon string into a GeoJSON MultiPolygon string,
    preserving separate polygon boundaries and interior holes."""
    if not wkt:
        return None
    s = wkt.strip()
    upper = s.upper()
    open_idx = s.find("(")
    if open_idx < 0:
        return None
    inner = s[open_idx + 1 : s.rfind(")")]
    polygons: list[list[list[list[float]]]] = []
    if upper.startswith("MULTIPOLYGON"):
        for poly_str in _extract_paren_groups(inner):
            rings = [
                r
                for r in (_parse_wkt_ring(g) for g in _extract_paren_groups(poly_str))
                if r
            ]
            if rings:
                polygons.append(rings)
    elif upper.startswith("POLYGON"):
        rings = [
            r for r in (_parse_wkt_ring(g) for g in _extract_paren_groups(inner)) if r
        ]
        if rings:
            polygons.append(rings)
    else:
        rings = [r for r in (_parse_wkt_ring(g) for g in _RING_RE.findall(s)) if r]
        if rings:
            polygons.append(rings)
    if not polygons:
        return None
    return json.dumps({"type": "MultiPolygon", "coordinates": polygons})


def build_registry(
    con: duckdb.DuckDBPyConnection, base_reg: Path, out_dir: Path
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pq = out_dir / "registry.parquet"
    tmp_pq = out_dir / "registry.parquet.tmp"
    q_base = str(base_reg).replace("'", "''")
    q_tmp = str(tmp_pq).replace("'", "''")
    con.execute(
        f"""
        COPY (
            WITH base AS (
                SELECT * FROM read_parquet('{q_base}')
            ),
            base_located AS (
                SELECT building FROM base WHERE method <> 'none' AND bbl IS NOT NULL
            ),
            pipe AS (
                SELECT
                    r.slug AS building,
                    'pipeline_' || coalesce(l.link, 'none') AS method,
                    r.street AS query,
                    r.street AS label,
                    l.bbl::VARCHAR AS bbl,
                    l.bin::VARCHAR AS bin,
                    l.pluto_release::VARCHAR AS pad_version,
                    r.latitude::DOUBLE AS latitude,
                    r.longitude::DOUBLE AS longitude,
                    coalesce(l.footprint_metres, 0.0)::DOUBLE AS distance_m,
                    row_number() OVER (
                        PARTITION BY r.slug
                        ORDER BY (l.bbl IS NOT NULL) DESC, l.footprint_metres ASC NULLS LAST
                    ) AS rn
                FROM buildings.latest_record r
                LEFT JOIN buildings.lots l USING (building_id)
                WHERE r.slug IS NOT NULL
                  AND l.bbl IS NOT NULL
                  AND left(l.bbl::VARCHAR, 1) IN ('1', '2', '3', '4', '5')
                  AND r.latitude IS NOT NULL
                  AND r.longitude IS NOT NULL
            ),
            added AS (
                SELECT building, method, query, label, bbl, bin, pad_version,
                       latitude, longitude, distance_m
                FROM pipe
                WHERE rn = 1 AND building NOT IN (SELECT building FROM base_located)
            ),
            kept AS (
                SELECT building, method, query, label, bbl, bin, pad_version,
                       latitude, longitude, distance_m
                FROM base WHERE building NOT IN (SELECT building FROM added)
            )
            SELECT * FROM kept
            UNION ALL BY NAME
            SELECT * FROM added
        ) TO '{q_tmp}' (FORMAT PARQUET)
        """
    )
    tmp_pq.rename(out_pq)
    stats = con.execute(
        f"""
        SELECT left(bbl, 1) AS boro, count(*) AS n
        FROM read_parquet('{str(out_pq).replace("'", "''")}')
        GROUP BY 1 ORDER BY 1
        """
    ).fetchall()
    prov = {
        "built_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "base": str(base_reg),
        "pipeline_db": str(PIPELINE_DB),
        "rows_by_boro": {str(b): int(n) for b, n in stats},
        "sha256": _sha256(out_pq),
    }
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2))
    print(f"registry: {out_pq} -> {prov['rows_by_boro']}")
    return out_pq


def build_pluto(con: duckdb.DuckDBPyConnection, reg_pq: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pq = out_dir / "pluto.parquet"
    tmp_pq = out_dir / "pluto.parquet.tmp"
    q_reg = str(reg_pq).replace("'", "''")
    q_tmp = str(tmp_pq).replace("'", "''")
    select_parts = []
    for col in PLUTO_COLS:
        if col == "bbl":
            select_parts.append("try_cast(bbl AS DOUBLE)::BIGINT::VARCHAR AS bbl")
        elif col == "irrlotcode":
            select_parts.append(
                "(upper(trim(coalesce(irrlotcode, ''))) IN ('Y', 'YES', '1', 'TRUE')) AS irrlotcode"
            )
        else:
            select_parts.append(f"{col}::VARCHAR AS {col}")
    sel = ", ".join(select_parts)
    con.execute(
        f"""
        COPY (
            WITH latest AS (
                SELECT arg_max(release, published) AS rel FROM city.pluto
            ),
            wanted AS (
                SELECT DISTINCT bbl FROM read_parquet('{q_reg}') WHERE bbl IS NOT NULL
            ),
            raw AS (
                SELECT {sel},
                       row_number() OVER (
                           PARTITION BY try_cast(bbl AS DOUBLE)::BIGINT::VARCHAR
                           ORDER BY record ASC NULLS LAST
                       ) AS rn
                FROM city.pluto
                WHERE release = (SELECT rel FROM latest)
                  AND try_cast(bbl AS DOUBLE)::BIGINT::VARCHAR IN (SELECT bbl FROM wanted)
            )
            SELECT {", ".join(PLUTO_COLS)} FROM raw WHERE rn = 1
        ) TO '{q_tmp}' (FORMAT PARQUET)
        """
    )
    tmp_pq.rename(out_pq)
    cnt = con.execute(
        f"SELECT count(*) FROM read_parquet('{str(out_pq).replace(chr(39), chr(39) * 2)}')"
    ).fetchone()[0]
    (out_dir / "complete.json").write_text(
        json.dumps(
            {
                "built_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "registry": str(reg_pq),
                "output_rows": int(cnt),
                "output_sha256": _sha256(out_pq),
            },
            indent=2,
        )
    )
    print(f"pluto: {out_pq} -> {cnt:,} rows")
    return out_pq


def build_footprints(
    con: duckdb.DuckDBPyConnection, reg_pq: Path, out_dir: Path
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pq = out_dir / "footprints.parquet"
    tmp_pq = out_dir / "footprints.parquet.tmp"
    q_reg = str(reg_pq).replace("'", "''")
    rows = con.execute(
        f"""
        WITH latest AS (
            SELECT arg_max(release, published) AS rel FROM city.footprints
        ),
        wanted_bin AS (
            SELECT DISTINCT bin FROM read_parquet('{q_reg}') WHERE bin IS NOT NULL
        ),
        wanted_bbl AS (
            SELECT DISTINCT bbl FROM read_parquet('{q_reg}') WHERE bbl IS NOT NULL
        ),
        raw AS (
            SELECT
                bin::VARCHAR AS bin,
                coalesce(mappluto_bbl, base_bbl)::VARCHAR AS base_bbl,
                height_roof::VARCHAR AS height_roof,
                construction_year::VARCHAR AS construction_year,
                the_geom::VARCHAR AS the_geom,
                row_number() OVER (
                    PARTITION BY bin::VARCHAR
                    ORDER BY record ASC NULLS LAST
                ) AS rn
            FROM city.footprints
            WHERE release = (SELECT rel FROM latest)
              AND (
                  bin::VARCHAR IN (SELECT bin FROM wanted_bin)
                  OR base_bbl::VARCHAR IN (SELECT bbl FROM wanted_bbl)
                  OR mappluto_bbl::VARCHAR IN (SELECT bbl FROM wanted_bbl)
              )
        )
        SELECT bin, base_bbl, height_roof, construction_year, the_geom
        FROM raw WHERE rn = 1
        """
    ).fetchall()
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table(
        {
            "bin": [r[0] for r in rows],
            "base_bbl": [r[1] for r in rows],
            "height_roof": [r[2] for r in rows],
            "construction_year": [r[3] for r in rows],
            "geometry": [_wkt_to_geojson(r[4]) for r in rows],
        }
    )
    pq.write_table(table, tmp_pq)
    tmp_pq.rename(out_pq)
    (out_dir / "complete.json").write_text(
        json.dumps(
            {
                "built_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "registry": str(reg_pq),
                "output_rows": len(rows),
                "output_sha256": _sha256(out_pq),
            },
            indent=2,
        )
    )
    print(f"footprints: {out_pq} -> {len(rows):,} rows")
    return out_pq


def build_lpc(con: duckdb.DuckDBPyConnection, reg_pq: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pq = out_dir / "lpc.parquet"
    tmp_pq = out_dir / "lpc.parquet.tmp"
    q_reg = str(reg_pq).replace("'", "''")
    q_tmp = str(tmp_pq).replace("'", "''")
    sel = ", ".join(f"{c}::VARCHAR AS {c}" for c in LPC_COLS)
    con.execute(
        f"""
        COPY (
            WITH latest AS (
                SELECT arg_max(release, published) AS rel FROM city.landmarks
            ),
            wanted AS (
                SELECT DISTINCT bbl FROM read_parquet('{q_reg}') WHERE bbl IS NOT NULL
            )
            SELECT {sel}
            FROM city.landmarks
            WHERE release = (SELECT rel FROM latest)
              AND bbl::VARCHAR IN (SELECT bbl FROM wanted)
        ) TO '{q_tmp}' (FORMAT PARQUET)
        """
    )
    tmp_pq.rename(out_pq)
    cnt = con.execute(
        f"SELECT count(*) FROM read_parquet('{str(out_pq).replace(chr(39), chr(39) * 2)}')"
    ).fetchone()[0]
    (out_dir / "complete.json").write_text(
        json.dumps(
            {
                "built_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "registry": str(reg_pq),
                "output_rows": int(cnt),
                "output_sha256": _sha256(out_pq),
            },
            indent=2,
        )
    )
    print(f"lpc: {out_pq} -> {cnt:,} rows")
    return out_pq


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db", type=Path, default=PIPELINE_DB, help="Pipeline DuckDB database"
    )
    parser.add_argument(
        "--base-registry",
        type=Path,
        default=None,
        help="Base registry.parquet to preserve (defaults to newest under external/registry)",
    )
    parser.add_argument(
        "--tag", default="5boro", help="Suffix for dated external snapshot directories"
    )
    args = parser.parse_args(argv)
    stamp = f"{dt.date.today():%Y%m%d}-{_git_short()}-{args.tag}"
    base_reg = args.base_registry or _newest("registry", "registry.parquet")
    con = duckdb.connect(str(args.db), read_only=True)
    reg_pq = build_registry(
        con, base_reg, EXTERNAL_ROOT / "registry" / f"{stamp}-extend"
    )
    build_pluto(con, reg_pq, EXTERNAL_ROOT / "pluto" / stamp)
    build_footprints(con, reg_pq, EXTERNAL_ROOT / "footprints" / stamp)
    build_lpc(con, reg_pq, EXTERNAL_ROOT / "lpc" / stamp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
