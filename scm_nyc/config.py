"""Canonical paths, constants, and configuration for the NYC Structural Causal Model."""
from __future__ import annotations

import math
from pathlib import Path

WORKSPACE_ROOT = Path("/home/ben/.t3/worktrees/apartments/t3-a539167e-0d360ad55845a810")
SCM_ROOT = WORKSPACE_ROOT / "scm_nyc"
OUTPUT_DIR = SCM_ROOT / "outputs"
DATA_OUT_DIR = OUTPUT_DIR / "data"
MODEL_OUT_DIR = OUTPUT_DIR / "models"
CAUSAL_OUT_DIR = OUTPUT_DIR / "causal"
SEARCH_OUT_DIR = OUTPUT_DIR / "search"
VISUAL_OUT_DIR = OUTPUT_DIR / "visuals"

# Raw pipeline datasets (latest build: 2026-12-12)
PIPELINE_DIR = Path("/data1/apartments/pipeline/datasets")
RAW_ROWS_PATH = PIPELINE_DIR / "rows-e6deb79ae55ebdd2.parquet"
RAW_ADS_PATH = PIPELINE_DIR / "ads-06d8226c85ba9323.parquet"
RAW_RECORDS_PATH = PIPELINE_DIR / "records-1b8bab22e813c4a6.parquet"

# Raw NYC external public datasets
EXTERNAL_DIR = Path("/data1/apartments/external")
REGISTRY_PATH = EXTERNAL_DIR / "registry/20261212-d43f2a3-extend/registry.parquet"
PLUTO_PATH = EXTERNAL_DIR / "pluto/20261205-d488719-5boro-1205/pluto.parquet"
FOOTPRINTS_PATH = EXTERNAL_DIR / "footprints/20261205-d488719-5boro-1205/footprints.parquet"
LPC_PATH = EXTERNAL_DIR / "lpc/20261205-d488719-5boro-1205/lpc.parquet"
SUBWAY_PATH = EXTERNAL_DIR / "subway/20260929-8e7c364/subway.parquet"
GTFS_DIR = EXTERNAL_DIR / "mta-gtfs/20261006"
PARKS_PATH = EXTERNAL_DIR / "parks/20261022-ec93668/parks.parquet"
RIVERPARKS_PATH = EXTERNAL_DIR / "riverparks/20261009-6f20a5f/riverparks.parquet"
BASEMAP_PATH = EXTERNAL_DIR / "basemap/20261016-5f07157-all/basemap.parquet"
TRUCK_GEOJSON_PATH = EXTERNAL_DIR / "truckroutes/raw/truck.geojson"
LODES_PATH = EXTERNAL_DIR / "lodes/20261006-e587e60/lodes.parquet"
RENTSTAB_PATH = EXTERNAL_DIR / "rentstab/20261008-b487c8a/rentstab.parquet"
COVID_CSV_PATH = EXTERNAL_DIR / "covid/20261122-nychealth/data-by-day.csv"

# Geographic projection centered at Empire State / Midtown Manhattan
ORIGIN_LAT = 40.7484
ORIGIN_LON = -73.9857
KM_PER_DEG_LAT = 111.050
KM_PER_DEG_LON = 111.320 * math.cos(math.radians(ORIGIN_LAT))

# Target scope: Manhattan (1), Brooklyn (3), Queens (4)
MBQ_BORO_CODES = ("1", "3", "4")
BORO_CODE_TO_NAME = {"1": "Manhattan", "3": "Brooklyn", "4": "Queens"}
BORO_CODE_TO_SHORT = {"1": "MN", "3": "BK", "4": "QN"}

# Modal configuration
MODAL_APP_NAME = "nyc-rent-scm-v1"
MODAL_VOLUME_NAME = "nyc-scm-v1-vol"
MODAL_BUDGET_USD = 100.0

# Random seed for reproducible splits and sampling
GLOBAL_SEED = 20261212


def ensure_output_dirs() -> None:
    for d in (OUTPUT_DIR, DATA_OUT_DIR, MODEL_OUT_DIR, CAUSAL_OUT_DIR, SEARCH_OUT_DIR, VISUAL_OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)
