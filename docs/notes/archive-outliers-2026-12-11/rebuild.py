"""Build an isolated, same-order copy of the weekly model rows for a paired refit."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import tempfile

from rentfrontier.b0fractional import patch

from rentfrontier import fractional_beds
from rentfrontier.b0data import sha256
from sample import BASE, OUT


def build(out):
    result = json.loads((BASE / "result.json").read_text())
    ds = Path(result["dataset"])
    manifest = json.loads((ds / "manifest.json").read_text())
    records = manifest["build"]["records"]
    if (
        sha256(ds / "rows.parquet") != result["dataset_observations_sha256"]
        or sha256(Path(records["path"])) != records["sha256"]
    ):
        raise ValueError("changed inputs")
    changes = OUT / "changes.csv"
    changes_hash = sha256(changes)
    if changes_hash != Path(__file__).with_name("changes.sha256").read_text().strip():
        raise ValueError("unexpected treatment")
    vals = {
        r["listing_id"]: float(r["value"])
        for r in csv.DictReader(changes.read_text().splitlines())
    }
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        dst = Path(temp) / "dataset"
        dst.mkdir()
        patch(ds / "rows.parquet", dst / "rows.parquet", vals)
        shutil.copyfile(ds / "inputs.json", dst / "inputs.json")
        manifest["fractional_beds"] = dict(
            base_run=BASE.name,
            source_rows=manifest["rows_sha256"],
            changes=changes_hash,
            code=sha256(Path(fractional_beds.__file__)),
            ads=len(vals),
        )
        manifest["rows_sha256"] = sha256(dst / "rows.parquet")
        (dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        dst.rename(out)
    print(manifest["fractional_beds"], manifest["rows_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out.resolve())
