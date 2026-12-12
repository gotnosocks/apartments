"""Pin the original export paths for a separate build, leaving the live export untouched."""

import argparse
import json
from pathlib import Path
import shutil

from census import DATA, FILES


def pin_city(directory, source):
    archive = Path(source["city"]["archive"])
    contents = source["city"]["files"]
    lines = [
        line
        for line in (archive / "manifest.ndjson").read_text().splitlines()
        if json.loads(line)["path"] in contents
    ]
    assert {r["path"]: r["sha256"] for r in map(json.loads, lines)} == contents
    city = directory / "city"
    city.mkdir()
    for parent in {Path(k).parts[0] for k in contents}:
        (city / parent).symlink_to(archive / parent, target_is_directory=True)
    (city / "manifest.ndjson").write_text("\n".join(lines) + "\n")


def pin(directory, tag):
    catalog = [
        json.loads(line) for line in (DATA / "catalog.ndjson").read_text().splitlines()
    ]
    rows, ads, records = FILES[tag]
    source = next(
        r
        for r in reversed(catalog)
        if r["rows"]["path"] == f"rows-{rows}.parquet"
        and r["records"]["path"] == f"records-{records}.parquet"
        and r["ads_file"]["path"] == f"ads-{ads}.parquet"
    )
    export = Path(source["export"])
    selected = source["ads"]["files"] | source["buildings"]["files"]
    lines = [
        line
        for line in (export / "manifest.ndjson").read_text().splitlines()
        if json.loads(line)["path"] in selected
    ]
    assert {r["path"]: r["sha256"] for r in map(json.loads, lines)} == selected
    directory.mkdir(parents=True, exist_ok=False)
    pin_city(directory, source)
    frozen = directory / "export"
    frozen.mkdir()
    for table in ("ads", "buildings"):
        (frozen / table).symlink_to(export / table, target_is_directory=True)
    (frozen / "manifest.ndjson").write_text("\n".join(lines) + "\n")
    (directory / "baseline.json").write_text(json.dumps(source) + "\n")
    (directory / "state").mkdir()
    # The pipeline validates its cache by path, digest, inode, size and both timestamps.
    shutil.copyfile(
        DATA.parent / "state/export-hashes.json", directory / "state/export-hashes.json"
    )
    print(source["built"], source["rows"]["path"], len(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("tag", choices=FILES)
    args = p.parse_args()
    pin(args.directory, args.tag)
