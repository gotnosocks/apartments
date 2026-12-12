"""Run a single bounded fit on Modal. Transfer a narrow panel, no ads or raw JSON."""

import argparse
import io
import json
import time
import zipfile
from pathlib import Path

import duckdb
import modal

from .prepare import WORK

app = modal.App("three-borough-rent-scm")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgomp1")
    .pip_install_from_requirements(str(Path(__file__).with_name("requirements.txt")))
    .env({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "14"})
    .add_local_python_source("rent_scm")
)
LIMIT = 5400
CORES = 16
MEM = 32768


@app.function(
    image=image,
    cpu=(CORES, CORES),
    memory=(MEM, MEM),
    timeout=LIMIT,
    max_containers=1,
    retries=0,
)
def compute(panel: bytes, variant: str, models: bytes | None) -> tuple[bytes, float]:
    start = time.monotonic()
    from tempfile import TemporaryDirectory

    from rent_scm.train import TEST_START, fit_model, replay

    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        input_file = base / "panel.parquet"
        input_file.write_bytes(panel)
        out = base / "results"
        out.mkdir()
        if models is None:
            fit_model(input_file, out, variant)
        else:
            unpack(models, base / "model")
            replay(input_file, base / "model", TEST_START).to_parquet(
                out / "predictions.parquet", index=False
            )
        return pack(out), time.monotonic() - start


def pack(folder: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(
        buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3
    ) as z:
        for p in sorted(folder.iterdir()):
            if p.is_file():
                z.write(p, p.name)
    return buf.getvalue()


def unpack(blob: bytes, folder: Path) -> None:
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for key in z.namelist():
            if Path(key).name != key:
                raise ValueError("Unexpected archive member")
            (folder / key).write_bytes(z.read(key))


def subset(work: Path, trial: bool) -> Path:
    path = work / ("development.parquet" if trial else "scoring.parquet")
    db = duckdb.connect(config={"threads": 3, "memory_limit": "2000MB"})
    db.read_parquet(str(work / "panel.parquet")).create_view("p")
    clause = "where day<'2026-07-01'" if trial else ""
    # Keep raw text, URLs, and fee markers local. Preserve listing order.
    db.execute(
        f"""copy (select * exclude(no_fee,fee,washer,class) from p {clause})
                  to ? (format parquet,compression zstd)""",
        [str(path)],
    )
    return path


def launch(work: Path, variant: str, score: bool) -> None:
    output = work / variant
    if not score and output.exists():
        raise FileExistsError(output)
    models = pack(output) if score else None
    panel = subset(work, not score)
    ledger = work / "modal.jsonl"
    # Reserve a full timeout plus headroom for startup, image builds and transfers.
    reserve = 3.0
    used = (
        sum(json.loads(s).get("reserve", 0.0) for s in ledger.read_text().splitlines())
        if ledger.exists()
        else 0.0
    )
    if used + reserve > 95:
        raise RuntimeError("Modal budget exhausted")
    started = time.time()
    with ledger.open("a") as fp:
        print(
            json.dumps(
                dict(variant=variant, score=score, start=started, reserve=reserve)
            ),
            file=fp,
        )
    with modal.enable_output(), app.run():
        blob, seconds = compute.remote(panel.read_bytes(), variant, models)
    unpack(blob, output)
    cost = seconds * (CORES * 0.0000131 + MEM / 1024 * 0.00000222)
    with ledger.open("a") as fp:
        print(
            json.dumps(
                dict(
                    variant=variant,
                    score=score,
                    seconds=seconds,
                    elapsed=time.time() - started,
                    compute_estimate=cost,
                )
            ),
            file=fp,
        )
    print(
        f"Compute {seconds:.1f}s, estimated ${cost:.3f} excluding startup and transfers"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument(
        "--variant", choices=["minimal", "full", "state"], default="full"
    )
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    launch(args.work, args.variant, args.score)
