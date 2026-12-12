"""Run a single bounded fit on Modal. Transfer a narrow panel, no ads or raw JSON."""

import argparse
import fcntl
import io
import json
import os
import time
import zipfile
from pathlib import Path

import duckdb
import modal

from .forecast import mask, verify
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
        if variant == "history_index":
            from rent_scm.snapshot import build

            if models is None:
                raise ValueError("Missing historical references")
            unpack(models, base / "model")
            date = json.loads((base / "model" / "fit.json").read_text())["date"]
            build(input_file, base / "model", out, date)
        elif variant in ("chain_dev", "chain_test"):
            from rent_scm.chain import stage

            if models is None:
                raise ValueError("Missing opening and trajectory mechanisms")
            unpack(models, base / "model")
            stage(input_file, base / "model", out, variant == "chain_test")
        elif variant in ("endpoint_dev", "endpoint_test"):
            from rent_scm.endpoint import fit_stage, test_stage

            if models is None:
                raise ValueError("Need frozen weekly mechanisms")
            unpack(models, base / "model")
            (fit_stage if variant == "endpoint_dev" else test_stage)(
                input_file, base / "model", out
            )
        elif variant == "vintage":
            from rent_scm.edition import fit_vintage

            fit_vintage(input_file, out)
        elif variant == "opportunity":
            from rent_scm.opportunity import fit

            fit(input_file, out)
        elif variant == "placebo":
            from rent_scm.behavior import population

            if models is None:
                raise ValueError("A fixed out-of-time price reference is required")
            unpack(models, base / "model")
            frame = population(input_file, base / "model", False, historical=True)
            frame[["listing_id", "expected"]].to_parquet(
                out / "premiums.parquet", index=False
            )

        elif variant == "behavior":
            from rent_scm.behavior import fit_behavior, replay_behavior

            if models is None:
                fit_behavior(input_file, out)
            else:
                unpack(models, base / "model")
                replay_behavior(input_file, base / "model", out)
        elif models is None:
            fit_model(input_file, out, variant)
        else:
            unpack(models, base / "model")
            if variant == "masked":
                from rent_scm.forecast import forecast

                with duckdb.connect(config={"threads": 1}) as dates:
                    last = (
                        dates.read_parquet(str(input_file))
                        .aggregate("max(day)::date")
                        .fetchone()[0]
                    )
                pressure = base / "model" / "pressure.txt"
                forecast(
                    input_file,
                    base / "model",
                    str(last),
                    pressure if pressure.exists() else None,
                ).to_parquet(out / "batch.parquet", index=False)
            else:
                replay(input_file, base / "model", TEST_START).to_parquet(
                    out / "predictions.parquet", index=False
                )
        return pack(out), time.monotonic() - start


def pack(folder: Path, weights: bool = False, *, pressure: Path | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(
        buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3
    ) as z:
        for p in sorted(folder.rglob("*")):
            if p.parent != folder and p.parent not in (
                folder / "restricted",
                folder / "response",
                folder / "endpoint",
                folder / "entry",
                folder / "state",
                folder / "complete_peers",
            ):
                continue
            if p.is_file() and (
                not weights
                or p.suffix == ".txt"
                or p.name
                in {
                    "fit.json",
                    "calibration.json",
                    "joint.json",
                    "transitions.json",
                    "support.json",
                    "observation.json",
                }
            ):
                z.write(p, str(p.relative_to(folder)))
        if pressure is not None:
            z.write(pressure, "pressure.txt")
        spec = folder / "fit.json"
        if (
            weights
            and spec.exists()
            and json.loads(spec.read_text()).get("variant") == "blend"
        ):
            for sibling in ("state", "complete_peers"):
                for member in (folder.parent / sibling).iterdir():
                    if member.suffix == ".txt" or member.name == "fit.json":
                        z.write(member, str(Path(sibling) / member.name))
    return buf.getvalue()


def unpack(blob: bytes, folder: Path) -> None:
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for key in z.namelist():
            path = Path(key)
            if (
                path.parent
                not in (
                    Path("."),
                    Path("restricted"),
                    Path("response"),
                    Path("endpoint"),
                    Path("entry"),
                    Path("state"),
                    Path("complete_peers"),
                )
                or path.name in ("", ".", "..")
                or str(path) != key
            ):
                raise ValueError("Unexpected archive member")
            (folder / path).parent.mkdir(exist_ok=True)
            (folder / key).write_bytes(z.read(key))


def subset(work: Path, trial: bool) -> Path:
    path = work / ("development.parquet" if trial else "scoring.parquet")
    db = duckdb.connect(config={"threads": 2, "memory_limit": "1000MB"})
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
    check = variant == "masked"
    output = work / ("state" if check else variant)
    score = score or check
    if not score and output.exists():
        raise FileExistsError(output)
    models = pack(output, weights=True) if score else None
    if check:
        path = work / "masked.parquet"
        mask(work / "panel.parquet", None, path)
    else:
        path = subset(work, not score)
    submit(work, output, path, variant, models)
    if check:
        result = verify(output, output / "batch.parquet")
        print(result)
        (work / "verification.json").write_text(json.dumps(result, indent=2) + "\n")


def submit(
    work: Path, output: Path, path: Path, variant: str, models: bytes | None
) -> None:
    """Share one atomic spending ledger between the primary and extension runs."""
    score = models is not None
    panel = path.read_bytes()
    ledger = work / "modal.jsonl"
    # Reserve more than a full timeout at list rates plus headroom for startup,
    # image builds and transfers. Failed and interrupted runs retain their reservation.
    reserve = 3.0
    with ledger.open("a+") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        fp.seek(0)
        if sum(json.loads(line).get("reserve", 0.0) for line in fp) + reserve > 95:
            raise RuntimeError("Modal budget exhausted")
        started = time.time()
        print(
            json.dumps(
                dict(variant=variant, score=score, start=started, reserve=reserve)
            ),
            file=fp,
            flush=True,
        )
    # Persist the call id before waiting. A laptop restart must not require
    # discarding the fitted weights or paying for a second fit.
    with modal.enable_output(), app.run(detach=True):
        call = compute.spawn(panel, variant, models)
        record = dict(
            variant=variant,
            score=score,
            call=call.object_id,
            app=app.app_id,
            start=started,
        )
        with ledger.open("a") as fp:
            print(json.dumps(record), file=fp, flush=True)
            os.fsync(fp.fileno())
        print("Submitted", call.object_id, flush=True)
        blob, seconds = call.get()
    finish(work, output, record, blob, seconds)


def recover(work: Path, output: Path, call_id: str) -> None:
    """Collect a previously submitted job into a new folder without a new execution."""
    ledger = work / "modal.jsonl"
    records = [json.loads(line) for line in ledger.read_text().splitlines()]
    matches = [row for row in records if row.get("call") == call_id and "app" in row]
    if len(matches) != 1 or output.exists():
        raise ValueError("Need a recorded call and an unused destination")
    blob, seconds = modal.FunctionCall.from_id(call_id).get()
    finish(work, output, matches[0], blob, seconds)


def finish(work: Path, output: Path, record: dict, blob: bytes, seconds: float) -> None:
    ledger = work / "modal.jsonl"
    variant, score, started = record["variant"], record["score"], record["start"]
    unpack(blob, output)
    cost = seconds * (CORES * 0.0000131 + MEM / 1024 * 0.00000222)
    with ledger.open("a") as fp:
        print(
            json.dumps(
                dict(
                    variant=variant,
                    score=score,
                    call=record["call"],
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
        "--variant", choices=["minimal", "full", "state", "masked"], default="full"
    )
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    launch(args.work, args.variant, args.score)
