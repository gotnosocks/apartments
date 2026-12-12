"""Attach compact columnar attributes to batches without sorting a wide listing archive."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


class Lookup:
    def __init__(self, source: Path, key: str, prefix: str):
        table = pq.read_table(source, use_threads=False)
        self.index = pd.Index(table[key].to_numpy())
        if not self.index.is_unique or self.index.hasnans:
            raise ValueError(f"Need one row per {key}")
        self.key = key
        self.values = table.select(
            [k for k in table.column_names if k.startswith(prefix)]
        ).combine_chunks()
        if not self.values.num_columns:
            raise ValueError(f"No {prefix} variables at {source}")

    def take(self, batch: pa.Table, ads: pa.Table | None = None) -> pa.Table:
        pos = self.index.get_indexer(batch[self.key].to_numpy())
        if ads is None and np.any(pos < 0):
            raise ValueError(f"Incomplete {self.key} lookup")
        values = self.values.take(pa.array(pos, mask=pos < 0))
        if ads is None:
            return values
        # A live ad must supply its own description flags. It may share
        # pre-existing lot attributes if the building is already known.
        new = pd.Index(ads["listing_id"].to_numpy()).get_indexer(
            batch["listing_id"].to_numpy()
        )
        if np.all(new < 0):
            return values
        input_rows = ads.take(pa.array(new, mask=new < 0))
        result = {}
        for field in values.schema:
            name = field.name
            if name in ads.column_names:
                value = pc.cast(input_rows[name], field.type)
            elif self.key == "listing_id":
                value = pa.nulls(len(pos), type=field.type)
            else:
                value = values[name]
            result[name] = pc.if_else(new >= 0, value, values[name])
        return pa.table(result)


def enrich(
    work: Path, source: Path, dest: Path, arm: str, ads: Path | None = None
) -> None:
    """Process 32K-row batches. The same routine supplies fit and forecast covariates."""
    lookups = []
    if arm in ("parcel", "interior", "peers"):
        lookups.append(Lookup(work / "parcel.parquet", "bid", "lot_"))
    if arm in ("interior", "peers"):
        lookups.append(Lookup(work / "interior.parquet", "listing_id", "space_"))
    inputs = pq.read_table(ads, use_threads=False) if ads else None
    stream = pq.ParquetFile(source)
    fields = [*stream.schema_arrow]
    for lookup in lookups:
        fields.extend(lookup.values.schema)
    with pq.ParquetWriter(dest, pa.schema(fields), compression="zstd") as writer:
        for chunk in stream.iter_batches(batch_size=32768, use_threads=False):
            frame = pa.Table.from_batches([chunk])
            columns = frame.columns
            for lookup in lookups:
                columns.extend(lookup.take(frame, inputs).columns)
            writer.write_table(pa.Table.from_arrays(columns, schema=pa.schema(fields)))
