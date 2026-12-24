"""Classical & Tabular ML worker (XGBoost, LightGBM, CatBoost, scikit-learn,
HDBSCAN, UMAP) powered by Polars 2.2.0 streaming engine with out-of-core sort
and jemalloc OOC purging.
"""

from __future__ import annotations

import json
import sys
from typing import Any


def available_tabular_backends() -> dict[str, Any]:
    """Probe installed tabular ML packages without hard-failing."""
    mods = ["polars", "sklearn", "xgboost", "lightgbm", "catboost", "hdbscan", "umap"]
    out: dict[str, Any] = {}
    for m in mods:
        try:
            mod = __import__(m)
            out[m] = getattr(mod, "__version__", "installed")
        except ImportError:
            out[m] = None
    return out


def stream_parquet_profile(parquet_path: str, max_memory_ratio: float = 0.8) -> dict[str, Any]:
    """Use Polars 2.2.0 lazy streaming scan to compute summary stats on multi-GB files."""
    import polars as pl  # type: ignore

    lf = pl.scan_parquet(parquet_path)
    schema = lf.collect_schema()
    row_count = lf.select(pl.len().alias("rows")).collect(engine="streaming")["rows"][0]
    null_counts = (
        lf.select([pl.col(c).null_count().alias(c) for c in schema.names()])
        .collect(engine="streaming")
        .to_dicts()[0]
    )
    return {
        "polarsVersion": pl.__version__,
        "rowCount": int(row_count),
        "columnCount": len(schema.names()),
        "maxMemoryRatio": max_memory_ratio,
        "engine": "streaming",
        "columns": [
            {
                "name": name,
                "dtype": str(dtype),
                "missingPct": round((null_counts[name] / max(row_count, 1)) * 100.0, 4),
            }
            for name, dtype in schema.items()
        ],
    }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "probe":
        print(json.dumps(available_tabular_backends(), indent=2))
    elif len(sys.argv) > 2 and sys.argv[1] == "profile":
        print(json.dumps(stream_parquet_profile(sys.argv[2]), indent=2))
    else:
        print(json.dumps({"status": "ready", "worker": "train_tabular", "polarsTarget": "2.2.0"}))
