"""Sentinel fraud scoring and model operations."""

import os

__version__ = "1.0.0"

# Small tabular batches benefit from one native math thread per worker.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
