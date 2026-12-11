"""fridge_peering_mode capability package."""

import os

# One OpenBLAS thread (microwave PR #164): local IK inverts many tiny 6x6/7x7 matrices; the
# threaded build adds ~3 ms per inverse on a loaded Orin (~2x speedup with 1 thread).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
