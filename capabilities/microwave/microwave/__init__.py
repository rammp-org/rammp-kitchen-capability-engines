"""The microwave capability.

The planning's local IK (measured on the close's search) solves many 6x6 systems. Multi-threaded OpenBLAS wakes its
threads for each one, and on a busy Jetson each inverse then took ~3 ms: the close's search ran 1.1 s instead of
0.55 s as a bare process, 2.8 s instead of 1.6 s beside the node's subscriptions (2026-12-08, snorlax). One thread
is plenty for these sizes. Set here, before numpy is first imported by the package, and in the Dockerfile; an
explicit setting in the environment wins.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
