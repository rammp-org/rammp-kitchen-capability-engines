"""The microwave_grab capability.

The take-out's local IK and path checks solve many small least-squares systems; multi-threaded OpenBLAS wakes its
threads for each one, which on a busy Jetson makes them several times slower (rammp-deployments#261: the microwave
close's search 1.1 s -> 0.55 s with one thread). Set here, before numpy is first imported by the package, and in the
Dockerfile; an explicit setting in the environment wins.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
