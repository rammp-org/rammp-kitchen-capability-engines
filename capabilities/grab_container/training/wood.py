"""Generate a light butcher-block texture without using reference-frame pixels."""

import cv2
import numpy as np

rng = np.random.default_rng(624)
size = 1024
texture = np.empty((size, size, 3), np.float32)
for y in range(0, size, 64):
    low = cv2.resize(rng.normal(0, 5, (12, 7)), (size, 64), interpolation=cv2.INTER_CUBIC)
    high = cv2.resize(rng.normal(0, 1.5, (64, 42)), (size, 64), interpolation=cv2.INTER_CUBIC)
    strip = low + high + rng.uniform(-5, 5)
    x = int(rng.integers(100, 900))
    strip[:, :x] += rng.uniform(-10, 9)
    strip[0, :] -= 5
    strip[:, x] -= 7
    texture[y : y + 64] = np.array([171, 196, 212]) + strip[..., None]
cv2.imwrite("T_ButcherBlock.png", np.clip(texture, 0, 255).astype(np.uint8))
