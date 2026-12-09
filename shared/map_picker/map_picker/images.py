"""sensor_msgs/Image messages as numpy arrays (the message objects only: no ROS import here)."""

import numpy as np

DEPTH_SCALE = {"16UC1": 0.001, "mono16": 0.001, "32FC1": 1.0}  # encoding -> metres per unit


def rgb_array(msg):
    """A colour image (rgb8, bgr8, rgba8, bgra8) -> HxWx3 uint8 RGB."""
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}.get(msg.encoding.lower())
    if channels is None:
        raise ValueError(f"colour encoding {msg.encoding!r} (expected rgb8, bgr8, rgba8 or bgra8)")
    img = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[:, : msg.width * channels]
    img = img.reshape(msg.height, msg.width, channels)[:, :, :3]
    return np.ascontiguousarray(img[:, :, ::-1] if msg.encoding.lower().startswith("bgr") else img)


def depth_metres(msg):
    """A depth image (16UC1 / mono16 in mm, 32FC1 in m) -> HxW float32 metres (0 = none)."""
    scale = DEPTH_SCALE.get(msg.encoding)
    if scale is None:
        raise ValueError(f"depth encoding {msg.encoding!r} (expected one of {sorted(DEPTH_SCALE)})")
    dtype = np.dtype(np.uint16 if scale != 1.0 else np.float32).newbyteorder(">" if msg.is_bigendian else "<")
    row = msg.step // dtype.itemsize
    depth = np.frombuffer(bytes(msg.data), dtype=dtype).reshape(msg.height, row)[:, : msg.width]
    out = depth.astype(np.float32) * scale
    out[~np.isfinite(out)] = 0.0
    return out
