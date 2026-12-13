"""The brightness of the whole picture over time.

A camera's exposure and the room's light drift a little from frame to frame.
That is a lighting change of the whole scene at once, so it is kept as one
gain and one offset per colour for every frame, and applied when a frame is
rebuilt.
"""
import numpy as np

STRIDE = 4          # every 4th pixel each way is enough to measure it
MIN_GAIN = 0.02     # a clip whose brightness changes less than this (and MIN_OFFSET) is taken as steady
MIN_OFFSET = 2.0    # grey levels
GAINS = (0.5, 2.0)  # a gain outside this from one frame to the picture expected is a failed measurement, not light


def _fit(pred, real):
    """real ~ gain * pred + offset, ignoring the pixels that do not follow the rest
    (a local shadow, something that moved)."""
    keep = np.ones(len(pred), bool)
    gain, offset = 1.0, 0.0
    for _ in range(4):
        if keep.sum() < 100 or pred[keep].std() < 1.0:
            return 1.0, 0.0
        gain, offset = np.polyfit(pred[keep], real[keep], 1)
        miss = np.abs(real - (gain * pred + offset))
        keep = miss <= max(2.5 * 1.4826 * np.median(miss[keep]), 1.0)
    if not GAINS[0] <= gain <= GAINS[1]:  # a nearly black picture has too little in it to measure a gain
        return 1.0, 0.0
    return float(gain), float(offset)


def estimate(frames, predict):
    """Gain and offset per colour for every frame, against what `predict(t)` gives
    (the picture by the motion equations alone, and how much of each pixel an object covers).
    None when the brightness is steady."""
    gains, offsets = [], []
    for t, frame in enumerate(frames):
        pred, cover = predict(t)
        free = cover[::STRIDE, ::STRIDE].ravel() < 0.01
        p = pred[::STRIDE, ::STRIDE].reshape(-1, 3)[free]
        r = frame[::STRIDE, ::STRIDE].reshape(-1, 3).astype(np.float32)[free]
        fits = [_fit(p[:, c], r[:, c]) for c in range(3)]
        gains.append([f[0] for f in fits])
        offsets.append([f[1] for f in fits])
    gains, offsets = np.round(gains, 4), np.round(offsets, 2)
    if np.abs(gains - 1).max() < MIN_GAIN and np.abs(offsets).max() < MIN_OFFSET:
        return None
    return dict(gain=gains.tolist(), offset=offsets.tolist())


def at(exposure, t):
    """Gain and offset at time t; between frames they are interpolated, outside the clip held."""
    g, o = np.asarray(exposure["gain"]), np.asarray(exposure["offset"])
    k = np.arange(len(g))
    return (np.float32([np.interp(t, k, g[:, c]) for c in range(3)]),
            np.float32([np.interp(t, k, o[:, c]) for c in range(3)]))


def apply(exposure, canvas, t):
    if not exposure:
        return canvas
    gain, offset = at(exposure, t)
    return canvas * gain + offset
