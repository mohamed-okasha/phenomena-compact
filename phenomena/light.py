"""Light and shadow modeling. The numbered steps are the ones in the original sketch of the idea.

1-3. same as motion: take an area, find it in later frames, measure the difference
4.   where the area did not move but its colour did, outline the changed region
     with a closed multi-point curve (and tell a lighting change apart from
     another object getting in the way)
4.2  outline it again in the following frames, then estimate the expansion
     equation from where the outline is at each time
4.3  measure the colour gradient across the outline

Here "did not move" is taken care of first: the motion model predicts each frame
(background + objects where their equations put them), so what is left to
explain is colour change only, even on top of a moving object.
"""
import cv2
import numpy as np

from .fit import fit_curve
from .render import light_polygon, signed_distance

MIN_CHANGE = 0.08   # ignore brightness changes smaller than 8%
MIN_AREA = 150      # px; smaller regions are not outlined
REACH = 20          # px on each side of the outline over which the gradient is measured
MIN_FRAMES = 5
MAX_JITTER = 0.12   # fit error allowed for the outline's equations, as a share of its size


def _blur_pair(frame, pred, sigma):
    a = cv2.GaussianBlur(frame.astype(np.float32), (0, 0), sigma)
    b = cv2.GaussianBlur(pred, (0, 0), sigma)
    return a, b


def _texture_kept(frame, pred, noise, k=15):
    """Where the frame still shows the predicted texture, only brighter or darker.

    A lighting change keeps the texture underneath; another object replaces it.
    Returns (kept, textured): flat places have no texture to judge by.
    """
    # Fine detail only, so a smooth brightness ramp (a soft shadow edge) does not count.
    detail = lambda m: m - cv2.GaussianBlur(m, (0, 0), 3.0)
    a, b = detail(frame.astype(np.float32).mean(axis=2)), detail(pred.mean(axis=2))
    blur = lambda m: cv2.blur(m, (k, k))
    va, vb = blur(a * a), blur(b * b)
    ncc = blur(a * b) / np.sqrt(np.maximum(va * vb, 1e-6))
    return ncc > 0.4, vb >= 9 * noise * noise


def _is_lighting(region, kept, textured):
    """Lighting or another object in the way? Needs texture underneath to tell,
    and most of that texture must still be there."""
    inside = region.pop("inside")
    judged = textured[inside]
    return judged.mean() >= 0.15 and kept[inside][judged].mean() > 0.5


def _outline(mask):
    """Step 4: the changed region as a closed multi-point curve."""
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if area < MIN_AREA:
        return None
    poly = cv2.approxPolyDP(contour, 0.004 * cv2.arcLength(contour, True), True).reshape(-1, 2).astype(np.float32)
    pts = contour.reshape(-1, 2)
    x0, y0, x1, y1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
    inside = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(inside, [contour], -1, 1, -1)
    return dict(cx=(x0 + x1) / 2, cy=(y0 + y1) / 2, w=float(x1 - x0 + 1), h=float(y1 - y0 + 1), area=float(area), polygon=poly, inside=inside.astype(bool))


def estimate_lighting(frames, predict, noise):
    """Returns (lighting model or None, per-frame measurements).

    `predict(t)` gives the motion-only prediction of frame t and the object coverage.
    """
    ratios, kept = [], []
    for t, frame in enumerate(frames):
        pred, _ = predict(t)
        a, b = _blur_pair(frame, pred, 2.5)
        ratios.append(a.sum(axis=2) / np.maximum(b.sum(axis=2), 1.0))
        kept.append(_texture_kept(frame, pred, noise))

    lo, hi = np.percentile(np.stack([r[::4, ::4] for r in ratios]), [0.5, 99.5])
    if max(1 - lo, hi - 1) < MIN_CHANGE:
        return None, []
    extreme = lo if (1 - lo) >= (hi - 1) else hi

    found = []
    for t, (ratio, same_texture) in enumerate(zip(ratios, kept)):
        changed = (ratio - 1) / (extreme - 1) > 0.5
        region = _outline(changed.astype(np.uint8))
        if region and _is_lighting(region, *same_texture):
            found.append(dict(region, t=t))
    measurements = [{k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in d.items()} for d in found]
    if len(found) < MIN_FRAMES:
        return None, measurements

    # Step 4.2: where the outline is and how big it is, as equations of time.
    ts = [d["t"] for d in found]
    ref = max(found, key=lambda d: d["area"])
    shape = (ref["polygon"] - [ref["cx"], ref["cy"]]) / [ref["w"] / 2, ref["h"] / 2]
    light = dict(
        kind="darkening" if extreme < 1 else "brightening",
        t_start=int(ts[0]),
        t_end=int(ts[-1]),
        shape=[[float(u), float(v)] for u, v in shape],
        cx=fit_curve(ts, [d["cx"] for d in found]),
        cy=fit_curve(ts, [d["cy"] for d in found]),
        w=fit_curve(ts, [d["w"] for d in found]),
        h=fit_curve(ts, [d["h"] for d in found]),
    )

    # One phenomenon changes smoothly. If the outline jumps around from frame to
    # frame, these are unrelated leftovers, not something to write an equation for.
    size = float(np.mean([d["w"] for d in found] + [d["h"] for d in found]))
    if max(light[k]["rms"] for k in ("cx", "cy", "w", "h")) > MAX_JITTER * size:
        return None, measurements

    # Step 4.3: the colour gradient across the outline, per channel.
    big = [d for d in found if d["area"] >= 0.25 * ref["area"]]
    picked = [big[i] for i in sorted(set(np.linspace(0, len(big) - 1, 16).round().astype(int)))]
    dist_samples, ratio_samples = [], []
    for d in picked:
        t = d["t"]
        pred, cover = predict(t)
        a, b = _blur_pair(frames[t], pred, 1.5)
        sd = signed_distance(light_polygon(light, t), cover.shape)
        usable = (sd >= -REACH - 0.5) & (cv2.dilate(cover, np.ones((7, 7), np.uint8)) < 0.01)
        dist_samples.append(sd[usable])
        ratio_samples.append((a / np.maximum(b, 1.0))[usable])
    sd = np.concatenate(dist_samples)
    ratio = np.concatenate(ratio_samples)
    # everything deeper than REACH falls in the last bin: the settled inside value
    index = np.clip(np.rint(sd).astype(int) + REACH, 0, 2 * REACH)
    gain = np.full((2 * REACH + 1, 3), np.nan)
    for i in range(2 * REACH + 1):
        sel = index == i
        if sel.sum() >= 30:
            gain[i] = np.median(ratio[sel], axis=0)
    bins = np.arange(2 * REACH + 1)
    for c in range(3):
        ok = ~np.isnan(gain[:, c])
        gain[:, c] = np.interp(bins, bins[ok], gain[ok, c]) if ok.any() else 1.0
    fade = np.clip(bins / 4.0, 0, 1)[:, None]  # ease into "no change" at the outer end
    gain = 1 + (gain - 1) * fade
    light["profile"] = dict(
        distance=[int(v) for v in bins - REACH],
        gain=[[round(float(v), 4) for v in row] for row in gain],
    )
    return light, measurements
