"""Motion modeling. The numbered steps are the ones in the original sketch of the idea.

1. take a small area, starting from one edge of the frame
2. look for that area in the next frame (template matching)
3. measure the difference
4. grow the area and repeat; stop growing a side when the difference rises
5. stop growing a side when it reaches the edge of the frame
6. from the positions over time, build the velocity equation and its time bounds

Steps 1-5 are repeated every few frames, so an area that starts moving (or
enters the frame) later in the clip is picked up too.
"""
import cv2
import numpy as np

from .fit import eval_curve, fit_curve, fit_periodic, rate

BLOCK = 16        # size of the starting area (step 1)
STRIDE = 8        # how far the starting area slides between tries
SEARCH = 24       # how far an area may move between two frames, px
GROW = 4          # thickness of the strip added per growth step (step 4)
PAD = 4           # margin added around the grown area
SAME_SHARE = 0.6  # share of a strip that must fit the area's movement for it to be added
MOVED_SHARE = 0.25  # share of a strip that must visibly have moved (not flat, not still)
MIN_SCORE = 0.6   # match score below which the area is considered lost
MIN_SHIFT = 4.0   # px an area should have moved before it is grown
SEED_EVERY = 5    # frames between two searches for newly moving areas
MIN_FRAMES = 6    # an area followed for fewer frames than this is dropped
MIN_TRAVEL = 8.0  # px; an "object" that moves less than this in total is dropped
FIT_TOL = 1.5     # px; an equation further off than this (rms) is split in time
SWING_TOL = 0.02  # a periodic equation may be off by this share of the width of its swing
REST = 1.5        # px; staying this close to where it was counts as standing still
OVERLAP = 0.3     # share of an area already explained by another object: not a new object
TURN_STEP = 1.5   # degrees between the angles tried when an area may be turning
SIZE_STEP = 0.01  # share of its size between the sizes tried when an area may be growing
MIN_TURN = 8.0    # degrees; an area that turned less than this over the clip did not turn
PIVOT_TURN = 20.0 # degrees; an area that turned at least this much shows the point it turns about
MIN_RESIZE = 1.06 # an area whose size changed by less than this factor did not change size


def gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)


def detail(g):
    """Fine detail only. A change of light is smooth, so it mostly drops out here,
    and a shadow edge sweeping over still ground is not mistaken for movement."""
    return g - cv2.GaussianBlur(g, (0, 0), 3.0)


def _peak(v):
    """Sub-pixel offset of the maximum of three samples (parabola through them)."""
    denom = v[0] - 2 * v[1] + v[2]
    if denom >= 0:
        return 0.0
    return float(np.clip(0.5 * (v[0] - v[2]) / denom, -0.5, 0.5))


def match(tpl, img, gx, gy, search):
    """Step 2: find `tpl` in `img` near (gx, gy). Returns (x, y, score), sub-pixel."""
    h, w = tpl.shape
    hh, ww = img.shape
    x0, y0 = max(0, gx - search), max(0, gy - search)
    x1, y1 = min(ww, gx + w + search), min(hh, gy + h + search)
    if x1 - x0 < w or y1 - y0 < h:
        return None
    res = cv2.matchTemplate(img[y0:y1, x0:x1], tpl, cv2.TM_CCOEFF_NORMED)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, score, _, (mx, my) = cv2.minMaxLoc(res)
    sx = _peak(res[my, mx - 1:mx + 2]) if 0 < mx < res.shape[1] - 1 else 0.0
    sy = _peak(res[my - 1:my + 2, mx]) if 0 < my < res.shape[0] - 1 else 0.0
    return x0 + mx + sx, y0 + my + sy, float(score)


def scan_blocks(g0, g1):
    """Steps 1-3 for every starting area. Returns the noise level and moving candidates."""
    h, w = g0.shape
    # Step 3 for all areas at once: how different each one is if it stayed where it was.
    still = cv2.blur(np.abs(g0 - g1), (BLOCK, BLOCK), anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)
    still = still[0:h - BLOCK + 1:STRIDE, 0:w - BLOCK + 1:STRIDE]
    noise = float(np.median(still))
    moving = []
    for iy, ix in zip(*np.nonzero(still > max(3 * noise, 2.0))):  # only areas that changed
        x, y, err0 = int(ix) * STRIDE, int(iy) * STRIDE, float(still[iy, ix])
        tpl = g0[y:y + BLOCK, x:x + BLOCK]
        if tpl.std() < 3:  # flat area: nothing to match on
            continue
        m = match(tpl, g1, x, y, SEARCH)
        if m is None:
            continue
        dx, dy = int(round(m[0] - x)), int(round(m[1] - y))
        if dx == 0 and dy == 0:
            continue
        errd = float(np.mean(np.abs(tpl - g1[y + dy:y + dy + BLOCK, x + dx:x + dx + BLOCK])))
        if m[2] > 0.8 and errd < 0.5 * err0:
            moving.append(dict(x=x, y=y, d=(m[0] - x, m[1] - y), score=m[2], err0=err0, errd=errd))
    moving.sort(key=lambda b: b["errd"])
    return noise, moving


def _grow(same, moved, seed):
    """One growth pass. `same` marks the pixels that fit the area's movement,
    `moved` those that fit it and visibly did not stay where they were."""
    h, w = same.shape
    x0, y0 = seed["x"], seed["y"]
    x1, y1 = x0 + BLOCK, y0 + BLOCK
    history = [(x0, y0, x1 - x0, y1 - y0)]
    active = ["left", "top", "right", "bottom"]
    while active:
        for side in list(active):
            if side == "left":
                strip = (x0 - GROW, y0, x0, y1)
            elif side == "right":
                strip = (x1, y0, x1 + GROW, y1)
            elif side == "top":
                strip = (x0, y0 - GROW, x1, y0)
            else:
                strip = (x0, y1, x1, y1 + GROW)
            sx0, sy0, sx1, sy1 = strip
            if sx0 < 0 or sy0 < 0 or sx1 > w or sy1 > h:
                active.remove(side)  # step 5: reached the edge of the frame
                continue
            if same[sy0:sy1, sx0:sx1].mean() < SAME_SHARE or moved[sy0:sy1, sx0:sx1].mean() < MOVED_SHARE:
                # step 4: the difference rose (or the strip is flat/still, so it
                # would fit any movement and proves nothing): stop this side
                active.remove(side)
                continue
            x0, y0, x1, y1 = min(x0, sx0), min(y0, sy0), max(x1, sx1), max(y1, sy1)
            history.append((x0, y0, x1 - x0, y1 - y0))
    return (x0, y0, x1, y1), history


def grow_region(g0, g1, seed, noise):
    """Steps 4-5: grow the area side by side while it still moves as one piece.

    Returns the grown area, the growth steps, and the area's displacement.
    """
    h, w = g0.shape
    # A light blur keeps compression noise and sub-pixel shifts from counting as "different".
    b0, b1 = cv2.GaussianBlur(g0, (0, 0), 1.0), cv2.GaussianBlur(g1, (0, 0), 1.0)
    limit = max(4 * noise, 6.0)
    d = seed["d"]
    for _ in range(2):  # the bigger area gives a better displacement; grow once more with it
        # b1 pulled back by the area's displacement: where the area really moved as
        # one piece, this lines up with b0 and the difference is only noise.
        back = cv2.warpAffine(
            b1, np.float32([[1, 0, -d[0]], [0, 1, -d[1]]]), (w, h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1000,
        )
        same = np.abs(b0 - back) < limit
        moved = same & (np.abs(b0 - b1) >= limit)
        (x0, y0, x1, y1), history = _grow(same, moved, seed)
        m = match(g0[y0:y1, x0:x1], g1, int(round(x0 + d[0])), int(round(y0 + d[1])), 3)
        if m is not None:
            d = (m[0] - x0, m[1] - y0)

    # A rectangle cannot hug a round object: the strips at its rim are mostly
    # background, so growth stops a little short. Take in the rest of the piece:
    # the connected pixels that moved with the area and did not simply stay put.
    piece = cv2.morphologyEx(moved.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(piece)
    inside = labels[y0:y1, x0:x1]
    counts = np.bincount(inside[inside > 0])
    if counts.size:
        bx, by, bw, bh = stats[int(np.argmax(counts)), :4]
        x0, y0, x1, y1 = min(x0, bx), min(y0, by), max(x1, bx + bw), max(y1, by + bh)
        history.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0)))

    x0, y0 = int(max(0, x0 - PAD)), int(max(0, y0 - PAD))
    x1, y1 = int(min(w, x1 + PAD)), int(min(h, y1 + PAD))
    history.append((x0, y0, x1 - x0, y1 - y0))
    return (x0, y0, x1 - x0, y1 - y0), history, d


def _overlap(rect, others):
    """How much `rect` and any one of `others` (all as x, y, w, h) cover each other:
    the shared area as a share of the smaller of the two."""
    x, y, w, h = rect
    best = 0.0
    for ox, oy, ow, oh in others:
        iw = min(x + w, ox + ow) - max(x, ox)
        ih = min(y + h, oy + oh) - max(y, oy)
        if iw > 0 and ih > 0:
            best = max(best, iw * ih / min(w * h, ow * oh))
    return best


def _heading_out(px, py, vel, size, frame_size):
    """Lost while on its way out of the picture? (where it would be three frames on)"""
    fx, fy = px + 3 * vel[0], py + 3 * vel[1]
    return bool(np.hypot(*vel) > 0.5 and (fx < 0 or fy < 0 or fx + size[0] > frame_size[0] or fy + size[1] > frame_size[1]))


def _follow(grays, tpl, x, y, vel, t_ref, step, others_at):
    """Follow the area frame by frame, forward (step=1) or backward (step=-1) in time.

    Returns the positions found and why the following stopped: "end" of the
    clip, "out" of the picture, "taken" by another object, or "lost".
    """
    h, w = tpl.shape
    hh, ww = grays[0].shape
    found, px, py = [], float(x), float(y)
    t = t_ref + step
    while 0 <= t < len(grays):
        gx, gy = int(round(px + vel[0])), int(round(py + vel[1]))
        m = None
        if gx >= 0 and gy >= 0 and gx + w <= ww and gy + h <= hh:
            m = match(tpl, grays[t], gx, gy, SEARCH // 2)
        if (m is None or m[2] < MIN_SCORE) and np.hypot(*vel) > SEARCH // 4:
            # not where its speed would have put it: it may have bounced or been
            # stopped, so look all around where it was
            again = match(tpl, grays[t], int(round(px)), int(round(py)), SEARCH)
            if again is not None and again[2] >= MIN_SCORE:
                m = again
        if m is None or m[2] < MIN_SCORE:
            return found, "out" if _heading_out(px, py, vel, (w, h), (ww, hh)) else "lost"
        if _overlap((m[0], m[1], w, h), others_at(t)) > OVERLAP:
            return found, "taken"  # another object already explains this area from here on
        vel = (m[0] - px, m[1] - py)
        px, py = m[0], m[1]
        found.append((t, px, py))
        t += step
    return found, "end"


def _turned(ref, rect, angle, scale):
    """The area as it looks turned by `angle` degrees and `scale` times as large, about its centre."""
    x, y, w, h = rect
    tw, th = max(4, int(round(w * scale))), max(4, int(round(h * scale)))
    m = cv2.getRotationMatrix2D((x + (w - 1) / 2, y + (h - 1) / 2), angle, scale)
    m[:, 2] += ((tw - 1) / 2 - (x + (w - 1) / 2), (th - 1) / 2 - (y + (h - 1) / 2))
    return cv2.warpAffine(ref, m, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _follow_turning(grays, rect, vel, t_ref, step, others_at):
    """Like _follow, for an area that also turns and changes size: in every frame
    the area is looked for at a few angles and sizes around the last ones found.

    Returns (t, x, y, angle, scale) per frame, and why the following stopped.
    """
    x, y, w, h = rect
    hh, ww = grays[0].shape
    ref = grays[t_ref]
    found = []
    cx, cy, angle, scale, spin = x + (w - 1) / 2, y + (h - 1) / 2, 0.0, 1.0, 0.0
    t = t_ref + step
    while 0 <= t < len(grays):
        angles = [angle + spin + k * TURN_STEP for k in (-2, -1, 0, 1, 2)]
        scales = [scale * (1 + k * SIZE_STEP) for k in (-1, 0, 1)]
        score = np.full((len(scales), len(angles)), -1.0)
        places = {}
        for i, sc in enumerate(scales):
            for j, an in enumerate(angles):
                tpl = _turned(ref, rect, an, sc)
                th, tw = tpl.shape
                gx, gy = int(round(cx + vel[0] - (tw - 1) / 2)), int(round(cy + vel[1] - (th - 1) / 2))
                if gx < 0 or gy < 0 or gx + tw > ww or gy + th > hh:
                    continue
                m = match(tpl, grays[t], gx, gy, SEARCH // 2)
                if m is not None:
                    score[i, j], places[i, j] = m[2], (m[0] + (tw - 1) / 2, m[1] + (th - 1) / 2)
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        if score[i, j] < MIN_SCORE:
            return found, "out" if _heading_out(cx - (w - 1) / 2, cy - (h - 1) / 2, vel, (w, h), (ww, hh)) else "lost"
        nx, ny = places[i, j]
        if _overlap((nx - (w - 1) / 2, ny - (h - 1) / 2, w, h), others_at(t)) > OVERLAP:
            return found, "taken"
        # between the angles and sizes tried: the top of the curve through the best one and its neighbours
        new_angle = angles[j] + (_peak(score[i, j - 1:j + 2]) * TURN_STEP if 0 < j < len(angles) - 1 and score[i, j - 1:j + 2].min() > -1 else 0.0)
        new_scale = scales[i] * (1 + (_peak(score[i - 1:i + 2, j]) * SIZE_STEP if 0 < i < len(scales) - 1 and score[i - 1:i + 2, j].min() > -1 else 0.0))
        vel, spin = (nx - cx, ny - cy), new_angle - angle
        cx, cy, angle, scale = nx, ny, new_angle, new_scale
        found.append((t, cx - (w - 1) / 2, cy - (h - 1) / 2, angle, scale))
        t += step
    return found, "end"


def track(grays, rect, t_ref, vel, others_at):
    """Follow the grown area through the clip, both ways in time from frame t_ref.

    The area is first followed as it is. If it is lost inside the picture, it is
    followed again allowing it to turn and change size; that is kept when it
    holds on clearly longer and the area really did turn or change size.
    Returns the points (t, x, y, angle, scale) and whether it enters and exits.
    """
    x, y, w, h = rect
    tpl = grays[t_ref][y:y + h, x:x + w]
    after, stop_after = _follow(grays, tpl, x, y, vel, t_ref, 1, others_at)
    before, stop_before = _follow(grays, tpl, x, y, (-vel[0], -vel[1]), t_ref, -1, others_at)
    points = [p + (0.0, 1.0) for p in before[::-1] + [(t_ref, float(x), float(y))] + after]
    if "lost" in (stop_after, stop_before):
        after2, stop_after2 = _follow_turning(grays, rect, vel, t_ref, 1, others_at)
        before2, stop_before2 = _follow_turning(grays, rect, (-vel[0], -vel[1]), t_ref, -1, others_at)
        turning = before2[::-1] + [(t_ref, float(x), float(y), 0.0, 1.0)] + after2
        angles, scales = [p[3] for p in turning], [p[4] for p in turning]
        changed = max(angles) - min(angles) >= MIN_TURN or max(scales) / min(scales) >= MIN_RESIZE
        if changed and len(turning) >= len(points) + MIN_FRAMES:
            points, stop_after, stop_before = turning, stop_after2, stop_before2
    return points, stop_before == "out", stop_after == "out"


def _still_run(xs, ys):
    """How many samples, from the first one on, stay within REST of the first."""
    far = np.nonzero(np.hypot(xs - xs[0], ys - ys[0]) > REST)[0]
    return len(xs) if far.size == 0 else int(far[0])


def _cut(ts, xs, ys, miss):
    """Where to cut a path in two: at its sharpest turn (a bounce, a hit) or where
    the single equation is furthest off, whichever leaves the two parts simplest."""
    n = len(ts)
    turn = np.hypot(np.diff(xs, 2), np.diff(ys, 2))  # the change of velocity around each sample
    tries = {int(np.argmax(miss)) + d for d in (-1, 0, 1)} | {int(np.argmax(turn)) + 1 + d for d in (-1, 0, 1)}

    def cost(k):  # how far two plain curves, one per side, stay from the path
        total = 0.0
        for part in (slice(0, k), slice(k, n)):
            u = ts[part] - ts[part][0]
            a = np.c_[np.ones_like(u), u, u * u]
            for v in (xs[part], ys[part]):
                with np.errstate(all="ignore"):
                    total += float(np.sum((a @ np.linalg.lstsq(a, v, rcond=None)[0] - v) ** 2))
        return total

    return min((int(np.clip(k, MIN_FRAMES, n - MIN_FRAMES)) for k in tries), key=cost)


def _split(ts, xs, ys):
    """Step 6: equations of time for a followed path. When one equation does not
    describe the whole path closely enough, a periodic one is tried (a swing);
    failing that, the path is cut in time and each part gets its own equation
    and its own time bounds."""
    x, y = fit_curve(ts, xs), fit_curve(ts, ys)
    n = len(ts)
    if max(x["rms"], y["rms"]) <= FIT_TOL or n < 2 * MIN_FRAMES:
        return [dict(t_start=int(ts[0]), t_end=int(ts[-1]), x=x, y=y)]
    swing = fit_periodic(ts, [xs, ys])
    if swing:  # a wide swing filmed for real is allowed a miss in proportion to its width
        width = max((np.hypot(a, b) for c in swing for _, a, b in c["waves"]), default=0.0)
        if max(c["rms"] for c in swing) <= max(FIT_TOL, SWING_TOL * width):
            return [dict(t_start=int(ts[0]), t_end=int(ts[-1]), x=swing[0], y=swing[1])]
    k = _cut(ts, xs, ys, np.hypot(xs - eval_curve(x, ts), ys - eval_curve(y, ts)))
    return _split(ts[:k], xs[:k], ys[:k]) + _split(ts[k:], xs[k:], ys[k:])


def _edge_time(seg, size, t, step, n_frames, frame_size):
    """Going on from frame t with the equation alone: the last frame at which
    the area still touches the picture."""
    ww, hh = frame_size
    w, h = size
    while 0 <= t + step < n_frames:
        x, y = float(eval_curve(seg["x"], t + step)), float(eval_curve(seg["y"], t + step))
        if x + w <= 0 or y + h <= 0 or x >= ww or y >= hh:
            break
        t += step
    return t


def _pivot(ts, xs, ys, angles, scales, size):
    """The point a turning area really turns about.

    The area was followed about the middle of its rectangle, which is rarely the
    middle of the thing itself, so the followed path wobbles once per turn. The
    pivot is the point of the area whose own path has no such wobble. Returns
    it (in the cut-out's coordinates) and the path of the area measured at it.
    """
    w, h = size
    u = ts - ts[0]
    rad = np.radians(angles)
    c, sn = scales * np.cos(rad), scales * np.sin(rad)
    zero, one = np.zeros_like(u), np.ones_like(u)
    # middle(t) = smooth path(t) - turn(t)·offset, solved for the path and the offset together
    rows_x = np.c_[one, u, u * u, zero, zero, zero, -c, -sn]
    rows_y = np.c_[zero, zero, zero, one, u, u * u, sn, -c]
    sol, *_ = np.linalg.lstsq(np.r_[rows_x, rows_y], np.r_[xs, ys], rcond=None)
    ox, oy = sol[6], sol[7]
    if np.hypot(ox, oy) > max(w, h) / 2:  # not a believable pivot: keep the middle
        return None, xs, ys
    return [float((w - 1) / 2 + ox), float((h - 1) / 2 + oy)], xs + c * ox + sn * oy - ox, ys - sn * ox + c * oy - oy


def _make_object(points, enters, exits, rect, t_ref, n_frames, frame_size):
    """Turn the followed positions into an object: equations of time with their
    bounds. Standing still before or after the movement is kept as such, not
    forced into an equation."""
    ts = np.array([p[0] for p in points], dtype=np.float64)
    xs = np.array([p[1] for p in points])
    ys = np.array([p[2] for p in points])
    angles, scales = np.array([p[3] for p in points]), np.array([p[4] for p in points])
    pivot = None
    if angles.max() - angles.min() >= PIVOT_TURN:
        pivot, xs, ys = _pivot(ts, xs, ys, angles, scales, rect[2:])
    head, tail = _still_run(xs, ys), _still_run(xs[::-1], ys[::-1])
    rest_before, rest_after = head >= 4, tail >= 4
    a = head - 1 if rest_before else 0
    b = len(ts) - tail if rest_after else len(ts) - 1
    if b - a + 1 < MIN_FRAMES or np.hypot(xs[b] - xs[a], ys[b] - ys[a]) < MIN_TRAVEL:
        return None
    segments = _split(ts[a:b + 1], xs[a:b + 1], ys[a:b + 1])
    enters, exits = bool(enters and not rest_before), bool(exits and not rest_after)
    turn_eq = fit_curve(ts[a:b + 1], angles[a:b + 1]) if angles.max() - angles.min() >= MIN_TURN else None
    size_eq = fit_curve(ts[a:b + 1], scales[a:b + 1]) if scales.max() / scales.min() >= MIN_RESIZE else None
    size = rect[2:]
    t_start, t_end = segments[0]["t_start"], segments[-1]["t_end"]
    return dict(
        rect=[int(v) for v in rect],      # the area in frame t_ref
        t_ref=int(t_ref),
        segments=segments,                # each: an equation for x and y, and the frames it holds for
        rest_before=bool(rest_before), rest_after=bool(rest_after),
        enters=enters, exits=exits,
        pivot=pivot,    # the point of the cut-out it turns about (None: its middle)
        turn=turn_eq,   # degrees turned since frame t_ref, as an equation of time (None: it does not turn)
        size=size_eq,   # size as a share of its size in frame t_ref (None: it keeps its size)
        # first and last frame in which the object is drawn
        t_first=int(ts[0]) if rest_before else (_edge_time(segments[0], size, t_start, -1, n_frames, frame_size) if enters else t_start),
        t_last=int(ts[-1]) if rest_after else (_edge_time(segments[-1], size, t_end, 1, n_frames, frame_size) if exits else t_end),
    )


def _segment(obj, t):
    """The equation in force at frame t, and t itself held at the bounds if the object rests there."""
    segments = obj["segments"]
    if obj["rest_before"]:
        t = max(t, segments[0]["t_start"])
    if obj["rest_after"]:
        t = min(t, segments[-1]["t_end"])
    for seg in segments:
        if t <= seg.get("until", seg["t_end"]):  # "until": the exact moment of a bounce, between two frames
            return seg, t
    return segments[-1], t


def own_time(obj, t):
    """The object's own time at frame t. An edited object may carry a clock of its
    own: it runs `rate` times as fast as the clip from frame `origin` on."""
    clock = obj.get("clock")
    return t if not clock else clock["origin"] + clock["rate"] * (t - clock["origin"])


def position(obj, t):
    seg, t = _segment(obj, own_time(obj, t))
    return float(eval_curve(seg["x"], t)), float(eval_curve(seg["y"], t))


def turn_and_size(obj, t):
    """Degrees turned and size (1 = as in frame t_ref) at time t."""
    if not obj.get("turn") and not obj.get("size"):
        return 0.0, 1.0
    _, t = _segment(obj, own_time(obj, t))
    return (float(eval_curve(obj["turn"], t)) if obj.get("turn") else 0.0, float(eval_curve(obj["size"], t)) if obj.get("size") else 1.0)


def placement(obj, t):
    """The 2x3 matrix that puts the object's cut-out into the picture at time t."""
    x, y = position(obj, t)
    angle, scale = turn_and_size(obj, t)
    if angle == 0.0 and scale == 1.0:
        return np.float32([[1, 0, x], [0, 1, y]])
    w, h = obj["rect"][2:]
    m = cv2.getRotationMatrix2D(tuple(obj.get("pivot") or ((w - 1) / 2, (h - 1) / 2)), angle, scale)
    m[:, 2] += (x, y)
    return np.float32(m)


def corners(obj, t):
    """The four corners of the object's area at time t, turned and sized."""
    w, h = obj["rect"][2:]
    box = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    m = placement(obj, t)
    return box @ m[:, :2].T + m[:, 2]


def extent(obj, t):
    """The upright box (x, y, w, h) that holds the object at time t."""
    c = corners(obj, t)
    x0, y0 = c.min(axis=0)
    x1, y1 = c.max(axis=0)
    return float(x0), float(y0), float(x1 - x0), float(y1 - y0)


def velocity(obj, t):
    t = own_time(obj, t)
    seg, held = _segment(obj, t)
    if held != t:
        return 0.0, 0.0  # standing still
    speedup = obj["clock"]["rate"] if obj.get("clock") else 1.0
    return float(rate(seg["x"], t)) * speedup, float(rate(seg["y"], t)) * speedup


def is_visible(obj, t):
    return obj["t_first"] <= own_time(obj, t) <= obj["t_last"]


def find_objects(grays):
    """Run steps 1-6 over the whole clip. Returns the moving objects and the noise level."""
    n = len(grays)
    hh, ww = grays[0].shape
    objects, noises = [], []

    def rects_at(t):
        return [extent(o, t) for o in objects if is_visible(o, t)]

    for t0 in range(0, n - 1, SEED_EVERY):
        g0, d0 = grays[t0], detail(grays[t0])
        # A slow area barely differs from its surroundings one frame later, so look
        # further ahead until the areas that move have moved far enough to tell apart.
        candidates, gap = [], 1
        for step in (1, 2, 4, 8):
            if t0 + step >= n:
                break
            gap = step
            noise, candidates = scan_blocks(d0, detail(grays[t0 + gap]))
            if gap == 1:
                noises.append(noise)
            if candidates and np.median([np.hypot(*c["d"]) for c in candidates]) >= MIN_SHIFT:
                break
        taken = rects_at(t0)
        for seed in candidates:
            if _overlap((seed["x"], seed["y"], BLOCK, BLOCK), taken) > OVERLAP:
                continue
            rect, history, d = grow_region(g0, grays[t0 + gap], seed, noise)
            if _overlap(rect, taken) > OVERLAP:
                continue
            if rect[0] == 0 or rect[1] == 0 or rect[0] + rect[2] == ww or rect[1] + rect[3] == hh:
                continue  # cut off by the frame edge: wait until it is fully in view
            taken.append(rect)
            points, enters, exits = track(grays, rect, t0, (d[0] / gap, d[1] / gap), rects_at)
            obj = _make_object(points, enters, exits, rect, t0, n, (ww, hh))
            if obj is None:
                continue
            obj.update(
                id=len(objects),
                seed=[seed["x"], seed["y"], BLOCK, BLOCK],
                growth=[[int(v) for v in r] for r in history],
                track=dict(t=[p[0] for p in points], x=[p[1] for p in points], y=[p[2] for p in points], angle=[p[3] for p in points], scale=[p[4] for p in points]),
            )
            objects.append(obj)
    return objects, float(np.median(noises)) if noises else 1.0


def build_background(frames, objects):
    """The first frame with the objects removed: every pixel an object hides there
    is taken from the first later frame in which no object is over it.

    Also returns the pixels that stay hidden for the whole clip.
    """
    hh, ww = frames[0].shape[:2]

    def cover(t):
        mask = np.zeros((hh, ww), bool)
        for obj in objects:
            if is_visible(obj, t):
                x, y, w, h = extent(obj, t)
                mask[max(0, int(y) - 2):max(0, int(np.ceil(y + h)) + 2), max(0, int(x) - 2):max(0, int(np.ceil(x + w)) + 2)] = True
        return mask

    hidden = cover(0)
    bg = frames[0].astype(np.float32).copy()
    for t in range(1, len(frames)):
        if not hidden.any():
            break
        shown = hidden & ~cover(t)
        bg[shown] = frames[t][shown]
        hidden &= ~shown
    return bg, hidden


def cut_sprite(frames, bg, hidden, obj, noise):
    """The object's pixels and its outline (alpha), cut out of frame t_ref."""
    x, y, w, h = obj["rect"]
    patch = frames[obj["t_ref"]][y:y + h, x:x + w].astype(np.float32)
    if hidden[y:y + h, x:x + w].mean() > 0.1:  # what is behind it was never seen: keep the whole area
        return patch, np.ones((h, w), np.float32)
    diff = np.abs(cv2.GaussianBlur(patch, (0, 0), 1.0) - cv2.GaussianBlur(bg[y:y + h, x:x + w], (0, 0), 1.0))
    mask = (diff.max(axis=2) > max(6 * noise, 12.0)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    alpha = np.zeros((h, w), np.float32)
    if contours:
        cv2.drawContours(alpha, [max(contours, key=cv2.contourArea)], -1, 1.0, -1)
    return patch, cv2.GaussianBlur(alpha, (0, 0), 0.8)
