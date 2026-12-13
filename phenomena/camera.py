"""The camera's own movement.

A camera on a tripod still sways by a few pixels, and one held or turned by
hand pans and zooms. Left alone, that looks like motion of the whole picture.
Here it is measured for every frame against the first frame, as a shift and,
when there is one, a zoom about the middle of the picture. It is taken out
before the analysis and put back when a frame is rebuilt.

When the movement is steady (a pan, a zoom), it is kept as equations of time.
A sway that follows no equation is kept as one shift per frame.
"""
import cv2
import numpy as np

from .fit import eval_curve, fit_curve
from .motion import match

MIN_SWAY = 0.5    # px; a camera that moves less than this over the clip is taken as still
MIN_ZOOM = 0.004  # a picture whose size changes by less than this share is taken as not zoomed
BLOCK = 32        # side of the patches that are followed
SEARCH = 16       # px; how far a patch is looked for
MIN_SCORE = 0.8   # a patch found with a lower match score is not counted
MIN_PATCHES = 6   # with fewer patches found, the frame is taken as not shifted
ZOOM_EXPLAINS = 0.5  # a zoom must leave less than this share of what a shift alone leaves unexplained
FOLLOWS = 0.3     # px; the camera follows an equation when the equation stays this close to it


def _patches(g):
    """Corners of well-textured patches spread over the picture."""
    h, w = g.shape
    pts = cv2.goodFeaturesToTrack(g, 80, 0.02, BLOCK)
    out = []
    for x, y in (pts.reshape(-1, 2) if pts is not None else []):
        x, y = int(x) - BLOCK // 2, int(y) - BLOCK // 2
        if 0 <= x <= w - BLOCK and 0 <= y <= h - BLOCK:
            out.append((x, y))
    return out


def _zoom_and_shift(src, dst, middle):
    """The zoom about `middle` and the shift that take the points src to dst,
    by the points that agree (a few moving on their own are left out)."""
    rel = src - middle
    keep = np.ones(len(src), bool)
    z, d = 1.0, np.zeros(2)
    for _ in range(4):
        r, m = rel[keep], dst[keep] - src[keep]
        # dst - src = (z - 1)·rel + d, least squares over both coordinates
        a = np.r_[np.c_[r[:, 0], np.ones(len(r)), np.zeros(len(r))], np.c_[r[:, 1], np.zeros(len(r)), np.ones(len(r))]]
        sol, *_ = np.linalg.lstsq(a, np.r_[m[:, 0], m[:, 1]], rcond=None)
        z, d = 1 + sol[0], sol[1:]
        off = np.hypot(*((dst - src) - (z - 1) * rel - d).T)
        again = off <= max(1.0, 2.5 * np.median(off[keep]))
        if again.sum() < MIN_PATCHES or (again == keep).all():
            break
        keep = again
    return float(z), d


def estimate(grays):
    """How the camera moved: None for a still camera, else a dict with

    shift     (dx, dy) of every frame against the first
    zoom      size of every frame against the first, when the camera zooms (else absent)
    equation  dx(t), dy(t) and zoom(t), when the movement follows equations (else absent)

    Patches of the first frame are looked for in every frame. The shift is the
    one most of them agree on, so things that move on their own do not pull it.
    """
    h, w = grays[0].shape
    blurred = [cv2.GaussianBlur(g, (0, 0), 1.5) for g in grays]
    patches = _patches(blurred[0])
    src = np.array(patches, dtype=np.float64).reshape(-1, 2)
    middle = np.array([(w - 1) / 2, (h - 1) / 2]) - BLOCK / 2  # of the picture, in patch-corner coordinates
    shifts, fits = [], []
    left_by_shift, left_by_zoom = 0.0, 0.0  # what the patches still disagree by, under each description
    for g in blurred:
        found, at = [], []
        for i, (x, y) in enumerate(patches):
            m = match(blurred[0][y:y + BLOCK, x:x + BLOCK], g, x, y, SEARCH)
            if m and m[2] >= MIN_SCORE:
                found.append((m[0] - x, m[1] - y))
                at.append(i)
        enough = len(found) >= MIN_PATCHES
        shifts.append(np.median(found, axis=0) if enough else (0.0, 0.0))
        fits.append(_zoom_and_shift(src[at], src[at] + np.array(found), middle) if enough else (1.0, np.zeros(2)))
        if enough:
            moved, (z, d) = np.array(found), fits[-1]
            left_by_shift += float(np.median(np.hypot(*(moved - shifts[-1]).T)))
            left_by_zoom += float(np.median(np.hypot(*(moved - (z - 1) * (src[at] - middle) - d).T)))
    zooms = np.array([f[0] for f in fits])
    # A zoom is believed only when it explains the patches clearly better than a
    # shift alone. A large thing moving across the picture also drags patches
    # apart, but no zoom about the middle accounts for that.
    zoomed = np.abs(zooms - 1).max() >= MIN_ZOOM and left_by_zoom < ZOOM_EXPLAINS * left_by_shift
    if zoomed:
        shifts = [f[1] for f in fits]
    shifts = np.round(np.array(shifts, dtype=np.float64), 2)
    if np.abs(shifts).max() < MIN_SWAY and not zoomed:
        return None
    out = dict(shift=shifts.tolist())
    if zoomed:
        out["zoom"] = np.round(zooms, 5).tolist()

    # does the movement follow equations of time?
    t = np.arange(len(grays))
    eq = dict(dx=fit_curve(t, shifts[:, 0]), dy=fit_curve(t, shifts[:, 1]))
    worst = max(eq["dx"]["rms"], eq["dy"]["rms"])
    if zoomed:
        eq["zoom"] = fit_curve(t, zooms)
        worst = max(worst, eq["zoom"]["rms"] * np.hypot(w, h) / 2)  # in px at the corner of the picture
    if worst <= FOLLOWS:
        out["equation"] = eq
    return out


def pose_at(camera, t):
    """The camera at time t: (dx, dy, zoom). From its equations when it has them;
    else between frames it is interpolated, and outside the clip it is held."""
    if not camera:
        return 0.0, 0.0, 1.0
    eq = camera.get("equation")
    if eq:
        return float(eval_curve(eq["dx"], t)), float(eval_curve(eq["dy"], t)), float(eval_curve(eq["zoom"], t)) if "zoom" in eq else 1.0
    s = np.asarray(camera["shift"])
    k = np.arange(len(s))
    zoom = float(np.interp(t, k, camera["zoom"])) if camera.get("zoom") else 1.0
    return float(np.interp(t, k, s[:, 0])), float(np.interp(t, k, s[:, 1])), zoom


def shift_at(camera, t):
    """The camera's shift at time t."""
    return pose_at(camera, t)[:2]


def reach(camera, n_frames):
    """The furthest the camera shifts over the clip, px, and the furthest it zooms from 1."""
    poses = np.array([pose_at(camera, t) for t in range(n_frames)])
    return float(np.abs(poses[:, :2]).max()), float(np.abs(poses[:, 2] - 1).max())


def _matrix(pose, shape):
    dx, dy, z = pose
    h, w = shape[:2]
    return np.float32([[z, 0, dx + (1 - z) * (w - 1) / 2], [0, z, dy + (1 - z) * (h - 1) / 2]])


def to_view(camera, t, points, shape):
    """Points of the steady picture, as the camera sees them at time t."""
    m = _matrix(pose_at(camera, t), shape)
    return np.asarray(points, dtype=np.float32) @ m[:, :2].T + m[:, 2]


def view(img, pose):
    """The steady picture as the camera in this pose sees it."""
    if tuple(pose) == (0.0, 0.0, 1.0):
        return img
    h, w = img.shape[:2]
    return cv2.warpAffine(img, _matrix(pose, img.shape), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def move(img, dx, dy):
    """The picture moved by (dx, dy) pixels."""
    return view(img, (dx, dy, 1.0))


def steady(frames, camera):
    """Every frame as a camera that did not move would have seen it.

    A camera that zooms in or pans away stops seeing the rim of the first
    picture; there, the first frame is kept.
    """
    if not camera:
        return frames
    out = []
    for t, f in enumerate(frames):
        pose = pose_at(camera, t)
        h, w = f.shape[:2]
        back = cv2.invertAffineTransform(_matrix(pose, f.shape))
        if camera.get("zoom"):
            out.append(cv2.warpAffine(f, back, (w, h), dst=frames[0].copy(), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_TRANSPARENT))
        else:
            out.append(f if pose[:2] == (0.0, 0.0) else cv2.warpAffine(f, back, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    return out
