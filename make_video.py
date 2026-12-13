"""Synthetic test clip: a ball moving in one direction, plus a shadow that grows.

The ground truth is printed so the equations the analysis recovers can be
checked against it.
"""
import argparse
import json

import cv2
import numpy as np

from phenomena.io import write_video

W, H, FPS, FRAMES = 480, 360, 30, 90

BALL = dict(radius=26, start=(60.0, 70.0), velocity=(4.4, 2.4), acceleration=(0.0, 0.0))  # px, px/frame, px/frame²
SHADOW = dict(
    center=(330.0, 230.0),
    squash=0.7,          # vertical radius = squash * horizontal radius
    start_frame=10,
    growth=1.2,          # px of horizontal radius per frame
    soft=12.0,           # width of the soft edge, px
    gain=(0.62, 0.56, 0.50),  # B, G, R inside the shadow (slightly blue)
)
NOISE = 1.5


def make_background(rng, line=True):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.stack(
        [150 + 30 * xx / W, 165 - 20 * yy / H, 170 + 15 * (xx + yy) / (W + H)], -1
    )
    tex = rng.normal(0, 1, (H, W)).astype(np.float32)
    tex = cv2.GaussianBlur(tex, (0, 0), 2.0)
    tex /= tex.std()
    img = base + 14 * tex[..., None]
    cv2.rectangle(img, (300, 36), (384, 88), (95, 125, 205), -1)
    cv2.circle(img, (120, 280), 34, (205, 150, 110), -1)
    if line:
        cv2.line(img, (0, 330), (W, 310), (70, 70, 70), 3, cv2.LINE_AA)
    return np.clip(img, 0, 255).astype(np.float32)


def make_ball(rng, r):
    """Ball sprite (BGR float) and its anti-aliased alpha."""
    size = 2 * r + 5
    c = size / 2 - 0.5
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dist = np.hypot(xx - c, yy - c)
    alpha = np.clip(r + 0.5 - dist, 0, 1)

    shade = 1.0 - 0.45 * (dist / r) ** 2
    highlight = np.exp(-(((xx - c + 0.35 * r) ** 2 + (yy - c + 0.35 * r) ** 2) / (0.12 * r * r)))
    color = np.float32([40, 95, 235])  # orange-red, BGR
    img = color * shade[..., None] + 90 * highlight[..., None]

    stripes = np.sin((xx + 0.6 * yy) * 0.55) > 0.55
    img[stripes] *= 0.45
    tex = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 1.2)
    img += 16 * (tex / tex.std())[..., None]
    return np.clip(img, 0, 255).astype(np.float32), alpha.astype(np.float32)


def shadow_gain(t):
    s = SHADOW
    radius = max(0.0, s["growth"] * (t - s["start_frame"]))
    if radius <= 0:
        return None
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rho = np.hypot(xx - s["center"][0], (yy - s["center"][1]) / s["squash"])
    x = np.clip((radius - rho) / s["soft"] + 0.5, 0, 1)
    m = x * x * (3 - 2 * x) * min(1.0, radius / s["soft"])
    return 1.0 - m[..., None] * (1.0 - np.float32(s["gain"]))


def render(seed=7):
    rng = np.random.default_rng(seed)
    bg = make_background(rng)
    ball, alpha = make_ball(rng, BALL["radius"])
    half = ball.shape[0] / 2 - 0.5
    frames = []
    for t in range(FRAMES):
        cx = BALL["start"][0] + BALL["velocity"][0] * t + 0.5 * BALL["acceleration"][0] * t * t
        cy = BALL["start"][1] + BALL["velocity"][1] * t + 0.5 * BALL["acceleration"][1] * t * t
        m = np.float32([[1, 0, cx - half], [0, 1, cy - half]])
        b = cv2.warpAffine(ball, m, (W, H), flags=cv2.INTER_LINEAR)
        a = cv2.warpAffine(alpha, m, (W, H), flags=cv2.INTER_LINEAR)[..., None]
        frame = bg * (1 - a) + b * a
        gain = shadow_gain(t)
        if gain is not None:
            frame = frame * gain
        frame = frame + rng.normal(0, NOISE, frame.shape)
        frames.append(np.clip(frame, 0, 255).astype(np.uint8))
    return frames


def ground_truth():
    return dict(
        fps=FPS,
        frames=FRAMES,
        ball=dict(BALL),
        shadow=dict(
            SHADOW,
            width_px_per_frame=2 * SHADOW["growth"],
            height_px_per_frame=2 * SHADOW["growth"] * SHADOW["squash"],
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="out/ball.mp4")
    args = ap.parse_args()
    codec = write_video(args.out, render(), FPS)
    print(f"wrote {args.out} ({codec})")
    print(json.dumps(ground_truth(), indent=2))
