"""Generated test clips, one per phenomenon, each with its ground truth.

    pendulum   a ball swinging on a pendulum: periodic motion
    bounce     a ball falling under gravity and bouncing off the floor
    spin       a patterned square that turns and grows while it moves
    collide    a rolling ball hits a ball at rest
    camera     the ball-and-shadow clip filmed by a camera that pans and zooms

    python make_cases.py bounce --out out/bounce.mp4
"""
import argparse
import json

import cv2
import numpy as np

import make_video
from make_video import FPS, H, NOISE, W, make_background, make_ball
from phenomena.io import write_video


def paste(frame, sprite, alpha, cx, cy, angle=0.0, scale=1.0):
    """Put a sprite on the frame, centred at (cx, cy), turned by `angle` degrees and scaled."""
    h, w = sprite.shape[:2]
    m = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, scale)
    m[:, 2] += (cx - (w - 1) / 2, cy - (h - 1) / 2)
    s = cv2.warpAffine(sprite, m, (W, H), flags=cv2.INTER_LINEAR)
    a = cv2.warpAffine(alpha, m, (W, H), flags=cv2.INTER_LINEAR)[..., None]
    return frame * (1 - a) + s * a


def finish(frame, rng):
    return np.clip(frame + rng.normal(0, NOISE, frame.shape), 0, 255).astype(np.uint8)


def pendulum(frames=150, seed=11):
    rng = np.random.default_rng(seed)
    bg = make_background(rng)
    ball, alpha = make_ball(rng, 22)
    pivot, length, swing, period = (240.0, -60.0), 230.0, 0.55, 60.0  # px, px, rad, frames
    out = []
    for t in range(frames):
        theta = swing * np.sin(2 * np.pi * t / period)
        out.append(finish(paste(bg, ball, alpha, pivot[0] + length * np.sin(theta), pivot[1] + length * np.cos(theta)), rng))
    return out, dict(period_frames=period, swing_px=length * np.sin(swing), length_px=length)


def bounce(frames=150, seed=12):
    rng = np.random.default_rng(seed)
    bg = make_background(rng, line=False)
    r, floor, gravity, keep = 20, 316.0, 0.35, 0.78  # floor: where the ball's lowest point stops
    ground = bg[int(floor) + 1:] * 0.35 + np.float32([40, 60, 80])  # the floor: everything below is dark ground
    bg[int(floor) + 1:] = ground
    ball, alpha = make_ball(rng, r)
    x, y, vx, vy = 70.0, 60.0, 2.2, 0.0
    out, hits = [], []
    for t in range(frames):
        out.append(finish(paste(bg, ball, alpha, x, y), rng))
        left = 1.0  # the share of this frame's time still to go
        while True:  # free flight, with the bounce placed inside the frame it happens in
            reach = floor - r - y
            disc = vy * vy + 2 * gravity * reach
            hit = (-vy + np.sqrt(disc)) / gravity if disc >= 0 else np.inf
            if hit > left:
                break
            vy = -(vy + gravity * hit) * keep
            y = floor - r
            hits.append(round(t + 1 - left + hit, 2))
            left -= hit
        y += vy * left + 0.5 * gravity * left * left
        vy += gravity * left
        x += vx
    return out, dict(gravity_px_per_frame2=gravity, bounce_keeps=keep, floor_y=floor, bounces_at=hits, vx=vx)


def spin(frames=120, seed=13):
    rng = np.random.default_rng(seed)
    bg = make_background(rng)
    size = 56
    cells = rng.integers(40, 235, (4, 4, 3)).astype(np.float32)
    square = cv2.resize(cells, (size, size), interpolation=cv2.INTER_NEAREST)
    square += 10 * cv2.GaussianBlur(rng.normal(0, 1, (size, size, 1)).astype(np.float32), (0, 0), 1.0)[..., None]
    alpha = np.ones((size, size), np.float32)
    turn, grow, start, velocity = 2.5, 0.004, (95.0, 110.0), (2.4, 1.0)  # degrees/frame, share of size/frame
    out = [finish(paste(bg, np.clip(square, 0, 255), alpha, start[0] + velocity[0] * t, start[1] + velocity[1] * t, turn * t, 1 + grow * t), rng) for t in range(frames)]
    return out, dict(turn_deg_per_frame=turn, grow_per_frame=grow, velocity=velocity)


def collide(frames=90, seed=14):
    rng = np.random.default_rng(seed)
    bg = make_background(rng)
    r, keep, speed = 22, 0.9, 5.0
    a, a_alpha = make_ball(rng, r)
    b, b_alpha = make_ball(np.random.default_rng(seed + 1), r)
    b = b[..., ::-1].copy()  # another colour
    ax, bx, y = 60.0, 262.0, 190.0
    va, vb, hit_at = speed, 0.0, None
    out = []
    for t in range(frames):
        out.append(finish(paste(paste(bg, a, a_alpha, ax, y), b, b_alpha, bx, y), rng))
        if hit_at is None and bx - (ax + va) <= 2 * r:  # they touch during this frame
            before = (bx - ax - 2 * r) / va
            ax += va * before
            hit_at = round(t + before, 2)
            va, vb = speed * (1 - keep) / 2, speed * (1 + keep) / 2  # equal masses
            ax, bx = ax + va * (1 - before), bx + vb * (1 - before)
        else:
            ax, bx = ax + va, bx + vb
    return out, dict(speed_before=speed, speeds_after=(speed * (1 - keep) / 2, speed * (1 + keep) / 2), hit_at=hit_at, keeps=keep)


def camera(seed=15):
    rng = np.random.default_rng(seed)
    pan, zoom = (0.10, -0.04), 0.0003  # px/frame, share of size/frame
    out = []
    for t, frame in enumerate(make_video.render()):
        z = 1 + zoom * t
        m = np.float32([[z, 0, pan[0] * t + (1 - z) * W / 2], [0, z, pan[1] * t + (1 - z) * H / 2]])
        out.append(finish(cv2.warpAffine(frame.astype(np.float32), m, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT), rng))
    return out, dict(pan_px_per_frame=pan, zoom_per_frame=zoom)


CASES = dict(pendulum=pendulum, bounce=bounce, spin=spin, collide=collide, camera=camera)


def make(name, out=None):
    """Write the clip; returns its path and its ground truth."""
    frames, truth = CASES[name]()
    out = out or f"out/{name}.mp4"
    write_video(out, frames, FPS)
    return out, dict(truth, case=name, fps=FPS, frames=len(frames))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", choices=sorted(CASES))
    ap.add_argument("--out")
    args = ap.parse_args()
    path, truth = make(args.case, args.out)
    print(f"wrote {path}")
    print(json.dumps(truth, indent=2))
