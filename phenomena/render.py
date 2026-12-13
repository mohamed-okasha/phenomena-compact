"""The model on disk, and rebuilding frames from it.

A model is: one background image, one cut-out per moving object, and a small
JSON file of equations. Every frame of the clip is regenerated from those.
"""
import json
import os

import cv2
import numpy as np

from . import camera, exposure
from .fit import eval_curve
from .motion import is_visible, placement


def save_model(out_dir, model, assets):
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, "background.png"), np.clip(np.rint(assets["background"]), 0, 255).astype(np.uint8))
    for i, (sprite, alpha) in enumerate(assets["sprites"]):
        bgra = np.dstack([np.clip(np.rint(sprite), 0, 255), np.rint(alpha * 255)]).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, f"sprite_{i}.png"), bgra)
    with open(os.path.join(out_dir, "model.json"), "w") as f:
        json.dump(model, f, indent=1)


def load_model(out_dir):
    with open(os.path.join(out_dir, "model.json")) as f:
        model = json.load(f)
    background = cv2.imread(os.path.join(out_dir, "background.png")).astype(np.float32)
    sprites = []
    for i in range(len(model["objects"])):
        bgra = cv2.imread(os.path.join(out_dir, f"sprite_{i}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
        sprites.append((np.ascontiguousarray(bgra[..., :3]), np.ascontiguousarray(bgra[..., 3]) / 255.0))
    return model, dict(background=background, sprites=sprites)


def render_motion(model, assets, t):
    """Background plus every object at the place its equation puts it at time t.

    Also returns how much of each pixel is covered by an object.
    """
    canvas = assets["background"].copy()
    h, w = canvas.shape[:2]
    cover = np.zeros((h, w), np.float32)
    for obj, (sprite, alpha) in zip(model["objects"], assets["sprites"]):
        if not is_visible(obj, t):
            continue
        m = placement(obj, t)
        s = cv2.warpAffine(sprite, m, (w, h), flags=cv2.INTER_LINEAR)
        a = cv2.warpAffine(alpha, m, (w, h), flags=cv2.INTER_LINEAR)
        canvas = canvas * (1 - a[..., None]) + s * a[..., None]
        cover = np.maximum(cover, a)
    return canvas, cover


def light_polygon(light, t):
    """The closed outline of the lit/shaded region at time t, from its equations."""
    if not light or not light["t_start"] <= t <= light["t_end"]:
        return None
    w, h = float(eval_curve(light["w"], t)), float(eval_curve(light["h"], t))
    if w < 2 or h < 2:
        return None
    center = [float(eval_curve(light["cx"], t)), float(eval_curve(light["cy"], t))]
    return np.float32(light["shape"]) * np.float32([w / 2, h / 2]) + np.float32(center)


def signed_distance(poly, shape_hw):
    """Distance of every pixel to the outline: positive inside, negative outside."""
    mask = np.zeros(shape_hw, np.uint8)
    cv2.fillPoly(mask, [np.round(poly * 16).astype(np.int32)], 255, lineType=cv2.LINE_AA, shift=4)
    inside = (mask > 127).astype(np.uint8)
    return cv2.distanceTransform(inside, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)


def light_gain(light, t, shape_hw):
    """Per-pixel, per-channel brightness factor at time t (None when nothing to apply)."""
    poly = light_polygon(light, t)
    if poly is None:
        return None
    sd = signed_distance(poly, shape_hw)
    dist = np.float32(light["profile"]["distance"])
    gain = np.float32(light["profile"]["gain"])
    return np.stack([np.interp(sd, dist, gain[:, c]) for c in range(3)], -1).astype(np.float32)


def render_frame(model, assets, t, lighting=True):
    canvas, _ = render_motion(model, assets, t)
    if lighting:
        gain = light_gain(model.get("lighting"), t, canvas.shape[:2])
        if gain is not None:
            canvas = canvas * gain
    canvas = exposure.apply(model.get("exposure"), canvas, t)               # brightness of the whole picture
    canvas = camera.view(canvas, camera.pose_at(model.get("camera"), t))    # the camera's movement, put back
    return np.clip(np.rint(canvas), 0, 255).astype(np.uint8)
