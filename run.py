"""Analyze a clip into a model (equations), rebuild every frame from the model, compare.

    python run.py                 # makes the synthetic ball clip and runs on it
    python run.py some_clip.mp4   # runs on your own clip
"""
import argparse
import json
import os

import cv2
import numpy as np

from phenomena import camera, exposure, laws, motion
from phenomena.fit import describe
from phenomena.io import read_video, write_video
from phenomena.light import estimate_lighting
from phenomena.render import light_polygon, load_model, render_frame, render_motion, save_model


def analyze(frames, fps):
    grays = [motion.gray(f) for f in frames]
    sway = camera.estimate(grays)
    if sway:  # from here on, work on the frames as a still camera would have seen them
        frames = camera.steady(frames, sway)
        grays = [motion.gray(f) for f in frames]
    objects, noise = motion.find_objects(grays)
    background, hidden = motion.build_background(frames, objects)
    sprites = [motion.cut_sprite(frames, background, hidden, o, noise) for o in objects]
    diagnostics = dict(
        noise=noise,
        objects=[dict(seed=o.pop("seed"), growth=o.pop("growth"), track=o.pop("track")) for o in objects],
    )
    h, w = frames[0].shape[:2]
    model = dict(meta=dict(width=w, height=h, fps=fps, frames=len(frames)), camera=sway, exposure=None, objects=objects, lighting=None)
    assets = dict(background=background, sprites=sprites)
    model["exposure"] = exposure.estimate(frames, lambda t: render_motion(model, assets, t))

    def predict(t):  # the frame by motion and overall brightness; what is left is local lighting
        canvas, cover = render_motion(model, assets, t)
        return exposure.apply(model["exposure"], canvas, t), cover

    model["lighting"], diagnostics["lighting"] = estimate_lighting(frames, predict, noise)
    laws.annotate(model)  # the law behind each equation, and the bounces and hits between them
    return model, assets, diagnostics


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def label(img, text):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (0, 0), (w + 12, h + 12), (0, 0, 0), -1)
    cv2.putText(img, text, (6, h + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def overlay(frame, model, t, highlight=None):
    """The frame with what the model says is there: object boxes, velocity, light outline.

    `highlight` is the id of one object to draw with a thicker box.
    """
    img = frame.copy()
    def seen(points):  # where the camera, as it stands at time t, sees these points
        return camera.to_view(model.get("camera"), t, points, frame.shape)

    for obj in model["objects"]:
        if not motion.is_visible(obj, t):
            continue
        box = seen(motion.corners(obj, t))
        cv2.polylines(img, [np.round(box).astype(np.int32)], True, (0, 255, 0), 3 if obj["id"] == highlight else 1, cv2.LINE_AA)
        vx, vy = motion.velocity(obj, t)
        c = tuple(int(v) for v in np.round(box.mean(axis=0)))
        cv2.arrowedLine(img, c, (int(round(c[0] + 8 * vx)), int(round(c[1] + 8 * vy))), (0, 255, 0), 2, cv2.LINE_AA, tipLength=0.25)
    poly = light_polygon(model.get("lighting"), t)
    if poly is not None:
        poly = seen(poly)
        cv2.polylines(img, [np.round(poly).astype(np.int32)], True, (0, 255, 255), 1, cv2.LINE_AA)
        for p in np.round(poly).astype(int):
            cv2.circle(img, (int(p[0]), int(p[1])), 2, (0, 255, 255), -1)
    return img


def panels(frame, recon, model, t):
    diff = np.clip(np.abs(frame.astype(np.int16) - recon.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
    return [
        label(frame.copy(), f"original  t={t}"),
        label(overlay(frame, model, t), "model: region, velocity, light outline"),
        label(recon.copy(), "rebuilt from the model"),
        label(diff, "|original - rebuilt| x4"),
    ]


def growth_picture(frames, model, diag):
    """The growth steps of the first object, drawn on the frame it was found in."""
    if not model["objects"]:
        return label(cv2.resize(frames[0], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), "no moving area found")
    img = cv2.resize(frames[model["objects"][0]["t_ref"]], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    obj = diag["objects"][0]
    steps = obj["growth"]
    for i, (x, y, w, h) in enumerate(steps):
        k = i / max(len(steps) - 1, 1)
        color = (int(255 * (1 - k)), int(255 * k), 0)  # blue -> green as it grows
        cv2.rectangle(img, (2 * x, 2 * y), (2 * (x + w), 2 * (y + h)), color, 1)
    x, y, w, h = obj["seed"]
    cv2.rectangle(img, (2 * x, 2 * y), (2 * (x + w), 2 * (y + h)), (0, 0, 255), 2)
    return label(img, "red: starting area   blue->green: growth steps")


def lifetime(o):
    """In words: when the object is there and what it does outside its equations."""
    parts = [f"moves during frames {o['segments'][0]['t_start']}..{o['segments'][-1]['t_end']}"]
    if o["rest_before"]:
        parts.insert(0, f"stands still from frame {o['t_first']}")
    elif o["enters"]:
        parts.insert(0, f"enters the frame around frame {o['t_first']}")
    if o["rest_after"]:
        parts.append(f"then stands still until frame {o['t_last']}")
    elif o["exits"]:
        parts.append(f"then leaves the frame by frame {o['t_last']}")
    return ", ".join(parts)


def report(model, scores, sizes):
    fps = model["meta"]["fps"]
    lines = [f"clip: {model['meta']['width']}x{model['meta']['height']}, {model['meta']['frames']} frames, {fps:g} fps", ""]
    sway = model.get("camera")
    if sway:
        far, zoom = camera.reach(sway, model["meta"]["frames"])
        moved = f"moves by up to {far:.1f} px" + (f" and zooms by up to {100 * zoom:.1f}%" if sway.get("zoom") else "")
        if sway.get("equation"):
            lines.append(f"camera: {moved}, following equations:")
            lines += [f"      {describe(c, k, fine=k == 'zoom')}" for k, c in sway["equation"].items()]
        else:
            lines.append(f"camera: {moved}; it follows no equation, so one shift per frame is kept")
    else:
        lines.append("camera: still")
    if model.get("exposure"):
        lines.append(f"brightness of the whole picture: changes by up to {100 * np.abs(np.array(model['exposure']['gain']) - 1).max():.0f}%; one gain and offset per colour per frame is kept")
    else:
        lines.append("brightness of the whole picture: steady")
    lines.append(f"moving objects: {len(model['objects'])}")
    for o in model["objects"]:
        w, h = o["rect"][2:]
        vx, vy = motion.velocity(o, o["segments"][0]["t_start"])
        lines.append(f"  #{o['id']}: area {w}x{h}; {lifetime(o)}")
        for seg in o["segments"]:
            law = seg.get("law", {})
            lines += [
                f"      frames {seg['t_start']}..{seg['t_end']}:   [fit error {max(seg['x']['rms'], seg['y']['rms']):.2f} px]   law: "
                + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else str(v) for k, v in law.items()),
                f"          {describe(seg['x'], 'x')}",
                f"          {describe(seg['y'], 'y')}",
            ]
        lines.append(f"      velocity at start: ({vx:.2f}, {vy:.2f}) px/frame = {float(np.hypot(vx, vy)) * fps:.0f} px/s, direction {np.degrees(np.arctan2(vy, vx)):.1f} deg")
        if o.get("turn"):
            lines.append(f"      turning (degrees since frame {o['t_ref']}): {describe(o['turn'], 'turn')}")
        if o.get("size"):
            lines.append(f"      size (1 = as in frame {o['t_ref']}): {describe(o['size'], 'size', fine=True)}")
    for e in model.get("events", []):
        if e["kind"] == "bounce":
            lines.append(f"  event, frame {e['t']:.2f}: #{e['object']} bounces off a surface and keeps {100 * e['keeps']:.0f}% of its speed into it")
        else:
            lines.append(f"  event, frame {e['t']:.2f}: #{e['objects'][0]} hits #{e['objects'][1]}; {100 * e['keeps']:.0f}% of the closing speed is kept, mass ratio {e['mass_ratio']:.2f}")
    light = model["lighting"]
    lines.append("")
    if light:
        inside = light["profile"]["gain"][-1]
        lines += [
            f"lighting: {light['kind']}, frames {light['t_start']}..{light['t_end']}, outline of {len(light['shape'])} points",
            f"      {describe(light['w'], 'width')}    [fit error {light['w']['rms']:.2f} px]",
            f"      {describe(light['h'], 'height')}    [fit error {light['h']['rms']:.2f} px]",
            f"      {describe(light['cx'], 'cx')}",
            f"      {describe(light['cy'], 'cy')}",
            f"      brightness inside (B, G, R): {inside[0]:.2f}, {inside[1]:.2f}, {inside[2]:.2f}",
        ]
    else:
        lines.append("lighting: no change found")
    lines += ["", "how close the rebuilt frames are to the original (PSNR, higher is closer):"]
    for name, values in scores.items():
        lines.append(f"  {name:<28} mean {np.mean(values):5.1f} dB   worst frame {np.min(values):5.1f} dB")
    lines += ["", f"model on disk: {sizes['model']:,} bytes (background + cut-outs + equations); source clip: {sizes['clip']:,} bytes"]
    return "\n".join(lines)


def truth_text(truth):
    if "ball" not in truth:  # one of the other generated clips
        return "\n\nground truth of the generated clip:\n  " + json.dumps(truth)
    b, s = truth["ball"], truth["shadow"]
    return (
        "\n\nground truth of the synthetic clip:"
        f"\n  ball velocity ({b['velocity'][0]}, {b['velocity'][1]}) px/frame"
        f"\n  shadow from frame {s['start_frame']}, width +{s['width_px_per_frame']:.2f} px/frame, height +{s['height_px_per_frame']:.2f} px/frame,"
        f" brightness inside (B, G, R) {s['gain'][0]}, {s['gain'][1]}, {s['gain'][2]}"
    )


def make_demo():
    """Write the synthetic ball clip. Returns its path and its ground truth."""
    import make_video
    path = os.path.join("out", "ball.mp4")
    write_video(path, make_video.render(), make_video.FPS)
    return path, make_video.ground_truth()


def process(video, out=None, max_frames=300, truth=None, keep=False):
    """Clip -> model on disk -> frames rebuilt from the model -> comparison files.

    Used by both the command line and the desktop app. With `keep`, the frames
    and the loaded model are returned too, so a viewer can show them.
    """
    out = out or os.path.join("out", os.path.splitext(os.path.basename(video))[0])
    frames, fps = read_video(video, max_frames)

    model, assets, diag = analyze(frames, fps)
    save_model(out, model, assets)
    with open(os.path.join(out, "analysis.json"), "w") as f:
        json.dump(diag, f, default=lambda v: v.tolist())

    # Rebuild from what is on disk only: the background, the cut-outs and the equations.
    model, assets = load_model(out)
    n = len(frames)
    rebuilt = [render_frame(model, assets, t) for t in range(n)]
    scores = {
        "key frame held still": [psnr(frames[t], frames[0]) for t in range(n)],
        "motion equations only": [psnr(frames[t], render_frame(model, assets, t, lighting=False)) for t in range(n)],
        "motion + lighting equations": [psnr(frames[t], rebuilt[t]) for t in range(n)],
    }

    write_video(os.path.join(out, "rebuilt.mp4"), rebuilt, fps)
    grid = []
    for t in range(n):
        p = panels(frames[t], rebuilt[t], model, t)
        grid.append(np.vstack([np.hstack(p[:2]), np.hstack(p[2:])]))
    write_video(os.path.join(out, "compare.mp4"), grid, fps)
    picks = sorted(set(int(round(k * (n - 1))) for k in (0.1, 0.4, 0.68, 0.95)))
    cv2.imwrite(os.path.join(out, "sheet.png"), np.vstack([np.hstack(panels(frames[t], rebuilt[t], model, t)) for t in picks]))
    cv2.imwrite(os.path.join(out, "growth.png"), growth_picture(camera.steady(frames, model.get("camera")), model, diag))

    sizes = dict(
        model=sum(os.path.getsize(os.path.join(out, f)) for f in ["model.json", "background.png"] + [f"sprite_{i}.png" for i in range(len(model["objects"]))]),
        clip=os.path.getsize(video),
    )
    text = report(model, scores, sizes) + (truth_text(truth) if truth else "")
    with open(os.path.join(out, "report.txt"), "w") as f:
        f.write(text + "\n")
    result = dict(out=out, model=model, scores=scores, sizes=sizes, truth=truth, text=text)
    if keep:
        result.update(frames=frames, assets=assets)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?", help="clip to analyze (default: generate the synthetic ball clip)")
    ap.add_argument("--out", help="output folder (default: out/<clip name>)")
    ap.add_argument("--max-frames", type=int, default=300)
    args = ap.parse_args()

    truth = None
    if args.video is None:
        args.video, truth = make_demo()
    result = process(args.video, args.out, args.max_frames, truth)
    print(result["text"])
    print(f"\noutputs in {result['out']}/: model.json, background.png, sprite_*.png, rebuilt.mp4, compare.mp4, sheet.png, growth.png, report.txt")


if __name__ == "__main__":
    main()
