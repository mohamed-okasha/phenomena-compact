"""Measure the model against existing techniques on one clip, per use.

    python compare.py some_clip.mp4

Four uses are measured, each against what is commonly used for it today:

  in-between frames   every second frame is hidden, then rebuilt and compared with the hidden one
  prediction          only the first part of the clip is analysed, the rest is predicted
  storage             size of the model against H.264 at the same closeness
  measurement         the position the equations give against a separate, direct measurement

Quality is PSNR against the real frames; cost is time on this machine's CPU.
"""
import argparse
import copy
import glob
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time

import cv2
import numpy as np

import run as pipeline
from phenomena import camera, motion
from phenomena.io import read_video
from phenomena.render import load_model, render_frame, save_model

FFMPEG = shutil.which("ffmpeg")


def psnr_mean(truth, made):
    return float(np.mean([pipeline.psnr(a, b) for a, b in zip(truth, made)]))


def changed(a, b):
    """Where the picture differs between two frames, with a margin: the part that moved."""
    mask = (cv2.absdiff(a, b).max(axis=2) > 25).astype(np.uint8)
    return cv2.dilate(mask, np.ones((15, 15), np.uint8)) > 0


def psnr_where(truth, made, masks):
    """PSNR over the marked pixels only."""
    values = []
    for a, b, m in zip(truth, made, masks):
        if m.sum() >= 50:
            mse = np.mean((a[m].astype(np.float32) - b[m].astype(np.float32)) ** 2)
            values.append(10 * np.log10(255.0 ** 2 / max(mse, 1e-6)))
    return float(np.mean(values)) if values else float("nan")


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def model_of(frames, fps, folder):
    """Analyse, write the model to disk and read it back, so only what is stored is used."""
    (model, assets, _), seconds = timed(lambda: pipeline.analyze(frames, fps))
    save_model(folder, model, assets)
    model, assets = load_model(folder)
    files = ["model.json", "background.png"] + [f"sprite_{i}.png" for i in range(len(model["objects"]))]
    return model, assets, seconds, sum(os.path.getsize(os.path.join(folder, f)) for f in files)


def write_pngs(frames, folder):
    for i, f in enumerate(frames):
        cv2.imwrite(os.path.join(folder, f"{i:05d}.png"), f)


def read_pngs(folder):
    return [cv2.imread(p) for p in sorted(glob.glob(os.path.join(folder, "*.png")))]


def ffmpeg(*args):
    subprocess.run([FFMPEG, "-v", "error", "-y", *args], check=True)


# ---- in-between frames

def ffmpeg_between(kept, fps, step):
    """ffmpeg's motion-compensated frame interpolation, multiplying the frame rate by `step`."""
    with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
        write_pngs(kept, src)
        _, seconds = timed(lambda: ffmpeg(
            "-framerate", f"{fps:g}", "-i", os.path.join(src, "%05d.png"),
            "-vf", f"minterpolate=fps={step * fps:g}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir",
            "-start_number", "0", os.path.join(dst, "%05d.png"),
        ))
        made = read_pngs(dst)
    return made, seconds


def flow_at(a, b, share):
    """Dense optical flow (Farneback), then both neighbours moved to the moment in between and mixed."""
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 5, 25, 3, 7, 1.5, 0)
    h, w = ga.shape
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    from_a = cv2.remap(a, x - share * flow[..., 0], y - share * flow[..., 1], cv2.INTER_LINEAR)
    from_b = cv2.remap(b, x + (1 - share) * flow[..., 0], y + (1 - share) * flow[..., 1], cv2.INTER_LINEAR)
    return cv2.addWeighted(from_a, 1 - share, from_b, share, 0)


def in_between(frames, fps, folder, step):
    """Keep every `step`-th frame, rebuild the hidden ones, compare with the real ones."""
    kept = frames[0::step]
    spots = [(k, j) for k in range(len(kept) - 1) for j in range(1, step)]  # hidden frame k*step + j
    hidden = [frames[k * step + j] for k, j in spots]
    masks = [changed(kept[k], kept[k + 1]) for k, j in spots]
    n = len(hidden)
    rows, made_by = [], {}

    def add(key, made, seconds, **more):
        usable = len(made)
        rows.append(dict(key=key, whole=psnr_mean(hidden[:usable], made), moving=psnr_where(hidden[:usable], made, masks[:usable]),
                         ms=1000 * seconds / n, **more))
        made_by[key] = made

    model, assets, analysis, _ = model_of(kept, fps / step, os.path.join(folder, f"every_{step}"))
    ours, seconds = timed(lambda: [render_frame(model, assets, k + j / step) for k, j in spots])
    add("model", ours, seconds, analysis=analysis)
    add("repeat", [kept[k] for k, j in spots], 0.0)
    mix, seconds = timed(lambda: [cv2.addWeighted(kept[k], 1 - j / step, kept[k + 1], j / step, 0) for k, j in spots])
    add("mix", mix, seconds)
    flow, seconds = timed(lambda: [flow_at(kept[k], kept[k + 1], j / step) for k, j in spots])
    add("flow", flow, seconds)
    if FFMPEG:
        made, seconds = ffmpeg_between(kept, fps / step, step)
        # ffmpeg may start its output one frame late: take the alignment that fits the kept frames best
        offset = max(range(step), key=lambda o: psnr_mean(kept[1:4], made[o + step::step][:3]))
        picked = [made[offset + k * step + j] for k, j in spots if offset + k * step + j < len(made)]
        if len(picked) >= 0.9 * n:
            add("ffmpeg", picked, seconds)  # its time includes reading and writing image files

    # one hidden frame as each method rebuilt it: the one where plain mixing is furthest off
    worst = int(np.argmin([pipeline.psnr(a, b) for a, b in zip(hidden, mix)]))
    pictures = dict(truth=hidden[worst], **{key: made[min(worst, len(made) - 1)] for key, made in made_by.items() if key != "repeat"})
    return dict(rows=rows, pictures=pictures)


# ---- prediction

def predict(frames, fps, folder, seen_share=0.6):
    seen = int(len(frames) * seen_share)
    model, assets, _, _ = model_of(frames[:seen], fps, os.path.join(folder, "seen"))
    model = copy.deepcopy(model)
    for o in model["objects"]:
        if o["t_last"] >= seen - 2:  # still there at the end of what was seen: it goes on by its equation
            o["t_last"] = 10 ** 9
    rows = []
    step = max(1, int(round(fps / 2)))
    for a in range(seen, len(frames), step):
        b = min(a + step, len(frames))
        truth = frames[a:b]
        ours = [render_frame(model, assets, t) for t in range(a, b)]
        hold = [frames[seen - 1]] * (b - a)
        masks = [changed(frames[seen - 1], f) for f in truth]
        rows.append(dict(start=(a - seen) / fps, end=(b - seen) / fps, model=psnr_mean(truth, ours), hold=psnr_mean(truth, hold),
                         model_moving=psnr_where(truth, ours, masks), hold_moving=psnr_where(truth, hold, masks)))
    return dict(seen=seen, rows=rows)


# ---- storage

def h264(frames, fps, crf):
    with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
        write_pngs(frames, src)
        clip = os.path.join(dst, "clip.mp4")
        _, seconds = timed(lambda: ffmpeg(
            "-framerate", f"{fps:g}", "-i", os.path.join(src, "%05d.png"),
            "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", clip,
        ))
        size = os.path.getsize(clip)
        ffmpeg("-i", clip, "-start_number", "0", os.path.join(dst, "%05d.png"))
        back = read_pngs(dst)
    return size, psnr_mean(frames, back[:len(frames)]), seconds


def storage(frames, fps, folder):
    model, assets, analysis, size = model_of(frames, fps, os.path.join(folder, "full"))
    n = len(frames)
    rebuilt, seconds = timed(lambda: [render_frame(model, assets, t) for t in range(n)])
    rows = [dict(key="model_png", size=size, psnr=psnr_mean(frames, rebuilt), seconds=analysis)]

    # the background image is most of the model; kept as a JPEG it is much smaller
    ok, jpeg = cv2.imencode(".jpg", np.clip(np.rint(assets["background"]), 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
    lighter = dict(assets, background=cv2.imdecode(jpeg, cv2.IMREAD_COLOR).astype(np.float32))
    png = os.path.getsize(os.path.join(folder, "full", "background.png"))
    rows.append(dict(key="model_jpeg", size=size - png + len(jpeg), psnr=psnr_mean(frames, [render_frame(model, lighter, t) for t in range(n)]), seconds=analysis))
    if FFMPEG:
        for crf in (23, 28, 33, 38, 43, 48, 51):
            s, p, sec = h264(frames, fps, crf)
            rows.append(dict(key="h264", crf=crf, size=s, psnr=p, seconds=sec))
    size_of = lambda v: len(json.dumps(v).encode()) if v else 0
    return model, assets, rows, dict(
        analysis=analysis, render_ms=1000 * seconds / n,
        equations=size_of(dict(model, camera=None, exposure=None)), sway=size_of(model.get("camera")), exposure=size_of(model.get("exposure")),
    )


# ---- measurement

def measure(frames, model, assets):
    """Each object's position by its equations against its centre found directly in the picture.

    The direct measurement: the pixels of the real frame that differ from the frame
    rebuilt without that object, inside the area the equations give; their centre
    should then keep a fixed place in that area.
    """
    still = camera.steady(frames, model.get("camera"))
    h, w = assets["background"].shape[:2]
    rows = []
    longest = sorted(model["objects"], key=lambda o: o["segments"][0]["t_start"] - o["segments"][-1]["t_end"])[:3]
    for o in longest:
        others = [i for i, other in enumerate(model["objects"]) if other is not o]
        without = dict(model, camera=None, objects=[model["objects"][i] for i in others])
        without_assets = dict(assets, sprites=[assets["sprites"][i] for i in others])
        bw, bh = o["rect"][2:]
        gaps = []
        for t in range(o["segments"][0]["t_start"], o["segments"][-1]["t_end"] + 1):
            x, y = motion.position(o, t)
            x0, y0 = int(round(x)), int(round(y))
            if x0 < 0 or y0 < 0 or x0 + bw > w or y0 + bh > h:
                continue
            empty = render_frame(without, without_assets, t)[y0:y0 + bh, x0:x0 + bw]
            differs = cv2.absdiff(still[t][y0:y0 + bh, x0:x0 + bw], empty).max(axis=2) > 40
            if differs.sum() < 20:
                continue
            ys, xs = np.nonzero(differs)
            gaps.append((x0 + xs.mean() - x, y0 + ys.mean() - y))
        if len(gaps) >= 20:
            gaps = np.array(gaps)
            vx, vy = motion.velocity(o, o["segments"][0]["t_start"])
            rows.append(dict(id=o["id"], frames=len(gaps), gap=float(np.hypot(*gaps.std(axis=0))), speed=float(np.hypot(vx, vy)), parts=len(o["segments"])))
    return sorted(rows, key=lambda r: -r["frames"])


NAMES = dict(truth="the real hidden frame", model="this model (equations)", repeat="repeat the previous frame",
             mix="mix of the two neighbours", flow="optical flow (OpenCV Farneback)", ffmpeg="ffmpeg minterpolate",
             model_png="this model, background as PNG", model_jpeg="this model, background as JPEG")


def h264_size_at(rows, quality):
    """The size at which H.264 is as close to the original as `quality` (dB), read off its measured sizes."""
    points = sorted((r["psnr"], r["size"]) for r in rows if r["key"] == "h264")
    if len(points) < 2:
        return None
    return float(np.exp(np.interp(quality, [p for p, _ in points], [np.log(s) for _, s in points])))


def compare(frames, fps, folder, progress=lambda stage: None):
    """All four measurements on one clip. `progress` is told which one starts."""
    os.makedirs(folder, exist_ok=True)
    result = dict(frames=len(frames), fps=fps, size=frames[0].shape[1::-1], cpu=platform.processor() or platform.machine(), between={})
    for step in (2, 4):
        progress(f"between_{step}")
        result["between"][step] = in_between(frames, fps, folder, step)
    progress("predict")
    result["predict"] = predict(frames, fps, folder)
    progress("storage")
    model, assets, result["storage"], result["cost"] = storage(frames, fps, folder)
    progress("measure")
    result["measure"] = measure(frames, model, assets)
    return result


def report(r):
    w, h = r["size"]
    lines = [f"clip: {w}x{h}, {r['frames']} frames, {r['fps']:g} fps; all times on this machine's CPU ({r['cpu']}), no graphics card", ""]
    lines.append("1. in-between frames (frames are hidden, rebuilt from the kept ones, and compared with the real hidden ones)")
    for step, part in r["between"].items():
        lines.append(f"   keeping 1 frame of every {step}:                 whole picture   where things move   time per frame")
        for row in part["rows"]:
            note = f"after {row['analysis']:.1f} s of analysis, once" if "analysis" in row else ""
            lines.append(f"     {NAMES[row['key']]:<32} {row['whole']:8.1f} dB {row['moving']:14.1f} dB {row['ms']:12.1f} ms   {note}")
    lines += ["", f"2. prediction (the model saw frames 0..{r['predict']['seen'] - 1} only)"]
    lines.append("                       whole picture: model / last seen frame held     where things changed: model / held")
    for row in r["predict"]["rows"]:
        lines.append(f"   {row['start']:.1f}-{row['end']:.1f} s ahead: {row['model']:19.1f} / {row['hold']:.1f} dB {row['model_moving']:36.1f} / {row['hold_moving']:.1f} dB")
    lines += ["", "3. storage"]
    for row in r["storage"]:
        name = f"H.264 (x264, crf {row['crf']})" if row["key"] == "h264" else NAMES[row["key"]]
        lines.append(f"   {name:<32} {row['size']:>9,} bytes   {row['psnr']:5.1f} dB   {row['seconds']:5.1f} s to make")
    cost = r["cost"]
    lines.append(f"   of the model: equations {cost['equations']:,} bytes, camera sway {cost['sway']:,} bytes, overall brightness {cost['exposure']:,} bytes, the rest is pictures")
    lines += ["", "4. measurement (position by the equations against the object's centre found directly in each frame)"]
    for row in r["measure"]:
        lines.append(f"   object #{row['id']}: {row['frames']} frames, {row['parts']} equation(s) in time, differs by {row['gap']:.2f} px; "
                     f"speed at start {row['speed']:.2f} px/frame = {row['speed'] * r['fps']:.0f} px/s")
    lines += ["", f"cost of the model: analysis {cost['analysis']:.1f} s for {r['frames']} frames ({1000 * cost['analysis'] / r['frames']:.0f} ms per frame, once), "
                  f"then {cost['render_ms']:.1f} ms to rebuild a frame"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--max-frames", type=int, default=150)
    args = ap.parse_args()

    frames, fps = read_video(args.video, args.max_frames)
    out = os.path.join("out", os.path.splitext(os.path.basename(args.video))[0], "compare")
    result = compare(frames, fps, out)
    for step, part in result["between"].items():  # one hidden frame, as each method rebuilt it
        tiles = [pipeline.label(img.copy(), NAMES[key]) for key, img in part["pictures"].items()]
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(os.path.join(out, f"in_between_{step}.png"), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
    text = report(result)
    print(text)
    with open(os.path.join(out, "comparison.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
