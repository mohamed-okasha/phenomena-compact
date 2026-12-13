"""What the model is good for, each shown on one clip.

Every function takes the frames and/or the model of a clip and returns
    dict(count, fps, views=[(caption, frame_at)], lines=[...])
where `frame_at(k)` gives picture k of that view, and captions and lines are
(Arabic, English) pairs so the window can show either language.

    measuring    speed()       real speed and braking of a car, from the equations
    predicting   collision()   when a moving object reaches an obstacle, before it does
                 beyond()      the frames after the end of the clip
                 foresee()     see part of the clip, forecast the rest, compare with what was filmed
    measuring    gravity_scale()  real sizes from a free fall, with no number from outside
    steadying    steady()      the camera's own movement taken out
    editing      retime()      one object faster or slower, the rest untouched
                 remove()      one object taken out
                 unlit()       the shadow or light taken out
                 slow()        frames in between the filmed ones
    watching     intruder()    what the scene's model cannot explain
    storing      event_storage()  a still camera kept as a scene plus what intruded
"""
import copy
import zlib

import cv2
import numpy as np

import compare
import run as pipeline
from phenomena import camera, exposure, laws, motion
from phenomena.fit import describe, fit_curve, rate
from phenomena.render import render_frame

RED, GREEN, YELLOW, WHITE = (60, 60, 235), (80, 220, 80), (20, 204, 250), (255, 255, 255)


def say(ar, en):
    return (ar, en)


def result(count, fps, views, lines):
    return dict(count=count, fps=fps, views=views, lines=lines)


def text(img, words, x, y, scale=0.6, color=WHITE):
    cv2.putText(img, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def chart(width, values, alarm=None, height=70, top=None):
    """A strip to put under a picture: `values` per frame as bars, red where `alarm` is set."""
    strip = np.full((height, width, 3), 28, np.uint8)
    top = top or max(float(np.max(values)), 1e-6)
    n = len(values)
    for k, v in enumerate(values):
        x0, x1 = int(k * width / n), max(int((k + 1) * width / n), int(k * width / n) + 1)
        y = int((height - 8) * min(v / top, 1.0))
        if y:
            cv2.rectangle(strip, (x0, height - 4 - y), (x1 - 1, height - 4), RED if alarm is not None and alarm[k] else (170, 170, 170), -1)
    return strip


def with_chart(frame, strip, k, n):
    strip = strip.copy()
    x = int((k + 0.5) * strip.shape[1] / n)
    cv2.line(strip, (x, 0), (x, strip.shape[0]), YELLOW, 1)
    return np.vstack([frame, strip])


ORIGINAL = say("الأصل", "Original")


# ---- editing: the motion, the light and the background are kept apart, so each can be changed alone

def retime(frames, model, assets, object_id, speedup):
    edited = copy.deepcopy(model)
    obj = edited["objects"][object_id]
    obj["clock"] = dict(origin=obj["segments"][0]["t_start"], rate=speedup)
    if not obj["exits"]:
        obj["t_last"] = 10 ** 9  # past the end of what was filmed it goes on by its last equation
    before = np.hypot(*motion.velocity(model["objects"][object_id], obj["clock"]["origin"])) * model["meta"]["fps"]
    return result(len(frames), model["meta"]["fps"], [
        (ORIGINAL, frames.__getitem__),
        (say(f"الجسم {object_id + 1} بسرعة ×{speedup:g}، والباقي كما هو", f"Object {object_id + 1} at ×{speedup:g} speed, the rest untouched"),
         lambda k: pipeline.overlay(render_frame(edited, assets, k), dict(edited, objects=[obj], lighting=None), k)),
    ], [
        say(f"غُيِّر رقم واحد في النموذج: ساعة الجسم {object_id + 1} تجري بـ ×{speedup:g}. سرعته عند البداية صارت {before * speedup:.0f} بكسل/ثانية بدل {before:.0f}.",
            f"One number in the model changed: object {object_id + 1}'s clock runs at ×{speedup:g}. Its speed at the start is now {before * speedup:.0f} px/s instead of {before:.0f}."),
        say("بقية الأجسام والخلفية والإضاءة أعيد بناؤها بمعادلاتها الأصلية. الجسم يتبع مساره نفسه، فلا يعرف اصطدامًا جديدًا قد ينتج عن التوقيت المختلف.",
            "The other objects, the background and the light are rebuilt from their own equations. The object follows its own path, so it knows nothing of a new collision the changed timing could cause."),
    ])


def remove(frames, model, assets, object_id):
    keep = [i for i in range(len(model["objects"])) if i != object_id]
    edited = dict(model, objects=[model["objects"][i] for i in keep])
    less = dict(assets, sprites=[assets["sprites"][i] for i in keep])
    return result(len(frames), model["meta"]["fps"], [
        (ORIGINAL, frames.__getitem__),
        (say(f"بدون الجسم {object_id + 1}", f"Without object {object_id + 1}"), lambda k: render_frame(edited, less, k)),
    ], [
        say(f"حُذف الجسم {object_id + 1} من قائمة الأجسام، وما كان خلفه يأتي من صورة الخلفية.",
            f"Object {object_id + 1} was taken off the list of objects; what was behind it comes from the background picture."),
    ])


def unlit(frames, model, assets):
    return result(len(frames), model["meta"]["fps"], [
        (ORIGINAL, frames.__getitem__),
        (say("بدون الظل", "Without the shadow"), lambda k: render_frame(model, assets, k, lighting=False)),
    ], [
        say("الإضاءة محفوظة كمعادلة مستقلة عن الحركة، فأعيد بناء الإطارات بدونها والكرة تتحرك كما هي.",
            "The light is kept as an equation of its own, apart from the motion, so the frames were rebuilt without it and the ball moves as before."),
    ])


def slow(frames, model, assets, factor=4):
    n = len(frames)
    return result((n - 1) * factor + 1, model["meta"]["fps"], [
        (say("الأصل: كل إطار يُكرَّر", "Original: every frame repeated"), lambda k: frames[k // factor]),
        (say(f"من المعادلات: {factor - 1} إطارات جديدة بين كل إطارين", f"From the equations: {factor - 1} new frames between every two"), lambda k: render_frame(model, assets, k / factor)),
    ], [
        say(f"المعادلة مستمرة في الزمن، فيُحسب موضع كل جسم عند الإطار 10.25 مثلًا. المقطع صار أبطأ {factor} مرات بلا تقطّع في الحركة.",
            f"An equation is continuous in time, so each object's place is computed at frame 10.25, say. The clip is {factor} times slower with no stutter in the motion."),
        say("دقة هذه الإطارات مقيسة في تبويب المقارنة (الإطارات البينية).", "How accurate such frames are is measured in the comparison tab (in-between frames)."),
    ])


def beyond(frames, model, assets, seconds=1.5):
    n, fps = len(frames), model["meta"]["fps"]
    extra = int(round(seconds * fps))
    ahead = laws.extend(model, n - 1 + extra)
    bounces = sum(1 for o in ahead["objects"] for seg in o["segments"] if "forecast" in seg)

    def predicted(k):
        frame = render_frame(ahead, assets, k)
        if k >= n:
            text(frame, f"+{(k - n + 1) / fps:.1f} s", 12, 28, 0.8, YELLOW)
        return frame

    return result(n + extra, fps, [
        (say("الأصل: ينتهي عند آخر إطار", "Original: ends at the last frame"), lambda k: frames[min(k, n - 1)]),
        (say("من المعادلات: يكمل بعد النهاية", "From the equations: goes on after the end"), predicted),
    ], [
        say(f"بعد آخر إطار مصوَّر يستمر كل جسم بمعادلته الأخيرة {seconds:g} ثانية أخرى. الإطارات المعلَّمة بالأصفر لم تُصوَّر.",
            f"After the last filmed frame every object goes on by its last equation for {seconds:g} more seconds. The frames marked in yellow were never filmed."),
        say(f"في هذه المدة يرتد جسم {bounces} مرة عن سطح سبق أن ارتد عنه شيء في المقطع، بنسبة السرعة المقيسة هناك.",
            f"In that time an object bounces {bounces} time(s) off a surface something already bounced off in the clip, keeping the share of speed measured there.")
        if bounces else
        say("النموذج يعرف الارتداد فقط عن سطح رأى شيئًا يرتد عنه. ما لم يره (حافة جديدة، جسم يعترض) لا يتوقعه.",
            "The model knows a bounce only off a surface it saw something bounce off. What it has not seen (a new edge, something in the way) it does not expect."),
    ])


def foresee(frames, fps, seen):
    """Analyse only the first `seen` frames, forecast the rest, and compare with what was really filmed."""
    n = len(frames)
    model, assets, _ = pipeline.analyze(frames[:seen], fps)
    with_laws, without = laws.extend(model, n - 1), laws.extend(model, n - 1, use_events=False)
    truth = frames[seen:]
    made = {key: [render_frame(m, assets, t) for t in range(seen, n)] for key, m in (("laws", with_laws), ("plain", without))}
    score = {key: compare.psnr_mean(truth, v) for key, v in made.items()}
    score["hold"] = compare.psnr_mean(truth, [frames[seen - 1]] * (n - seen))
    bounces = [seg["forecast"] for o in with_laws["objects"] for seg in o["segments"] if "forecast" in seg]
    swings = [seg["law"]["period"] for o in model["objects"] for seg in o["segments"] if seg["law"]["kind"] == "periodic"]

    def forecast(k):
        if k < seen:
            return frames[k]
        frame = made["laws"][k - seen].copy()
        text(frame, f"forecast +{(k - seen + 1) / fps:.1f} s", 12, 28, 0.7, YELLOW)
        return frame

    lines = [
        say(f"النموذج رأى أول {seen} إطارًا فقط ({seen / fps:.1f} ثانية)، وتوقع الـ {n - seen} الباقية ({(n - seen) / fps:.1f} ثانية). الإطارات المعلَّمة بالأصفر متوقَّعة.",
            f"The model saw only the first {seen} frames ({seen / fps:.1f} s) and forecast the other {n - seen} ({(n - seen) / fps:.1f} s). The frames marked in yellow are forecast."),
        say(f"قرب التوقع من ما صُوِّر فعلًا: {score['laws']:.1f} dB. لو ثُبِّت آخر إطار رآه: {score['hold']:.1f} dB.",
            f"How close the forecast is to what was really filmed: {score['laws']:.1f} dB. Holding the last frame it saw: {score['hold']:.1f} dB."),
    ]
    if bounces:
        lines.append(say(
            f"توقع {len(bounces)} ارتدادًا لم يرها (عند الإطارات {'، '.join(f'{b:.1f}' for b in bounces)}) من قانون الارتداد الذي قاسه في الجزء الذي رآه. بدون هذا القانون تستمر المعادلة الأخيرة عبر السطح: {score['plain']:.1f} dB.",
            f"It forecast {len(bounces)} bounce(s) it never saw (at frames {', '.join(f'{b:.1f}' for b in bounces)}) from the bounce law it measured in the part it saw. Without that law the last equation carries on through the surface: {score['plain']:.1f} dB."))
    if swings:
        lines.append(say(f"الحركة دورية (دورة كل {swings[0]:.1f} إطارًا)، ومعادلتها لا نهاية لها، فتتكرر كما هي.",
                         f"The motion is periodic (one cycle every {swings[0]:.1f} frames); its equation has no end, so it simply repeats."))
    if not bounces and not swings:
        lines.append(say("لم يجد في الجزء الذي رآه ارتدادًا ولا حركة دورية، فالتوقع استمرار للمعادلة الأخيرة فقط.",
                         "It found no bounce and no periodic motion in the part it saw, so the forecast is only the last equation carried on."))
    out = result(n, fps, [
        (say("ما صُوِّر فعلًا", "What was really filmed"), lambda k: frames[k]),
        (say(f"ما رآه النموذج، ثم توقعه من الإطار {seen}", f"What the model saw, then its forecast from frame {seen}"), forecast),
    ], lines)
    out.update(score=score, bounces=bounces)
    return out


def steady(frames, model, assets):
    """The clip as a camera that did not move would have filmed it."""
    cam = model.get("camera")
    still = camera.steady(frames, cam)
    far, zoom = camera.reach(cam, len(frames)) if cam else (0.0, 0.0)
    lines = [say(f"حركة الكاميرا المقيسة (حتى {far:.1f} بكسل" + (f"، وتقريب حتى {100 * zoom:.1f}%" if cam and cam.get("zoom") else "") + ") أُخرجت من كل إطار، فبقيت حركة الأجسام وحدها.",
                 f"The camera's measured movement (up to {far:.1f} px" + (f", and a zoom of up to {100 * zoom:.1f}%" if cam and cam.get("zoom") else "") + ") was taken out of every frame; only the objects' own motion is left.")]
    if cam and cam.get("equation"):
        eq = cam["equation"]
        written = "، ".join(f"\u202a{describe(c, k, fine=k == 'zoom')}\u202c" for k, c in eq.items())
        lines.append(say(f"الكاميرا تتبع معادلات: {written}.", "The camera follows equations: " + ", ".join(describe(c, k, fine=k == "zoom") for k, c in eq.items()) + "."))
    else:
        lines.append(say("حركة الكاميرا هنا اهتزاز لا تصفه معادلة، فحُفظت إزاحة لكل إطار.", "The camera's movement here is a sway no equation describes, so one shift per frame is kept."))
    lines.append(say("حيث لم تعد الكاميرا ترى طرف الصورة الأولى، يبقى ما كان في الإطار الأول.", "Where the camera no longer sees the rim of the first picture, what was in the first frame stays."))
    return result(len(frames), model["meta"]["fps"], [
        (say("الأصل", "Original"), lambda k: frames[k]),
        (say("بعد إخراج حركة الكاميرا", "With the camera's movement taken out"), lambda k: still[k]),
    ], lines)


G = 9.81  # m/s², free fall on Earth


def gravity_scale(frames, model, assets):
    """Real sizes from a fall: the acceleration found in px/frame² is Earth's gravity in m/s²."""
    fps = model["meta"]["fps"]
    falls = [(o, seg) for o in model["objects"] for seg in o["segments"] if seg["law"]["kind"] == "gravity"]
    if not falls:
        return result(len(frames), fps, [(say("الأصل", "Original"), lambda k: frames[k])],
                      [say("لم يُعثر على جسم يسقط سقوطًا حرًّا في هذا المقطع.", "No object in free fall was found in this clip.")])
    g = float(np.median([seg["law"]["acceleration"] for _, seg in falls]))
    metres = G / (g * fps * fps)  # per pixel
    obj = falls[0][0]
    bounces = [e for e in model["events"] if e["kind"] == "bounce" and e["object"] == obj["id"]]
    solid = np.nonzero(assets["sprites"][obj["id"]][1] > 0.5)  # the cut-out itself, without the margin of its rectangle
    size = (min(np.ptp(solid[0]), np.ptp(solid[1])) + 1) * metres if solid[0].size else min(obj["rect"][2:]) * metres
    bar = int(round(0.5 / metres))  # half a metre, in px

    def margin(n):  # how far the cut-out's rectangle reaches past the thing itself, towards the surface
        if not solid[0].size:
            return 0.0
        w, h = obj["rect"][2:]
        return (abs(n[0]) * (w - np.ptp(solid[1]) - 1) + abs(n[1]) * (h - np.ptp(solid[0]) - 1)) / 2

    def measured(k):
        frame = pipeline.overlay(frames[k], model, k, highlight=obj["id"])
        h, w = frame.shape[:2]
        for e in bounces:  # the surface found at each bounce
            n = np.array(e["normal"])
            p = np.array(e["surface"]) + n * margin(n)
            a, b = p + 60 * np.array([-n[1], n[0]]), p - 60 * np.array([-n[1], n[0]])
            cv2.line(frame, tuple(int(v) for v in a), tuple(int(v) for v in b), RED, 2, cv2.LINE_AA)
        cv2.line(frame, (16, h - 18), (16 + bar, h - 18), YELLOW, 3)
        text(frame, "0.5 m", 16, h - 26, 0.55, YELLOW)
        vx, vy = motion.velocity(obj, k)
        text(frame, f"{np.hypot(vx, vy) * fps * metres:.1f} m/s", 12, 28, 0.8)
        return frame

    lines = [
        say(f"الجسم يتسارع إلى الأسفل بمقدار ثابت {g:.3f} بكسل/إطار² في {len(falls)} مقاطع من مساره: هذا سقوط حر.",
            f"The object speeds up downward by a constant {g:.3f} px/frame² in {len(falls)} stretches of its path: this is free fall."),
        say(f"إن كان المشهد على الأرض فهذا التسارع هو 9.81 م/ث²، إذن البكسل = {1000 * metres:.1f} مم، بلا أي رقم من خارج الصورة.",
            f"If the scene is on Earth, that acceleration is 9.81 m/s², so one pixel = {1000 * metres:.1f} mm, with no number from outside the picture."),
        say(f"بهذا المقياس: عرض الجسم نحو {size:.2f} م، والسرعة الظاهرة على الصورة بالمتر/ثانية.",
            f"At that scale the object is about {size:.2f} m across, and the speed drawn on the picture is in metres per second."),
    ]
    if bounces:
        keeps = [e["keeps"] for e in bounces]
        lines.append(say(f"ارتد {len(bounces)} مرات (الخط الأحمر: السطح)، وفي كل مرة يحتفظ بـ {100 * np.mean(keeps):.0f}% من سرعته العمودية على السطح.",
                         f"It bounced {len(bounces)} times (red line: the surface), each time keeping {100 * np.mean(keeps):.0f}% of its speed into the surface."))
    lines.append(say("المقياس صحيح فقط إذا كانت الحركة في مستوى عمودي على اتجاه الكاميرا، والسقوط حرًّا فعلًا.",
                     "The scale holds only if the motion is in a plane square to the camera's view, and the fall really is free."))
    out = result(len(frames), fps, [(say("أخضر: الجسم وسرعته. أصفر: نصف متر", "Green: the object and its velocity. Yellow: half a metre"), measured)], lines)
    out.update(gravity=g, metres_per_pixel=metres)
    return out


# ---- measuring: real units from the equations

def parts_together(model, t_from=0, t_to=4):
    """The tracked parts that move together from the start (one rigid thing seen as several areas)."""
    early = [o for o in model["objects"] if o["segments"][0]["t_start"] <= t_to and motion.is_visible(o, t_to)]
    if not early:
        return []
    v = np.array([motion.velocity(o, t_to) for o in early])
    mid = np.median(v, axis=0)
    return [o for o, vo in zip(early, v) if np.hypot(*(vo - mid)) <= 0.25 * max(np.hypot(*mid), 1.0)]


def speed(frames, model, metres_per_pixel, seconds_per_frame, reference=None):
    """Speed over time of the thing that moves, in km/h, and how hard it brakes.

    `metres_per_pixel` and `seconds_per_frame` come from outside the picture's
    equations: a known length seen in the clip, and the camera's frame rate.
    """
    n = len(frames)
    parts = parts_together(model)
    per_frame = []
    for t in range(n):
        v = [motion.velocity(o, t) for o in parts if o["segments"][0]["t_start"] <= t <= o["segments"][-1]["t_end"]]
        per_frame.append(float(np.hypot(*np.median(v, axis=0))) if v else 0.0)
    kmh = np.array(per_frame) * metres_per_pixel / seconds_per_frame * 3.6
    first = float(np.median(kmh[:10]))
    # braking: from the frame it drops under 90% of the starting speed to the frame it is under 20%
    slow_from = next((t for t in range(n) if kmh[t] < 0.9 * first and t > 3), None)
    slow_to = next((t for t in range(slow_from or 0, n) if kmh[t] < 0.2 * first), None) if slow_from else None
    lines = [
        say(f"السرعة قبل الاصطدام: {first:.1f} كم/ساعة ({first / 3.6:.1f} م/ث)، من معادلات {len(parts)} جزءًا من الشاحنة تتحرك معًا.",
            f"Speed before the impact: {first:.1f} km/h ({first / 3.6:.1f} m/s), from the equations of {len(parts)} parts of the truck that move together."),
    ]
    if reference:
        lines.append(say(f"السرعة المقرَّرة لهذا الاختبار {reference:.1f} كم/ساعة: الفرق {100 * (first - reference) / reference:+.1f}%.",
                         f"The speed this test is run at is {reference:.1f} km/h: off by {100 * (first - reference) / reference:+.1f}%."))
    if slow_from and slow_to and slow_to > slow_from:
        drop = (kmh[slow_from] - kmh[slow_to]) / 3.6 / ((slow_to - slow_from) * seconds_per_frame)
        lines.append(say(f"الكبح: من {kmh[slow_from]:.0f} إلى {kmh[slow_to]:.0f} كم/ساعة في {1000 * (slow_to - slow_from) * seconds_per_frame:.0f} مللي ثانية، أي {drop:.0f} م/ث² ({drop / 9.81:.0f} ضعف الجاذبية).",
                         f"Braking: from {kmh[slow_from]:.0f} to {kmh[slow_to]:.0f} km/h in {1000 * (slow_to - slow_from) * seconds_per_frame:.0f} ms, that is {drop:.0f} m/s² ({drop / 9.81:.0f} g)."))
    lines.append(say(f"من خارج الصورة أُخذ رقمان: المسافة بين محورَي الشاحنة (البكسل = {1000 * metres_per_pixel:.1f} ملم) وزمن الإطار من عدّاد الكاميرا السريعة ({1000 * seconds_per_frame:.2f} مللي ثانية).",
                     f"Two numbers come from outside the picture: the truck's wheelbase (one pixel = {1000 * metres_per_pixel:.1f} mm) and the time per frame from the high-speed camera's counter ({1000 * seconds_per_frame:.2f} ms)."))
    strip = chart(frames[0].shape[1], kmh)

    def shown(k):
        frame = frames[k].copy()
        for o in parts:
            if o["segments"][0]["t_start"] <= k <= o["segments"][-1]["t_end"]:
                x, y = motion.position(o, k)
                cv2.rectangle(frame, (int(x), int(y)), (int(x + o["rect"][2]), int(y + o["rect"][3])), GREEN, 1)
        text(frame, f"{kmh[k]:.0f} km/h", 12, 34, 1.0, YELLOW)
        return with_chart(frame, strip, k, n)

    return dict(result(n, model["meta"]["fps"], [(say("السرعة في كل إطار (الشريط: السرعة عبر الزمن)", "Speed at every frame (the strip: speed over time)"), shown)], lines),
                kmh=kmh.tolist(), first=first, parts=len(parts))


def leading_edge(a, b, parts, t, direction):
    """The front of what moved between two frames: starting from the tracked parts and
    going along the travel, the last column of changed pixels before the picture is still again."""
    boxes = [motion.position(o, t) + tuple(o["rect"][2:]) for o in parts]
    top, bottom = int(min(y for _, y, _, _ in boxes)), int(max(y + h for _, y, _, h in boxes))
    moved = (cv2.absdiff(a, b).max(axis=2)[top:bottom] > 30).sum(axis=0) >= 6
    x = int(np.median([x + w / 2 for x, _, w, _ in boxes]))
    step, still = (1 if direction > 0 else -1), 0
    front = x
    while 0 <= x < len(moved) and still < 8:
        if moved[x]:
            front, still = x, 0
        else:
            still += 1
        x += step
    return float(front)


def collision(frames, fps, seen, obstacle_x, seconds_per_frame, truth_frame=None):
    """From the first `seen` frames only: when does the moving thing reach the obstacle?

    The obstacle's place in the picture (`obstacle_x`) is given by hand.
    """
    model, assets, _ = pipeline.analyze(frames[:seen], fps)
    last = seen - 1
    parts = parts_together(model, t_to=min(4, last))
    v = float(np.median([motion.velocity(o, last)[0] for o in parts]))
    still = camera.steady(frames[:seen], model.get("camera"))
    front = leading_edge(still[last - 3], still[last], parts, last, v)
    hit = last + (obstacle_x - front) / v  # in frames
    ms = lambda k: 1000 * k * seconds_per_frame
    lines = [
        say(f"النموذج رأى أول {seen} إطارات فقط ({ms(seen):.0f} مللي ثانية). معادلة مقدمة الشاحنة: \u202ax(t) = {front:.0f} + {v:.2f}·(t-{last})\u202c بكسل.",
            f"The model saw only the first {seen} frames ({ms(seen):.0f} ms). Equation of the truck's front: x(t) = {front:.0f} + {v:.2f}·(t-{last}) px."),
        say(f"التوقع: تبلغ الحاجز عند الإطار {hit:.1f}، أي بعد {ms(hit - last):.0f} مللي ثانية من آخر إطار رآه.",
            f"Forecast: it reaches the barrier at frame {hit:.1f}, that is {ms(hit - last):.0f} ms after the last frame it saw."),
    ]
    if truth_frame is not None:
        lines.append(say(f"الواقع: عدّاد الفيلم يسجّل الاصطدام عند الإطار {truth_frame}. خطأ التوقع {ms(hit - truth_frame):+.1f} مللي ثانية ({hit - truth_frame:+.1f} إطار).",
                         f"What happened: the film's counter puts the impact at frame {truth_frame}. The forecast is off by {ms(hit - truth_frame):+.1f} ms ({hit - truth_frame:+.1f} frames)."))
    lines.append(say("موضع الحاجز في الصورة حُدِّد يدويًا لهذا المقطع؛ النموذج لا يعرف بعدُ أن جسمًا ثابتًا يعترض المسار.",
                     "The barrier's place in the picture was given by hand for this clip; the model does not yet know that a still thing stands in the path."))
    h = frames[0].shape[0]

    def shown(k):
        frame = frames[k].copy()
        cv2.line(frame, (int(obstacle_x), 0), (int(obstacle_x), h), RED, 2)
        x = int(round(min(front + v * (k - last), obstacle_x))) if k >= last else None
        if x is not None:
            cv2.line(frame, (x, int(h * 0.3)), (x, int(h * 0.75)), GREEN, 2)
        if k <= last:
            text(frame, "seen", 12, 30, 0.8, GREEN)
        elif k < hit:
            text(frame, f"impact in {ms(hit - k):.0f} ms", 12, 30, 0.8, YELLOW)
        else:
            text(frame, "IMPACT (forecast)", 12, 30, 0.8, RED)
        return frame

    return dict(result(len(frames), fps, [(say("أخضر: مقدمة الشاحنة بالمعادلة. أحمر: الحاجز", "Green: the truck's front by the equation. Red: the barrier"), shown)], lines),
                hit=hit, velocity=v, front=front)


# ---- watching: what the scene's model cannot explain is what matters

MIN_AREA = 150   # px; smaller unexplained spots are noise
DIFFERS = 30     # grey levels by which a pixel must differ from the model of the scene
MIN_RUN = 3      # frames in a row before it counts as an alarm


def scene_of(frames, learn):
    """The scene as it normally looks: the median of the first `learn` frames."""
    return np.median(np.stack(frames[:learn]), axis=0).astype(np.float32)


def explained(scene, frame):
    """The frame as the scene's model gives it: the scene, at this frame's overall brightness."""
    p = scene[::4, ::4].reshape(-1, 3)
    r = frame[::4, ::4].reshape(-1, 3).astype(np.float32)
    fits = [exposure._fit(p[:, c], r[:, c]) for c in range(3)]
    gain, offset = np.float32([f[0] for f in fits]), np.float32([f[1] for f in fits])
    return scene * gain + offset, gain, offset


def unexplained(scene, frame):
    """Boxes (x, y, w, h, area) of what is in the frame and not in the scene's model, and the brightness fit."""
    model, gain, offset = explained(scene, frame)
    diff = cv2.absdiff(cv2.GaussianBlur(frame.astype(np.float32), (5, 5), 0), cv2.GaussianBlur(model, (5, 5), 0)).max(axis=2)
    mask = cv2.morphologyEx((diff > DIFFERS).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    count, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    boxes = [tuple(int(v) for v in stats[i][:4]) + (int(stats[i][4]),) + tuple(float(c) for c in centres[i]) for i in range(1, count) if stats[i][4] >= MIN_AREA]
    return sorted(boxes, key=lambda b: -b[4]), gain, offset


def watch(frames, learn):
    scene = scene_of(frames, learn)
    found = [unexplained(scene, f) for f in frames]
    area = np.array([sum(b[4] for b in boxes) for boxes, _, _ in found], np.float32)
    alarm = np.zeros(len(frames), bool)
    run = 0
    for t, a in enumerate(area):
        run = run + 1 if a > 0 else 0
        if run >= MIN_RUN:
            alarm[t - MIN_RUN + 1:t + 1] = True
    return scene, found, area, alarm


def intruder(frames, fps, learn_seconds=1.5):
    n, (h, w) = len(frames), frames[0].shape[:2]
    learn = int(round(learn_seconds * fps))
    scene, found, area, alarm = watch(frames, learn)
    gains = np.array([g for _, g, _ in found])
    lines = [say(f"تعلّم النموذج المشهد من أول {learn_seconds:g} ثانية ({learn} إطارًا)، ثم راقب الباقي: ما لا تفسّره صورة المشهد وسطوعه العام يُعلَّم بالأحمر.",
                 f"The model learned the scene from the first {learn_seconds:g} s ({learn} frames), then watched the rest: what the scene's picture and its overall brightness cannot explain is marked in red.")]
    if alarm.any():
        first = int(np.argmax(alarm))
        ts = [t for t in range(n) if alarm[t] and found[t][0]]
        xs, ys = [found[t][0][0][5] for t in ts], [found[t][0][0][6] for t in ts]
        fx, fy = fit_curve(ts, xs), fit_curve(ts, ys)
        vx, vy = float(rate(fx, ts[0])), float(rate(fy, ts[0]))
        box = found[first][0][0]
        edge = (say("اليمنى", "right") if box[0] + box[2] >= w - 2 else say("اليسرى", "left") if box[0] <= 1 else
                say("السفلى", "bottom") if box[1] + box[3] >= h - 2 else say("العليا", "top") if box[1] <= 1 else None)
        where_ar = f"من حافة الصورة {edge[0]}" if edge else f"عند ({box[5]:.0f}, {box[6]:.0f})"
        where_en = f"from the {edge[1]} edge of the picture" if edge else f"at ({box[5]:.0f}, {box[6]:.0f})"
        lines += [
            say(f"إنذار: جسم دخيل ظهر {where_ar} عند الثانية {first / fps:.1f} (الإطار {first})، وبقي {int(alarm.sum())} إطارًا. أكبر مساحة غير مفسَّرة {int(area.max())} بكسل.",
                f"Alarm: an intruder appeared {where_en} at {first / fps:.1f} s (frame {first}) and stayed for {int(alarm.sum())} frames. Largest unexplained area: {int(area.max())} px."),
            say(f"مساره: ‪{describe(fx, 'x')}‬ و ‪{describe(fy, 'y')}‬، أي {np.hypot(vx, vy) * fps:.0f} بكسل/ثانية عند الدخول.",
                f"Its path: {describe(fx, 'x')} and {describe(fy, 'y')}, that is {np.hypot(vx, vy) * fps:.0f} px/s on entering."),
            say(f"قبل الإنذار: {int((~alarm[learn:first]).sum())} من {max(first - learn, 0)} إطارًا مراقَبًا مرّت بلا إنذار.",
                f"Before the alarm: {int((~alarm[learn:first]).sum())} of {max(first - learn, 0)} watched frames passed with no alarm."),
        ]
    else:
        lines.append(say("لم يظهر ما لا يفسّره المشهد: لا إنذار.", "Nothing showed up that the scene cannot explain: no alarm."))
    lines.append(say(f"سطوع الصورة كلها تغيّر حتى {100 * np.abs(gains - 1).max():.0f}% أثناء المقطع، وحُسب كتغيّر إضاءة لا كجسم دخيل.",
                     f"The brightness of the whole picture changed by up to {100 * np.abs(gains - 1).max():.0f}% during the clip, and was taken as a change of light, not as an intruder."))
    strip = chart(w, area, alarm)

    def shown(k):
        frame = frames[k].copy()
        if alarm[k]:
            for x, y, bw, bh, *_ in found[k][0]:
                cv2.rectangle(frame, (x - 3, y - 3), (x + bw + 3, y + bh + 3), RED, 2)
            text(frame, "ALARM", 12, 30, 0.8, RED)
        elif k < learn:
            text(frame, "learning the scene", 12, 30, 0.7, GREEN)
        return with_chart(frame, strip, k, n)

    return dict(result(n, fps, [(say("الشريط: المساحة غير المفسَّرة في كل إطار", "The strip: unexplained area at every frame"), shown)], lines),
                alarm=alarm.tolist(), area=area.tolist(), learn=learn)


# ---- storing: a still camera kept as its scene, plus only what intruded

def event_storage(frames, fps, learn_seconds=1.5):
    """Keep the scene once, the overall brightness per frame, and a cut-out of what intruded.
    Against H.264 at the same closeness to the original, for the whole clip and for its quiet part."""
    n = len(frames)
    learn = int(round(learn_seconds * fps))
    scene, found, area, alarm = watch(frames, learn)
    ok, scene_file = cv2.imencode(".jpg", np.clip(np.rint(scene), 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
    kept_scene = cv2.imdecode(scene_file, cv2.IMREAD_COLOR).astype(np.float32)
    light = np.array([np.r_[g, o] for _, g, o in found])
    light_file = zlib.compress(np.round(np.c_[light[:, :3] * 1000, light[:, 3:] * 10]).astype(np.int16).tobytes(), 9)
    light = np.c_[np.round(light[:, :3] * 1000) / 1000, np.round(light[:, 3:] * 10) / 10].astype(np.float32)
    cutouts, cut_bytes, rebuilt = 0, 0, []
    for t, frame in enumerate(frames):
        made = np.clip(np.rint(kept_scene * light[t, :3] + light[t, 3:]), 0, 255).astype(np.uint8)
        if alarm[t]:
            for x, y, bw, bh, *_ in found[t][0]:
                x0, y0, x1, y1 = max(x - 4, 0), max(y - 4, 0), x + bw + 4, y + bh + 4
                ok, cut = cv2.imencode(".jpg", frame[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 80])
                made[y0:y1, x0:x1] = cv2.imdecode(cut, cv2.IMREAD_COLOR)
                cut_bytes += len(cut) + 8  # and the box: four 16-bit numbers
                cutouts += 1
        rebuilt.append(made)
    ours = len(scene_file) + len(light_file) + cut_bytes
    quality = compare.psnr_mean(frames, rebuilt)
    quiet = [t for t in range(n) if not alarm[t]]
    quiet_quality = compare.psnr_mean([frames[t] for t in quiet], [rebuilt[t] for t in quiet])
    lines = [
        say(f"المحفوظ: صورة المشهد مرة واحدة ({len(scene_file) / 1024:.0f} كيلوبايت)، وسطوع كل إطار ({len(light_file) / 1024:.1f} كيلوبايت)، و{cutouts} قصاصة للجسم الدخيل ({cut_bytes / 1024:.0f} كيلوبايت). المجموع {ours / 1024:.0f} كيلوبايت، والقرب من الأصل {quality:.1f} dB.",
            f"Kept: the scene's picture once ({len(scene_file) / 1024:.0f} KB), each frame's brightness ({len(light_file) / 1024:.1f} KB), and {cutouts} cut-outs of the intruder ({cut_bytes / 1024:.0f} KB). {ours / 1024:.0f} KB in all, {quality:.1f} dB close to the original."),
    ]
    out = dict(size=ours, psnr=quality, scene=len(scene_file), light=len(light_file), cuts=cut_bytes)
    if compare.FFMPEG:
        rows = [dict(zip(("size", "psnr", "seconds"), compare.h264(frames, fps, crf)), key="h264", crf=crf) for crf in (18, 23, 28, 33, 38, 43)]
        same = compare.h264_size_at(rows, quality)
        inside = min(r["psnr"] for r in rows) <= quality <= max(r["psnr"] for r in rows)
        if inside:
            ratio = same / ours
            lines.append(say(f"H.264 يبلغ القرب نفسه بنحو {same / 1024:.0f} كيلوبايت: " + (f"أكبر من هذا التخزين {ratio:.1f} مرة." if ratio >= 1 else f"أصغر من هذا التخزين {1 / ratio:.1f} مرة."),
                             f"H.264 gets as close with about {same / 1024:.0f} KB: " + (f"{ratio:.1f} times larger than this storage." if ratio >= 1 else f"{1 / ratio:.1f} times smaller than this storage.")))
        else:
            lines.append(say("قرب هذا التخزين من الأصل خارج المدى الذي قيس عليه H.264، فلا يُقارن الحجمان مباشرة.",
                             "This storage's closeness to the original is outside the range H.264 was measured over, so the two sizes are not compared directly."))
        # the quiet part alone: what each costs per hour when nothing happens
        if len(quiet) >= 2 * fps:
            crf = min(rows, key=lambda r: abs(r["psnr"] - quiet_quality))["crf"]
            size, close, _ = compare.h264([frames[t] for t in quiet], fps, crf)
            per_frame = len(light_file) / n
            hour = 3600 * fps
            lines.append(say(f"حين لا يحدث شيء ({len(quiet)} إطارًا هادئًا): هذا التخزين يكتب {per_frame:.1f} بايت للإطار (السطوع فقط) بقرب {quiet_quality:.1f} dB، و H.264 يكتب {size / len(quiet):.0f} بايت للإطار بقرب {close:.1f} dB.",
                             f"When nothing happens ({len(quiet)} quiet frames): this storage writes {per_frame:.1f} bytes a frame (brightness only) at {quiet_quality:.1f} dB, and H.264 writes {size / len(quiet):.0f} bytes a frame at {close:.1f} dB."))
            lines.append(say(f"لو استمر الهدوء ساعة بالمعدل نفسه (تقدير لا قياس): {per_frame * hour / 1e6:.1f} ميغابايت مقابل {size / len(quiet) * hour / 1e6:.1f} ميغابايت.",
                             f"Were it quiet for an hour at the same rates (an estimate, not a measurement): {per_frame * hour / 1e6:.1f} MB against {size / len(quiet) * hour / 1e6:.1f} MB."))
            out.update(quiet_ours=per_frame, quiet_h264=size / len(quiet), quiet_h264_psnr=close, quiet_psnr=quiet_quality)
        out.update(h264=same if inside else None, rows=rows)
    lines.append(say("ما يضيع: ضجيج الكاميرا وكل حركة أصغر من حدّ الإنذار. المشهد المحفوظ نظيف، والأصل فيه ضجيج.",
                     "What is lost: the camera's noise and any motion smaller than the alarm's threshold. The kept scene is clean; the original is noisy."))
    return dict(result(n, fps, [(ORIGINAL, frames.__getitem__), (say("أعيد بناؤه من المحفوظ", "Rebuilt from what was kept"), rebuilt.__getitem__)], lines), **out)
