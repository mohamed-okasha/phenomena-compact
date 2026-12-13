"""Phenomena Compact: the desktop app of the proof of concept (Qt).

    python desktop.py

Pick an example or a clip of your own, then:
  - step through it frame by frame: the original, what the model understood,
    the frame rebuilt from the equations, and the difference;
  - read how the model does against existing methods on the same clip;
  - press one of the clip's applications (measure a speed, forecast an impact,
    change one object's speed, spot an intruder, ...).
The window speaks Arabic or English; `--english` starts it in English.
"""
import html
import os
import sys

import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)  # the pipeline writes under ./out

from PySide6.QtCore import QRect, Qt, QThread, QTimer, QUrl, Signal  # noqa: E402
from PySide6.QtGui import QColor, QDesktopServices, QFontDatabase, QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QDialog, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMainWindow,
    QMenu, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSlider, QSplitter, QTableWidget,
    QTableWidgetItem, QTabWidget, QTextBrowser, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

import apps  # noqa: E402
import compare as comparison  # noqa: E402
import guide  # noqa: E402
import make_cases  # noqa: E402
import run as pipeline  # noqa: E402
from phenomena import camera, motion  # noqa: E402
from phenomena.fit import describe, period, rate, swing  # noqa: E402
from phenomena.render import render_frame  # noqa: E402

NAME = "Phenomena Compact"
MAX_FRAMES = 150
LANGUAGE = ["ar"]  # the language the window speaks now: "ar" or "en"


def tr(ar, en=None):
    """One of two wordings, by the window's language. Takes two strings or an (Arabic, English) pair."""
    if isinstance(ar, tuple):
        ar, en = ar
    return ar if LANGUAGE[0] == "ar" else en


# What can be done with a clip's model, and whether it acts on one chosen object.
ACTIONS = {
    "speed": (("قياس السرعة", "Measure the speed"), False),
    "collision": (("التنبؤ بالاصطدام", "Forecast the impact"), False),
    "intruder": (("كشف الدخيل", "Spot the intruder"), False),
    "storage": (("تخزين كاميرا المراقبة", "Storage for a watching camera"), False),
    "half": (("أبطئ الجسم المختار إلى النصف", "Slow the chosen object to half"), True),
    "double": (("ضاعف سرعة الجسم المختار", "Double the chosen object's speed"), True),
    "remove": (("احذف الجسم المختار", "Remove the chosen object"), True),
    "unlit": (("أزل الظل", "Remove the shadow"), False),
    "foresee": (("رأى جزءًا: توقع الباقي", "See a part, forecast the rest"), False),
    "gravity": (("المقياس من الجاذبية", "Scale from gravity"), False),
    "steady": (("ثبّت الكاميرا", "Steady the camera"), False),
    "slow": (("حركة بطيئة ×4", "Slow motion ×4"), False),
    "beyond": (("أكمل بعد نهاية المقطع", "Go on after the clip ends"), False),
}
OWN_ACTIONS = ["half", "double", "remove", "gravity", "steady", "slow", "beyond"]  # for a clip of the user's own
# path None: the clip is generated on the spot (`make` names which one; without it, the ball and shadow).
# `facts` are numbers taken from outside the picture.
EXAMPLES = [
    dict(name=("كرة وظل", "Ball and shadow"), about=("فيديو مولَّد، قيمه الحقيقية معروفة", "generated clip, its true values are known"),
         path=None, actions=["unlit", "slow", "beyond"]),
    dict(name=("بندول", "Pendulum"), about=("مولَّد: حركة دورية", "generated: periodic motion"),
         path=None, make="pendulum", actions=["foresee", "slow", "beyond"], facts=dict(seen=105)),
    dict(name=("بندول حقيقي", "Real pendulum"), about=("لقطة حقيقية: كرة بندول أمام خلفية سوداء", "real footage: a pendulum bob against a black background"),
         path=os.path.join("samples", "pendulum_real.mp4"), actions=["foresee", "slow", "beyond"], facts=dict(seen=90)),
    dict(name=("كرة تسقط وترتد", "Ball falling and bouncing"), about=("مولَّد: جاذبية وارتداد عن الأرض", "generated: gravity and bouncing off the floor"),
         path=None, make="bounce", actions=["foresee", "gravity", "beyond", "slow"], facts=dict(seen=80)),
    dict(name=("مربع يدور ويكبر", "Square that turns and grows"), about=("مولَّد: دوران وتكبير", "generated: turning and growing"),
         path=None, make="spin", actions=["slow", "beyond"]),
    dict(name=("كرة تصدم كرة", "Ball hitting a ball"), about=("مولَّد: تصادم جسمين", "generated: two objects colliding"),
         path=None, make="collide", actions=["slow"]),
    dict(name=("كاميرا تتحرك وتقرّب", "Camera that pans and zooms"), about=("مولَّد: حركة الكاميرا كمعادلة", "generated: the camera's movement as an equation"),
         path=None, make="camera", actions=["steady", "unlit", "slow"]),
    dict(name=("بلياردو", "Billiards"), about=("لقطة حقيقية: تعديل سرعة كرة واحدة", "real footage: change one ball's speed"),
         path=os.path.join("samples", "billiards.mp4"), actions=["half", "double", "remove", "steady", "slow"],
         object=2),  # the white ball: the object acted on when none is picked in the list
    dict(name=("اختبار تصادم شاحنة", "Truck crash test"), about=("لقطة حقيقية بكاميرا سريعة: قياس السرعة والتنبؤ بالاصطدام", "real high-speed footage: measure speed, forecast the impact"),
         path=os.path.join("samples", "crash_test.mp4"), actions=["speed", "collision"],
         facts=dict(
             metres_per_pixel=3.099 / 338.5,        # the truck's wheelbase, and the distance between its wheels in the picture
             seconds_per_frame=3 * 0.00097563,      # from the counter printed on the film: every third frame of a 1025 fps camera
             reference_kmh=56.3,                    # frontal tests of this programme are run at 35 mph
             obstacle_x=574, seen=9, impact_frame=17,  # the middle of the barrier's face; the film's counter reads 0 at frame 17
         )),
    dict(name=("كاميرا أمام منزل", "Camera in front of a house"), about=("لقطة حقيقية ليلًا: كشف الدخيل والتخزين", "real night footage: spot the intruder, storage"),
         path=os.path.join("samples", "driveway.mp4"), actions=["intruder", "storage"]),
    dict(name=("أجسام تتدحرج على منحدر", "Things rolling down a slope"), about=("رسوم متحركة: الأجسام تدور وتكبر", "animation: the things spin and grow"),
         path=os.path.join("samples", "rolling_racers.ogv"), actions=["slow"]),
    dict(name=("مشاة في ساحة", "People walking in a square"), about=("لقطة حقيقية: أجسام يتغيّر شكلها", "real footage: things that change shape"),
         path=os.path.join("samples", "pedestrians.avi"), actions=["slow"]),
]
METHODS = {  # how the window words each method that is compared
    "truth": ("الإطار المخفي الحقيقي", "The real hidden frame"),
    "model": ("هذا النموذج (المعادلات)", "This model (equations)"),
    "repeat": ("تكرار الإطار السابق", "Repeat the previous frame"),
    "mix": ("مزج الإطارين المجاورين", "Mix the two neighbouring frames"),
    "flow": ("التدفق البصري (OpenCV Farneback)", "Optical flow (OpenCV Farneback)"),
    "ffmpeg": ("تعويض الحركة في ffmpeg (minterpolate)", "Motion compensation in ffmpeg (minterpolate)"),
    "model_png": ("هذا النموذج (الخلفية PNG)", "This model (PNG background)"),
    "model_jpeg": ("هذا النموذج (الخلفية JPEG)", "This model (JPEG background)"),
}
STAGES = {
    "between_2": ("الإطارات البينية، بإخفاء إطار من كل اثنين", "in-between frames, hiding 1 frame of every 2"),
    "between_4": ("الإطارات البينية، بإخفاء 3 من كل 4", "in-between frames, hiding 3 of every 4"),
    "predict": ("التنبؤ", "prediction"),
    "storage": ("التخزين", "storage"),
    "measure": ("القياس", "measurement"),
}
TABS = [("الإطارات", "Frames"), ("المقارنة بالطرق الموجودة", "Against existing methods"), ("التطبيق", "Application")]
MEASURING = ("جارٍ القياس…", "measuring…")
SCORES = [  # the pipeline's name for each comparison, and how the window words it
    ("key frame held still", ("لو ثبّتنا الإطار الأول", "Holding the first frame")),
    ("motion equations only", ("معادلات الحركة فقط", "Motion equations only")),
    ("motion + lighting equations", ("الحركة والإضاءة معًا", "Motion and lighting together")),
]
KIND = {"linear": ("خطية", "linear"), "quadratic": ("تربيعية", "quadratic"), "exponential": ("أسّية", "exponential"), "periodic": ("دورية", "periodic")}


def law_words(law):
    """The law an equation follows, in words."""
    kind = law["kind"]
    if kind == "uniform":
        return tr("سرعة ثابتة", "steady speed")
    if kind == "gravity":
        return tr(f"سقوط حر، التسارع {law['acceleration']:.3f} بكسل/إطار²", f"free fall, speeding up by {law['acceleration']:.3f} px/frame²")
    if kind == "friction":
        return tr(f"احتكاك، يتباطأ {law['acceleration']:.3f} بكسل/إطار²", f"friction, slowing by {law['acceleration']:.3f} px/frame²")
    if kind == "force":
        ax, ay = law["acceleration"]
        return tr(f"قوة ثابتة، التسارع {ltr(f'({ax:.3f}, {ay:.3f})')} بكسل/إطار²", f"constant force, acceleration ({ax:.3f}, {ay:.3f}) px/frame²")
    if kind == "periodic":
        return tr(f"حركة دورية، دورة كل {law['period']:.1f} إطارًا", f"periodic motion, one cycle every {law['period']:.1f} frames")
    if kind == "drag":
        return tr("مقاومة تتناسب مع السرعة", "drag in proportion to speed")
    return tr("تسارع أسّي", "exponential speeding up")


def event_words(e):
    """A bounce or a hit, in words."""
    if e["kind"] == "bounce":
        return tr(f"الإطار {e['t']:.1f}: الجسم {e['object'] + 1} ارتد عن سطح، واحتفظ بـ {100 * e['keeps']:.0f}% من سرعته العمودية عليه.",
                  f"Frame {e['t']:.1f}: object {e['object'] + 1} bounced off a surface, keeping {100 * e['keeps']:.0f}% of its speed into it.")
    a, b = e["objects"]
    return tr(f"الإطار {e['t']:.1f}: الجسم {a + 1} صدم الجسم {b + 1}. بقي {100 * e['keeps']:.0f}% من سرعة التقارب، وكتلة الثاني {e['mass_ratio']:.2f} من كتلة الأول.",
              f"Frame {e['t']:.1f}: object {a + 1} hit object {b + 1}. {100 * e['keeps']:.0f}% of the closing speed was kept; the second has {e['mass_ratio']:.2f} of the first one's mass.")


def truth_rows(model, truth):
    """For a generated clip: (what, its true value, what the analysis found)."""
    across, down, sep = tr("أفقيًا", "across"), tr("عموديًا", "down"), tr("، ", ", ")
    objects, events = model["objects"], model.get("events", [])
    first = objects[0] if objects else None
    missing = tr("لم يُعثر عليه", "not found")
    rows = []
    case = truth.get("case")
    if case is None:  # the ball and its shadow
        light = model["lighting"]
        if first:
            vx, vy = motion.velocity(first, first["segments"][0]["t_start"])
            tv = truth["ball"]["velocity"]
            rows.append((tr("سرعة الكرة (بكسل/إطار)", "The ball's velocity (px/frame)"), f"{tv[0]:.2f} {across}{sep}{tv[1]:.2f} {down}", f"{vx:.3f} {across}{sep}{vy:.3f} {down}"))
        if light:
            ts, inside = truth["shadow"], light["profile"]["gain"][-1]
            w_rate, h_rate = float(rate(light["w"], light["t_start"])), float(rate(light["h"], light["t_start"]))
            rows.append((tr("توسّع عرض الظل (بكسل/إطار)", "Spreading of the shadow's width (px/frame)"), f"{ts['width_px_per_frame']:.2f}", f"{w_rate:.2f}"))
            rows.append((tr("توسّع ارتفاع الظل (بكسل/إطار)", "Spreading of the shadow's height (px/frame)"), f"{ts['height_px_per_frame']:.2f}", f"{h_rate:.2f}"))
            rows.append((tr("السطوع داخل الظل (أحمر، أخضر، أزرق)", "Brightness inside the shadow (red, green, blue)"),
                         sep.join(f"{ts['gain'][i]:.2f}" for i in (2, 1, 0)), sep.join(f"{inside[i]:.2f}" for i in (2, 1, 0))))
    elif case == "pendulum":
        swings = [seg for o in objects for seg in o["segments"] if seg["law"]["kind"] == "periodic"]
        rows.append((tr("مدة الدورة (إطار)", "Length of one cycle (frames)"), f"{truth['period_frames']:.1f}", f"{swings[0]['law']['period']:.2f}" if swings else missing))
        rows.append((tr("مدى التأرجح أفقيًا (بكسل)", "Reach of the swing, across (px)"), f"{truth['swing_px']:.1f}", f"{swing(swings[0]['x']):.1f}" if swings and swings[0]["x"]["kind"] == "periodic" else missing))
    elif case == "bounce":
        falls = [seg["law"]["acceleration"] for o in objects for seg in o["segments"] if seg["law"]["kind"] == "gravity"]
        bounces = [e for e in events if e["kind"] == "bounce"]
        rows.append((tr("تسارع السقوط (بكسل/إطار²)", "Speeding up of the fall (px/frame²)"), f"{truth['gravity_px_per_frame2']:.3f}", f"{np.median(falls):.3f}" if falls else missing))
        rows.append((tr("ما يبقى من السرعة بعد الارتداد", "Share of speed kept by a bounce"), f"{truth['bounce_keeps']:.2f}", f"{np.mean([e['keeps'] for e in bounces]):.2f}" if bounces else missing))
        rows.append((tr("لحظات الارتداد (إطار)", "Moments of the bounces (frame)"), sep.join(f"{t:.1f}" for t in truth["bounces_at"]), sep.join(f"{e['t']:.1f}" for e in bounces) or missing))
    elif case == "spin":
        if first:
            t0 = first["segments"][0]["t_start"]
            vx, vy = motion.velocity(first, t0)
            rows.append((tr("السرعة (بكسل/إطار)", "Velocity (px/frame)"), f"{truth['velocity'][0]:.2f} {across}{sep}{truth['velocity'][1]:.2f} {down}", f"{vx:.3f} {across}{sep}{vy:.3f} {down}"))
            rows.append((tr("الدوران (درجة/إطار)", "Turning (degrees/frame)"), f"{truth['turn_deg_per_frame']:.2f}", f"{float(rate(first['turn'], t0)):.3f}" if first.get("turn") else missing))
            rows.append((tr("التكبير (% لكل إطار)", "Growing (% per frame)"), f"{100 * truth['grow_per_frame']:.2f}", f"{100 * float(rate(first['size'], t0)):.3f}" if first.get("size") else missing))
    elif case == "collide":
        hits = [e for e in events if e["kind"] == "collision"]
        rows.append((tr("لحظة التصادم (إطار)", "Moment of the hit (frame)"), f"{truth['hit_at']:.1f}", f"{hits[0]['t']:.1f}" if hits else missing))
        rows.append((tr("سرعة الكرتين بعده (بكسل/إطار)", "The two balls' speeds after it (px/frame)"), sep.join(f"{v:.2f}" for v in truth["speeds_after"]),
                     sep.join(f"{np.hypot(*v):.2f}" for v in hits[0]["after"]) if hits else missing))
        rows.append((tr("ما يبقى من سرعة التقارب", "Share of the closing speed kept"), f"{truth['keeps']:.2f}", f"{hits[0]['keeps']:.2f}" if hits else missing))
        rows.append((tr("نسبة الكتلتين", "Ratio of the two masses"), "1.00", f"{hits[0]['mass_ratio']:.2f}" if hits else missing))
    elif case == "camera":
        eq = (model.get("camera") or {}).get("equation")
        pan = truth["pan_px_per_frame"]
        rows.append((tr("تحريك الكاميرا (بكسل/إطار)", "The camera's pan (px/frame)"), f"{pan[0]:.3f} {across}{sep}{pan[1]:.3f} {down}",
                     f"{float(rate(eq['dx'], 0)):.3f} {across}{sep}{float(rate(eq['dy'], 0)):.3f} {down}" if eq else missing))
        rows.append((tr("التقريب (% لكل إطار)", "Zoom (% per frame)"), f"{100 * truth['zoom_per_frame']:.3f}", f"{100 * float(rate(eq['zoom'], 0)):.3f}" if eq and "zoom" in eq else missing))
        if first:
            vx, vy = motion.velocity(first, first["segments"][0]["t_start"])
            rows.append((tr("سرعة الكرة بعد إخراج الكاميرا (بكسل/إطار)", "The ball's velocity with the camera taken out (px/frame)"), f"4.40 {across}{sep}2.40 {down}", f"{vx:.3f} {across}{sep}{vy:.3f} {down}"))
    return rows
VIEWS = [
    ("original", ("الأصل", "Original")),
    ("model", ("ما فهمه النموذج: المنطقة، السرعة، حدود الظل", "What the model understood: area, velocity, shadow outline")),
    ("rebuilt", ("المعاد بناؤه من المعادلات", "Rebuilt from the equations")),
    ("diff", ("الفرق بينهما، مكبَّرًا 4 مرات", "The difference between them, ×4")),
]


def ltr(text):
    """Keep an equation left-to-right inside right-to-left text."""
    return "‪" + text + "‬"


def para(*lines):
    """Lines of rich text in the window's direction, even when one starts with a word of the other script."""
    direction = "rtl" if LANGUAGE[0] == "ar" else "ltr"
    return "".join(f'<div dir="{direction}">{line}</div>' for line in lines)


def lifetime(o):
    """In words: when the object is there and what it does outside its equations."""
    parts = [tr(f"يتحرك من الإطار {o['segments'][0]['t_start']} إلى {o['segments'][-1]['t_end']}",
                f"moves from frame {o['segments'][0]['t_start']} to {o['segments'][-1]['t_end']}")]
    if o["rest_before"]:
        parts.insert(0, tr(f"واقف من الإطار {o['t_first']}", f"stands still from frame {o['t_first']}"))
    elif o["enters"]:
        parts.insert(0, tr(f"يدخل الصورة عند الإطار {o['t_first']}", f"enters the picture at frame {o['t_first']}"))
    if o["rest_after"]:
        parts.append(tr(f"ثم يقف حتى الإطار {o['t_last']}", f"then stands still until frame {o['t_last']}"))
    elif o["exits"]:
        parts.append(tr(f"ثم يخرج من الصورة عند الإطار {o['t_last']}", f"then leaves the picture at frame {o['t_last']}"))
    return tr("، ", ", ").join(parts)


class Speaking:
    """For a widget with fixed texts in two languages: `say` sets one and remembers it,
    `say_again` sets them all anew after the language changed."""

    def say(self, setter, ar, en=None):
        pair = ar if isinstance(ar, tuple) else (ar, en)
        if not hasattr(self, "_said"):
            self._said = []
        self._said.append((setter, pair))
        setter(tr(pair))

    def said(self, widget, ar, en=None):
        self.say(widget.setText if hasattr(widget, "setText") else widget.setTitle, ar, en)
        return widget

    def say_again(self):
        for setter, pair in getattr(self, "_said", []):
            setter(tr(pair))


class Analysis(QThread):
    """Runs the pipeline off the window's thread so the window stays responsive."""
    done = Signal(object)  # `object`, so Qt hands the result over untouched
    failed = Signal(str)

    def __init__(self, video=None, make=None):
        super().__init__()
        self.video = video  # None: a generated clip
        self.make = make    # which generated clip; None: the ball and its shadow

    def run(self):
        try:
            video, truth = (self.video, None) if self.video else (make_cases.make(self.make) if self.make else pipeline.make_demo())
            result = pipeline.process(video, None, MAX_FRAMES, truth, keep=True)
            result["file"] = os.path.basename(video)
            self.done.emit(result)
        except (Exception, SystemExit) as e:  # read_video reports unreadable clips with SystemExit
            self.failed.emit(str(e))


class Picture(QWidget):
    """Shows one frame, scaled to fit while keeping its proportions."""

    def __init__(self):
        super().__init__()
        self.image = None
        self.setMinimumSize(200, 150)

    def set_frame(self, bgr):
        bgr = np.ascontiguousarray(bgr)
        h, w = bgr.shape[:2]
        self.image = QImage(bgr.data, w, h, 3 * w, QImage.Format.Format_BGR888).copy()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(18, 18, 18))
        if self.image is None:
            return
        size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(
            QRect((self.width() - size.width()) // 2, (self.height() - size.height()) // 2, size.width(), size.height()),
            self.image,
        )


class Comparison(QThread):
    """Measures the existing methods on the clip, off the window's thread."""
    stage = Signal(int, str)
    done = Signal(int, object)
    failed = Signal(int, str)

    def __init__(self, number, frames, fps, folder):
        super().__init__()
        self.number, self.frames, self.fps, self.folder = number, frames, fps, folder
        self.cancelled = False

    def run(self):
        def progress(stage):
            if self.cancelled:
                raise InterruptedError
            self.stage.emit(self.number, stage)

        try:
            self.done.emit(self.number, comparison.compare(self.frames, self.fps, self.folder, progress))
        except InterruptedError:
            pass
        except Exception as e:
            self.failed.emit(self.number, str(e))


class Application(QThread):
    """Works out one application of the model, off the window's thread."""
    done = Signal(int, object)
    failed = Signal(int, str)

    def __init__(self, number, job):
        super().__init__()
        self.number, self.job = number, job

    def run(self):
        try:
            self.done.emit(self.number, self.job())
        except Exception as e:
            self.failed.emit(self.number, str(e))


def db(value):
    return "—" if value != value else ltr(f"{value:.1f} dB")  # NaN: nothing to measure there


def lead(model, others):
    """In words: the model against the best of the other methods (both in dB)."""
    best = max(others, key=others.get)
    gap = model - others[best]
    name = tr(METHODS[best]).split(" (")[0]
    if gap >= 0.5:
        return tr(f"النموذج يتقدم على أفضل طريقة موجودة ({name}) بـ {gap:.1f} dB.", f"The model leads the best existing method ({name}) by {gap:.1f} dB.")
    if gap <= -0.5:
        return tr(f"أفضل طريقة موجودة ({name}) تتقدم على النموذج بـ {-gap:.1f} dB.", f"The best existing method ({name}) leads the model by {-gap:.1f} dB.")
    return tr(f"النموذج وأفضل طريقة موجودة ({name}) متقاربان.", f"The model and the best existing method ({name}) are close.")


def group_of(box, items):
    layout = QVBoxLayout(box)
    for item in items:
        layout.addWidget(item) if isinstance(item, QWidget) else layout.addLayout(item)
    return box


def words(text=""):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


class ComparisonTab(QScrollArea, Speaking):
    """The model against existing methods, per use: tables, a few pictures, and what the numbers say."""

    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.result = None
        self.state = (("حلّل مقطعًا أولًا: بعد كل تحليل تُقاس الطرق الموجودة على المقطع نفسه وتظهر النتيجة هنا.",
                       "Analyse a clip first: after each analysis the existing methods are measured on the same clip, and the result shows here."), False)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setFixedWidth(140)
        head = QHBoxLayout()
        head.addWidget(self.status, 1)
        head.addWidget(self.busy)

        self.tables = {key: self.table() for key in ("between", "predict", "storage")}
        self.says = {key: words() for key in ("between", "predict", "storage", "measure")}
        self.pictures, pictures = {}, QGridLayout()
        for i, key in enumerate(("truth", "model", "mix", "flow", "ffmpeg")):
            cell = QVBoxLayout()
            cell.setSpacing(3)
            caption = self.said(QLabel(), METHODS[key])
            self.pictures[key] = (Picture(), caption)
            self.pictures[key][0].setMinimumHeight(170)
            cell.addWidget(caption)
            cell.addWidget(self.pictures[key][0], 1)
            pictures.addLayout(cell, i // 3, i % 3)

        self.groups = [
            group_of(self.said(QGroupBox(), "1. الإطارات البينية (حركة بطيئة)", "1. In-between frames (slow motion)"), [
                self.said(words(), "تُخفى إطارات من المقطع، ثم تبنيها كل طريقة من الإطارات الباقية، ويُقاس قربها من الإطارات الحقيقية المخفية.",
                          "Frames are hidden from the clip, each method rebuilds them from the frames left, and how close they come to the real hidden frames is measured."),
                self.tables["between"], self.says["between"],
                self.said(words(), "إطار مخفي واحد كما بنته كل طريقة (عند إخفاء 3 من كل 4):", "One hidden frame as each method rebuilt it (hiding 3 of every 4):"), pictures,
            ]),
            group_of(self.said(QGroupBox(), "2. التنبؤ بما بعد المقطع", "2. Predicting what comes after the clip"), [
                self.said(words(), "يرى النموذج أول 60% من المقطع فقط، ثم يكمل بمعادلاته. الطريقة الموجودة الرخيصة هي تثبيت آخر إطار.",
                          "The model sees only the first 60% of the clip, then goes on by its equations. The cheap existing method is to hold the last frame."),
                self.tables["predict"], self.says["predict"],
            ]),
            group_of(self.said(QGroupBox(), "3. التخزين", "3. Storage"), [self.tables["storage"], self.says["storage"]]),
            group_of(self.said(QGroupBox(), "4. القياس من الفيديو", "4. Measuring from video"), [self.says["measure"]]),
        ]
        self.foot = self.said(
            words(),
            "الأزمنة على معالج هذا الجهاز بلا كرت شاشة. نماذج الذكاء الاصطناعي لم تُقَس هنا؛ المنشور عنها: "
            "RIFE للإطارات البينية يعمل بأكثر من 30 إطارًا في الثانية لفيديو 720p على كرت 2080 Ti، "
            "وSAM 2 لتتبّع الأجسام (224 مليون معامل) بنحو 30 إطارًا في الثانية على كرت A100.",
            "Times are on this machine's processor, with no graphics card. AI models were not measured here; what is published: "
            "RIFE, for in-between frames, runs at over 30 frames a second on 720p video with a 2080 Ti card, "
            "and SAM 2, for following objects (224 million parameters), at about 30 frames a second on an A100 card.",
        )
        self.foot.setEnabled(False)

        body = QWidget()
        layout = QVBoxLayout(body)
        layout.addLayout(head)
        for g in self.groups:
            layout.addWidget(g)
        layout.addWidget(self.foot)
        layout.addStretch(1)
        self.setWidget(body)
        self.waiting(*self.state)

    def table(self):
        t = QTableWidget()
        t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        t.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        t.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        t.verticalHeader().hide()
        t.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        return t

    def fill(self, table, headers, rows, best=(), ours=()):
        """`best` are the (row, column) cells to set in bold; `ours` the rows of this model."""
        table.clear()
        table.setRowCount(len(rows))
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        side = Qt.AlignmentFlag.AlignRight if LANGUAGE[0] == "ar" else Qt.AlignmentFlag.AlignLeft
        for r, row in enumerate(rows):
            for c, text in enumerate(row):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter if c else Qt.AlignmentFlag.AlignVCenter | side)
                if (r, c) in best or (r in ours and c == 0):
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                if r in ours:
                    item.setBackground(QColor(250, 204, 20, 60))
                table.setItem(r, c, item)
        table.resizeRowsToContents()
        height = table.horizontalHeader().sizeHint().height() + sum(table.rowHeight(r) for r in range(len(rows))) + 2 * table.frameWidth() + 2
        table.setFixedHeight(height)

    # ---- states

    def waiting(self, text, busy=True):
        """`text` is an (Arabic, English) pair."""
        self.result, self.state = None, (text, busy)
        self.status.setText(tr(text))
        self.status.show()
        self.busy.setVisible(busy)
        for g in self.groups:
            g.hide()
        self.foot.hide()

    def speak(self):
        """Word everything anew in the window's language."""
        self.say_again()
        if self.result is not None:
            self.show_result(self.result)
        else:
            self.status.setText(tr(self.state[0]))

    def show_result(self, r):
        self.result = r
        self.status.hide()
        self.busy.hide()
        ms = tr("مللي ثانية", "ms")

        # 1. in-between frames
        two, four = ({row["key"]: row for row in r["between"][step]["rows"]} for step in (2, 4))
        keys = [k for k in ("model", "repeat", "mix", "flow", "ffmpeg") if k in two and k in four]
        columns = [(two, "whole"), (two, "moving"), (four, "whole"), (four, "moving")]
        rows = [[tr(METHODS[k])] + [db(part[k][field]) for part, field in columns] + [f"{two[k]['ms']:.1f} {ms}"] for k in keys]
        best = {(max(range(len(keys)), key=lambda i: part[keys[i]][field]), c + 1) for c, (part, field) in enumerate(columns)}
        self.fill(self.tables["between"], tr(
            ["الطريقة", "إخفاء 1 من 2:\nالصورة كلها", "إخفاء 1 من 2:\nمنطقة الحركة", "إخفاء 3 من 4:\nالصورة كلها", "إخفاء 3 من 4:\nمنطقة الحركة", "زمن بناء الإطار"],
            ["Method", "Hiding 1 of 2:\nwhole picture", "Hiding 1 of 2:\nwhere things move", "Hiding 3 of 4:\nwhole picture", "Hiding 3 of 4:\nwhere things move", "Time to build a frame"],
        ), rows, best, ours={0})
        others = lambda part, field: {k: part[k][field] for k in keys if k != "model"}
        self.says["between"].setText(para(
            tr("بإخفاء إطار من كل اثنين: ", "Hiding 1 frame of every 2: ") + lead(two["model"]["whole"], others(two, "whole")),
            tr("بإخفاء 3 من كل 4: ", "Hiding 3 of every 4: ") + lead(four["model"]["whole"], others(four, "whole")),
            tr(f"تحليل النموذج يأخذ {two['model']['analysis']:.1f} ثانية مرة واحدة، قبل بناء أي إطار.",
               f"The model's analysis takes {two['model']['analysis']:.1f} s once, before any frame is built."),
        ))
        for key, (view, caption) in self.pictures.items():
            shown = key in r["between"][4]["pictures"]
            view.setVisible(shown)
            caption.setVisible(shown)
            if shown:
                view.set_frame(r["between"][4]["pictures"][key])

        # 2. prediction
        ahead = r["predict"]["rows"]
        self.fill(self.tables["predict"], tr(
            ["المدى بعد آخر إطار رآه", "النموذج:\nالصورة كلها", "تثبيت آخر إطار:\nالصورة كلها", "النموذج:\nمنطقة التغيّر", "تثبيت آخر إطار:\nمنطقة التغيّر"],
            ["How far after the last frame seen", "The model:\nwhole picture", "Holding the last frame:\nwhole picture", "The model:\nwhere things change", "Holding the last frame:\nwhere things change"],
        ), [[tr(f"{a['start']:.1f} إلى {a['end']:.1f} ثانية", f"{a['start']:.1f} to {a['end']:.1f} s"), db(a["model"]), db(a["hold"]), db(a["model_moving"]), db(a["hold_moving"])] for a in ahead],
            best={(i, 1 if a["model"] >= a["hold"] else 2) for i, a in enumerate(ahead)})
        gain = float(np.mean([a["model"] - a["hold"] for a in ahead])) if ahead else 0.0
        self.says["predict"].setText(para(
            (tr(f"النموذج أقرب إلى ما حدث فعلًا بـ {gain:.1f} dB في المتوسط.", f"The model is closer to what really happened by {gain:.1f} dB on average.") if gain >= 0.5 else
             tr(f"تثبيت آخر إطار أقرب بـ {-gain:.1f} dB في المتوسط: المعادلات لم تتنبأ بما حدث.", f"Holding the last frame is closer by {-gain:.1f} dB on average: the equations did not foresee what happened.") if gain <= -0.5 else
             tr("النموذج وتثبيت آخر إطار متقاربان.", "The model and holding the last frame are close."))
            + tr(" المعادلات لا تعرف ما لم تره: ارتدادًا عن حافة، أو جسمًا يتوقف.", " The equations know nothing they have not seen: a bounce off an edge, an object that stops.")
        ))

        # 3. storage
        kept = r["storage"]
        kb = tr("كيلوبايت", "KB")
        name = lambda row: tr(f"H.264 (جودة crf {row['crf']})", f"H.264 (quality crf {row['crf']})") if row["key"] == "h264" else tr(METHODS[row["key"]])
        self.fill(self.tables["storage"], tr(["الطريقة", "الحجم", "القرب من الأصل"], ["Method", "Size", "Closeness to the original"]),
                  [[name(row), f"{row['size'] / 1024:.0f} {kb}", db(row["psnr"])] for row in kept],
                  ours={i for i, row in enumerate(kept) if row["key"] != "h264"})
        ours = next(row for row in kept if row["key"] == "model_jpeg")
        codec = sorted(row["psnr"] for row in kept if row["key"] == "h264")
        cost = r["cost"]
        parts = tr(f"من حجم النموذج: المعادلات {cost['equations'] / 1024:.0f} كيلوبايت، والباقي صور (الخلفية وقصاصات الأجسام).",
                   f"Of the model's size: the equations are {cost['equations'] / 1024:.0f} KB, the rest is pictures (the background and the objects' cut-outs).")
        if codec and codec[0] <= ours["psnr"] <= codec[-1]:
            same = comparison.h264_size_at(kept, ours["psnr"])
            ratio = ours["size"] / same
            verdict = tr(
                f"يبلغ H.264 قرب النموذج نفسه ({ours['psnr']:.1f} dB) بنحو {same / 1024:.0f} كيلوبايت: " + (f"أصغر من النموذج {ratio:.1f} مرة." if ratio >= 1 else f"أكبر من النموذج {1 / ratio:.1f} مرة."),
                f"H.264 gets as close as the model ({ours['psnr']:.1f} dB) with about {same / 1024:.0f} KB: " + (f"{ratio:.1f} times smaller than the model." if ratio >= 1 else f"{1 / ratio:.1f} times larger than the model."),
            )
        elif codec:
            verdict = tr("قرب النموذج من الأصل خارج المدى الذي قيس عليه H.264، فلا يُقارن الحجمان مباشرة.",
                         "The model's closeness to the original is outside the range H.264 was measured over, so the two sizes are not compared directly.")
        else:
            verdict = tr("لم يُقَس H.264: برنامج ffmpeg غير موجود على هذا الجهاز.", "H.264 was not measured: ffmpeg is not on this machine.")
        self.says["storage"].setText(para(verdict, parts))

        # 4. measurement
        lines = [
            tr(f"جسم {m['id'] + 1}: موضعه بالمعادلات يطابق مركزه المقيس مباشرة من الصورة بفارق {m['gap']:.2f} بكسل، على {m['frames']} إطارًا"
               f" ({m['parts']} معادلة زمنية، وسرعته عند البداية {m['speed'] * r['fps']:.0f} بكسل/ثانية).",
               f"Object {m['id'] + 1}: its place by the equations agrees with its centre measured straight from the picture to {m['gap']:.2f} px, over {m['frames']} frames"
               f" ({m['parts']} equations in time; speed at the start {m['speed'] * r['fps']:.0f} px/s).")
            for m in r["measure"]
        ] or [tr("لم يُتتبَّع جسم مدة تكفي للقياس.", "No object was followed long enough to measure.")]
        lines.append(tr(
            f"التكلفة: تحليل المقطع {cost['analysis']:.1f} ثانية ({1000 * cost['analysis'] / r['frames']:.0f} مللي ثانية للإطار) ويعطي معادلات تُقرأ."
            f" التدفق البصري يأخذ {two['flow']['ms']:.0f} مللي ثانية للإطار ويعطي متجهًا لكل بكسل لا معادلات.",
            f"Cost: analysing the clip takes {cost['analysis']:.1f} s ({1000 * cost['analysis'] / r['frames']:.0f} ms a frame) and gives equations one can read."
            f" Optical flow takes {two['flow']['ms']:.0f} ms a frame and gives a vector per pixel, not equations.",
        ))
        self.says["measure"].setText(para(*lines))

        for g in self.groups:
            g.show()
        self.foot.show()


class ApplicationTab(QWidget, Speaking):
    """One application of the model on the clip: what it made, played back, and what it found."""

    def __init__(self):
        super().__init__()
        self.result, self.title = None, None
        self.state = (("بعد تحليل مقطع تظهر فوق هذه التبويبات أزرار تطبيقاته. اضغط واحدًا لترى نتيجته هنا.",
                       "Once a clip is analysed, buttons for its applications show above these tabs. Press one to see its result here."), False)
        self.heading = QLabel("")
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setFixedWidth(140)
        head = QHBoxLayout()
        head.addWidget(self.heading)
        head.addWidget(self.status, 1)
        head.addWidget(self.busy)

        self.views, pictures = [], QHBoxLayout()
        pictures.setSpacing(8)
        for _ in range(2):
            holder = QWidget()
            cell = QVBoxLayout(holder)
            cell.setContentsMargins(0, 0, 0, 0)
            cell.setSpacing(3)
            caption, picture = QLabel(""), Picture()
            caption.setFixedHeight(caption.fontMetrics().height() + 8)  # same height whatever the script of the text
            cell.addWidget(caption)
            cell.addWidget(picture, 1)
            pictures.addWidget(holder, 1)
            self.views.append((holder, caption, picture))
        self.play_button = QPushButton("")
        self.play_button.setCheckable(True)
        self.play_button.toggled.connect(self.toggle_play)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.slider.valueChanged.connect(self.show_frame)
        self.frame_label = QLabel("")
        self.frame_label.setMinimumWidth(110)
        self.controls = QWidget()
        controls = QHBoxLayout(self.controls)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(self.play_button)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.frame_label)
        self.found = words()
        self.box = group_of(self.said(QGroupBox(), "ما وجده", "What it found"), [self.found])
        self.timer = QTimer(self)
        self.timer.timeout.connect(lambda: self.slider.setValue((self.slider.value() + 1) % (self.slider.maximum() + 1)))

        layout = QVBoxLayout(self)
        layout.addLayout(head)
        layout.addLayout(pictures, 1)
        layout.addWidget(self.controls)
        layout.addWidget(self.box)
        self.waiting(*self.state)

    def waiting(self, text, busy=True, title=None):
        self.timer.stop()
        self.result, self.state, self.title = None, (text, busy), title
        self.busy.setVisible(busy)
        for holder, _, _ in self.views:
            holder.hide()
        self.controls.hide()
        self.box.hide()
        self.speak()

    def show_result(self, title, result):
        self.result, self.title = result, title
        self.busy.hide()
        self.status.hide()
        for i, (holder, _, _) in enumerate(self.views):
            holder.setVisible(i < len(result["views"]))
        self.controls.show()
        self.box.show()
        self.timer.setInterval(max(15, int(round(1000 / result["fps"]))))
        self.slider.blockSignals(True)
        self.slider.setRange(0, result["count"] - 1)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.speak()
        self.show_frame(0)
        self.play_button.setChecked(True)
        self.toggle_play(True)

    def speak(self):
        self.say_again()
        self.heading.setText(f"<b>{html.escape(tr(self.title))}</b>" if self.title else "")
        self.play_button.setText(tr("إيقاف", "Pause") if self.play_button.isChecked() else tr("تشغيل", "Play"))
        if self.result is None:
            self.status.setText(tr(self.state[0]))
            self.status.show()
            return
        for (_, caption, _), (name, _) in zip(self.views, self.result["views"]):
            caption.setText(tr(name))
        self.found.setText(para(*(html.escape(tr(line)) for line in self.result["lines"])))
        self.show_frame(self.slider.value())

    def show_frame(self, k):
        if self.result is None:
            return
        for (_, _, picture), (_, frame_at) in zip(self.views, self.result["views"]):
            picture.set_frame(frame_at(k))
        self.frame_label.setText(tr(f"الصورة {k} من {self.result['count'] - 1}", f"Picture {k} of {self.result['count'] - 1}"))

    def toggle_play(self, playing):
        self.play_button.setText(tr("إيقاف", "Pause") if playing else tr("تشغيل", "Play"))
        self.timer.start() if playing and self.result is not None else self.timer.stop()

    def pause(self):
        self.play_button.setChecked(False)


class MainWindow(QMainWindow, Speaking):
    def __init__(self):
        super().__init__()
        self.say(self.setWindowTitle, f"{NAME}: نمذجة الظواهر الطبيعية لإعادة بناء إطارات الفيديو", f"{NAME}: natural phenomena modeling for reverse video frame construction")
        self.setAcceptDrops(True)
        self.resize(1320, 860)
        self.result = None
        self.example = None    # the example the clip came from, if it did
        self.rebuilt = {}      # frames rebuilt so far, by frame number
        self.selected = None   # id of the object picked in the list
        self.worker = None
        self.comparison = None   # number of the comparison whose result is wanted
        self.comparing = False
        self.comparisons = []    # comparison threads still running
        self.application = 0     # number of the application whose result is wanted
        self.applications = []   # application threads still running
        self.status_text = None
        self.mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)

        # top bar
        self.open_button = self.said(QPushButton(), "اختر فيديو…", "Choose a video…")
        self.demo_button = self.said(QPushButton(), "أمثلة", "Examples")
        self.open_button.clicked.connect(self.choose_file)
        self.menu = QMenu(self)
        self.demo_button.setMenu(self.menu)
        self.language_button = QPushButton("")
        self.language_button.clicked.connect(self.switch_language)
        self.help_button = self.said(QPushButton(), "مساعدة", "Help")
        self.help_button.clicked.connect(self.show_help)
        self.help = None  # the help window, once it has been opened
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setFixedWidth(140)
        self.busy.hide()
        top = QHBoxLayout()
        top.addWidget(self.open_button)
        top.addWidget(self.demo_button)
        top.addWidget(self.status, 1)
        top.addWidget(self.busy)
        top.addWidget(self.help_button)
        top.addWidget(self.language_button)

        # the applications of the clip that is open
        self.actions_label = self.said(QLabel(), "تطبيقات هذا المقطع:", "Applications for this clip:")
        self.actions_row = QHBoxLayout()
        self.actions_row.setContentsMargins(0, 0, 0, 0)
        self.actions_row.addWidget(self.actions_label)
        self.action_buttons = {}
        for key, (name, _) in ACTIONS.items():
            button = self.said(QPushButton(), name)
            button.clicked.connect(lambda _=False, key=key: self.run_action(key))
            button.setFixedHeight(self.open_button.sizeHint().height())  # a "×" in the text must not make one taller
            self.actions_row.addWidget(button)
            self.action_buttons[key] = button
        self.actions_row.addStretch(1)
        self.actions_bar = QWidget()
        self.actions_bar.setLayout(self.actions_row)
        self.actions_bar.hide()

        # viewer: four pictures and the frame controls
        self.views = {}
        grid = QGridLayout()
        grid.setSpacing(8)
        for i, (key, caption) in enumerate(VIEWS):
            cell = QVBoxLayout()
            cell.setSpacing(3)
            cell.addWidget(self.said(QLabel(), caption))
            self.views[key] = Picture()
            cell.addWidget(self.views[key], 1)
            grid.addLayout(cell, i // 2, i % 2)
        self.play_button = QPushButton("")
        self.play_button.setCheckable(True)
        self.play_button.toggled.connect(self.toggle_play)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setLayoutDirection(Qt.LayoutDirection.LeftToRight)  # time runs left to right, as in video players
        self.slider.valueChanged.connect(self.show_frame)
        self.frame_label = QLabel("")
        self.frame_label.setMinimumWidth(110)
        controls = QHBoxLayout()
        controls.addWidget(self.play_button)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.frame_label)
        viewer = QWidget()
        viewer_layout = QVBoxLayout(viewer)
        viewer_layout.setContentsMargins(0, 0, 0, 0)
        viewer_layout.addLayout(grid, 1)
        viewer_layout.addLayout(controls)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.next_frame)

        # results
        self.clip_label = words()
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setMinimumHeight(240)
        # long lines scroll sideways instead of being cut with "…"
        self.tree.header().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.tree.header().setStretchLastSection(False)
        self.tree.currentItemChanged.connect(self.pick_object)
        self.motion_hint = QLabel("")
        self.motion_hint.setWordWrap(True)
        self.events_label = words()
        self.light_label = words()
        self.score_rows = {}
        scores = QGridLayout()
        for i, (key, name) in enumerate(SCORES):
            bar = QProgressBar()
            bar.setRange(0, 500)  # 0 to 50 dB
            bar.setTextVisible(False)
            value = QLabel("")
            scores.addWidget(self.said(QLabel(), name), i, 0)
            scores.addWidget(bar, i, 1)
            scores.addWidget(value, i, 2)
            self.score_rows[key] = (bar, value)
        note = self.said(QLabel(), "مقياس PSNR: كلما ارتفع الرقم كان الإطار المعاد بناؤه أقرب إلى الأصل.", "PSNR: the higher the number, the closer the rebuilt frame is to the original.")
        note.setWordWrap(True)
        note.setEnabled(False)  # the platform's "secondary text" look
        scores.addWidget(note, 3, 0, 1, 3)
        self.model_label = words()
        self.folder_button = self.said(QPushButton(), "افتح مجلد النتائج", "Open the results folder")
        self.growth_button = self.said(QPushButton(), "خطوات تنمية المساحة", "How the area was grown")
        self.folder_button.clicked.connect(self.open_folder)
        self.growth_button.clicked.connect(self.show_growth)
        model_buttons = QHBoxLayout()
        model_buttons.addWidget(self.folder_button)
        model_buttons.addWidget(self.growth_button)
        model_buttons.addStretch(1)
        self.truth_label = words()

        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        panel_layout.addWidget(self.clip_label)
        panel_layout.addWidget(group_of(self.said(QGroupBox(), "الحركة", "Motion"), [self.motion_hint, self.tree, self.events_label]))
        panel_layout.addWidget(group_of(self.said(QGroupBox(), "الإضاءة والظل", "Light and shadow"), [self.light_label]))
        panel_layout.addWidget(group_of(self.said(QGroupBox(), "قرب الإطارات المعاد بناؤها من الأصل", "How close the rebuilt frames are to the original"), [scores]))
        panel_layout.addWidget(group_of(self.said(QGroupBox(), "النموذج", "The model"), [self.model_label, model_buttons]))
        self.truth_group = group_of(self.said(QGroupBox(), "مقارنة مع الحقيقة (الفيديو مولَّد، فقيمه الحقيقية معروفة)", "Against the truth (the clip is generated, so its true values are known)"), [self.truth_label])
        panel_layout.addWidget(self.truth_group)
        panel_layout.addStretch(1)
        self.panel = QScrollArea()
        self.panel.setWidgetResizable(True)
        self.panel.setWidget(panel)
        self.panel.setMinimumWidth(380)

        self.compare_tab = ComparisonTab()
        self.app_tab = ApplicationTab()
        self.tabs = QTabWidget()
        for widget in (viewer, self.compare_tab, self.app_tab):
            self.tabs.addTab(widget, "")

        splitter = QSplitter()
        splitter.addWidget(self.panel)
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([440, 880])

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addLayout(top)
        layout.addWidget(self.actions_bar)
        layout.addWidget(splitter, 1)
        self.setCentralWidget(central)
        self.set_ready(False)
        self.set_status((f"اختر مثالًا من «أمثلة»، أو اختر فيديو قصيرًا بكاميرا ثابتة (أو اسحبه إلى النافذة). يُحلَّل أول {MAX_FRAMES} إطارًا.",
                         f"Pick one of the examples, or choose a short video from a still camera (or drop it on the window). The first {MAX_FRAMES} frames are analysed."))
        self.speak()

    # ---- the two languages

    def switch_language(self):
        LANGUAGE[0] = "en" if LANGUAGE[0] == "ar" else "ar"
        QApplication.instance().setLayoutDirection(Qt.LayoutDirection.RightToLeft if LANGUAGE[0] == "ar" else Qt.LayoutDirection.LeftToRight)
        self.speak()

    def speak(self):
        """Word the whole window anew in the language in force."""
        self.say_again()
        self.language_button.setText(tr("English", "العربية"))  # the language it switches to
        self.menu.clear()
        for example in EXAMPLES:
            action = self.menu.addAction(f"{tr(example['name'])}: {tr(example['about'])}")
            action.setEnabled(example["path"] is None or os.path.exists(example["path"]))
            action.triggered.connect(lambda _=False, example=example: self.start(example["path"], example))
        for i, name in enumerate(TABS):
            self.tabs.setTabText(i, tr(name) + (f" ({tr(MEASURING)})" if i == 1 and self.comparing else ""))
        self.play_button.setText(tr("إيقاف", "Pause") if self.play_button.isChecked() else tr("تشغيل", "Play"))
        self.status.setText(tr(self.status_text))
        self.compare_tab.speak()
        self.app_tab.speak()
        if self.help is not None:
            self.fill_help()
        if self.result is not None:
            self.fill_result()
            self.show_frame(self.slider.value())

    def show_help(self):
        if self.help is None:
            self.help = QDialog(self)
            self.help.resize(820, 760)
            self.help_page = QTextBrowser()
            self.help_page.setOpenExternalLinks(True)
            layout = QVBoxLayout(self.help)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(self.help_page)
        self.fill_help()
        self.help.show()
        self.help.raise_()
        self.help.activateWindow()

    def fill_help(self):
        self.help.setWindowTitle(tr(f"مساعدة {NAME}", f"{NAME} help"))
        self.help_page.setHtml(guide.page(LANGUAGE[0], self.mono.family()))

    def set_status(self, pair):
        self.status_text = pair
        self.status.setText(tr(pair))

    def title(self):
        return tr(self.example["name"]) if self.example else self.result["file"]

    def equation(self, text):
        family = self.mono.family()
        return f'<div dir="ltr" align="left" style="font-family:\'{family}\'">{ltr(text)}</div>'

    # ---- running an analysis

    def set_ready(self, ready):
        for w in (self.panel, self.play_button, self.slider):
            w.setEnabled(ready)

    def set_busy(self, busy):
        self.open_button.setEnabled(not busy)
        self.demo_button.setEnabled(not busy)
        self.busy.setVisible(busy)

    def choose_file(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("اختر فيديو", "Choose a video"), "",
                                              tr("فيديو (*.mp4 *.mov *.m4v *.avi *.webm *.mkv *.ogv);;كل الملفات (*)", "Video (*.mp4 *.mov *.m4v *.avi *.webm *.mkv *.ogv);;All files (*)"))
        if path:
            self.start(path)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        files = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if files:
            self.start(files[0])

    def start(self, video, example=None):
        if self.worker is not None:
            return  # one analysis at a time
        self.play_button.setChecked(False)
        self.app_tab.pause()
        self.pending = example
        name = example["name"] if example else (os.path.basename(video),) * 2
        self.set_busy(True)
        self.set_status((f"جارٍ تحليل {name[0]}…", f"Analysing {name[1]}…"))
        self.worker = Analysis(video, (example or {}).get("make"))
        self.worker.done.connect(self.show_result)
        self.worker.failed.connect(self.show_failure)
        self.worker.finished.connect(self.worker_finished)
        self.worker.start()

    def worker_finished(self):
        self.worker.deleteLater()
        self.worker = None
        self.set_busy(False)

    def show_failure(self, detail):
        self.set_status(("تعذّر تحليل هذا الفيديو. جرّب مقطعًا آخر.", "This video could not be analysed. Try another clip."))
        QMessageBox.warning(self, tr("تعذّر التحليل", "Analysis failed"),
                            tr("لم أتمكن من تحليل هذا الفيديو. جرّب مقطعًا آخر بصيغة MP4.", "This video could not be analysed. Try another clip, as MP4.") + f"\n\n{detail}")

    def closeEvent(self, event):
        self.hide()
        self.timer.stop()
        self.app_tab.timer.stop()
        for c in self.comparisons:
            c.cancelled = True
        for thread in [self.worker, *self.comparisons, *self.applications]:
            if thread is not None:
                thread.wait()
        super().closeEvent(event)

    # ---- comparison with existing methods, measured after each analysis

    def start_comparison(self, result):
        for c in self.comparisons:  # an older one stops at its next step
            c.cancelled = True
        self.comparison = (self.comparison or 0) + 1
        c = Comparison(self.comparison, result["frames"], result["model"]["meta"]["fps"], os.path.join(result["out"], "compare"))
        c.stage.connect(self.comparison_stage)
        c.done.connect(self.comparison_done)
        c.failed.connect(self.comparison_failed)
        c.finished.connect(self.comparison_finished)
        self.comparisons.append(c)
        self.set_comparing(True)
        self.compare_tab.waiting(("جارٍ قياس الطرق الموجودة على هذا المقطع…", "Measuring the existing methods on this clip…"))
        c.start()

    def set_comparing(self, comparing):
        self.comparing = comparing
        self.tabs.setTabText(1, tr(TABS[1]) + (f" ({tr(MEASURING)})" if comparing else ""))

    def comparison_stage(self, number, stage):
        if number == self.comparison:
            ar, en = STAGES.get(stage, (stage, stage))
            self.compare_tab.waiting((f"جارٍ القياس: {ar}…", f"Measuring: {en}…"))

    def comparison_done(self, number, result):
        if number == self.comparison:
            self.set_comparing(False)
            self.compare_tab.show_result(result)

    def comparison_failed(self, number, detail):
        if number == self.comparison:
            self.set_comparing(False)
            self.compare_tab.waiting((f"تعذّر قياس المقارنة على هذا المقطع: {detail}", f"The comparison could not be measured on this clip: {detail}"), busy=False)

    def comparison_finished(self):
        for c in [c for c in self.comparisons if c.isFinished()]:
            self.comparisons.remove(c)
            c.deleteLater()

    # ---- the applications of the clip that is open

    def show_actions(self):
        model = self.result["model"]
        keys = self.example["actions"] if self.example else OWN_ACTIONS
        for key, button in self.action_buttons.items():
            falls = any(seg["law"]["kind"] == "gravity" for o in model["objects"] for seg in o["segments"])
            possible = (key in keys and (not ACTIONS[key][1] or bool(model["objects"])) and (key != "unlit" or bool(model["lighting"]))
                        and (key != "steady" or bool(model.get("camera"))) and (key != "gravity" or falls))
            button.setVisible(possible)
        self.actions_bar.setVisible(any(not b.isHidden() for b in self.action_buttons.values()))

    def chosen_object(self):
        """The object picked in the list, or else the one that travels furthest."""
        if self.selected is not None:
            return self.selected
        if self.example and "object" in self.example and self.example["object"] < len(self.result["model"]["objects"]):
            return self.example["object"]

        def travel(o):
            ends = [(motion.position(o, seg["t_start"]), motion.position(o, seg["t_end"])) for seg in o["segments"]]
            return sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in ends)

        return max(self.result["model"]["objects"], key=travel)["id"]

    def run_action(self, key):
        if self.result is None:
            return
        r = self.result
        frames, model, assets, fps = r["frames"], r["model"], r["assets"], r["model"]["meta"]["fps"]
        facts = (self.example or {}).get("facts", {})
        obj = self.chosen_object() if ACTIONS[key][1] else None
        jobs = {
            "speed": lambda: apps.speed(frames, model, facts["metres_per_pixel"], facts["seconds_per_frame"], facts["reference_kmh"]),
            "collision": lambda: apps.collision(frames, fps, facts["seen"], facts["obstacle_x"], facts["seconds_per_frame"], facts["impact_frame"]),
            "intruder": lambda: apps.intruder(frames, fps),
            "storage": lambda: apps.event_storage(frames, fps),
            "half": lambda: apps.retime(frames, model, assets, obj, 0.5),
            "double": lambda: apps.retime(frames, model, assets, obj, 2.0),
            "remove": lambda: apps.remove(frames, model, assets, obj),
            "unlit": lambda: apps.unlit(frames, model, assets),
            "foresee": lambda: apps.foresee(frames, fps, facts["seen"]),
            "gravity": lambda: apps.gravity_scale(frames, model, assets),
            "steady": lambda: apps.steady(frames, model, assets),
            "slow": lambda: apps.slow(frames, model, assets),
            "beyond": lambda: apps.beyond(frames, model, assets),
        }
        self.play_button.setChecked(False)  # one thing playing at a time
        self.application += 1
        worker = Application(self.application, jobs[key])
        worker.title = ACTIONS[key][0]
        worker.done.connect(self.application_done)
        worker.failed.connect(self.application_failed)
        worker.finished.connect(self.application_finished)
        self.applications.append(worker)
        self.app_tab.waiting(("جارٍ الحساب…", "Working it out…"), title=worker.title)
        self.tabs.setCurrentWidget(self.app_tab)
        worker.start()

    def application_done(self, number, result):
        if number == self.application:
            self.app_tab.show_result(self.sender().title, result)

    def application_failed(self, number, detail):
        if number == self.application:
            self.app_tab.waiting((f"تعذّر هذا التطبيق على هذا المقطع: {detail}", f"This application could not be worked out on this clip: {detail}"), busy=False, title=self.sender().title)

    def application_finished(self):
        for w in [w for w in self.applications if w.isFinished()]:
            self.applications.remove(w)
            w.deleteLater()

    # ---- showing a result

    def show_result(self, result):
        self.result = result
        self.example = self.pending
        self.rebuilt = {}
        self.selected = None
        self.application += 1  # an application still being worked out belongs to the clip before
        fps = result["model"]["meta"]["fps"]
        self.fill_result()
        self.show_actions()
        self.app_tab.waiting(("اضغط أحد أزرار «تطبيقات هذا المقطع» أعلاه لترى نتيجته هنا.", "Press one of the “Applications for this clip” buttons above to see its result here."), busy=False)
        self.set_ready(True)
        self.timer.setInterval(max(15, int(round(1000 / fps))))
        self.slider.blockSignals(True)
        self.slider.setRange(0, result["model"]["meta"]["frames"] - 1)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.tabs.setCurrentIndex(0)
        self.show_frame(0)
        self.play_button.setChecked(True)
        self.start_comparison(result)

    def fill_result(self):
        """Everything the side panel says about the clip, in the language in force."""
        result = self.result
        model, meta = result["model"], result["model"]["meta"]
        fps = meta["fps"]
        self.set_status((f"انتهى تحليل {self.example['name'][0] if self.example else result['file']}. حرّك الشريط لتتنقل بين الإطارات.",
                         f"Finished analysing {self.example['name'][1] if self.example else result['file']}. Move the slider to step through the frames."))
        self.clip_label.setText(para(
            f"<b>{html.escape(self.title())}</b>",
            tr(f"عدد الإطارات {meta['frames']}، العرض {meta['width']} والارتفاع {meta['height']} بكسل، {fps:.0f} إطارًا في الثانية",
               f"{meta['frames']} frames, {meta['width']} px wide and {meta['height']} px high, {fps:.0f} frames a second"),
        ))

        # motion
        self.tree.blockSignals(True)
        self.tree.clear()
        for o in model["objects"]:
            top = QTreeWidgetItem([tr(f"جسم {o['id'] + 1}: ", f"Object {o['id'] + 1}: ") + lifetime(o)])
            top.setData(0, Qt.ItemDataRole.UserRole, o["id"])
            vx, vy = motion.velocity(o, o["segments"][0]["t_start"])
            speed = float(np.hypot(vx, vy))
            angle = ltr(f"{np.degrees(np.arctan2(vy, vx)):.1f}°")
            QTreeWidgetItem(top, [tr(f"السرعة عند البداية: أفقيًا {ltr(f'{vx:.2f}')} وعموديًا {ltr(f'{vy:.2f}')} بكسل/إطار",
                                     f"Velocity at the start: {vx:.2f} across and {vy:.2f} down, px/frame")])
            QTreeWidgetItem(top, [tr(f"أي {speed * fps:.0f} بكسل/ثانية، في الاتجاه {angle} (0° يمين، 90° أسفل)",
                                     f"that is {speed * fps:.0f} px/s, heading {angle} (0° right, 90° down)")])
            parts = []
            for seg in o["segments"]:
                kinds = tr(" و", " and ").join(dict.fromkeys(tr(KIND[seg[k]["kind"]]) for k in ("x", "y")))
                miss = max(seg["x"]["rms"], seg["y"]["rms"])
                part = QTreeWidgetItem(top, [tr(f"الإطارات {seg['t_start']} إلى {seg['t_end']}: معادلة {kinds}، خطؤها {miss:.2f} بكسل",
                                                f"Frames {seg['t_start']} to {seg['t_end']}: {kinds} equation, off by {miss:.2f} px")])
                QTreeWidgetItem(part, [tr("القانون: ", "Law: ") + law_words(seg["law"])])
                for axis in ("x", "y"):
                    line = QTreeWidgetItem(part, [ltr(describe(seg[axis], axis))])
                    line.setFont(0, self.mono)
                parts.append(part)
            t0 = o["segments"][0]["t_start"]
            for key, name, fine, said in (
                ("turn", "turn", False, lambda r: tr(f"يدور {ltr(f'{r:.2f}')} درجة في الإطار (الموجب عكس عقارب الساعة)", f"Turns {r:.2f} degrees a frame (positive is counter-clockwise)")),
                ("size", "size", True, lambda r: tr(f"حجمه يتغيّر {ltr(f'{100 * r:+.2f}%')} في الإطار", f"Its size changes by {100 * r:+.2f}% a frame")),
            ):
                if o.get(key):
                    part = QTreeWidgetItem(top, [said(float(rate(o[key], t0)))])
                    line = QTreeWidgetItem(part, [ltr(describe(o[key], name, fine=fine))])
                    line.setFont(0, self.mono)
                    parts.append(part)
            self.tree.addTopLevelItem(top)
            for part in parts:  # only takes effect once the item is in the tree
                part.setExpanded(True)
        if model["objects"]:
            picked = self.tree.topLevelItem(self.selected or 0)
            picked.setExpanded(True)
            if self.selected is not None:
                self.tree.setCurrentItem(picked)
            equations = sum(len(o["segments"]) for o in model["objects"])
            self.motion_hint.setText(tr(
                f"الأجسام المتحركة: {len(model['objects'])}. المقاطع الزمنية، ولكل مقطع معادلته: {equations}. اختر جسمًا لتمييزه في الفيديو.",
                f"Moving objects: {len(model['objects'])}. Stretches of time, each with its own equation: {equations}. Pick an object to mark it in the video.",
            ))
        else:
            self.motion_hint.setText(tr("لم يُعثر على جسم متحرك. يجب أن يكون للجسم نقش ظاهر وأن يتحرك بضعة بكسلات على الأقل.",
                                        "No moving object was found. An object needs a visible texture and has to move at least a few pixels."))
        self.tree.setVisible(bool(model["objects"]))
        self.tree.blockSignals(False)
        events = model.get("events", [])
        self.events_label.setVisible(bool(events))
        self.events_label.setText(para(f"<b>{tr('أحداث بين المعادلات', 'Events between the equations')}</b>", *[event_words(e) for e in events[:8]],
                                       *([tr(f"و{len(events) - 8} أخرى.", f"and {len(events) - 8} more.")] if len(events) > 8 else [])))

        # lighting
        light = model["lighting"]
        if light:
            b, g, r = light["profile"]["gain"][-1]
            w_rate, h_rate = float(rate(light["w"], light["t_start"])), float(rate(light["h"], light["t_start"]))
            lines = [describe(light["w"], "width"), describe(light["h"], "height"), describe(light["cx"], "cx"), describe(light["cy"], "cy")]
            kind = tr("ظل يتوسّع", "A spreading shadow") if light["kind"] == "darkening" else tr("ضوء يتوسّع", "A spreading light")
            self.light_label.setText(
                para(f"<b>{kind}</b>" + tr(f" · منحنى مغلق من {len(light['shape'])} نقطة · من الإطار {light['t_start']} إلى {light['t_end']}",
                                           f" · a closed curve of {len(light['shape'])} points · from frame {light['t_start']} to {light['t_end']}"))
                + "".join(self.equation(line) for line in lines)
                + para(tr(f"معدل التوسّع: العرض {w_rate:.2f} والارتفاع {h_rate:.2f} بكسل/إطار", f"Rate of spreading: width {w_rate:.2f} and height {h_rate:.2f} px/frame"),
                       tr(f"السطوع في الداخل: أحمر {r:.2f}، أخضر {g:.2f}، أزرق {b:.2f} (1 = بلا تغيير)", f"Brightness inside: red {r:.2f}, green {g:.2f}, blue {b:.2f} (1 = unchanged)"))
            )
        else:
            self.light_label.setText(tr("لم يُعثر على تغيّر إضاءة واضح. يحتاج الكشف إلى سطح له نقش، وإلى تغيّر في السطوع يتجاوز 8%.",
                                        "No clear change of light was found. Finding one needs a textured surface and a change in brightness above 8%."))

        # scores
        for key, (bar, value) in self.score_rows.items():
            mean = float(np.mean(result["scores"][key]))
            bar.setValue(int(round(min(mean, 50.0) * 10)))
            value.setText(f"{mean:.1f} dB")

        # model
        sizes = result["sizes"]
        notes = [tr(f"{sizes['model'] / 1024:.0f} كيلوبايت (خلفية واحدة + قصاصة كل جسم + المعادلات)، والفيديو الأصلي {sizes['clip'] / 1024:.0f} كيلوبايت.",
                    f"{sizes['model'] / 1024:.0f} KB (one background + a cut-out per object + the equations); the source video is {sizes['clip'] / 1024:.0f} KB.")]
        cam = model.get("camera")
        if cam:
            far, zoom = camera.reach(cam, meta["frames"])
            moved = tr(f"الكاميرا تتحرك حتى {far:.1f} بكسل", f"The camera moves by up to {far:.1f} px") + (tr(f" وتقرّب حتى {100 * zoom:.1f}%", f" and zooms by up to {100 * zoom:.1f}%") if cam.get("zoom") else "")
            if cam.get("equation"):
                notes.append(moved + tr("، وحركتها تتبع معادلات:", "; its movement follows equations:")
                             + "".join(self.equation(describe(c, k, fine=k == "zoom")) for k, c in cam["equation"].items()))
            else:
                notes.append(moved + tr("، ولا تصفها معادلة، فإزاحتها محفوظة لكل إطار.", "; no equation describes it, so its shift is kept for every frame."))
        if model.get("exposure"):
            change = 100 * np.abs(np.array(model["exposure"]["gain"]) - 1).max()
            notes.append(tr(f"سطوع الصورة كلها يتغيّر حتى {change:.0f}%، وهو محفوظ لكل إطار.", f"The brightness of the whole picture changes by up to {change:.0f}%; it is kept for every frame."))
        self.model_label.setText(para(*notes))

        # ground truth (generated clips only)
        truth = result["truth"]
        self.truth_group.setVisible(bool(truth))
        if truth:
            self.truth_label.setText(
                f'<table cellspacing="0" cellpadding="4"><tr><td></td><td><b>{tr("الحقيقة", "Truth")}</b></td><td><b>{tr("المستخرَج", "Extracted")}</b></td></tr>'
                + "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in truth_rows(model, truth))
                + "</table>"
            )

    def pick_object(self, item, _previous=None):
        if item is None or self.result is None:
            return
        while item.parent() is not None:
            item = item.parent()
        self.selected = item.data(0, Qt.ItemDataRole.UserRole)
        obj = self.result["model"]["objects"][self.selected]
        self.play_button.setChecked(False)
        if self.slider.value() == obj["t_ref"]:
            self.show_frame(obj["t_ref"])
        else:
            self.slider.setValue(obj["t_ref"])  # the frame the object was found in

    def show_frame(self, t):
        if self.result is None:
            return
        model, frame = self.result["model"], self.result["frames"][t]
        if t not in self.rebuilt:  # built from the background, the cut-outs and the equations
            self.rebuilt[t] = render_frame(model, self.result["assets"], t)
        rebuilt = self.rebuilt[t]
        diff = np.clip(np.abs(frame.astype(np.int16) - rebuilt.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
        self.views["original"].set_frame(frame)
        self.views["model"].set_frame(pipeline.overlay(frame, model, t, self.selected))
        self.views["rebuilt"].set_frame(rebuilt)
        self.views["diff"].set_frame(diff)
        self.frame_label.setText(tr(f"الإطار {t} من {model['meta']['frames'] - 1}", f"Frame {t} of {model['meta']['frames'] - 1}"))

    def next_frame(self):
        self.slider.setValue((self.slider.value() + 1) % (self.slider.maximum() + 1))

    def toggle_play(self, playing):
        self.play_button.setText(tr("إيقاف", "Pause") if playing else tr("تشغيل", "Play"))
        if playing:
            self.app_tab.pause()  # one thing playing at a time
        self.timer.start() if playing and self.result is not None else self.timer.stop()

    def open_folder(self):
        if self.result:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(self.result["out"])))

    def show_growth(self):
        if not self.result:
            return
        image = cv2.imread(os.path.join(self.result["out"], "growth.png"))
        if image is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(tr("خطوات تنمية المساحة", "How the area was grown"))
        dialog.resize(980, 760)
        layout = QVBoxLayout(dialog)
        picture = Picture()
        picture.set_frame(image)
        layout.addWidget(picture, 1)
        layout.addWidget(QLabel(tr("الأحمر: المساحة الصغيرة التي بدأ منها. من الأزرق إلى الأخضر: المساحة وهي تكبر حتى يزيد الفرق. (الجسم الأول فقط)",
                                   "Red: the small area it started from. Blue to green: the area as it grows until the difference rises. (First object only)")))
        dialog.exec()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(NAME)
    if "--english" in sys.argv:
        LANGUAGE[0] = "en"
    app.setLayoutDirection(Qt.LayoutDirection.RightToLeft if LANGUAGE[0] == "ar" else Qt.LayoutDirection.LeftToRight)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
