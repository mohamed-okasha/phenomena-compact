"""What the equations mean: the law each one follows, and the sudden events between them.

The motion step gives every object a chain of equations of time. Here each
equation is given the name of the law it obeys (steady speed, constant force
such as gravity, friction, a swing), and every sudden change of velocity is
explained as an event: a bounce off something still, or a hit between two
objects. Knowing the events is what lets the model go on past the end of the
clip: an object that bounced off a wall once will bounce off it again.
"""
import copy

import numpy as np

from .fit import eval_curve, period, rate
from .motion import position

SUDDEN = 1.5        # px/frame; a change of velocity smaller than this is not an event
SUDDEN_SHARE = 0.4  # nor is one smaller than this share of the speed
SOLID = 8           # frames; an equation shorter than this is too weak to read an event from
MEET = 2.0          # px; the equations before and after an event must come this close to each other
KEEPS = (0.05, 1.1) # share of speed a real bounce or hit keeps: it neither gains speed nor goes on through
NEAR = 3.0          # frames; two objects changing velocity this close in time may have hit each other
DOWN = 0.94         # cosine: an acceleration this close to straight down the picture can be gravity
OPPOSES = -0.9      # cosine: an acceleration this close to straight against the motion is friction
SAME = 0.2          # two accelerations within this share of each other are the same force


def _acceleration(seg):
    """The constant acceleration of an equation of the second degree, px/frame² (zero for a straight line)."""
    return np.array([2 * seg[k]["params"][2] if seg[k]["kind"] == "quadratic" else 0.0 for k in ("x", "y")])


def _velocity(seg, t):
    return np.array([float(rate(seg["x"], t)), float(rate(seg["y"], t))])


def _place(seg, t):
    return np.array([float(eval_curve(seg["x"], t)), float(eval_curve(seg["y"], t))])


def name_laws(obj):
    """Give each equation of the object the law it follows, in seg["law"]."""
    segments = obj["segments"]
    forces = [_acceleration(seg) for seg in segments]
    for i, seg in enumerate(segments):
        kinds = {seg["x"]["kind"], seg["y"]["kind"]}
        a, mid = forces[i], (seg["t_start"] + seg["t_end"]) / 2
        if "periodic" in kinds:
            both = seg["x"] if seg["x"]["kind"] == "periodic" else seg["y"]
            seg["law"] = dict(kind="periodic", period=float(period(both)))
        elif "exponential" in kinds:
            k = seg["x" if seg["x"]["kind"] == "exponential" else "y"]["params"][2]
            seg["law"] = dict(kind="drag" if k < 0 else "exponential", rate=float(k))
        elif np.hypot(*a) < 1e-9:
            seg["law"] = dict(kind="uniform")
        else:
            size = float(np.hypot(*a))
            v0, v1 = _velocity(seg, seg["t_start"]), _velocity(seg, seg["t_end"])
            turns_back = float(v0 @ a) * float(v1 @ a) < 0  # it slows, stops and comes back: a force, not friction
            shared = any(j != i and np.hypot(*(forces[j] - a)) <= SAME * size for j in range(len(segments)))
            v = _velocity(seg, mid)
            against = float(v @ a) / (np.hypot(*v) * size + 1e-9)
            if a[1] / size >= DOWN and (turns_back or shared):
                seg["law"] = dict(kind="gravity", acceleration=size)
            elif against <= OPPOSES and not turns_back:
                seg["law"] = dict(kind="friction", acceleration=size)
            else:
                seg["law"] = dict(kind="force", acceleration=[float(a[0]), float(a[1])])


def _meeting(before, after):
    """The moment two consecutive equations of one object give the same place:
    the instant of the bounce or the hit, between two frames."""
    ts = np.arange(before["t_end"] - 1.0, after["t_start"] + 1.0001, 0.01)
    gap = np.hypot(eval_curve(before["x"], ts) - eval_curve(after["x"], ts), eval_curve(before["y"], ts) - eval_curve(after["y"], ts))
    k = int(np.argmin(gap))
    return float(ts[k]), float(gap[k])


def _solid(seg):
    return seg["t_end"] - seg["t_start"] + 1 >= SOLID


def _changes(obj):
    """Every sudden change of the object's velocity: time, velocity before and after, and its centre then."""
    half = np.array(obj["rect"][2:]) / 2
    out = []
    segments = obj["segments"]
    for before, after in zip(segments, segments[1:]):
        t, gap = _meeting(before, after)
        if gap > MEET or not (_solid(before) and _solid(after)):
            continue
        out.append(dict(t=t, v0=_velocity(before, t), v1=_velocity(after, t), at=_place(after, t) + half, joint=(before, after)))
    if obj["rest_before"] and _solid(segments[0]):
        seg = segments[0]
        out.append(dict(t=float(seg["t_start"]), v0=np.zeros(2), v1=_velocity(seg, seg["t_start"]), at=_place(seg, seg["t_start"]) + half, joint=None))
    if obj["rest_after"] and _solid(segments[-1]):
        seg = segments[-1]
        out.append(dict(t=float(seg["t_end"]), v0=_velocity(seg, seg["t_end"]), v1=np.zeros(2), at=_place(seg, seg["t_end"]) + half, joint=None))
    return [c for c in out if np.hypot(*(c["v1"] - c["v0"])) > max(SUDDEN, SUDDEN_SHARE * np.hypot(*c["v0"]))]


def _touching(a, b, at_a, at_b):
    reach = (np.array(a["rect"][2:]) + np.array(b["rect"][2:])) / 2 + 6
    return bool(np.all(np.abs(at_a - at_b) <= reach))


def find_events(objects):
    """Bounces and hits, from the sudden changes of velocity of all the objects.

    Two objects that change velocity at the same moment while touching have hit
    each other. A change with no partner is a bounce off something that stands still.
    """
    changes = [(o, c) for o in objects for c in _changes(o)]
    events, used = [], set()
    for i, (a, ca) in enumerate(changes):
        if i in used:
            continue
        hit = None
        for j, (b, cb) in enumerate(changes):
            if j <= i or j in used or b is a or abs(cb["t"] - ca["t"]) > NEAR or not _touching(a, b, ca["at"], cb["at"]):
                continue
            da, db = ca["v1"] - ca["v0"], cb["v1"] - cb["v0"]
            if float(da @ db) > -0.5 * np.hypot(*da) * np.hypot(*db):
                continue  # in a hit, what one object gains the other loses: the two changes point opposite ways
            n = (cb["at"] - ca["at"]) / (np.hypot(*(cb["at"] - ca["at"])) + 1e-9)  # the line through the two centres
            closing, parting = float((ca["v0"] - cb["v0"]) @ n), float((cb["v1"] - ca["v1"]) @ n)
            if closing <= 0.5 or not KEEPS[0] <= parting / closing <= KEEPS[1]:
                continue
            hit = dict(
                kind="collision", objects=[a["id"], b["id"]], t=round((ca["t"] + cb["t"]) / 2, 2),
                before=[ca["v0"].tolist(), cb["v0"].tolist()], after=[ca["v1"].tolist(), cb["v1"].tolist()],
                keeps=parting / closing,                                     # share of the closing speed kept
                mass_ratio=float(np.hypot(*da) / (np.hypot(*db) + 1e-9)),    # second object's mass over the first's
            )
            used.add(j)
            for c in (ca, cb):  # from here on the equations change over at the exact moment, not at a whole frame
                if c["joint"]:
                    c["joint"][0]["until"] = c["t"]
            break
        if hit:
            events.append(hit)
        elif ca["joint"]:
            dv = ca["v1"] - ca["v0"]
            n = dv / np.hypot(*dv)  # points away from the surface
            along = np.array([-n[1], n[0]])
            into, slide = float(ca["v0"] @ n), float(ca["v0"] @ along)
            if into > -1.0 or not KEEPS[0] <= -(ca["v1"] @ n) / into <= KEEPS[1]:
                continue  # it was not heading into anything, or came away faster: not a bounce
            ca["joint"][0]["until"] = ca["t"]
            w, h = a["rect"][2:]
            events.append(dict(
                kind="bounce", object=a["id"], t=round(ca["t"], 2), normal=n.tolist(),
                keeps=float(-(ca["v1"] @ n) / into),                                   # share of the speed into the surface kept
                keeps_along=float((ca["v1"] @ along) / slide) if abs(slide) > 0.5 else 1.0,
                # a point of the surface: the object's centre, moved to its rim on the surface side
                surface=(ca["at"] - n * (abs(n[0]) * w + abs(n[1]) * h) / 2).tolist(),
            ))
    return sorted(events, key=lambda e: e["t"])


def annotate(model):
    """Name the laws and find the events of a freshly analysed model."""
    for obj in model["objects"]:
        name_laws(obj)
    model["events"] = find_events(model["objects"])
    return model


def _curve(p, v, a, t0):
    """Equations for a place p, velocity v and constant acceleration a at time t0."""
    def one(k):
        if abs(a[k]) < 1e-12:
            return dict(kind="linear", params=[float(p[k]), float(v[k])], t0=float(t0), rms=0.0)
        return dict(kind="quadratic", params=[float(p[k]), float(v[k]), float(a[k]) / 2], t0=float(t0), rms=0.0)
    return one(0), one(1)


def _next_hit(p, v, a, surfaces, half, t_left):
    """The first surface the object reaches within t_left frames: (time from now, surface)."""
    best = (None, None)
    for s in surfaces:
        n = np.array(s["normal"])
        reach = (abs(n[0]) * half[0] + abs(n[1]) * half[1])
        d0 = float((p + half - n * reach - np.array(s["surface"])) @ n)  # the rim's height above the surface
        vn, an = float(v @ n), float(a @ n)
        if abs(an) < 1e-9:
            roots = [-d0 / vn] if abs(vn) > 1e-9 else []
        else:
            disc = vn * vn - 2 * an * d0
            roots = [(-vn - np.sqrt(disc)) / an, (-vn + np.sqrt(disc)) / an] if disc >= 0 else []
        for r in roots:
            if 1e-3 < r <= t_left and vn + an * r < -1e-6 and (best[0] is None or r < best[0]):
                best = (float(r), s)
    return best


def extend(model, until, use_events=True):
    """The model carried on to frame `until`, past the end of what was seen.

    Every object still moving at the end keeps obeying its last equation. With
    `use_events`, an object under a named force that reaches a surface something
    has already bounced off bounces off it too, keeping the share of speed measured there.
    A swing simply goes on: its equation has no end.
    """
    model = copy.deepcopy(model)
    last = model["meta"]["frames"] - 1
    surfaces = [e for e in model.get("events", []) if e["kind"] == "bounce"] if use_events else []
    for obj in model["objects"]:
        seg = obj["segments"][-1]
        if obj["rest_after"] or obj["t_last"] < last or seg["t_end"] < last:
            if obj["rest_after"] and obj["t_last"] >= last:
                obj["t_last"] = until
            continue
        obj["t_last"], obj["exits"] = until, False
        law = seg.get("law", {}).get("kind")
        if law in ("periodic", "drag", "exponential") or not surfaces:
            seg["t_end"] = until
            continue
        half = np.array(obj["rect"][2:]) / 2
        t = float(last)
        p, v, a = _place(seg, t), _velocity(seg, t), _acceleration(seg)
        for _ in range(60):
            dt, hit = _next_hit(p, v, a, surfaces, half, until - t)
            if hit is None:
                break
            seg["t_end"], seg["until"] = int(np.floor(t + dt)), t + dt
            p, v, t = p + v * dt + a * dt * dt / 2, v + a * dt, t + dt
            n = np.array(hit["normal"])
            along = np.array([-n[1], n[0]])
            v = along * float(v @ along) * hit["keeps_along"] - n * float(v @ n) * hit["keeps"]
            if float(v @ n) < 0.3 and float(a @ n) < 0:  # too slow to leave the surface: it stays on it
                v, a = along * float(v @ along), along * float(a @ along)
            x, y = _curve(p, v, a, t)
            seg = dict(t_start=int(np.ceil(t)), t_end=until, x=x, y=y, law=dict(seg.get("law", {})), forecast=t)  # forecast: the moment of the bounce before it
            obj["segments"].append(seg)
        seg["t_end"] = until
    model["meta"]["frames"] = until + 1
    return model
