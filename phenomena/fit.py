"""Turn a measured series into an equation of time: linear, quadratic, exponential or periodic.

A straight line is kept unless a curve explains the measurements clearly
better, so a noisy straight line is not mistaken for a curve. A periodic
equation (a swing, a vibration) is fitted separately, for all the series of
one thing at once, because they share one period.
"""
import numpy as np

# Measurements are only good to about half a pixel; a fit that close is good enough.
GOOD_ENOUGH = 0.5
# A curve must beat the straight line's error by this factor to be chosen.
CLEARLY_BETTER = 1.25


def _lstsq(a, y):
    with np.errstate(all="ignore"):  # this platform's matrix product warns about nothing
        coef, *_ = np.linalg.lstsq(a, y, rcond=None)
        return coef, float(np.sqrt(np.mean((a @ coef - y) ** 2)))


def fit_curve(t, y):
    """Fit y(t). Returns {'kind', 'params', 't0', 'rms'}; time is measured from t0."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    t0 = float(t[0])
    u = t - t0
    n = len(u)
    if n == 1:
        return dict(kind="linear", params=[float(y[0]), 0.0], t0=t0, rms=0.0)

    ones = np.ones_like(u)
    coef, rms = _lstsq(np.c_[ones, u], y)
    kind = "linear"

    if n >= 6:
        curves = [("quadratic",) + _lstsq(np.c_[ones, u, u * u], y)]
        span = max(u[-1], 1.0)
        for k in np.r_[-np.geomspace(0.3, 5, 30), np.geomspace(0.3, 5, 30)] / span:
            c, r = _lstsq(np.c_[ones, np.exp(k * u)], y)
            curves.append(("exponential", np.r_[c, k], r))
        best = min(curves, key=lambda c: c[2])
        if rms > max(CLEARLY_BETTER * best[2], GOOD_ENOUGH):
            kind, coef, rms = best

    return dict(kind=kind, params=[float(c) for c in coef], t0=t0, rms=rms)


HARMONICS = 3       # a periodic equation is a sine at the period plus this many multiples of it, at most
MIN_PERIODS = 1.5   # the measurements must cover this many periods before they are called periodic
MIN_PERIOD = 8.0    # frames
MIN_WAVE = 0.4      # px; a multiple of the base sine weaker than this is left out
SAME_FIT = 1.3      # a shorter period whose squared miss is within this factor of the best one is preferred
DIPS = 8            # how many of the best periods tried are looked at closely


def _waves(u, omega, orders):
    return np.column_stack([np.ones_like(u)] + [f(k * omega * u) for k in orders for f in (np.sin, np.cos)])


def fit_periodic(t, series):
    """One period for all the series (say x and y of one object), or None when the
    measurements are too short to show a period.

    Each series becomes c + sum of a_k·sin(k·w·u) + b_k·cos(k·w·u), k = 1..HARMONICS.
    Returns the equations in the order of `series`.
    """
    t = np.asarray(t, dtype=np.float64)
    series = [np.asarray(y, dtype=np.float64) for y in series]
    u = t - t[0]
    span = float(u[-1])
    if span / MIN_PERIODS < MIN_PERIOD or len(u) < 4 * HARMONICS + 4:
        return None
    orders = list(range(1, HARMONICS + 1))

    def miss(omega, orders=orders):
        a = _waves(u, omega, orders)
        return sum(_lstsq(a, y)[1] ** 2 for y in series)

    periods = np.geomspace(MIN_PERIOD, span / MIN_PERIODS, 240)
    errors = [miss(2 * np.pi / p) for p in periods]
    def narrow(i):  # the best period between the two neighbours of a period tried
        lo, hi = periods[max(i - 1, 0)], periods[min(i + 1, len(periods) - 1)]
        for _ in range(40):
            a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            if miss(2 * np.pi / a) < miss(2 * np.pi / b):
                hi = b
            else:
                lo = a
        return (lo + hi) / 2

    # The shortest period that does about as well as the best: a swing also fits
    # two and three times its own period, through the higher waves alone.
    dips = [i for i in range(len(errors)) if errors[i] <= errors[max(i - 1, 0)] and errors[i] <= errors[min(i + 1, len(errors) - 1)]]
    found = sorted(narrow(i) for i in sorted(dips, key=lambda i: errors[i])[:DIPS])
    missed = [miss(2 * np.pi / p) for p in found]
    omega = 2 * np.pi / next(p for p, e in zip(found, missed) if e <= SAME_FIT * min(missed) + 1e-9)

    out = []
    for y in series:
        coef, _ = _lstsq(_waves(u, omega, orders), y)
        keep = [k for k in orders if np.hypot(coef[2 * k - 1], coef[2 * k]) >= MIN_WAVE]
        coef, rms = _lstsq(_waves(u, omega, keep), y)
        waves = [[k, float(coef[2 * i + 1]), float(coef[2 * i + 2])] for i, k in enumerate(keep)]
        out.append(dict(kind="periodic", params=[float(coef[0]), float(omega)], waves=waves, t0=float(t[0]), rms=rms))
    return out


def period(model):
    """Frames per cycle of a periodic equation."""
    return 2 * np.pi / model["params"][1]


def swing(model):
    """Half the distance between the two ends of a periodic equation's swing."""
    u = np.linspace(0, period(model), 400) + model["t0"]
    v = eval_curve(model, u)
    return float(v.max() - v.min()) / 2


def eval_curve(model, t):
    u = np.asarray(t, dtype=np.float64) - model["t0"]
    p = model["params"]
    if model["kind"] == "periodic":
        return p[0] + sum(a * np.sin(k * p[1] * u) + b * np.cos(k * p[1] * u) for k, a, b in model["waves"])
    if model["kind"] == "linear":
        return p[0] + p[1] * u
    if model["kind"] == "quadratic":
        return p[0] + p[1] * u + p[2] * u * u
    return p[0] + p[1] * np.exp(p[2] * u)


def rate(model, t):
    """First derivative at t (e.g. velocity in px per frame)."""
    u = np.asarray(t, dtype=np.float64) - model["t0"]
    p = model["params"]
    if model["kind"] == "periodic":
        return 0 * u + sum(k * p[1] * (a * np.cos(k * p[1] * u) - b * np.sin(k * p[1] * u)) for k, a, b in model["waves"])
    if model["kind"] == "linear":
        return p[1] + 0 * u
    if model["kind"] == "quadratic":
        return p[1] + 2 * p[2] * u
    return p[1] * p[2] * np.exp(p[2] * u)


def describe(model, name, fine=False):
    """The equation in writing. `fine` is for small quantities such as a zoom, which need more digits."""
    p = model["params"]
    tau = f"(t-{model['t0']:g})"
    a, b, c = (".4f", ".5f", ".6f") if fine else (".2f", ".3f", ".4f")
    if model["kind"] == "periodic":
        # each sine and cosine pair written as one sine with a size and a phase
        terms = [f"{np.hypot(u, v):{a}}·sin({k * p[1]:.4f}·{tau}{np.arctan2(v, u):+.2f})" for k, u, v in model["waves"]]
        return f"{name}(t) = " + " + ".join([f"{p[0]:{a}}"] + terms)
    if model["kind"] == "linear":
        return f"{name}(t) = {p[0]:{a}} + {p[1]:{b}}·{tau}"
    if model["kind"] == "quadratic":
        return f"{name}(t) = {p[0]:{a}} + {p[1]:{b}}·{tau} + {p[2]:{c}}·{tau}²"
    return f"{name}(t) = {p[0]:{a}} + {p[1]:{a}}·exp({p[2]:.4f}·{tau})"
