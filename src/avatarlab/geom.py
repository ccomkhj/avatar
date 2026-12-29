"""Curve helpers. Points are always (N, 2) float arrays."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def P(*pts):
    return np.array(pts, float)


def resample(p, n, closed=False):
    p = np.asarray(p, float)
    if closed:
        p = np.vstack([p, p[:1]])
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if d[-1] == 0:
        return np.repeat(p[:1], n, 0)
    t = np.linspace(0, d[-1], n, endpoint=not closed)
    return np.c_[np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])]


def smooth(p, sigma, closed=True):
    return gaussian_filter1d(np.asarray(p, float), sigma, axis=0, mode='wrap' if closed else 'nearest')


def length(p, closed=False):
    if closed:
        p = np.vstack([p, p[:1]])
    return float(np.hypot(*np.diff(p, axis=0).T).sum())


def area(p):
    x, y = np.asarray(p, float).T
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def ellipse(cx, cy, rx, ry=None, n=72, rot=0.0, a0=0.0, a1=360.0, power=2.0):
    """Ellipse, superellipse (power > 2 is squarer) or arc thereof."""
    ry = rx if ry is None else ry
    full = abs(a1 - a0) >= 360
    t = np.radians(np.linspace(a0, a1, n, endpoint=not full))
    c, s = np.cos(t), np.sin(t)
    x = np.sign(c) * np.abs(c) ** (2 / power) * rx
    y = np.sign(s) * np.abs(s) ** (2 / power) * ry
    r = np.radians(rot)
    return np.c_[cx + x * np.cos(r) - y * np.sin(r), cy + x * np.sin(r) + y * np.cos(r)]


def bezier(p0, p1, p2, p3=None, n=24):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = (np.asarray(a, float) for a in (p0, p1, p2))
    if p3 is None:
        return (1 - t) ** 2 * p0 + 2 * t * (1 - t) * p1 + t ** 2 * p2
    p3 = np.asarray(p3, float)
    return (1 - t) ** 3 * p0 + 3 * t * (1 - t) ** 2 * p1 + 3 * t ** 2 * (1 - t) * p2 + t ** 3 * p3


def spline(p, n=12, closed=False, tension=0.5):
    """Catmull-Rom through the given points."""
    p = np.asarray(p, float)
    q = np.vstack([p[-1:], p, p[:2]]) if closed else np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = []
    for i in range(1, len(q) - 2):
        a, b, c, d = q[i - 1], q[i], q[i + 1], q[i + 2]
        m1, m2 = tension * (c - a), tension * (d - b)
        out.append((2 * t**3 - 3 * t**2 + 1) * b + (t**3 - 2 * t**2 + t) * m1
                   + (-2 * t**3 + 3 * t**2) * c + (t**3 - t**2) * m2)
    out = np.vstack(out)
    return out if closed else np.vstack([out, p[-1:]])


def taper(p, w0, w1=None, wm=None, n=40, cap=True):
    """A brush stroke: polygon around a centre line whose width runs w0 -> wm -> w1."""
    w1 = w0 if w1 is None else w1
    wm = (w0 + w1) / 2 if wm is None else wm
    p = resample(p, n)
    t = np.linspace(0, 1, n)
    w = np.interp(t, [0, 0.5, 1], [w0, wm, w1])
    w = gaussian_filter1d(w, n / 10, mode='nearest') / 2
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    nrm = np.c_[-d[:, 1], d[:, 0]]
    a, b = p + nrm * w[:, None], p - nrm * w[:, None]
    if not cap:
        return np.vstack([a, b[::-1]])

    def end(c, dr, r):
        ang = np.arctan2(dr[1], dr[0])
        th = np.linspace(ang + np.pi / 2, ang - np.pi / 2, 9)[1:-1]
        return np.c_[c[0] + r * np.cos(th), c[1] + r * np.sin(th)]
    return np.vstack([a, end(p[-1], d[-1], w[-1]), b[::-1], end(p[0], -d[0], w[0])])


def simplify(p, eps, closed=True):
    import cv2
    return cv2.approxPolyDP(np.float32(p).reshape(-1, 1, 2), eps, closed).reshape(-1, 2).astype(float)


def confident(p, eps=0.05, sharp=105, n=14, keep=None):
    """Redraw a noisy traced outline the way an illustrator would: a few long
    curves, with corners kept only where the outline really turns (hair tips)."""
    v = simplify(p, eps)
    if len(v) < 4:
        return np.asarray(p, float)
    a, b = np.roll(v, 1, 0) - v, np.roll(v, -1, 0) - v
    cos = (a * b).sum(1) / np.maximum(np.hypot(*a.T) * np.hypot(*b.T), 1e-9)
    corner = np.degrees(np.arccos(np.clip(cos, -1, 1))) < sharp
    if keep is not None:
        corner &= keep(v)
    if not corner.any():
        return spline(v, n, closed=True)
    s = int(np.argmax(corner))
    v, corner = np.roll(v, -s, 0), np.roll(corner, -s)
    idx = list(np.flatnonzero(corner)) + [len(v)]
    vv = np.vstack([v, v[:1]])
    out = []
    for i, j in zip(idx[:-1], idx[1:]):
        seg = vv[i:j + 1]
        out.append(spline(seg, n)[:-1] if len(seg) > 2 else seg[:-1])
    return np.vstack(out)


def wobble(p, amp, scale=6, seed=0, closed=True):
    """Hand-drawn jitter: low-frequency displacement along the curve."""
    r = np.random.default_rng(seed)
    n = len(p)
    d = gaussian_filter1d(r.normal(size=(n, 2)), scale, axis=0, mode='wrap' if closed else 'nearest')
    return p + d / max(d.std(), 1e-9) * amp


def poly(p):
    """Points -> valid shapely geometry."""
    from shapely.geometry import Polygon
    return Polygon(p).buffer(0)


def rings(g):
    """Exterior rings of any shapely geometry as point arrays."""
    if g.is_empty:
        return []
    gs = getattr(g, 'geoms', [g])
    return [np.array(q.exterior.coords)[:-1] for q in gs if q.geom_type == 'Polygon' and q.area > 0]


def inside(pts, ring):
    from matplotlib.path import Path
    return Path(ring).contains_points(pts)
