"""A small signed-distance-field raymarcher in numpy: real 3D form, soft
shadows and ambient occlusion with no GPU and no 3D engine.

A scene is a function `scene(p) -> (distance, material index)` for points of
shape (N, 3). x right, y up, z towards the camera."""
from __future__ import annotations

import numpy as np

F = np.float32
v3 = lambda *a: np.array(a, F)


# -- primitives ---------------------------------------------------------------
def ellipsoid(p, c, r):
    q, r = p - v3(*c), v3(*r)
    k0 = np.linalg.norm(q / r, axis=1)
    k1 = np.linalg.norm(q / (r * r), axis=1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-6)


def sphere(p, c, r):
    return np.linalg.norm(p - v3(*c), axis=1) - r


def capsule(p, a, b, ra, rb=None):
    a, b = v3(*a), v3(*b)
    pa, ba = p - a, b - a
    h = np.clip(pa @ ba / (ba @ ba), 0, 1)
    return np.linalg.norm(pa - h[:, None] * ba, axis=1) - (ra + ((rb if rb is not None else ra) - ra) * h)


def rbox(p, c, b, r):
    q = np.abs(p - v3(*c)) - v3(*b) + r
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r


def cyl(p, c, r, h, e=.02):
    q = p - v3(*c)
    d = np.stack([np.hypot(q[:, 0], q[:, 2]) - r + e, np.abs(q[:, 1]) - h + e], 1)
    return np.minimum(d.max(1), 0) + np.linalg.norm(np.maximum(d, 0), axis=1) - e


def polyline(p, pts, r):
    """Tube along a 3D polyline; r may vary per point."""
    r = np.broadcast_to(r, len(pts))
    d = np.full(len(p), 1e3, F)
    for a, b, ra, rb in zip(pts[:-1], pts[1:], r[:-1], r[1:]):
        d = np.minimum(d, capsule(p, a, b, ra, rb))
    return d


def smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


class Field2D:
    """A 2D outline as a distance field, for extruding traced shapes into 3D."""
    def __init__(self, polys, lo, hi, n=320, smooth=0.0):
        import cv2
        from scipy.ndimage import distance_transform_edt as edt
        self.lo, self.hi, self.n = lo, hi, n
        k, ss = (hi - lo) / n, 4                           # finer mask, then averaged: no stair steps
        m = np.zeros((n * ss, n * ss), np.uint8)
        for q in polys:
            cv2.fillPoly(m, [np.int32((np.asarray(q) - lo) / (hi - lo) * n * ss * 16)], 1, shift=4)
        d = ((edt(m == 0) - edt(m == 1)) * k / ss).astype(F)
        # average the ss*ss block around each sample point, which sits on the block's corner
        d = np.pad(d, ((ss // 2, 0), (ss // 2, 0)), mode='edge')[:n * ss, :n * ss]
        self.d = d.reshape(n, ss, n, ss).mean((1, 3))
        if smooth:
            from scipy.ndimage import gaussian_filter
            self.d = gaussian_filter(self.d, smooth / k)

    def __call__(self, x, y):
        s, n = self.n / (self.hi - self.lo), self.n
        fx, fy = np.clip((x - self.lo) * s, 0, n - 1.001), np.clip((y - self.lo) * s, 0, n - 1.001)
        ix, iy = fx.astype(np.int32), fy.astype(np.int32)
        fx, fy, d = fx - ix, fy - iy, self.d
        return (d[iy, ix] * (1 - fx) + d[iy, ix + 1] * fx) * (1 - fy) + (d[iy + 1, ix] * (1 - fx) + d[iy + 1, ix + 1] * fx) * fy


def extrude(d2, z, h, r=.03):
    w = np.stack([d2 + r, np.abs(z) - h + r], 1)
    return np.minimum(w.max(1), 0) + np.linalg.norm(np.maximum(w, 0), axis=1) - r


class Scene:
    """Collects (distance, material) pairs; nearest wins."""
    def __init__(self, p):
        self.d, self.m = np.full(len(p), 1e3, F), np.zeros(len(p), np.int16)

    def add(self, d, m):
        w = d < self.d
        self.d = np.where(w, d, self.d).astype(F)
        self.m = np.where(w, m, self.m)
        return self


def inflate(d2, z, R, kz=1.0):
    """Blow a 2D silhouette up into a pillow. For a disc this is a sphere."""
    q = np.maximum(d2 + R, 0)
    return (np.sqrt(q * q + (z / kz) ** 2 + 1e-6) - R) * min(kz, 1.0)


def render(scene, mats, size=512, eye=(0, .1, 7.5), look=(0, 0, 0), fov=26., bg=('#ffffff', '#dddddd'), key=(-.55, .8, .75),
           floor=None, tex=None, sky='#dfe9ff', ambient=.42, shadow=.75, exposure=1.0, threads=None, alpha=False):
    """mats: list of dicts {color, spec, rough, sss, reflect}. Returns float sRGB."""
    from concurrent.futures import ThreadPoolExecutor

    from scipy.ndimage import minimum_filter

    from . import color as K
    threads = threads or THREADS

    def lin(h):
        return K.to_linear(K.hex2rgb(h)).astype(F)
    eye, look = v3(*eye), v3(*look)
    w = look - eye
    w /= np.linalg.norm(w)
    u = np.cross(w, v3(0, 1, 0))
    u /= np.linalg.norm(u)
    v = np.cross(u, w)
    t = np.tan(np.radians(fov / 2))
    L = v3(*key)
    L /= np.linalg.norm(L)
    near, far = max(float(np.linalg.norm(eye - look)) - 3.6, .1), float(np.linalg.norm(eye - look)) + 6
    top, bot = lin(bg[0]), lin(bg[1])
    C = np.stack([lin(m['color']) for m in mats])
    prop = {k: np.array([m.get(k, dv) for m in mats], F) for k, dv in (('spec', .1), ('rough', .5), ('sss', .15), ('reflect', 0))}

    def rays(n):
        yy, xx = np.mgrid[0:n, 0:n].astype(F)
        a, b = (2 * (xx.ravel() + .5) / n - 1) * t, (1 - 2 * (yy.ravel() + .5) / n) * t
        rd = w + a[:, None] * u + b[:, None] * v
        return (rd / np.linalg.norm(rd, axis=1, keepdims=True)).astype(F)

    def march(rd, dist, steps, eps):
        dist, mat, hit = dist.copy(), np.zeros(len(rd), np.int16), np.zeros(len(rd), bool)
        live = np.flatnonzero(dist < far)
        for _ in range(steps):
            if not len(live):
                break
            d, m = scene(eye + rd[live] * dist[live, None])
            done = d < eps
            hit[live[done]], mat[live[done]] = True, m[done]
            dist[live[~done]] += d[~done] * .82
            live = live[~done]
            live = live[dist[live] < far]
        return dist, mat, hit

    def soft(p, k=8.):
        res, tt = np.ones(len(p), F), np.full(len(p), .05, F)
        for _ in range(18):
            h = scene(p + L * tt[:, None])[0]
            res = np.minimum(res, np.clip(k * h / tt, 0, 1))
            tt += np.clip(h, .04, .35)
        return res * res * (3 - 2 * res)

    def occl(p, nn):
        o, sc = np.zeros(len(p), F), 1.
        for h in (.03, .09, .18, .32):
            o += np.clip(h - scene(p + nn * h)[0], 0, None) * sc
            sc *= .72
        return np.clip(1 - 1.7 * o, 0, 1)

    # coarse pass: where is the object and how far away is it?
    nc = max(size // 8, 32)
    dc, _, hc = march(rays(nc), np.full(nc * nc, near, F), 70, .012)
    g = np.where(hc, dc, 1e3).reshape(nc, nc)
    g = minimum_filter(g, 5)
    g = np.repeat(np.repeat(g, -(-size // nc), 0), -(-size // nc), 1)[:size, :size]
    start = np.where(g < 900, g - .35, 1e3).ravel().astype(F)
    rd_all = rays(size)
    row = np.repeat(np.arange(size, dtype=F) / size, size)

    cov = np.zeros(size * size, F)

    def work(ix):
        rd = rd_all[ix]
        dist, mat, hit = march(rd, start[ix], 200, .0022)   # few rays need more than 40
        col = (top + (bot - top) * row[ix, None]).astype(F) * (not alpha)
        cov[ix] = hit
        if floor is not None:
            tf = (floor - eye[1]) / np.where(np.abs(rd[:, 1]) < 1e-5, 1e-5, rd[:, 1])
            fl = np.flatnonzero((tf > 0) & (tf < 60) & (~hit | (tf < dist)))
            pf = eye + rd[fl] * tf[fl, None]
            r = np.hypot(pf[:, 0], pf[:, 2])
            fl, pf, r = fl[r < 4.5], pf[r < 4.5], r[r < 4.5]
            if len(fl):
                s = (soft(pf) * .42 + .58) * (occl(pf, np.broadcast_to(v3(0, 1, 0), pf.shape)) * .5 + .5)
                col[fl] *= (1 - (1 - s) * np.clip((4.5 - r) / 2.5, 0, 1))[:, None]
                hit[fl] = False
        i = np.flatnonzero(hit)
        if not len(i):
            return ix, col
        p, m = eye + rd[i] * dist[i, None], mat[i]
        e = .004
        k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], F)
        nn = sum(kk * scene(p + kk * e)[0][:, None] for kk in k)
        nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
        base = C[m]
        if tex:
            base, nn = tex(p, nn, m, base)
        ndl, sss, spec = nn @ L, prop['sss'][m], prop['spec'][m]
        lit = ndl > -.02                                  # only lit points need a shadow ray
        sv = np.zeros(len(p), F)
        if lit.any():
            sv[lit] = soft(p[lit] + nn[lit] * .015)
        sv = np.where(lit, sv, np.clip(1 + ndl, 0, 1) * .5)
        diff = np.clip((ndl + sss) / (1 + sss), 0, 1) * (sv * shadow + 1 - shadow)
        ao = occl(p, nn)
        hemi = (nn[:, 1] * .5 + .5)[:, None] * lin(sky) + (.5 - nn[:, 1] * .5)[:, None] * bot * .75
        fill = np.clip(nn @ v3(.75, .15, .55), 0, 1) * .22 * ao
        rgb = base * (diff[:, None] * v3(1.0, .955, .88) * .92 + hemi * (ambient * ao)[:, None] * 1.25 + fill[:, None])
        vd = -rd[i]
        hv = L + vd
        hv /= np.linalg.norm(hv, axis=1, keepdims=True)
        sh = 2 / np.maximum(prop['rough'][m], .04) ** 2.2
        rgb += (spec * np.clip((nn * hv).sum(1), 0, 1) ** sh * np.clip(ndl * 4, 0, 1) * (.35 + .65 * diff))[:, None]
        nv = np.clip((nn * vd).sum(1), 0, 1)
        rgb += ((1 - nv) ** 3.2 * ao * (.08 + spec * .35))[:, None] * lin(sky)
        rf = prop['reflect'][m]
        if rf.any():                                     # procedural studio softboxes
            rr = 2 * (nn * vd).sum(1)[:, None] * nn - vd
            env = lin('#8b93a8') * .35 + np.clip(rr[:, 1:2], 0, 1) * .5
            for d_, w_, gain in ((v3(-.6, .7, .5), .93, 1.6), (v3(.85, .35, .45), .95, .9), (v3(0, -.7, .7), .9, .18)):
                d_ = d_ / np.linalg.norm(d_)
                env = env + (1 / (1 + np.exp(-np.clip((rr @ d_ - w_) * 70, -50, 50))))[:, None] * gain
            rgb = rgb * (1 - rf[:, None] * .55) + env * rf[:, None] * (base * .75 + .25)
        col[i] = rgb
        return ix, col

    def run(chunks):
        if threads > 1:
            with ThreadPoolExecutor(threads) as ex:
                return list(ex.map(work, chunks))
        return [work(ch) for ch in chunks]

    out = np.zeros((size * size, 3), F)
    order = np.arange(size * size).reshape(size, size)
    wx0, wy0, wx1, wy1 = [int(v * size) for v in WINDOW or (0, 0, 1, 1)]
    order = order[wy0:wy1, wx0:wx1]
    out_ = run([order[y:y + 128, x:x + 128].ravel() for y in range(0, order.shape[0], 128) for x in range(0, order.shape[1], 128)])
    for ix, col in out_:
        out[ix] = col
    # antialias only where neighbouring pixels differ
    im = K.to_srgb(np.clip(out, 0, 1)).reshape(size, size, 3)
    g = np.zeros((size, size), F)
    for ax in (0, 1):
        dd = np.abs(np.diff(im, axis=ax)).max(-1)
        g += np.pad(dd, [(1, 0), (0, 0)] if ax == 0 else [(0, 0), (1, 0)]) + np.pad(dd, [(0, 1), (0, 0)] if ax == 0 else [(0, 0), (0, 1)])
    if alpha:
        cv = cov.reshape(size, size)
        g += np.pad(np.abs(np.diff(cv, axis=0)), [(1, 0), (0, 0)]) + np.pad(np.abs(np.diff(cv, axis=0)), [(0, 1), (0, 0)])
        g += np.pad(np.abs(np.diff(cv, axis=1)), [(0, 0), (1, 0)]) + np.pad(np.abs(np.diff(cv, axis=1)), [(0, 0), (0, 1)])
    edge = np.flatnonzero(g.ravel() > .10)
    seen = cov.copy()
    base_rd = rd_all
    acc = out[edge].copy()
    for jx, jy in ((.25, .35), (-.35, .25), (-.25, -.35)):
        off = (2 * jx / size * t) * u - (2 * jy / size * t) * v
        r2 = base_rd[edge] + off
        rd_all = base_rd.copy()
        rd_all[edge] = r2 / np.linalg.norm(r2, axis=1, keepdims=True)
        got = np.zeros_like(out)
        for ix, col in run([edge[i:i + 16384] for i in range(0, len(edge), 16384)]):
            got[ix] = col
        acc += np.minimum(got[edge], 1.2)
        seen[edge] += cov[edge]
    out[edge] = acc / 4
    seen[edge] /= 4
    if alpha:                                            # colour of the covered part only
        out /= np.maximum(seen, 1e-3)[:, None]
    out *= exposure
    out = np.where(out > .8, .8 + .2 * np.tanh((out - .8) / .2 * .8), out)
    im = K.to_srgb(np.clip(out, 0, 1)).reshape(size, size, 3).astype(F)
    return np.dstack([im, seen.reshape(size, size)]).astype(F) if alpha else im


DRAFT = False          # quarter-size previews
WINDOW = None          # (x0, y0, x1, y1) in 0..1: trace only this part, the rest stays black
THREADS = 4            # tiles rendered at once; the CLI sets 1 because it runs one process per style


def supersample(fn, size=1024):
    """Final renders are antialiased inside render(); drafts are quarter-size."""
    return fn(384 if DRAFT else size)
