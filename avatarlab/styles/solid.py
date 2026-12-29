"""Real 3D: every one of these is modelled and lit by the raymarcher in sdf.py."""
import numpy as np
from . import style
from .. import color as K, geom as G, sdf as D
from ..figure import Fig, arc, inside, viseme

F = np.float32


class Head:
    """A measured head as inflated solids. Units: face units, y up."""
    def __init__(self, spec, R0=1.0, kz=.92, thick=.13, smooth=.10, eps=.05, soft=2, **kw):
        self.f = f = Fig(spec, cx=0, cy=0, s=1, **kw)
        self.spec, self.pal, self.kz, self.thick, self.R0 = spec, f.pal, kz, thick, R0
        up = lambda q: np.asarray(q) * [1, -1]
        self.face2 = up(f.face(temples=False))
        self.face = D.Field2D([self.face2], -4, 4, 400, smooth)
        self.hairp = [up(h) for h in f.hair(eps, 100, .015, soft)]
        self.has_hair = bool(self.hairp)
        if self.has_hair:
            self.hair = D.Field2D(self.hairp, -4, 4, 400, .018)
            u = G.poly(self.face2)
            for h in self.hairp:
                u = u.union(G.poly(h))
            u = u.buffer(.12).buffer(-.10)
            self.full = D.Field2D([max(G.rings(u), key=lambda q: abs(G.area(q)))], -4, 4, 400, smooth)
        self.chin = -f.chin_y
        top = max((h[:, 1].max() for h in self.hairp), default=1.4)
        self.room = max(0.0, top - 1.62 * f.up)            # extra headroom for big hair
        wide = max((np.abs(h[:, 0]).max() for h in self.hairp), default=1.2)
        self.fit = 1 + .17 * self.room + .20 * max(0, wide - 1.42)
        self.ears = [e for e in (f.ear('L', 1.1), f.ear('R', 1.1)) if e]

    def z(self, x, y):
        """Depth of the face surface at (x, y)."""
        q = np.maximum(self.face(np.atleast_1d(np.asarray(x, F)), np.atleast_1d(np.asarray(y, F))) + self.R0, 0)
        return self.kz * np.sqrt(np.maximum(self.R0 ** 2 - q * q, 0))

    def on(self, pts, off=0.0):
        """Lay canvas-oriented 2D points onto the face -> 3D polyline."""
        p = np.asarray(pts, float) * [1, -1]
        return np.c_[p, self.z(p[:, 0], p[:, 1]) + off]

    def d_face(self, p):
        return D.inflate(self.face(p[:, 0], p[:, 1]), p[:, 2], self.R0, self.kz)

    def d_ears(self, p):
        d = np.full(len(p), 1e3, F)
        for x, y, rx, ry, _ in self.ears:
            d = np.minimum(d, D.ellipsoid(p, (x, -y, -.05), (rx, ry, .13)))
        return d

    def d_hair(self, p, k=.05, back=-.45):
        """Hair = slightly larger head, cut by the traced silhouette in front."""
        full = D.inflate(self.full(p[:, 0], p[:, 1]), p[:, 2] + .05, self.R0 + self.thick, self.kz + .04)
        h2 = self.hair(p[:, 0], p[:, 1])
        nape = back - p[:, 1]                             # behind the ears hair fills down to the nape
        cut = np.where(p[:, 2] > -.12, h2, np.minimum(h2, np.maximum(nape, self.full(p[:, 0], p[:, 1]))))
        return D.smax(full, cut * .8, k)


def _flaps(f, **kw):
    """Collar outlines as 2D fields; wrapped onto a body by `_wrap`."""
    b = f.bust(**kw)
    return [D.Field2D([np.asarray(b[k]) * [1, -1]], -4, 4, 480, .012) for k in ('flapL', 'flapR') if k in b]


def _shrink(field, k, y0):
    """Scale a 2D field around (0, y0) for small bodies."""
    return lambda x, y: field(x / k, (y - y0) / k + y0) * k


def _wrap(p, body, flap, t=.045, lift=.035):
    """A sheet of thickness t following the surface of `body`, cut to an outline."""
    d = D.smax(flap(p[:, 0], p[:, 1]), np.abs(body - lift) - t, .03)
    return np.maximum(d, -.05 - p[:, 2])


def _grooves(hd, p, amp=.018, fr=17):
    """Combed grooves that radiate from the crown, applied as a bump on hair."""
    px = hd.spec.hair_part[0] * .5
    a = np.arctan2(p[:, 0] - px, -(p[:, 1] - 1.75))
    r = np.hypot(p[:, 0] - px, p[:, 1] - 1.75)
    return amp * np.clip(r * 1.6 - .35, 0, 1) * np.sin(a * fr + 1.6 * np.sin(p[:, 2] * 2 + p[:, 1] * 1.6))


@style('clay', 'Clay Bust', 'Real 3D', 'Modelled in soft clay under studio light, thumbprints included.')
def clay(c):
    hd = Head(c.spec, pose=c, round=.6, down=.82, power=2.2)
    f, p_ = hd.f, hd.pal
    ch = hd.chin
    eyes = [(f.at(sx * .43, .02) * [1, -1]) for sx in (-1, 1)]
    ez = [float(hd.z(*e)[0]) for e in eyes]
    m = c.spec.mouth
    mx, my = f.at(0, m['y'])
    gp = f.lips(0, my - .10, m['w'] * .43, .23, .26) * [1, -1]
    gf = D.Field2D([gp], -2, 2, 400)
    tp = viseme(c.mouth, 0, my - .10, m['w'] * .43, .23)[1] if c.mouth else np.vstack([gp[:26], gp[:26][::-1] - [0, .095]]) * [1, -1]
    teeth = D.Field2D([tp * [1, -1]], -2, 2, 400) if tp is not None else None
    lip_y, lip_w = (gp[:, 1].min() + .015, min(.15, np.ptp(gp[:, 0]) * .4)) if c.mouth else (-my - .15, .15)
    brows = [hd.on(f.brow(k, .04)[0][::3], .015) for k in 'LR']
    lids = [hd.on(arc(e[0], -e[1] + .03, .13, -.06, 9), .012) for e in eyes]
    nz = float(hd.z(0, -f.at(0, .42)[1])[0])
    ny = -f.at(0, .47)[1]
    collar = c.spec.outfit == 'collar'
    flaps = _flaps(f, neck=.40, drop=.40)

    def scene(p):
        s = D.Scene(p)
        body = D.ellipsoid(p, (0, ch - 1.28, -.12), (1.42, 1.0, .72))
        neck = D.capsule(p, (0, ch - .7, -.12), (0, ch + .3, -.1), .40, .38)
        cut = np.abs(p[:, 0]) * 1.0 + (ch - .92 - p[:, 1]) * .62       # V opening
        body_v = D.smax(body, -np.maximum(cut * .8, .2 - p[:, 2]), .04)
        s.add(D.smin(neck, body + .035, .1), 0)
        s.add(body_v, 1)
        if collar:
            whole = D.smin(neck, body, .16)
            for g in flaps:
                s.add(_wrap(p, whole, g, .05, .05), 2)
            for i in range(2):
                y = ch - 1.10 - i * .27
                zb = -.12 + .72 * np.sqrt(max(0, 1 - ((y - ch + 1.28) / 1.0) ** 2))
                s.add(D.sphere(p, (0.0, y, zb + .01), .038), 3)
        face = hd.d_face(p)
        nose = D.smin(D.ellipsoid(p, (0, ny, nz + .05), (.135, .13, .14)), D.capsule(p, (0, ny + .3, nz - .04), (0, ny, nz + .03), .05, .07), .08)
        face = D.smin(face, nose, .09)
        for sx in (-1, 1):
            ck = f.at(sx * .52, .52)
            face = D.smin(face, D.ellipsoid(p, (ck[0], -ck[1], float(hd.z(ck[0], -ck[1])[0]) - .10), (.23, .19, .17)), .12)
        g = gf(p[:, 0], p[:, 1])
        mz = float(hd.z(0, -my)[0])
        face = D.smax(face, -np.maximum(g, mz - .30 - p[:, 2]), .035)
        s.add(D.smin(face, hd.d_ears(p), .05), 0)
        if teeth:
            s.add(np.maximum(teeth(p[:, 0], p[:, 1]) + .008, np.abs(p[:, 2] - mz + .17) - .07), 4)
        s.add(np.maximum(g - .02, np.abs(p[:, 2] - mz + .30) - .06), 5)
        s.add(D.ellipsoid(p, (0, lip_y, mz - .16), (lip_w, .055, .09)), 6)
        for e, z, l in zip(eyes, ez, lids):
            if c.blink:
                s.add(D.polyline(p, l, .022), 7)
            else:
                s.add(D.ellipsoid(p, (e[0], e[1], z - .02), (.078, .10, .06)), 7)
                s.add(D.sphere(p, (e[0] + .025, e[1] + .035, z + .034), .017), 4)
        for b in brows:
            s.add(D.polyline(p, b, np.array([.028, .04, .046, .05, .05, .05, .045, .04, .035, .03, .03])[:len(b)] if len(b) <= 11 else .042), 8)
        if hd.has_hair:
            s.add(hd.d_hair(p) - _grooves(hd, p, .022, 15) * np.clip(1 - np.abs(p[:, 2]) * .1, 0, 1), 9)
        return s.d, s.m
    r = np.random.default_rng(3)
    W = r.normal(size=(7, 3)) * 3.6
    ph = r.uniform(0, 6, 7)

    def tex(p, n, m, base):                                # thumbed surface
        g = sum(np.cos(p @ w.astype(F) + a)[:, None] * w.astype(F) for w, a in zip(W, ph)) * .0085
        W2 = W[::-1] * 3.1
        g = g + sum(np.cos(p @ w.astype(F) + a)[:, None] * w.astype(F) for w, a in zip(W2, ph)) * .0016
        g = np.where((m == 7)[:, None], 0, g)
        n = n + g
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        ck = np.zeros(len(p), F)
        for sx in (-1, 1):
            q = f.at(sx * .55, .58)
            ck += np.exp(-(((p[:, 0] - q[0]) / .20) ** 2 + ((p[:, 1] + q[1]) / .15) ** 2)) * (p[:, 2] > 0)
        bl = K.to_linear(K.hex2rgb(p_.blush)).astype(F)
        a = (ck * .55 * (m == 0))[:, None]
        return base * (1 - a) + bl * a, n
    mats = [dict(color=p_.skin, spec=.10, rough=.55, sss=.35), dict(color=K.tweak(p_.cloth, dL=.05), spec=.07, rough=.6), dict(color=p_.cloth_l, spec=.07, rough=.6),
            dict(color='#efe6d8', spec=.2), dict(color='#fffaf0', spec=.25, rough=.35), dict(color='#7a3335'), dict(color='#e58a84', spec=.2),
            dict(color='#1d1719', spec=.7, rough=.2), dict(color=p_.brow, spec=.1), dict(color=K.tweak(p_.hair, dL=.03), spec=.16, rough=.45)]
    bg = (K.from_lch(.90, .05, 45), K.from_lch(.80, .085, 40))
    return D.supersample(lambda n: D.render(scene, mats, n, eye=(0, -.05, 9.8), look=(0, -.40 + hd.room * .4, 0), fov=27 * hd.fit, bg=bg, tex=tex))


@style('vinyl', 'Vinyl Figure', 'Real 3D', 'Collectible designer toy: oversized head, glossy paint, tiny shoes.')
def vinyl(c):
    hd = Head(c.spec, pose=c, round=.95, down=.62, up=.90, power=2.7, w=1.05, thick=.10, eps=.06, soft=3)
    f, p_ = hd.f, hd.pal
    ch = hd.chin
    es = [f.at(sx * .47, .10) * [1, -1] for sx in (-1, 1)]
    my = f.at(0, .84)[1]
    sm = D.Field2D([f.lips(0, my - .03, .21, .15, .2) * [1, -1]], -2, 2, 400)
    tp = viseme(c.mouth, 0, my - .03, .21, .15)[1] if c.mouth else f.lips(0, my - .03, .20, .055, .5)
    tt = D.Field2D([tp * [1, -1]], -2, 2, 400) if tp is not None else None
    brows = [D.Field2D([G.taper(f.brow(k, .17, 1.0, 1.25)[0], .05, .06, .08) * [1, -1]], -2, 2, 400) for k in 'LR']
    eyeF = [D.Field2D([G.ellipse(e[0], e[1], .105, .135) if not c.blink else G.taper(arc(e[0], -e[1], .12, -.06), .035) * [1, -1]], -2, 2, 400) for e in es]
    flaps = _flaps(f, neck=.20, drop=.10)
    flaps = [_shrink(g, .62, ch) for g in flaps]
    glint = [D.Field2D([G.ellipse(e[0] + .035, e[1] + .05, .036)], -2, 2, 400) for e in es]

    def scene(p):
        s = D.Scene(p)
        for sx in (-1, 1):
            q = p * D.v3(sx, 1, 1)
            s.add(D.capsule(q, (.27, ch - .78, 0), (.29, ch - 1.22, 0), .215, .20), 2)
            s.add(D.smax(D.ellipsoid(q, (.30, ch - 1.42, .12), (.25, .20, .37)), ch - 1.52 - p[:, 1], .03), 3)
            if c.hide != ('L' if sx < 0 else 'R'):
                s.add(D.capsule(q, (.44, ch - .22, 0), (.74, ch - .66, .08), .15, .13), 1)
                s.add(D.sphere(q, (.80, ch - .79, .10), .135), 0)
        body = D.smin(D.capsule(p, (0, ch - .20, 0), (0, ch - .62, 0), .42, .50), D.ellipsoid(p, (0, ch - .60, .02), (.54, .34, .42)), .1)
        body = D.smin(body, D.capsule(p, (-.4, ch - .22, 0), (.4, ch - .22, 0), .16), .1)
        s.add(D.smax(body, ch - .86 - p[:, 1], .05), 1)
        s.add(D.ellipsoid(p, (0, ch - .86, 0), (.53, .24, .41)), 2)
        for g in flaps:
            s.add(_wrap(p, body, g, .035, .03), 4)
        s.add(D.smin(hd.d_face(p), hd.d_ears(p), .04), 0)
        if hd.has_hair:
            s.add(hd.d_hair(p, .035, back=-.55), 5)
        return s.d, s.m
    dark, white, hair, blush, red = (K.to_linear(K.hex2rgb(h)).astype(F) for h in ('#16121a', '#ffffff', p_.hair, p_.blush, '#8e2f3a'))

    def tex(p, n, m, base):                                # pad-printed face
        fr = (m == 0) & (p[:, 2] > .2) & (p[:, 1] > ch - .02)
        x, y = p[:, 0], p[:, 1]

        def put(b, d, col, soft=.006):
            a = np.clip(-d / soft + .5, 0, 1) * fr
            return b * (1 - a[:, None]) + col * a[:, None]
        for sx in (-1, 1):
            q = f.at(sx * .66, .52)
            a = np.exp(-(((x - q[0]) / .15) ** 2 + ((y + q[1]) / .10) ** 2)) * .75 * fr
            base = base * (1 - a[:, None]) + blush * a[:, None]
        base = put(base, sm(x, y), red)
        if tt:
            base = put(base, np.maximum(tt(x, y), sm(x, y)), white)
        for i in range(2):
            base = put(base, eyeF[i](x, y), dark)
            if not c.blink:
                base = put(base, glint[i](x, y), white)
            base = put(base, brows[i](x, y), hair)
        if c.spec.outfit == 'collar':
            for i in range(2):
                a = (np.hypot(x, y - (ch - .52 - i * .17)) < .032) & (m == 1) & (p[:, 2] > 0)
                base = np.where(a[:, None], white * .8, base)
        return base, n
    acc = p_.tint(.80, .15)
    mats = [dict(color=p_.skin, spec=.45, rough=.22, sss=.25, reflect=.10), dict(color=K.tweak(p_.cloth, dL=.03), spec=.5, rough=.2, reflect=.12),
            dict(color=K.from_lch(.52, .075, 255), spec=.4, rough=.25, reflect=.10), dict(color=acc, spec=.5, rough=.2, reflect=.1),
            dict(color=p_.cloth_l, spec=.5, rough=.2, reflect=.12), dict(color=p_.hair, spec=.6, rough=.22, reflect=.16)]
    bg = (K.from_lch(.93, .06, 98), K.from_lch(.86, .11, 92))
    mid = (1.55 + ch - 1.55) / 2
    return D.supersample(lambda n: D.render(scene, mats, n, eye=(0, mid + .75, 12), look=(0, mid - .02 + hd.room * .4, 0), fov=20.8 * hd.fit, bg=bg, floor=ch - 1.52, tex=tex))


@style('amigurumi', 'Crochet Doll', 'Real 3D', 'Amigurumi: yarn stitches wrap the whole form, with safety-button eyes.')
def amigurumi(c):
    hd = Head(c.spec, pose=c, round=1.0, down=.68, up=.88, power=2.1, w=1.05, thick=.12, eps=.07, soft=4)
    f, p_ = hd.f, hd.pal
    ch = hd.chin
    es = [f.at(sx * .44, .13) * [1, -1] for sx in (-1, 1)]
    my = f.at(0, .80)[1]
    smile = hd.on(arc(0, my - .01, .11, .02, 9) if c.mouth else arc(0, my - .05, .20, .085, 13), .012)
    felt = []                                              # speaking: a felt mouth sewn over the stitches
    if c.mouth and c.mouth != 'M':
        for q, col in zip(viseme(c.mouth, 0, my - .07, .20, .15), (inside(f.pal, '#5e2830'), '#fff6ea', '#d9706c')):
            if q is not None:
                felt.append((D.Field2D([q * [1, -1]], -2, 2, 400), K.to_linear(K.hex2rgb(col)).astype(F)))
    brows = [hd.on(G.resample(f.brow(k, .20)[0], 9), .012) for k in 'LR']
    lids = [hd.on(arc(e[0], -e[1], .11, .05, 9), .015) for e in es]
    flaps = [_shrink(g, .66, ch) for g in _flaps(f, neck=.22, drop=.12)]
    ck = [f.at(sx * .68, .50) * [1, -1] for sx in (-1, 1)]

    def scene(p):
        s = D.Scene(p)
        for sx in (-1, 1):
            q = p * D.v3(sx, 1, 1)
            if c.hide != ('L' if sx < 0 else 'R'):
                s.add(D.capsule(q, (.46, ch - .24, .02), (.88, ch - .70, .16), .16, .15), 1)
                s.add(D.sphere(q, (.94, ch - .80, .18), .165), 0)
            s.add(D.capsule(q, (.30, ch - .98, .25), (.42, ch - 1.06, .85), .21, .21), 2)
            s.add(D.ellipsoid(q, (.44, ch - .99, .98), (.22, .27, .16)), 6)
        body = D.smin(D.ellipsoid(p, (0, ch - .62, 0), (.60, .62, .50)), D.sphere(p, (0, ch - .12, 0), .34), .15)
        s.add(body, 1)
        s.add(D.smax(D.ellipsoid(p, (0, ch - .92, 0), (.61, .36, .52)), p[:, 1] - (ch - .80), .03), 2)
        for g in flaps:
            s.add(_wrap(p, body, g, .045, .04), 3)
        s.add(D.smin(hd.d_face(p), hd.d_ears(p), .03), 0)
        for e, l in zip(es, lids):
            z = float(hd.z(*e)[0])
            if c.blink:
                s.add(D.polyline(p, l, .022), 4)
            else:
                s.add(D.ellipsoid(p, (e[0], e[1], z), (.095, .095, .055)), 4)
        if not felt:
            s.add(D.polyline(p, smile, .021), 4)
        for b in brows:
            s.add(D.polyline(p, b, .03), 5)
        ny = f.at(0, .42) * [1, -1]
        s.add(D.ellipsoid(p, (0, ny[1], float(hd.z(0, ny[1])[0])), (.07, .055, .06)), 7)
        if hd.has_hair:
            s.add(hd.d_hair(p, .05, back=-.5), 5)
        return s.d, s.m
    blush = K.to_linear(K.hex2rgb(p_.blush)).astype(F)

    def tex(p, n, m, base):
        """Single-crochet stitches: rows of little V loops around the vertical axis."""
        yarn = ~np.isin(m, (4,))
        rows = 15.0
        r = np.maximum(np.hypot(p[:, 0], p[:, 2]), .15)
        a = np.arctan2(p[:, 0], p[:, 2])
        sl = np.where(np.abs(n[:, 1]) > .85, np.hypot(p[:, 0], p[:, 2]) * rows, p[:, 1] * rows)
        row = np.floor(sl)
        v = sl - row
        cnt = np.maximum(np.round(2 * np.pi * np.round(r * 3) / 3 * rows * .82), 6)
        u = (a / (2 * np.pi) * cnt + .5 * (row % 2))
        u = u - np.floor(u)
        du = np.abs(u - .5) * 2                            # 0 at the stitch centre
        g = v - .55 * (1 - du)                             # chevron
        loop = np.cos((g + .28) * 2 * np.pi)
        ply = np.sin((u * 3 + v * 2.0) * 2 * np.pi)
        h = .5 + .5 * loop
        shade = .60 + .44 * h + .05 * ply
        shade = np.where(yarn, shade, 1.0)
        tilt = -np.sin((g + .28) * 2 * np.pi) * .30
        nn = n.copy()
        nn[:, 1] += np.where(yarn, tilt, 0)
        nn[:, 0] += np.where(yarn, np.sign(u - .5) * tilt * -.35, 0)
        nn /= np.linalg.norm(nn, axis=1, keepdims=True)
        for q in ck:
            w = np.exp(-(((p[:, 0] - q[0]) / .15) ** 2 + ((p[:, 1] - q[1]) / .11) ** 2)) * .8 * ((m == 0) & (p[:, 2] > 0))
            base = base * (1 - w[:, None]) + blush * w[:, None]
        base = base * shade[:, None]
        for g_, col in felt:
            a = np.clip(-g_(p[:, 0], p[:, 1]) / .008 + .5, 0, 1) * ((m == 0) & (p[:, 2] > .2))
            base = base * (1 - a[:, None]) + col * a[:, None]
        return base, nn.astype(F)
    w = dict(spec=.03, rough=.8, sss=.4)
    mats = [dict(color=p_.skin_l, **w), dict(color=K.tweak(p_.cloth, dL=.10, c=1.4), **w), dict(color=K.from_lch(.62, .07, 250), **w),
            dict(color=K.tweak(p_.cloth, dL=.24, c=1.4), **w), dict(color='#141014', spec=.9, rough=.14, reflect=.15), dict(color=p_.hair_l, **w),
            dict(color=p_.tint(.80, .14), **w), dict(color=p_.skin_d, **w)]
    bg = (K.from_lch(.93, .03, 350), K.from_lch(.86, .055, 355))
    return D.supersample(lambda n: D.render(scene, mats, n, eye=(0, .9, 12), look=(0, (1.45 + ch - 1.25) / 2 + hd.room * .4, 0), fov=20.6 * hd.fit, bg=bg, floor=ch - 1.27, tex=tex, exposure=1.08))


@style('peg-doll', 'Wooden Peg Doll', 'Real 3D', 'Turned beech, hand-painted hair and shirt, visible grain.')
def peg_doll(c):
    f = Fig(c.spec, cx=0, cy=0, s=1, round=1.0, down=.66, up=.70, power=2.0, top=-1.42, pose=c)
    p_ = f.pal
    up = lambda q: np.asarray(q) * [1, -1]
    R_, cy = 1.06, -.03
    hair = D.Field2D([up(h) for h in f.hair(.05, 100, 0, 1)], -4, 4, 400, .01) if c.spec.hair else None
    es = [f.at(sx * .40, .10) * [1, -1] for sx in (-1, 1)]
    ink = [D.Field2D([G.ellipse(e[0], e[1], .062, .078) if not c.blink else up(G.taper(arc(e[0], -e[1], .10, -.05), .035))], -2, 2, 400) for e in es]
    my = f.at(0, .80)[1]
    teeth = None
    if c.mouth:
        g, teeth, _ = viseme(c.mouth, 0, my - .09, .21, .17)
        ink.append(D.Field2D([up(g)], -2, 2, 400))
        teeth = D.Field2D([up(teeth)], -2, 2, 400) if teeth is not None else None
    else:
        ink.append(D.Field2D([up(G.taper(arc(0, my - .07, .24, .10), .03, .03, .045))], -2, 2, 400))
    brow = [D.Field2D([up(G.taper(f.brow(k, .10)[0], .035, .05, .065))], -2, 2, 400) for k in 'LR']

    def scene(p):
        s = D.Scene(p)
        s.add(D.ellipsoid(p, (0, cy, 0), (R_, R_, R_)), 0)
        r = np.hypot(p[:, 0], p[:, 2])
        y = p[:, 1]
        prof = np.interp(y, [-3.12, -3.0, -2.2, -1.5, -1.15, -1.0, -.8], [.90, .96, .90, .72, .52, .44, .42]).astype(F)
        d = np.maximum((r - prof) * .82, np.maximum(-3.10 - y, y + .75))
        s.add(D.smax(d, -3.10 - y, .05), 1)
        for e in (f.ear('L'), f.ear('R')):
            if e:
                s.add(D.sphere(p, (np.sign(e[0]) * 1.05, -e[1], 0), .17), 0)
        return s.d, s.m
    L = lambda h: K.to_linear(K.hex2rgb(h)).astype(F)
    wood, wood_d = L(K.mix(p_.skin_l, '#e9c79a', .45)), L(K.mix(p_.skin_d, '#c79660', .5))
    hairc, cloth, collar, dk, bl = L(p_.hair), L(K.tweak(p_.cloth, dL=.07, c=1.5)), L(p_.tint(.86, .11)), L('#231a1a'), L(p_.blush)

    def tex(p, n, m, base):
        x, y, z = p.T
        rr = np.hypot(x + .35 + .10 * np.sin(y * 1.1), (z + .9) * 1.0 + .06 * np.sin(y * 2 + 1)) * 13
        g = (rr % 1) ** 3 * .55 + .12 * np.sin(y * 90 + x * 30 + np.sin(x * 40)) * (np.sin(x * 57 + z * 31) > .3)
        base = wood * (1 - g[:, None] * .55) + wood_d * g[:, None] * .55
        hd_ = m == 0

        def put(b, d, col, a0=1.0, w=.007):
            a = np.clip(-d / w + .5, 0, 1) * a0
            return b * (1 - a[:, None]) + col * (1 - .10 * g[:, None]) * a[:, None]
        fr = hd_ & (z > 0) & (np.abs(x) < 1.0)
        for sx in (-1, 1):
            q = f.at(sx * .62, .48)
            w = np.exp(-(((x - q[0]) / .15) ** 2 + ((y + q[1]) / .13) ** 2) * 1.3) * .8 * fr
            base = base * (1 - w[:, None]) + bl * w[:, None]
        for k in ink:
            base = put(base, k(x, y), dk, fr)
        if teeth:
            base = put(base, teeth(x, y) + .012, L('#fff6e6'), fr)
        for k in brow:
            base = put(base, k(x, y), hairc, fr)
        if hair is not None:
            hx = np.where(z > 0, hair(np.clip(x / R_ * 1.0, -1.3, 1.3), y), -(y + .4))
            cap = np.minimum(hx, .84 - y - np.abs(x) * .1)
            base = put(base, cap, hairc, hd_ * (y > -.6) * (np.hypot(x, y - cy) < R_ + .004) * (np.abs(x) < 1.02))
        by = -1.27 + .10 * np.cos(np.arctan2(x, z))
        vcut = np.where(z > 0, np.abs(x) * 1.6 - (by - y) * .0, 1.) if c.spec.outfit != 'crew' else np.ones(len(p), F)
        shirt = np.maximum(y - by + np.clip(.30 - np.abs(x) * 1.5, 0, 1) * (z > 0) * (c.spec.outfit != 'crew'), 0 * vcut - 1)
        base = put(base, shirt, cloth, ~hd_)
        edge = np.abs(shirt + .06) - .045
        base = put(base, edge, collar, (~hd_) & (y > -1.75))
        for i in range(3):
            base = put(base, np.hypot(x, y + 1.93 + i * .30) - .045, collar, (~hd_) & (z > 0))
        return base, n
    mats = [dict(color='#ffffff', spec=.16, rough=.35, sss=.2), dict(color='#ffffff', spec=.16, rough=.35, sss=.15)]
    bg = (K.from_lch(.90, .045, 215), K.from_lch(.82, .06, 210))
    return D.supersample(lambda n: D.render(scene, mats, n, eye=(0, .1, 13), look=(0, -1.02, 0), fov=20.5, bg=bg, floor=-3.1, tex=tex))


@style('foil-balloon', 'Foil Balloon', 'Real 3D', 'Every part is an inflated mylar balloon with studio reflections.')
def foil_balloon(c):
    f = Fig(c.spec, cx=0, cy=0, s=1, round=.85, down=.74, power=2.25, pose=c)
    p_ = f.pal
    up = lambda q: np.asarray(q) * [1, -1]
    fd = lambda q, s=.03: D.Field2D(q, -4, 4, 420, s)
    face = fd([up(f.face(temples=False))], .06)
    hair = [fd([up(h)], .035) for h in f.hair(.07, 95, .05, 3)]
    room = max(0.0, max((up(h)[:, 1].max() for h in f.hair(.07, 95, .05, 3)), default=1.4) - 1.72)
    ears = [e for e in (f.ear('L', 1.25), f.ear('R', 1.25)) if e]
    b = f.bust(drop=.12, width=1.10, slope=.24, neck=.34, bottom=3.2)
    torso = fd([up(b['torso'])], .05)
    flaps = [fd([up(b[k])], .02) for k in ('flapL', 'flapR') if k in b]
    es = [f.at(sx * .43, .06) * [1, -1] for sx in (-1, 1)]
    my = f.at(0, .84)[1]
    mouth = fd([up(f.lips(0, my - .10, .36, .24, .2))], .015)
    teeth = None
    if c.mouth:
        teeth = viseme(c.mouth, 0, my - .10, .30, .24)[1]
        teeth = fd([up(teeth)], .012) if teeth is not None else None
        mouth = fd([up(f.lips(0, my - .10, .30, .24))], .012)
    brows = [np.c_[up(G.resample(f.brow(k, .12)[0], 7)), np.full(7, .74)] for k in 'LR']
    lids = [np.c_[up(arc(e[0], -e[1], .12, -.06, 7)), np.full(7, .80)] for e in es]

    def scene(p):
        s = D.Scene(p)
        x, y, z = p.T
        s.add(D.inflate(torso(x, y), z + .35, .42, .9), 1)
        for g in flaps:
            s.add(D.inflate(g(x, y), z + .02, .13, 1.0), 2)
        for e in ears:
            s.add(D.ellipsoid(p, (e[0] * 1.03, -e[1], 0), (.20, .30, .17)), 3)
        s.add(D.inflate(face(x, y), z, .95, .72), 0)
        for h in hair:
            s.add(D.inflate(h(x, y), z - .50, .30, 1.35), 4)
        for e, l in zip(es, lids):
            s.add(D.polyline(p, l, .032) if c.blink else D.ellipsoid(p, (e[0], e[1], .66), (.095, .125, .10)), 5)
        for q in brows:
            s.add(D.polyline(p, q, .042), 4)
        if c.mouth:
            s.add(D.inflate(mouth(x, y), z - .64, .10, .9), 5)
            if teeth:
                s.add(D.inflate(teeth(x, y) + .012, z - .70, .08, .9), 6)
        else:
            s.add(D.inflate(mouth(x, y), z - .64, .12, 1.0), 6)
        n = f.at(0, .46)
        s.add(D.ellipsoid(p, (0, -n[1], .73), (.105, .09, .10)), 3)
        return s.d, s.m
    W = np.random.default_rng(4).normal(size=(6, 3)).astype(F) * [7, 7, 3]

    def tex(p, n, m, base):                                # crinkles near seams
        g = sum(np.cos(p @ w + i)[:, None] * w for i, w in enumerate(W.astype(F))) * .0032
        n = n + g * (1.25 - np.abs(n[:, 2:3]))
        return base, (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(F)
    k = dict(spec=.8, rough=.13, reflect=.62)
    mats = [dict(color=K.tweak(p_.skin, dL=.04, c=1.15), **k), dict(color=K.tweak(p_.cloth, dL=.12, c=2.2), **k), dict(color=K.tweak(p_.cloth_l, dL=.16, c=2.0), **k),
            dict(color=K.tweak(p_.skin_d, c=1.15), **k), dict(color=K.tweak(p_.hair, dL=.02), **k), dict(color='#17131c', spec=1., rough=.1, reflect=.5), dict(color='#ffffff', **k)]
    bg = (K.from_lch(.88, .07, 330), K.from_lch(.78, .11, 320))
    return D.supersample(lambda n: D.render(scene, mats, n, eye=(0, 0, 10), look=(0, -.20 + room * .4, 0), fov=25 + 5 * room, bg=bg, tex=tex, ambient=.55))


@style('paper-cube', 'Papercraft Cube', 'Real 3D', 'Fold-up cube head in three-quarter view. Pixel-crisp, desk-toy charm.')
def paper_cube(c):
    sp = c.spec
    f = Fig(sp, cx=0, cy=.02, s=.93, round=.7, down=.62, up=.62, power=5, pose=c)
    p_ = f.pal
    up = lambda q: np.asarray(q) * [1, -1]
    g8 = 8                                                 # printed pixels per face
    cells = (np.arange(g8 * 2) + .5) / g8 - 1
    X, Y = np.meshgrid(cells, cells)
    pts = np.c_[X.ravel(), Y.ravel()] * [1, 1]
    hair = np.zeros(len(pts), bool)
    for h in f.hair(.05):
        hair |= G.inside(pts, up(h))
    top = -1.0 if not sp.hair else 1
    grid = hair.reshape(X.shape)                          # [y up, x]
    if sp.hair:
        grid[-3:, :] = True
    side = np.array([(grid[i, 0], grid[i, -1]) for i in range(len(cells))])

    def scene(p):
        s = D.Scene(p)
        s.add(D.rbox(p, (0, 0, 0), (1, 1, 1), .02), 0)
        s.add(D.rbox(p, (0, -1.62, 0), (.66, .62, .42), .02), 1)
        for sx in (-1, 1):
            if c.hide != ('L' if sx < 0 else 'R'):
                s.add(D.rbox(p, (sx * .84, -1.58, 0), (.17, .56, .27), .02), 2)
        return s.d, s.m
    L = lambda h: K.to_linear(K.hex2rgb(h)).astype(F)
    skin, hc, hl, cl, cl2, dk, wh, ck, sd = map(L, (p_.skin, p_.hair, K.tweak(p_.hair, dL=.035), K.tweak(p_.cloth, dL=.05), p_.cloth_l, '#1d161b', '#ffffff', p_.blush, p_.skin_d))
    ey = -f.at(0, .02)[1]
    pix = lambda a: np.clip(((a + 1) * g8).astype(int), 0, g8 * 2 - 1)

    def tex(p, n, m, base):
        x, y, z = p.T
        front, sidef, topf = np.abs(n[:, 2]) > .7, np.abs(n[:, 0]) > .7, np.abs(n[:, 1]) > .7
        hd = m == 0
        col = np.broadcast_to(skin, base.shape).copy()
        i, j, kz = pix(y), pix(x), pix(z)
        hm = grid[i, j] & front & (z > 0)
        sh = side[i, (x > 0).astype(int)] | (kz < 12) & (y > -.10 - .12 * (kz % 3 == 0)) | (kz < 6) & (y > -.5)
        ear = (np.abs(kz - 8.5) < 2) & (np.abs(i - pix(np.array([.0]))[0] + 1) < 2) & sidef
        hm = hm | (sidef & sh & ~ear) | (topf & (n[:, 1] > 0) & bool(sp.hair))
        chk = ((i * 7 + j * 5 + kz * 3) % 5 < 2)
        col = np.where(hm[:, None], np.where(chk[:, None], hl, hc), col)
        col = np.where((ear & hd)[:, None], sd, col)
        fr = front & (z > 0) & ~hm
        ex, r0 = np.abs(x), pix(np.array([ey]))[0]
        box = lambda a0, a1, b0, b1: fr & (ex > a0 / g8) & (ex < a1 / g8) & (i >= b0) & (i <= b1)
        if c.blink:
            col = np.where(box(2, 5, r0 - 1, r0 - 1)[:, None], dk, col)
        else:
            col = np.where(box(3, 5, r0 - 2, r0)[:, None], dk, col)
            col = np.where((box(3, 5, r0, r0) & (j % 8 == np.where(x > 0, 4, 4)) & (((x * g8) % 2) > 1))[:, None], wh, col)
        col = np.where(box(3, 5.6, r0 + 2, r0 + 2)[:, None], hc, col)
        col = np.where(box(5, 7, r0 - 5, r0 - 4)[:, None], ck, col)
        col = np.where(box(0, 1, r0 - 4, r0 - 4)[:, None], sd, col)
        if c.mouth:                                        # (half width, row, colour) in printed pixels
            for hw, i0, q in dict(M=[(2, 6, dk)], S=[(3, 6, wh)], E=[(3, 6, dk)], A=[(3, 6, dk), (3, 7, dk)], O=[(2, 6, dk), (2, 7, dk)], U=[(1, 6, dk)])[c.mouth]:
                col = np.where(box(0, hw, r0 - i0, r0 - i0)[:, None], q, col)
        elif sp.mouth['smile'] > .2:
            col = np.where(box(0, 4, r0 - 6, r0 - 6)[:, None], wh, col)
            col = np.where(box(3, 4, r0 - 5, r0 - 5)[:, None], wh, col)
        else:
            col = np.where(box(0, 2, r0 - 6, r0 - 6)[:, None], dk, col)
        b = m > 0
        bc = np.broadcast_to(cl, base.shape).copy()
        neckv = b & front & (np.abs(x) < (.30 + (y + 1.02) * .7)) & (m == 1)
        col_ = b & front & (np.abs(x) < (.52 + (y + 1.02) * .7)) & (m == 1)
        bc = np.where(col_[:, None], cl2, bc)
        bc = np.where(neckv[:, None], skin, bc)
        bc = np.where(((m == 2) & (y < -1.86))[:, None], skin, bc)
        col = np.where(b[:, None], bc, col)
        e = np.minimum.reduce([np.where(np.abs(a) > .985, 9, np.abs(np.abs(a) - 1)) for a in (x, y, z)])
        col = np.where((hd & (e < .022))[:, None], col * 1.0 + .10, col)   # folded paper edge
        return col.astype(F), n
    mats = [dict(color='#ffffff', spec=.04, rough=.7, sss=.1)] * 3
    bg = (K.from_lch(.92, .05, 75), K.from_lch(.85, .085, 68))
    return D.supersample(lambda n: D.render(scene, mats, n, eye=(-5.6, 3.6, 9.4), look=(0, -.55, 0), fov=20.5, bg=bg, floor=-2.24, tex=tex, key=(-.15, .95, .8)))
