"""FaceSpec -> drawable anatomy at any proportion.

`Fig` re-stages a measured face on a differently shaped head. The hair is
carried along in polar coordinates relative to the head outline, so somebody's
real fringe still lands correctly on a round chibi head or a square robot."""
from __future__ import annotations

import numpy as np

from . import color as K
from . import geom as G
from .analyze import PY, SKULL_TOP, FaceSpec

TH = np.radians(np.arange(0, 360, 2))


class Pal:
    """Working palette derived from the spec; every tone is an OKLCH step."""
    def __init__(self, sp):
        self.skin, self.hair, self.brow, self.lips, self.eye, self.cloth = \
            sp.skin, sp.hair_color, sp.brow_color, sp.lips, sp.eye_color, sp.cloth
        self.acc = sp.accents[0]
        aL, aC, aH = K.lch(self.acc)
        if 95 < aH < 150:                       # plants: nudge khaki light back to fresh green
            self.acc = K.from_lch(aL, aC, aH + (134 - aH) * .75)
        self.acc2 = sp.accents[1] if len(sp.accents) > 1 else K.tweak(self.acc, dH=-55, dL=-.08)
        L, C, H = K.lch(self.skin)
        self.skin_d = K.from_lch(L - .075, C * 1.10 + .004, H - 7)
        self.skin_dd = K.from_lch(L - .19, C * 1.12 + .008, H - 12)
        self.skin_l = K.from_lch(min(L + .06, .96), C * .8, H + 4)
        self.blush = K.from_lch(L - .035, min(C * .75 + .055, .15), 30)
        L, C, H = K.lch(self.hair)
        self.hair_d, self.hair_l = K.from_lch(L - .07, C, H), K.from_lch(L + .1, C * 1.15, H + 4)
        self.hair_ll = K.from_lch(L + .2, C * 1.2, H + 8)
        L, C, H = K.lch(self.cloth)
        self.cloth_d, self.cloth_l = K.from_lch(L - .07, C, H), K.from_lch(L + .09, C * 1.1, H)
        self.ink = K.from_lch(.25, .03, K.lch(self.hair)[2])

    def tint(self, L=.9, C=.06, dH=0):
        return K.from_lch(L, C, K.lch(self.acc)[2] + dH)


class Fig:
    def __init__(self, sp: FaceSpec, cx=512, cy=440, s=185, round=0.0, power=2.2, w=1.0, up=1.0, down=1.0, chin=None, top=None, pose=None):
        self.sp, self.cx, self.cy, self.s = sp, cx, cy, s
        self.blink, self.talk, self.arm = getattr(pose, 'blink', False), getattr(pose, 'mouth', None), getattr(pose, 'arm', False)
        self.w, self.up, self.down = w, up, down
        c = np.array(sp.contour)
        co, si = np.abs(np.cos(TH)), np.abs(np.sin(TH))
        lo, hi = (chin or sp.chin) - PY, PY - (top or SKULL_TOP)
        b = np.where(np.sin(TH) > 0, lo, hi)
        ideal = (co ** power + (si / b) ** power) ** (-1 / power)
        self._temple = None
        self.C, self.T = c, c * (1 - round) + ideal * round
        self.pal = Pal(sp)
        self.chin_y = self.at(0, sp.chin)[1]

    # -- coordinate transforms ----------------------------------------------
    def aff(self, p):
        """Affine only: style units -> canvas."""
        p = np.atleast_2d(np.asarray(p, float))
        y = np.where(p[:, 1] > 0, p[:, 1] * self.down, p[:, 1] * self.up)
        return np.c_[self.cx + p[:, 0] * self.w * self.s, self.cy + y * self.s]

    def at(self, x, y):
        return self.aff([[x, y]])[0]

    def warp(self, p):
        """Face units on the measured head -> face units on the target head."""
        p = np.atleast_2d(np.asarray(p, float))
        th = np.arctan2(p[:, 1] - PY, p[:, 0]) % (2 * np.pi)
        r = np.hypot(p[:, 0], p[:, 1] - PY)
        k = np.interp(th, TH, self.T, period=2 * np.pi) / np.interp(th, TH, self.C, period=2 * np.pi)
        return np.c_[np.cos(th) * r * k, np.sin(th) * r * k + PY]

    def map(self, p):
        return self.aff(self.warp(p))

    # -- anatomy -------------------------------------------------------------
    def face(self, grow=0.0, temples=True):
        r = self.T + grow
        p = self.aff(np.c_[np.cos(TH) * r, np.sin(TH) * r + PY])
        if not (temples and self.sp.hair):
            return p
        if self._temple is None:                # skin that shows between face and sideburns
            from shapely.geometry import box
            g = G.poly(p)
            for h in self.hair():
                g = g.union(G.poly(h))
            d = .20 * self.s
            lim = self.aff(np.c_[np.cos(TH) * self.T * 1.22, np.sin(TH) * self.T * 1.22 + PY])
            y0, y1 = self.at(0, -1.30)[1], self.at(0, .3)[1]
            self._temple = g.buffer(d).buffer(-d).difference(g).intersection(G.poly(lim)).intersection(box(-999, y0, 2999, y1)).buffer(.035 * self.s)
        rs = G.rings(G.poly(p).union(self._temple))
        return max(rs, key=lambda q: abs(G.area(q)))

    def hair(self, eps=0.04, sharp=100, grow=0.0, soft=0):
        """Traced hair, redrawn with confident curves. `soft` rounds it further."""
        out = []
        for h in self.sp.hair:
            h = np.array(h)
            if soft:
                h = G.smooth(h, soft)
            p = self.map(G.confident(h, eps, sharp))
            if grow:
                rs = G.rings(G.poly(p).buffer(grow * self.s))
                p = max(rs, key=lambda q: abs(G.area(q))) if rs else p
            out.append(p)
        return out

    def scalp(self, lift=0.06, line=-0.75):
        """A plain cap of hair for styles that want a simple dome."""
        a = np.linspace(np.pi * 1.0, np.pi * 2.0, 60)
        r = np.interp(a, TH, self.T) + lift
        return self.aff(np.c_[np.cos(a) * r, np.sin(a) * r + PY])

    def ear(self, k, size=1.0):
        """-> (cx, cy, rx, ry, rot) or None when the ear is covered by hair."""
        e = self.sp.ears[k]
        if e['out'] <= 0:
            return None
        sx = -1 if k == 'L' else 1
        y = max((e['top'] + e['bottom']) / 2, 0.12)
        out = np.clip(e['out'], 0.12, 0.24) * size
        r = float(np.interp(np.arctan2(y - PY, sx) % (2 * np.pi), TH, self.T, period=2 * np.pi))
        c = self.at(sx * (r + out * 0.12), y)
        ry = np.clip((e['bottom'] - e['top']) / 2, 0.24, 0.34) * size
        return c[0], c[1], out * self.s * self.w * 1.05, ry * self.s * (self.up + self.down) / 2, sx * 8

    def eye(self, k, lift=0.0, spread=1.0):
        e = self.sp.eyes[k]
        x, y = self.at(e['x'] * spread, e['y'] - lift)
        return x, y, e['w'] * self.s * self.w, e['h'] * self.s

    def brow(self, k, lift=0.0, spread=1.0, thick=1.0):
        b = self.sp.brows[k]
        # comfort: relax the inner ends so nobody looks stern
        p = np.array(b['line']) * [spread, 1] - [0, lift] - np.c_[np.zeros(5), [0, 0, .003, .016, .03]]
        return G.spline(self.aff(p), 8), max(b['t'], 0.06) * self.s * thick

    def mouth(self):
        """-> x, y, half width on canvas."""
        m = self.sp.mouth
        x, y = self.at(0, m['y'])
        return x, y, m['w'] / 2 * self.s * self.w

    def lips(self, x, y, w, h, curve=0.25, n=26):
        """Mouth outline: the resting smile, or the speaking shape of the current pose."""
        return viseme(self.talk, x, y, w, h)[0] if self.talk else grin(x, y, w, h, curve, n)

    def beard(self, lift=0.0):
        """Facial hair as canvas polygons (may be empty). The mouth keeps a clear window.
        `lift` follows styles that draw the mouth higher than measured."""
        from shapely.ops import unary_union
        b = self.sp.beard
        if not b:
            return []
        m, ch, base = self.sp.mouth, self.sp.chin, self.sp.nose['y']
        my, w = m['y'] - lift, min(m['w'] / 2, .44)
        up = min(base - lift + .10, my - .13)
        tache = G.spline([(0, up + .02), (w * .45, up), (w * .95, my - .06), (w * 1.22, my + .07), (w * .85, my + .03), (w * .4, my - .045),
                          (0, my - .055), (-w * .4, my - .045), (-w * .85, my + .03), (-w * 1.22, my + .07), (-w * .95, my - .06), (-w * .45, up)], 10, True)
        parts = [G.poly(self.aff(tache))]
        if b['kind'] != 'moustache':
            face = G.poly(self.face(grow=.035 if b['strength'] > .5 else -.004, temples=False))
            if b['kind'] == 'goatee':
                x = w * 1.02
                area = G.spline([(-x * 1.08, my + .02), (-x, my + .24), (-x * .72, ch - .06), (0, ch + .08), (x * .72, ch - .06), (x, my + .24), (x * 1.08, my + .02), (0, my - .02)], 12, True)
                parts.append(G.poly(self.aff(area)).intersection(face.buffer(.05 * self.s)))
            else:
                line = G.spline([(-1.5, .10), (-.93, .22), (-.80, .58), (-w * 1.25, my - .10), (0, my - .05), (w * 1.25, my - .10), (.80, .58), (.93, .22), (1.5, .10)], 14)
                area = np.vstack([line, [(1.6, ch + .5), (-1.6, ch + .5)]])
                parts.append(G.poly(self.aff(area)).intersection(face))
        g = unary_union(parts).buffer(3).buffer(-3)
        if b['kind'] != 'moustache':
            c, r = self.at(0, my + .035), np.array([w * .92 * self.w, .115]) * self.s
            g = g.difference(G.poly(G.ellipse(c[0], c[1], r[0], r[1], n=60)))
        return G.rings(g)

    @property
    def smile(self):
        return self.sp.mouth['smile']

    # -- clothes ---------------------------------------------------------------
    def bust(self, neck=0.52, slope=0.5, width=2.05, drop=0.42, bottom=1100, gap=0.0):
        """Neck, torso and collar pieces as a dict of canvas polygons."""
        sp, s = self.sp, self.s
        cy = self.chin_y
        X = lambda x: self.cx + x * s
        Y = lambda y: cy + y * s
        n = neck
        pts = lambda *a: np.array([[X(x), Y(y)] for x, y in a])
        r = dict(neck=np.vstack([pts((-n, -.9), (-n, .1)), pts((-n - .06, drop), (n + .06, drop)), pts((n, .1), (n, -.9))]))
        sh = G.bezier(pts((n + .02, drop - .1))[0], pts((n + .25, drop + .08))[0], pts((width - .5, drop + slope * .45))[0], pts((width, drop + slope + .35))[0])
        side = G.bezier(sh[-1], pts((width + .14, drop + slope + .75))[0], np.array([X(width + .2), bottom]), n=10)
        half = np.vstack([sh, side])
        flip = half * [-1, 1] + [2 * self.cx, 0]
        r['torso'] = np.vstack([half, flip[::-1]])
        v = min(max(sp.neck_v, .55), 1.0)
        if sp.outfit == 'collar':
            y0 = drop - .22
            ap = (0, y0 + .28 + v * .62)
            r['chest'] = np.vstack([G.bezier(pts((-n - .03, y0))[0], pts((-n + .02, y0 + .3))[0], pts(ap)[0]),
                                    G.bezier(pts(ap)[0], pts((n - .02, y0 + .3))[0], pts((n + .03, y0))[0])])
            fl = np.vstack([G.bezier(pts((-n + .015, y0 - .1))[0], pts((-n + .05, y0 + .3))[0], pts((-.15, y0 + .55))[0]),
                            pts((-.50, y0 + .84)),
                            G.bezier(pts((-.50, y0 + .84))[0], pts((-.82, y0 + .5))[0], pts((-n - .23, y0 + .1))[0])[1:],
                            G.bezier(pts((-n - .23, y0 + .1))[0], pts((-n - .15, y0 - .1))[0], pts((-n + .015, y0 - .1))[0])[1:-1]])
            r['flapL'], r['flapR'] = fl, fl * [-1, 1] + [2 * self.cx, 0]
            r['placket'] = pts(ap, (.02, ap[1] + 3))
            r['buttons'] = pts((-.09, ap[1] + .22), (-.09, ap[1] + .72))
        elif sp.outfit == 'vneck':
            r['chest'] = np.vstack([pts((-n - .1, drop - .12)), pts((0, drop + v * .75)), pts((n + .1, drop - .12))])
        else:
            r['chest'] = np.vstack([G.ellipse(self.cx, Y(drop - .1), (n + .1) * s, .3 * s, a0=180, a1=0, n=30)])
        r['bare'] = G.poly(r['neck']).union(G.poly(r['chest']))
        return r


# --------------------------------------------------------------------------
# Shared drawing vocabulary. Styles are free to ignore it.
# --------------------------------------------------------------------------
def draw_bust(s, fg, cloth=None, cloth_l=None, skin=None, skin_d=None, line=None, lw=0, button=None, shade=True, **kw):
    p, b = fg.pal, fg.bust(**kw)
    cloth, cloth_l, skin, skin_d = cloth or p.cloth, cloth_l or p.cloth_l, skin or p.skin, skin_d or p.skin_d
    o = dict(stroke=line, stroke_width=lw, stroke_linejoin='round', stroke_linecap='round') if line else {}
    s.path(b['torso'], cloth, **o)
    s.path(b['bare'], skin, **o)
    if shade:
        neck = G.poly(b['neck']).union(G.poly(b['chest']))
        sh = G.poly(fg.face()).buffer(1)
        from shapely.affinity import translate
        s.path(neck.intersection(translate(sh, 0, .2 * fg.s)), skin_d)
    if 'flapL' in b:
        s.line(b['placket'], line or p.cloth_d, lw or .025 * fg.s)
        for q in b['buttons']:
            s.circle(q[0], q[1], .035 * fg.s, button or p.cloth_l)
        for k in ('flapL', 'flapR'):
            s.path(b[k], cloth_l, **o)
    elif not line:
        ch = b['chest']
        s.line(ch, cloth_l, .09 * fg.s)
    return b


def draw_ears(s, fg, skin=None, inner=None, size=1.0, line=None, lw=0):
    for k in 'LR':
        e = fg.ear(k, size)
        if not e:
            continue
        o = dict(stroke=line, stroke_width=lw) if line else {}
        s.ell(*e[:4], skin or fg.pal.skin, rot=e[4], **o)
        if inner:
            sx = -1 if k == 'L' else 1
            s.ell(e[0] + sx * e[2] * .12, e[1], e[2] * .5, e[3] * .55, inner, rot=e[4])


def arc(x, y, w, h, n=24):
    """Quadratic arc; h > 0 sags like a smile, h < 0 arches like a happy eye."""
    return G.bezier((x - w, y), (x, y + 2 * h), (x + w, y), n=n)


def grin(x, y, w, h, curve=0.25, n=26):
    """Open smile: gently curved upper edge, deep lower edge."""
    a = G.bezier((x - w, y), (x, y + 2 * h * curve), (x + w, y), n=n)
    b = G.bezier((x + w, y), (x + w * .72, y + h * 1.32), (x - w * .72, y + h * 1.32), (x - w, y), n=n)
    return np.vstack([a, b[1:-1]])


# Speaking mouths. (half width, opening, corner height, teeth, tongue), sizes relative
# to the resting smile, so a small-mouthed style also speaks with a small mouth.
VISEMES = dict(
    M=(.56, .00, .0, 0, 0),        # m b p, short pauses
    S=(.80, .32, .22, .80, 0),     # s t i: teeth together
    E=(.76, .52, .24, .36, .25),   # e, most consonants
    A=(.68, .90, .34, .22, .36),   # a: wide open
    O=(.42, .72, .5, 0, .22),      # o
    U=(.27, .42, .5, 0, 0))        # u w


def viseme(v, x, y, w, h):
    """-> (outline, teeth or None, tongue or None) for a mouth whose resting smile
    has its corners at (x -/+ w, y) and is h deep. Canvas orientation, y down."""
    W, H, c, th, tg = VISEMES[v]
    r = (w + 1.4 * h) / 2
    W, H, top = W * r, H * r, y + .10 * r
    if v == 'M':
        return G.taper(arc(x, top + .12 * r, W, .15 * r), .05 * r, .05 * r, .115 * r), None, None
    if v in 'OU':
        g = G.ellipse(x, top + H / 2, W, H / 2, n=44)
    else:
        yc = top + H * c
        up = G.bezier((x - W, yc), (x - W * .55, top - H * c * .33), (x + W * .55, top - H * c * .33), (x + W, yc), n=26)
        lo = G.bezier((x + W, yc), (x + W * .92, yc + H * (1 - c) * 1.33), (x - W * .92, yc + H * (1 - c) * 1.33), (x - W, yc), n=26)
        g = np.vstack([up, lo[1:-1]])
    clip = lambda q: _biggest(G.poly(q).intersection(G.poly(g)))
    teeth = clip(G.P((x - 2 * W, top - H), (x + 2 * W, top - H), (x + 2 * W, top + H * th), (x - 2 * W, top + H * th))) if th else None
    tongue = clip(G.ellipse(x, top + H * 1.08, W * .66, H * tg * 1.3)) if tg else None
    return g, teeth, tongue


def _biggest(g):
    rs = G.rings(g) if not g.is_empty else []
    return max(rs, key=lambda q: abs(G.area(q))) if rs else None


def inside(p, dark):
    """Colour of an open mouth: on deep skin a warmer red, so small shapes stay readable.
    Never a pale outline around the lips: that is an old and ugly caricature."""
    L = K.lch(p.skin)[0]
    return K.from_lch(max(L + .07, .40), .125, 18) if L < .52 else dark


def draw_grin(s, f, x, y, w, h, curve=0.25, dark='#6d2f35', tongue='#e07a78', teeth='#fffdf8', tooth_h=0.42, line=None, lw=0):
    if f.talk:
        g, th, tg = viseme(f.talk, x, y, w, h)
        if line is None and dark == '#6d2f35':
            dark = inside(f.pal, dark)
        if f.talk == 'M':
            return s.path(g, line or dark)
        s.path(g, dark)
        if tongue and tg is not None:
            s.path(tg, tongue)
        if teeth and th is not None:
            s.path(th, teeth)
        if line:
            s.line(g, line, lw, closed=True)
        return s
    g = grin(x, y, w, h, curve)
    c = s.clip(g)
    s.path(g, dark)
    with s.group(clip_path=c):
        if tongue:
            s.ell(x, y + h * 1.12, w * .55, h * .42, tongue)
        if teeth:
            up = G.bezier((x - w, y), (x, y + 2 * h * curve), (x + w, y), n=26)
            s.path(np.vstack([up - [0, 6], up[::-1] + [0, h * tooth_h]]), teeth)
    if line:
        s.line(g, line, lw, closed=True)
    return s


def draw_glasses(s, f, lift=0.0, spread=1.0, k=1.0):
    """The person's own glasses: measured colour and weight, lenses centred on the drawn eyes."""
    g = f.sp.glasses
    if not g:
        return
    lw = (5 + 6 * g['thick']) * f.s / 165
    eyes = {q: f.eye(q, lift, spread)[:2] for q in 'LR'}
    gap = abs(eyes['R'][0] - eyes['L'][0])
    rx, ry = min(.40 * gap, .40 * f.s) * k, .30 * f.s * k
    for q, sx in (('L', -1), ('R', 1)):
        x, y = eyes[q]
        t = np.linspace(0, 2 * np.pi, 80, endpoint=False)
        lens = np.c_[x + sx * 3 + rx * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** .8, y + 4 + ry * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** .8]
        s.path(lens, g['color'] if g['dark'] else f.pal.skin_l, opacity=.58 if g['dark'] else .35)
        side = f.at(sx * 1.0, -.06)
        s.line(np.array([(x + sx * (rx + 3), y - ry * .30), side]), g['color'], lw * .9)
        s.line(lens, g['color'], lw, closed=True)
    (xl, yl), (xr, yr) = eyes['L'], eyes['R']
    s.line(G.bezier((xl + rx - 3, yl - ry * .12), ((xl + xr) / 2, (yl + yr) / 2 - ry * .55), (xr - rx + 3, yr - ry * .12), n=16), g['color'], lw)


def draw_brows(s, fg, color=None, lift=0.0, spread=1.0, thick=1.0, ends=(.45, .8)):
    for k in 'LR':
        p, t = fg.brow(k, lift, spread, thick)
        s.path(G.taper(p, t * ends[0], t * ends[1], t * 1.15), color or fg.pal.brow)


def almond(x, y, w, h, side, tilt=0.0, n=20):
    """Eye opening from measured width/height; side is -1 left / +1 right."""
    a, b = np.array([side * w / 2, 0.0]), np.array([-side * w / 2, h * .12])
    top = G.bezier(a, (side * w * .22, -h * 1.05), (-side * w * .25, -h * .95), b, n=n)
    bot = G.bezier(b, (-side * w * .2, h * .62), (side * w * .25, h * .62), a, n=n)
    p = np.vstack([top, bot[1:-1]])
    r = np.radians(-side * tilt)
    return p @ np.array([[np.cos(r), np.sin(r)], [-np.sin(r), np.cos(r)]]) + [x, y], len(top)


def draw_almond_eyes(s, fg, grow=1.35, iris=None, white='#fffdf9', lash=None, lw=9, lift=0.0, wide=1.05, tilt=.5):
    """Natural eyes: keeps the measured openness and slant, enlarged a touch."""
    p = fg.pal
    lash, iris = lash or p.ink, iris or K.tweak(p.eye, L=max(K.lch(p.eye)[0], .33))
    for k, sd in (('L', -1), ('R', 1)):
        x, y, w, h = fg.eye(k, lift)
        w, h = w * wide, max(h * grow, w * .3)
        if fg.blink:
            s.line(arc(x, y - h * .1, w * .48, -h * .3), lash, lw)
            continue
        a, n = almond(x, y, w, h, sd, fg.sp.eyes[k]['tilt'] * tilt)
        s.path(a, white)
        with s.group(clip_path=s.clip(a)):
            r = h * .62
            s.circle(x, y - h * .04, r, iris)
            s.circle(x, y - h * .04, r * .52, '#17131a')
            s.circle(x + r * .34, y - h * .04 - r * .38, r * .24, '#fff')
        s.path(G.taper(a[:n], lw * .7, lw * .5, lw * 1.3), lash)


def strands(fg, n=9, reach=(.45, .95), seed=2, spread=1.0):
    """Curves that comb the hair from the crown towards the fringe and temples."""
    if not fg.sp.hair:
        return []
    r = np.random.default_rng(seed)
    px = fg.sp.hair_part[0]
    top = min(np.array(h)[:, 1].min() for h in fg.sp.hair)
    crown = np.array([px * .55, top * .93])
    out = []
    for i, a in enumerate(np.linspace(-1, 1, n)):
        end = np.array([a * 1.22 * spread, -.12 - .95 * (1 - abs(a) ** 1.7)])
        side = np.sign(end[0] - crown[0]) or 1
        ctl = np.array([(crown[0] + end[0]) / 2 + side * .3, min(crown[1], end[1]) + .1 * (1 - abs(a))])
        c = G.bezier(crown, ctl, end, n=40)
        t0 = reach[0] + r.uniform(-.08, .08)
        t1 = reach[1] + r.uniform(-.12, .12)
        out.append(fg.map(c[int(np.clip(t0, 0, .8) * 39):int(np.clip(t1, .3, 1) * 39) + 1]))
    return out


def shine(fg, a0=-70, a1=-20, f=.62, t=.09):
    """Highlight band following the curve of the head."""
    a = np.radians(np.linspace(a0, a1, 40))
    if not fg.sp.hair:
        return None
    h = np.array(fg.sp.hair[0])
    ht = np.arctan2(h[:, 1] - PY, h[:, 0]) % (2 * np.pi)
    hr = np.hypot(h[:, 0], h[:, 1] - PY)
    outer = np.array([hr[np.abs((ht - q + np.pi) % (2 * np.pi) - np.pi) < .07].max(initial=1.0) for q in a])
    outer = G.smooth(np.c_[outer, outer], 4, False)[:, 0]
    r = outer - (1 - f) * .75
    c = np.c_[np.cos(a) * r, np.sin(a) * r + PY]
    return G.taper(fg.map(c), fg.s * t * .3, fg.s * t * .3, fg.s * t * 1.4)
