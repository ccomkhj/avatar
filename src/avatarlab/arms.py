"""The pointing arm, drawn in every style's own material.

One hand shape, described once in arm units, is laid out horizontally on the
1024 canvas (elbow left, fingertip right). Each style paints it its own way and
returns it as a cut-out RGBA sprite; `PLACE` says where the shoulder sits and at
which angles it points. The player only ever rotates and slides that sprite."""
from __future__ import annotations

import cv2
import numpy as np

from . import color as K
from . import geom as G
from . import raster as R
from . import sdf as D
from .figure import Pal
from .svg import SVG, mask

F = np.float32
X0, Y0 = 110, 512                                         # elbow on the sprite canvas


# ---------------------------------------------------------------- the shape
def arm_shape(H=104, L=390, fat=1.0, x0=X0, y0=Y0, cap=False):
    """-> dict of shapely pieces. H = thickness of the fist, L = elbow to wrist."""
    from shapely.geometry import LineString, Point
    from shapely.ops import unary_union
    P = lambda x, y: (x0 + L + x * H, y0 + y * H)
    tube = lambda a, b, r: LineString([P(*a), P(*b)]).buffer(r * H * fat)
    sleeve = G.poly(np.vstack([G.bezier((x0 - 30, y0 - .60 * H), (x0 + L * .5, y0 - .56 * H), (x0 + L, y0 - .45 * H)),
                               G.bezier((x0 + L, y0 + .45 * H), (x0 + L * .5, y0 + .62 * H), (x0 - 30, y0 + .60 * H))]))
    if cap:                                                # a shoulder that shows has to be round
        sleeve = sleeve.intersection(G.poly(G.P((x0, 0), (1024, 0), (1024, 1024), (x0, 1024)))).union(Point(x0, y0).buffer(.60 * H))
    cuff = G.poly(G.P(P(-.24, -.50), P(.10, -.48), P(.10, .48), P(-.24, .50))).buffer(.05 * H)
    palm = G.poly(G.spline(G.P(P(-.10, -.31), P(.30, -.42), P(.75, -.47), P(1.02, -.44), P(1.12, -.10), P(1.10, .30), P(.86, .50), P(.42, .46), P(-.10, .32)), 8, True))
    index = tube((.85, -.29), (1.98, -.27), .165)
    curled = [tube((.80, .05), (1.20, .05), .145), tube((.78, .28), (1.15, .28), .135), tube((.74, .47), (1.03, .47), .115)]
    thumb = tube((.40, -.10), (.86, .06), .135)
    hand = unary_union([palm, index, *curled]).buffer(.03 * H).buffer(-.03 * H)
    w = .032 * H * max(fat, .9)
    fold = lambda *q: G.poly(G.taper(G.bezier(*[P(*a) for a in q]), w, w, w * 2))
    folds = unary_union([fold((.78, -.115), (1.05, -.105), (1.30, -.115)), fold((1.02, .17), (1.18, .185), (1.31, .165)), fold((.96, .385), (1.08, .40), (1.24, .375)),
                         fold((.40, -.245), (.78, -.18), (.97, -.02)), fold((.97, -.02), (1.02, .19), (.84, .20)), fold((.84, .20), (.66, .16), (.52, .08))]).intersection(hand)
    nail = G.poly(G.ellipse(*P(2.02, -.31), .085 * H, .06 * H))
    return dict(sleeve=sleeve, cuff=cuff, hand=hand, folds=folds, nail=nail, thumb=thumb, all=unary_union([sleeve, cuff, hand]))


def arm_parts(p, **kw):
    """The arm under the piece names the material styles already know."""
    a = arm_shape(**kw)
    return [('torso', a['sleeve'], p.cloth), ('face', a['hand'], p.skin), ('flapL', a['cuff'], p.cloth_l), ('nose', a['folds'], p.skin_dd)]


def cut(im, grow=0, shadow=(0, 7, 8, .28), soft=0.8):
    """Cut the arm out of a rendered picture and give it a soft shadow."""
    a = R.blur(mask(arm_shape()['all'].buffer(grow)), soft)
    return lift(np.dstack([im[..., :3], a]), *shadow)


def lift(im, dx=0, dy=7, s=8, op=.28, col='#1a1014'):
    if not op:
        return im
    a = im[..., 3]
    sh = R.shadow(a, dx, dy, s) * op
    out = a + sh * (1 - a)
    rgb = (im[..., :3] * a[..., None] + R.rgb(col) * (sh * (1 - a))[..., None]) / np.maximum(out, 1e-4)[..., None]
    return np.dstack([rgb, out]).astype(F)


# ---------------------------------------------------------------- drawn styles
def flat(p, line=None, lw=0, sleeve=None, cuff=None, hand=None, fold=None, nail=None, shade=None, shadow=0, rim=None, fold_w=0, **kw):
    """Plain vector arm; `shade` darkens the lower half, `rim` = (colour, width, start) of a sticker edge."""
    a, s = arm_shape(**kw), SVG()
    o = dict(stroke=line, stroke_width=lw, stroke_linejoin='round') if line else {}
    if rim:
        s.path(a['all'].buffer(rim[1]).intersection(G.poly(G.P((X0 + rim[2], 0), (1024, 0), (1024, 1024), (X0 + rim[2], 1024)))), rim[0])
    s.path(a['sleeve'], sleeve or p.cloth, **o)
    s.path(a['hand'], hand or p.skin, **o)
    if shade:
        H, y = kw.get('H', 104), Y0
        with s.group(clip_path=s.clip(a['hand'])):
            s.rect(0, y + .20 * H, 1024, H, shade, opacity=.45)
    if fold != 'none':
        s.path(a['folds'].buffer(fold_w), fold or line or p.skin_dd)
    if nail:
        s.path(a['nail'], nail, opacity=.8)
    if cuff != 'none':
        s.path(a['cuff'], cuff or p.cloth_l, **o)
    im = s.png().astype(F)
    return lift(im, op=shadow) if shadow else im


def glossy(p, H=104):
    a, s = arm_shape(H=H), SVG()
    s.path(a['sleeve'], s.linear([p.cloth_l, p.cloth_d], y1=Y0 - H * .5, y2=Y0 + H * .5))
    s.path(a['hand'], s.linear([(0, p.skin_l), (.45, p.skin), (1, p.skin_d)], y1=Y0 - H * .55, y2=Y0 + H * .55))
    with s.group(clip_path=s.clip(a['hand'])):
        s.path(a['folds'].buffer(3), p.skin_dd, opacity=.55, filter=s.blur(4))
    s.path(a['folds'], p.skin_dd, opacity=.7)
    s.path(a['nail'], '#fff', opacity=.45)
    s.path(a['cuff'], s.linear([K.tweak(p.cloth_l, dL=.10), p.cloth_l], y1=Y0 - H * .5, y2=Y0 + H * .5), filter=s.shadow(2, 4, 5, '#000', .3))
    return lift(s.png().astype(F), op=.25)


def blocks(p):
    """Bauhaus: bar, half disc, bar."""
    s = SVG()
    s.rect(X0 - 30, Y0 - 52, 390, 104, p.cloth)
    s.rect(X0 - 30, Y0, 390, 52, K.tweak(p.cloth, dL=.12))
    s.rect(X0 + 360, Y0 - 58, 26, 116, '#f2b134')
    s.path(np.vstack([G.P((X0 + 386, Y0 - 50)), G.ellipse(X0 + 440, Y0, 62, 50, a0=-90, a1=90), G.P((X0 + 386, Y0 + 50))]), p.skin)
    s.path(np.vstack([G.P((X0 + 386, Y0)), G.ellipse(X0 + 440, Y0, 62, 50, a0=0, a1=90), G.P((X0 + 386, Y0 + 50))]), p.skin_d)
    s.path(np.vstack([G.P((X0 + 440, Y0 - 50)), G.ellipse(X0 + 586, Y0 - 32, 18, 18, a0=-90, a1=90), G.P((X0 + 440, Y0 - 14))]), '#e4572e')
    return s.png().astype(F)


def layered(p):
    a, s = arm_shape(), SVG()
    sh = lambda d=7, b=8, o=.4: s.shadow(0, d, b, '#1a1206', o)
    s.path(a['sleeve'], p.cloth, filter=sh())
    s.path(a['hand'], p.skin, filter=sh())
    s.path(a['thumb'].buffer(-1), K.tweak(p.skin, dL=.02), filter=sh(3, 4, .35))
    s.path(a['folds'].difference(a['thumb'].buffer(5)), p.skin_dd, opacity=.7)
    s.path(a['cuff'], p.cloth_l, filter=sh(4, 5, .4))
    im = s.png().astype(F)
    return np.dstack([R.paper(im[..., :3], .013, 5), im[..., 3]])


def halftone(p):
    from .styles.comic import tone
    ln = '#15131c'
    a, im = arm_shape(), flat(p, ln, 11, sleeve='#2a7de1', cuff='#ffd23f', hand='#ffffff', fold=ln, fold_w=1)
    skin = mask(a['hand']) * (im[..., :3].min(-1) > .95)
    warm = K.from_lch(np.clip(K.lch(p.skin)[0] + .10, .6, .95), .085, 62)
    rgb = R.over(im[..., :3], warm, skin)
    y = np.mgrid[0:1024, 0:1024][0].astype(F)
    rgb = R.over(rgb, K.from_lch(K.lch(p.skin)[0] - .10, .15, 40), tone(1024, 15, 45, R.clamp((y - Y0 + 40) / 200) * .7 + .06) * skin)
    return np.dstack([rgb, im[..., 3]])


def screentone(p):
    from .styles.comic import tone
    im = flat(p, '#111', 6, sleeve='#fff', cuff='#fff', hand='#fff', fold='#111')
    a = arm_shape()
    t = tone(1024, 11, 45, np.full((1024, 1024), .58, F)) * mask(a['sleeve'].difference(a['cuff']).buffer(-2))
    t = np.maximum(t, tone(1024, 9, 45, np.full((1024, 1024), .24, F)) * mask(a['hand'].intersection(G.poly(G.P((0, Y0 + 14), (1024, Y0 + 14), (1024, 800), (0, 800))))))
    return np.dstack([im[..., :3] * (1 - t[..., None]), im[..., 3]])


def grain(im, amt=.045):
    n = R.noise(1024, 1.6, 1) * .75
    return np.dstack([R.clamp(im[..., :3] * (1 + n[..., None] * amt)), im[..., 3]])


def pixels(p, L=11, way='right'):
    """On the 32 grid, one sprite per direction: rotated pixels would look broken."""
    g = np.zeros((32, 32), int)
    pal = [None, '#241a26', p.skin, p.skin_d, p.cloth, p.cloth_l]
    if way == 'right':                                     # forearm from the lower left, finger to the right
        for i in range(9):                                 # sleeve steps up one pixel every three
            y = 32 - i // 3
            g[y - 3:y + 3, 6 + i] = 4
        g[27:32, 15:17] = 5
        g[27:32, 17:21] = 2
        g[27:29, 21:26] = 2
        g[31, 17:21] = 3
        g[29, 19:21] = 3
    elif way == 'upright':
        for i in range(4):
            g[31 - i, 21 + i // 2:26 + i // 2] = 4
        g[26:28, 23:28] = 5
        g[22:26, 24:28] = 2
        for i in range(4):
            g[21 - i, 26 + i:28 + i] = 2
        g[22:26, 24] = 3
        g[24, 25:27] = 3
    else:
        g[27:32, 25:30] = 4
        g[25:27, 25:30] = 5
        g[21:25, 25:30] = 2
        g[16:21, 26:28] = 2
        g[21:25, 29] = 3
        g[22, 27:29] = 3
    fig = g > 0
    out = cv2.dilate(fig.astype(np.uint8), np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)) > 0
    g[out & ~fig] = 1
    lut = np.stack([[0, 0, 0]] + [R.rgb(q) for q in pal[1:]])
    im = np.dstack([lut[g], out.astype(F)])
    return np.repeat(np.repeat(im, 32, 0), 32, 1).astype(F)


def neon_arm(warm, cool):
    """Glass tubing in front of a dark backing, so the sign behind does not shine through."""
    a = arm_shape()
    light, core, sh = np.zeros((1024, 1024, 3), F), np.zeros((1024, 1024, 3), F), np.zeros((1024, 1024), F)
    for col, items in ((cool, [a['sleeve'].difference(a['cuff'].buffer(8)), a['cuff']]), (warm, [a['hand'].difference(a['cuff'].buffer(9)).buffer(-2)])):
        s = SVG()
        for g in items:
            s.path(g, 'none', stroke='#fff', stroke_width=11, stroke_linejoin='round')
        if col == warm:
            s.path(a['folds'].buffer(2.5), '#fff')
        m = s.png()[..., 3].astype(F)
        rgb = K.to_linear(R.rgb(col)).astype(F)
        inner = R.clamp(R.blur(m, 2.2) * 1.7 - .75)
        core = core * (1 - m[..., None]) + m[..., None] * (rgb + inner[..., None] * .95)
        light += (R.blur(m, 10)[..., None] * .55 + R.blur(m, 30)[..., None] * .7) * rgb
        sh = np.maximum(sh, m)
    back = R.blur(mask(a['all'].buffer(5)), 2)
    out = np.broadcast_to(K.to_linear(R.rgb('#1d141b')).astype(F), light.shape) + light * .55
    out = out * (1 - sh[..., None]) + core * sh[..., None] + np.stack([R.blur(core[..., i] * sh, 7) for i in range(3)], -1) * .34
    rgb = K.to_srgb(1 - np.exp(-np.clip(out, 0, None) * 1.35)).astype(F)
    return np.dstack([rgb, np.maximum(back * .94, sh)])


def glove(ink='#191512'):
    """Rubber-hose arm: a black tube and a white glove."""
    a, s = arm_shape(H=96, L=300, fat=1.12), SVG()
    o = dict(stroke=ink, stroke_width=11, stroke_linejoin='round')
    s.line(G.P((X0, Y0), (X0 + 300, Y0)), ink, 32)
    s.path(a['hand'], '#fffaf0', **o)
    s.path(a['folds'].buffer(2), ink)
    s.path(a['cuff'], '#fffaf0', **o)
    im = s.png().astype(F)
    return np.dstack([R.clamp(R.blur(im[..., :3], .9) + R.noise(1024, 1.5, 2)[..., None] * .035), im[..., 3]])


def metal(p):
    """Robot: ribbed hose, white shell hand, glowing fingertip."""
    a, s = arm_shape(H=96, L=250, fat=1.06), SVG()
    led = K.from_lch(.88, .17, K.lch(p.acc)[2])
    q = G.P((X0, Y0), (X0 + 240, Y0))
    s.line(q, '#5c6677', 46)
    s.line(q, '#7d8899', 30, stroke_dasharray='5 15', stroke_linecap='butt')
    s.path(a['hand'], s.linear(['#ffffff', '#eef1f5', '#c3ccd9'], y1=Y0 - 50, y2=Y0 + 50), stroke='#aeb9c8', stroke_width=4)
    s.path(a['folds'], '#8a96a8')
    x = X0 + 250 + 96 * 1.5
    s.rect(x, Y0 - 45, 7, 36, '#8a96a8')
    s.circle(X0 + 250 + 96 * 2.02, Y0 - 26, 11, led)
    s.path(a['cuff'], '#7d8899')
    return lift(s.png().astype(F), op=.25)


def sprout(p):
    """Garden Sprite: a stem, a leaf cuff and a pale green hand."""
    from .styles.character import leaf, leafy
    g = lambda L, C=.15: p.tint(L, C)
    skin = K.from_lch(.93, .055, 112) if leafy(p.acc) else K.from_lch(.94, .045, K.lch(p.acc)[2])
    a, s = arm_shape(H=74, L=170, fat=1.05), SVG()
    s.line(G.P((X0, Y0), (X0 + 180, Y0)), g(.56), 31)
    s.line(G.P((X0, Y0), (X0 + 180, Y0)), g(.74), 22)
    s.path(a['hand'], skin, stroke=g(.56), stroke_width=5, stroke_linejoin='round')
    s.path(a['folds'], g(.56))
    for ang in (150, 210, 180):
        s.path(leaf(X0 + 196, Y0, 84, ang, .42), g(.70 if ang != 180 else .78), stroke=g(.56), stroke_width=5, stroke_linejoin='round')
    return s.png().astype(F)


def paw(col, dark, line_w=0, sleeve=None, H=100, L=240, pad=None):
    """Cat: a round paw with one toe out."""
    a, s = arm_shape(H=H, L=L, fat=1.22, cap=True), SVG()
    s.path(a['sleeve'].union(a['hand']).buffer(8).buffer(-4), sleeve or col, stroke=dark, stroke_width=line_w or 5, stroke_linejoin='round')
    s.path(a['folds'], dark)
    s.path(a['nail'].buffer(4), pad or dark, opacity=.9)
    return lift(s.png().astype(F), op=.18)


def furry(p):
    """Bear hood: plush sleeve, your own hand."""
    im = flat(p, sleeve='#b98357', cuff='#cf9d72', shade=p.skin_d, H=92, L=330)
    m = mask(arm_shape(H=92, L=330)['sleeve'])
    return lift(np.dstack([R.clamp(im[..., :3] * (1 + R.noise(1024, 3, 3, 2, .8, 2) * m * .035)[..., None]), im[..., 3]]), op=.25)


# ---------------------------------------------------------------- painted from pixels
def arm_photo(c):
    """A softly lit arm in the person's colours, standing in for photo pixels."""
    p, a = Pal(c.spec), arm_shape()
    hand, sl = mask(a['hand'].difference(a['cuff'])).astype(F), mask(a['sleeve'].union(a['cuff'])).astype(F)
    im = np.zeros((1024, 1024, 3), F)
    y = np.mgrid[0:1024, 0:1024][0].astype(F)
    for m, g, lo, hi in ((sl, a['sleeve'], p.cloth_d, K.tweak(p.cloth, dL=.10)), (hand, a['hand'], p.skin_dd, p.skin_l)):
        h = R.blur(R.dome(mask(g), 48), 7)
        t = np.clip(.62 + (R.normals(h, 1.0) @ np.array([-.25, -.85, .2], F)) * .62, 0, 1)
        t = t * .85 + .15 * R.clamp(1 - (y - Y0 + 60) / 130)
        im = R.over(im, R.rgb(lo) * (1 - t[..., None]) + R.rgb(hi) * t[..., None], m)
    im = R.over(im, p.skin_dd, R.blur(mask(a['folds'].buffer(1.5)), 1.5) * .9)
    im = R.over(im, p.cloth_l, mask(a['cuff']) * .7)
    z = np.zeros((1024, 1024), F)
    im = R.over(R.canvas(p.skin_d), im, R.blur(mask(a['all'].buffer(3)), 1))
    return im.astype(F), dict(hair=z, skin=hand, body=z, cloth=sl, person=np.maximum(hand, sl)), np.zeros((478, 2), F)


# ---------------------------------------------------------------- modelled in 3D
def solid(p, mats, tex=None, kind='round', H=104, L=390, **kw):
    """Arm as solids. World units = pixels / 100, seen straight on. mats: sleeve, hand, cuff."""
    h, l = H / 100, L / 100
    x0, w = (X0 - 512) / 100, (X0 - 512 + L) / 100
    P = lambda x, y, z=0: (w + x * h, -y * h, z * h)

    def scene(q):
        s = D.Scene(q)
        if kind == 'box':
            s.add(D.rbox(q, (x0 + l / 2 - .15, 0, 0), (l / 2 + .15, .5 * h, .5 * h), .03), 0)
            s.add(D.rbox(q, P(.05, 0), (.10 * h, .56 * h, .56 * h), .03), 2)
            s.add(D.rbox(q, P(.62, 0), (.50 * h, .46 * h, .46 * h), .03), 1)
            s.add(D.rbox(q, P(1.55, -.27), (.50 * h, .17 * h, .17 * h), .03), 1)
            return s.d, s.m
        s.add(D.capsule(q, (x0 - .3, 0, 0), P(-.12, 0), .56 * h, .44 * h), 0)
        c = np.abs(q[:, 0] - (w - .06 * h)) - .13 * h
        s.add(D.smax(np.hypot(q[:, 1], q[:, 2]) - .53 * h, c, .06 * h), 2)
        d = D.smin(D.ellipsoid(q, P(.62, .02), (.60 * h, .47 * h, .40 * h)), D.capsule(q, P(0, 0), P(.4, 0), .30 * h, .34 * h), .15 * h)
        d = D.smin(d, D.capsule(q, P(.85, -.28, .02), P(1.98, -.27, .02), .185 * h, .155 * h), .07 * h)
        for x, y, r in ((1.16, .05, .150), (1.12, .29, .140), (1.02, .48, .118)):
            d = D.smin(d, D.capsule(q, P(.75, y, .20), P(x, y, .20), r * h * 1.1), .025 * h)
        d = D.smin(d, D.capsule(q, P(.36, -.12, .30), P(.92, .08, .38), .15 * h, .14 * h), .03 * h)
        s.add(d, 1)
        return s.d, s.m
    size = 512 if D.DRAFT else 1024
    return lift(D.render(scene, mats, size, eye=(0, 0, 40), look=(0, 0, 0), fov=2 * np.degrees(np.arctan(5.12 / 40)), tex=tex, alpha=True, **kw), op=.25)


def _up(im):
    return im if im.shape[0] == 1024 else cv2.resize(im, (1024, 1024), interpolation=cv2.INTER_CUBIC)


def _solids(sid, p):
    tw = K.tweak
    if sid == 'clay':
        r = np.random.default_rng(3)
        W, ph = r.normal(size=(7, 3)) * 3.6, r.uniform(0, 6, 7)

        def tex(q, n, m, base):
            g = sum(np.cos(q @ w.astype(F) + a)[:, None] * w.astype(F) for w, a in zip(W, ph)) * .0085
            n = n + g
            return base, n / np.linalg.norm(n, axis=1, keepdims=True)
        return solid(p, [dict(color=tw(p.cloth, dL=.05), spec=.07, rough=.6), dict(color=p.skin, spec=.10, rough=.55, sss=.35), dict(color=p.cloth_l, spec=.07, rough=.6)], tex)
    if sid == 'vinyl':
        return solid(p, [dict(color=tw(p.cloth, dL=.03), spec=.5, rough=.2, reflect=.12), dict(color=p.skin, spec=.45, rough=.22, sss=.25, reflect=.10), dict(color=p.cloth_l, spec=.5, rough=.2, reflect=.12)], H=112, L=190)
    if sid == 'amigurumi':
        def tex(q, n, m, base):                            # stitches run around the arm
            rows = 9.0
            sl = q[:, 0] * rows
            v = sl - np.floor(sl)
            u = np.arctan2(q[:, 1], q[:, 2]) / (2 * np.pi) * 22 + .5 * (np.floor(sl) % 2)
            u = u - np.floor(u)
            g = v - .55 * (1 - np.abs(u - .5) * 2) + .28
            n = n.copy()
            n[:, 0] -= np.sin(g * 2 * np.pi) * .30
            return base * (.60 + .22 * (1 + np.cos(g * 2 * np.pi)))[:, None], (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(F)
        w = dict(spec=.03, rough=.8, sss=.4)
        return solid(p, [dict(color=tw(p.cloth, dL=.10, c=1.4), **w), dict(color=p.skin_l, **w), dict(color=tw(p.cloth, dL=.24, c=1.4), **w)], tex, H=112, L=190, exposure=1.08)
    if sid == 'peg-doll':
        wood = K.mix(p.skin_l, '#e9c79a', .45)

        def tex(q, n, m, base):
            g = ((np.hypot(q[:, 1] + .9, q[:, 2] + .7) * 9 + .25 * np.sin(q[:, 0] * 1.3)) % 1) ** 3 * .45
            return base * (1 - g[:, None] * .45), n
        k = dict(spec=.16, rough=.35, sss=.2)
        return solid(p, [dict(color=tw(p.cloth, dL=.07, c=1.5), **k), dict(color=wood, **k), dict(color=p.tint(.86, .11), **k)], tex, H=84, L=150)
    if sid == 'foil-balloon':
        W = np.random.default_rng(4).normal(size=(6, 3)).astype(F) * [7, 7, 3]

        def tex(q, n, m, base):
            n = n + sum(np.cos(q @ w + i)[:, None] * w for i, w in enumerate(W.astype(F))) * .0032 * (1.25 - np.abs(n[:, 2:3]))
            return base, (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(F)
        k = dict(spec=.8, rough=.13, reflect=.62)
        return solid(p, [dict(color=tw(p.cloth, dL=.12, c=2.2), **k), dict(color=tw(p.skin, dL=.04, c=1.15), **k), dict(color=tw(p.cloth_l, dL=.16, c=2.0), **k)], tex, H=112, ambient=.55)
    k = dict(spec=.04, rough=.7, sss=.1)
    return solid(p, [dict(color=tw(p.cloth, dL=.05), **k), dict(color=p.skin, **k), dict(color=p.cloth_l, **k)], kind='box', H=96, L=150, key=(-.15, .95, .8))


# ---------------------------------------------------------------- who gets what
CUT = {'embroidery': 0, 'felt': 1, 'stained-glass': 5, 'mosaic': -1, 'icing': 27, 'enamel-pin': 7, 'watercolour': 1, 'woodblock': 3, 'pencil': 1, 'linocut': 6,
       'topographic': 0, 'confetti': 0, 'gouache': 1, 'riso': 0, 'screenprint': 9, 'engraving': 0, 'low-poly': 0}
PIXEL_WAYS = ('right', 'upright', 'up')


def sprite(c, sid, way='right'):
    """-> RGBA float 1024 x 1024 with the arm lying flat, fingertip to the right."""
    from .styles import REGISTRY, Ctx
    p = Pal(c.spec)
    if sid in CUT:
        im, _ = REGISTRY[sid].render(Ctx(c.spec, c.photo, arm=True))
        im = cut(im, CUT[sid], (0, 7, 8, 0 if sid in ('riso', 'engraving', 'linocut', 'woodblock', 'screenprint', 'topographic', 'stained-glass') else .28))
        return im
    if sid in ('clay', 'vinyl', 'amigurumi', 'peg-doll', 'foil-balloon', 'paper-cube'):
        return _up(_solids(sid, p))
    ink = '#1b1a1e'
    ln = K.from_lch(.27, .05, 40)
    small = K.tweak(p.hair, L=.24, c=1.2)
    return {
        'soft-flat': lambda: flat(p, shade=p.skin_d, shadow=.2),
        'toy-gloss': lambda: glossy(p),
        'faceless': lambda: flat(p, fold=K.mix(p.skin, p.skin_dd, .55), shadow=.14),
        'storybook': lambda: grain(flat(p, H=92, shadow=.12)),
        'ink-doodle': lambda: flat(p, ink, 13, sleeve='#fff', cuff=ink, hand='#fff', fold=ink, fold_w=1.5),
        'bauhaus': lambda: blocks(p),
        'paper-cut': lambda: layered(p),
        'chibi': lambda: flat(p, small, 9, H=62, L=112, fat=1.12, fold_w=.6, cap=True, rim=('#fff', 15, 42)),
        'app-icon': lambda: lift(flat(p, H=190, L=250, hand=p.skin_l, shade=p.skin), 0, 10, 16, .55, p.skin_dd),
        'walker': lambda: flat(p, H=46, L=190, sleeve=K.tweak(p.cloth, dL=.05), cap=True),
        'anime-film': lambda: flat(p, ln, 4.5, hand=p.skin_l, shade=p.skin_d, fold=ln, nail='#fff'),
        'manga': lambda: screentone(p),
        'rubber-hose': lambda: glove(),
        'pop-art': lambda: halftone(p),
        'saturday': lambda: flat(p, '#2a1d2e', 12, fat=1.1, sleeve=K.tweak(p.cloth, dL=.06, c=1.6), cuff=K.tweak(p.cloth_l, dL=.1, c=1.6), fold='#2a1d2e', fold_w=1.5),
        'pixel': lambda: pixels(p, way=way),
        'neon': lambda: REGISTRY['neon'].fn(Ctx(c.spec, c.photo, arm=True)),
        'one-line': lambda: flat(p, '#23202a', 8.5, sleeve='#f3efe8', cuff='none', hand='#f3efe8', fold='#23202a', fold_w=1),
        'bear-hood': lambda: furry(p),
        'leaf-sprite': lambda: sprout(p),
        'cat-self': lambda: paw(K.from_lch(.90, .045, 72), K.from_lch(.72, .065, 65), pad='#f2a6a0'),
        'robot': lambda: metal(p),
    }[sid]()
