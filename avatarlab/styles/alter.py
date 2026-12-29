"""Alter egos: something else entirely, still recognisably you."""
import numpy as np
from . import style
from .character import leaf, leafy
from .. import color as K, geom as G, raster as R
from ..figure import Fig, draw_grin, draw_brows, arc, strands
from ..svg import SVG, mask

F = np.float32


def soft_eyes(s, f, r=22, lift=-.08, spread=1.0, col=None, ry=1.18):
    for k in 'LR':
        x, y, *_ = f.eye(k, lift, spread)
        if f.blink:
            s.line(arc(x, y + 4, r * 1.4, -r * .6), col or f.pal.ink, r * .42)
        else:
            s.ell(x, y, r, r * ry, col or f.pal.ink)
            s.circle(x + r * .34, y - r * .42, r * .36, '#fff')
            s.circle(x - r * .32, y + r * .40, r * .17, '#fff', opacity=.8)


@style('bear-hood', 'Cosy Bear Hood', 'Alter egos', 'You in a plush bear onesie. Peak comfort.')
def bear_hood(c):
    f = Fig(c.spec, cy=520, s=176, round=1.0, down=.72, up=.86, power=2.2, w=1.04, pose=c)
    p, s = f.pal, SVG()
    fur, fur_d, fur_l, inn = '#b98357', '#9a6841', '#cf9d72', '#f3d9b8'
    s.rect(0, 0, 1024, 1024, s.linear([K.from_lch(.90, .05, 230), K.from_lch(.94, .035, 70)]))
    r = np.random.default_rng(2)
    for _ in range(26):
        x, y = r.uniform(0, 1024), r.uniform(0, 700)
        s.circle(x, y, r.uniform(4, 9), '#fff', opacity=.75)
    cy = f.chin_y
    suit = G.spline(G.P((300, 1060), (300, cy + 150), (380, cy + 20), (512, cy - 10), (644, cy + 20), (724, cy + 150), (724, 1060)), 14)
    s.path(suit, s.linear([fur, fur_d], y1=cy, y2=1024))
    s.ell(512, cy + 262, 122, 160, inn)
    for sx in (-1, 1):                                     # ears
        s.circle(512 + sx * 218, 252, 88, fur_d)
        s.circle(512 + sx * 214, 256, 80, fur)
        s.circle(512 + sx * 208, 264, 47, '#e9a893')
    hood = G.ellipse(512, 515, 312, 302, power=2.25, n=120)
    s.path(hood, s.radial([(0, fur_l), (.7, fur), (1, fur_d)], 470, 400, 380))
    s.path(G.ellipse(512, 545, 246, 244, power=2.25, n=120), fur_d, filter=s.blur(7), opacity=.7)
    s.path(G.ellipse(512, 548, 238, 234, power=2.25, n=120), inn)
    hole = G.ellipse(512, 552, 218, 212, power=2.3, n=120)
    s.path(hole, '#7d5236')
    with s.group(clip_path=s.clip(hole)):
        s.path(f.face(), s.radial([(0, p.skin_l), (.7, p.skin), (1, p.skin_d)], 512, 590, 250))
        for h in f.hair(.055, 98, .03):
            s.path(h + [0, 15], p.skin_d, opacity=.8)
            s.path(h, p.hair)
            with s.group(clip_path=s.clip(h)):
                for q in strands(f, 9, (.45, 1), 3):
                    s.path(G.taper(q, 1, 2, 9), p.hair_l)
        s.path(np.vstack([hole, hole[::-1] + [0, 16]]), '#000', opacity=.16)
    s.line(hole, '#e2c096', 5, closed=True)
    for sx, k in ((-1, 'L'), (1, 'R')):
        s.ell(*f.at(sx * .68, .60), 38, 25, p.blush, opacity=.75)
    draw_brows(s, f, p.hair, .06, .95, .95)
    soft_eyes(s, f, 21)
    x, y = f.at(0, .55)
    s.path(G.taper(arc(x, y, 13, 6), 4, 4, 8), p.skin_dd)
    x, y, w = f.mouth()
    draw_grin(s, f, x, y - 24, w * .72, 42, .2)
    for sx in (-1, 1):                                     # hood face
        s.ell(512 + sx * 72, 262, 14, 17, '#3a2519')
        s.circle(512 + sx * 72 + 4, 256, 5, '#fff')
    s.ell(512, 286, 36, 25, inn)
    s.ell(512, 278, 16, 11, '#3a2519')
    for sx in (-1, 1):                                     # paws on the belly
        if c.hide == ('L' if sx < 0 else 'R'):
            continue
        s.ell(512 + sx * 128, cy + 170, 54, 47, fur_l, rot=sx * -20)
        for j in (-1, 0, 1):
            s.line(G.P((512 + sx * 100 + j * 3, cy + 168 + j * 16), (512 + sx * 84 + j * 3, cy + 166 + j * 18)), fur_d, 6)
    im = R.flat(s.png())
    fz = R.noise(1024, 3, 3, 2, .8, 2)                     # plush nap everywhere but the face
    m = R.clamp(mask(hood) - mask(G.ellipse(512, 548, 238, 234, power=2.25)) + mask(G.poly(suit).difference(G.poly(hood))) * .8)
    return R.clamp(im * (1 + fz * m * .035)[..., None])


@style('leaf-sprite', 'Garden Sprite', 'Alter egos', 'Grown from the plants in your background: leafy hair in your own hairstyle.')
def leaf_sprite(c):
    f = Fig(c.spec, cy=500, s=196, round=1.0, down=.70, up=.92, power=2.15, w=1.03, pose=c)
    p, s = f.pal, SVG()
    g = lambda L, C=.15, d=0: p.tint(L, C, d)
    s.rect(0, 0, 1024, 1024, s.radial([K.from_lch(.965, .04, 100), K.from_lch(.89, .075, 92)], 512, 430, 720))
    r = np.random.default_rng(3)
    for _ in range(34):
        x, y = r.uniform(0, 1024, 2)
        s.circle(x, y, r.uniform(3, 8), '#fff', opacity=.8)
    cy = f.chin_y
    skin = K.from_lch(.93, .055, 112) if leafy(p.acc) else K.from_lch(.94, .045, K.lch(p.acc)[2])
    skin_d = K.tweak(skin, dL=-.07, c=1.4)
    # terracotta pot, soil and little leaf arms
    for sx in (-1, 1):
        if c.hide == ('L' if sx < 0 else 'R'):
            continue
        s.path(leaf(512 + sx * 78, cy + 78, 176, -28 if sx > 0 else 208, .30), g(.70), stroke=g(.56), stroke_width=5)
        a = np.radians(-28 if sx > 0 else 208)
        s.line(G.P((512 + sx * 80, cy + 78), (512 + sx * 78 + 140 * np.cos(a), cy + 78 + 140 * np.sin(a))), g(.86, .1), 4)
    s.path(G.P((452, cy - 40), (572, cy - 40), (600, cy + 130), (424, cy + 130)), skin_d)
    s.path(G.P((372, cy + 128), (652, cy + 128), (616, 960), (408, 960)), s.linear(['#c96f43', '#e39162', '#c4673c'], 372, 0, 652, 0), stroke='#c96f43', stroke_width=14, stroke_linejoin='round')
    s.rect(346, cy + 96, 332, 58, s.linear(['#d37a4c', '#f0a377', '#cc7044'], 346, 0, 678, 0), 16)
    s.ell(512, 986, 200, 15, '#000', opacity=.10)

    def ruffle(x, y, L, a, w, sd):
        """Lettuce leaf: wavy margin, pale rib."""
        q = leaf(0, 0, L, 0, w)
        t = np.linspace(0, 1, len(q))
        k = np.sin(np.pi * np.clip(np.abs(q[:, 0]) / L, 0, 1)) ** .5
        d = np.gradient(q, axis=0)
        nn = np.c_[-d[:, 1], d[:, 0]] / np.maximum(np.hypot(*d.T), 1e-6)[:, None]
        q = G.resample(q, 120, True)
        d = np.roll(q, -1, 0) - np.roll(q, 1, 0)
        nn = np.c_[-d[:, 1], d[:, 0]] / np.maximum(np.hypot(*d.T), 1e-6)[:, None]
        k = np.clip(q[:, 0] / L * 1.6, 0, 1)
        q = q + nn * (np.sin(np.arange(120) * .62 + sd) * 7.5 * k)[:, None]
        e = np.radians(a)
        M = np.array([[np.cos(e), np.sin(e)], [-np.sin(e), np.cos(e)]])
        return G.smooth(q, .8) @ M + [x, y], np.array([[0, 0], [L * .8, 0]]) @ M + [x, y]
    hair = f.hair(.05, 100, .02)
    base = f.at(c.spec.hair_part[0] * .4, -1.05)

    def put(x, y, L, a, w, col, sd):
        q, rib = ruffle(x, y, L, a, w, sd)
        s.path(q, col, stroke=K.tweak(col, dL=-.12), stroke_width=4.5, stroke_linejoin='round')
        s.path(G.taper(rib, 9, 2, 5), K.tweak(col, dL=.13, c=.7))
        for t in (.35, .55, .72):
            o = rib[0] + (rib[1] - rib[0]) * t
            for sd_ in (-1, 1):
                e = np.radians(a + sd_ * 42)
                s.line(G.P(o, o + L * .15 * np.array([np.cos(e), np.sin(e)])), K.tweak(col, dL=.10, c=.75), 3)
    for i, a in enumerate(np.linspace(-188, 8, 11)):      # back leaves sized by the real hair outline
        e = np.radians(a)
        rr = 236
        if hair:
            q = hair[0] - base
            t = np.arctan2(q[:, 1], q[:, 0])
            rr = np.hypot(*q.T)[np.abs((t - e + np.pi) % (2 * np.pi) - np.pi) < .2].max(initial=170)
        put(base[0], base[1] + 40, np.clip(rr + 78, 210, 330), a, .40, g((.62, .69, .58)[i % 3], .15, (0, 6, -8)[i % 3]), i)
    s.path(f.face(), s.radial([(0, K.tweak(skin, dL=.03)), (.75, skin), (1, skin_d)], 512, 570, 300))
    if hair:                                               # your fringe, cut from a leaf
        h = hair[0]
        s.path(h, s.linear([g(.80, .15), g(.66, .16)], y1=h[:, 1].min(), y2=h[:, 1].max()), stroke=g(.55, .14), stroke_width=5, stroke_linejoin='round')
        with s.group(clip_path=s.clip(h)):
            for q in strands(f, 11, (.1, 1), 3):
                s.path(G.taper(q, 6, 2, 5), g(.90, .10))
    for i, a in enumerate((-128, -58, -92)):               # sprout on top
        put(*f.at(c.spec.hair_part[0] * .4, -1.55 / .92 * .95), (112, 118, 146)[i], a, .42, g((.76, .72, .82)[i], .16), i + 3)
    draw_brows(s, f, g(.44, .11), .13, .95, 1.05)
    soft_eyes(s, f, 26, -.10, 1.0, '#2c2a1c')
    for sx in (-1, 1):
        s.ell(*f.at(sx * .70, .60), 40, 25, '#f59a86', opacity=.7)
    x, y, w = f.mouth()
    draw_grin(s, f, x, y - 26, w * .70, 44, .18)
    return s


@style('cat-self', 'Cat You', 'Alter egos', 'A cat with your hair as its markings, your brows and your grin.')
def cat_self(c):
    f = Fig(c.spec, cy=500, s=196, round=1.0, down=.70, up=.80, power=2.3, w=1.16, pose=c)
    p, s = f.pal, SVG()
    L, C, H = K.lch(p.hair)
    fur = K.from_lch(.90, .045, 72)
    fur_d, mark = K.from_lch(.82, .065, 65), p.hair_l if L < .45 else p.hair
    s.rect(0, 0, 1024, 1024, K.from_lch(.80, .095, 300))
    s.circle(512, 520, 412, K.from_lch(.87, .065, 305))
    cy = f.chin_y
    s.path(G.spline(G.P((742, 1040), (850, 900), (842, 740), (900, 690)), 16), 'none', closed=False, stroke=mark, stroke_width=54, stroke_linecap='round')
    s.path(G.spline(G.P((330, 1060), (346, cy + 120), (420, cy + 6), (512, cy - 30), (604, cy + 6), (678, cy + 120), (694, 1060)), 14), fur)
    s.ell(512, cy + 200, 104, 150, '#fffaf0')
    for sx in (-1, 1):                                     # polo collar, as in the photo
        s.path(G.P((512, cy + 74), (512 + sx * 136, cy - 14), (512 + sx * 176, cy + 60), (512 + sx * 92, cy + 134)), p.cloth, stroke=p.cloth, stroke_width=12, stroke_linejoin='round')
        s.path(G.P((512 + sx * 6, cy + 76), (512 + sx * 140, cy + 2), (512 + sx * 160, cy + 56), (512 + sx * 88, cy + 118)), p.cloth_l)
    s.circle(512, cy + 96, 23, '#f7c948')
    s.line(G.P((512, cy + 98), (512, cy + 112)), '#8a6416', 6)
    for sx in (-1, 1):                                     # ears
        a, b_, t = f.at(sx * .98, -.42), f.at(sx * .30, -1.12), f.at(sx * .98, -1.92)
        ear = np.vstack([G.bezier(a, (a[0] + sx * 20, (a[1] + t[1]) / 2), t), G.bezier(t, (t[0] - sx * 60, t[1] + 40), b_)])
        s.path(ear, mark, stroke=mark, stroke_width=26, stroke_linejoin='round')
        q = (ear - ear.mean(0)) * .60 + ear.mean(0) + [0, 14]
        s.path(q, '#f2a6a0', stroke='#f2a6a0', stroke_width=12, stroke_linejoin='round')
    face = f.face(temples=False)
    s.path(face, s.radial([(0, '#fffaf1'), (.65, fur), (1, fur_d)], 512, 620, 330))
    with s.group(clip_path=s.clip(face)):
        for h in f.hair(.055, 98, .02):
            s.path(h, mark)
        for sx in (-1, 1):                                 # cheek stripes
            for j in range(2):
                q = f.at(sx * 1.05, .42 + j * .24)
                s.path(G.taper(G.P(q, (q[0] - sx * (74 - j * 12), q[1] + 7)), 24, 5), mark)
    x, y = f.at(0, .66)
    for sx in (-1, 1):
        s.ell(x + sx * 40, y + 30, 56, 44, '#fffdf8')
    soft_eyes(s, f, 33, -.10, 1.10, '#33271f', 1.12)
    if not c.blink:
        for k in 'LR':
            ex, ey, *_ = f.eye(k, -.10, 1.10)
            s.path(G.ellipse(ex, ey + 10, 25, 22, a0=15, a1=165), K.from_lch(.72, .13, K.lch(p.acc)[2]), opacity=.85)
    draw_brows(s, f, K.tweak(p.hair, dL=-.02), .16, 1.0, .9)
    s.path(G.spline(G.P((x - 25, y - 13), (x, y - 18), (x + 25, y - 13), (x, y + 13)), 8, True), '#e77f83')
    s.ell(x - 7, y - 9, 7, 4, '#fff', opacity=.7)
    if c.mouth:
        draw_grin(s, f, x, y + 30, 40, 40, dark='#7c3038', teeth=None)
    elif c.spec.mouth['smile'] > .2:
        draw_grin(s, f, x, y + 28, 50, 42, .05, tooth_h=.0, teeth=None, dark='#7c3038')
        for sx in (-1, 1):
            s.path(G.P((x + sx * 34, y + 27), (x + sx * 20, y + 30), (x + sx * 25, y + 47)), '#fff')
    s.line(np.vstack([G.bezier((x - 66, y + 24), (x - 34, y + 50), (x, y + 24)), G.bezier((x, y + 24), (x + 34, y + 50), (x + 66, y + 24))]), '#4a342c', 8)
    s.line(G.P((x, y + 10), (x, y + 26)), '#4a342c', 7)
    for sx in (-1, 1):
        s.ell(*f.at(sx * .74, .66), 36, 23, '#f4a79c', opacity=.6)
        for j in range(3):
            s.path(G.taper(G.bezier((x + sx * 92, y + 14 + j * 15), (x + sx * 170, y - 4 + j * 22), (x + sx * 246, y - 8 + j * 33)), 5, 1), '#fffaf2')
    for sx in (-1, 1):                                     # paws
        if c.hide == ('L' if sx < 0 else 'R'):
            continue
        s.ell(512 + sx * 98, 996, 74, 50, '#fffaf1')
        for j in (-1, 0, 1):
            s.line(G.P((512 + sx * 98 + j * 24, 986), (512 + sx * 98 + j * 25, 1008)), fur_d, 6)
    return s


@style('robot', 'Friendly Robot', 'Alter egos', 'Screen-faced helper bot with your fringe as a head plate.')
def robot(c):
    f = Fig(c.spec, cy=492, s=196, round=1.0, down=.66, up=.84, power=4.2, w=1.10, pose=c)
    p, s = f.pal, SVG()
    sh, sh_d, sh_l, led = '#eef1f5', '#c3ccd9', '#ffffff', K.from_lch(.88, .17, K.lch(p.acc)[2])
    s.rect(0, 0, 1024, 1024, s.linear([K.from_lch(.78, .10, 215), K.from_lch(.66, .12, 245)]))
    s.circle(512, 480, 400, '#fff', opacity=.10)
    s.circle(512, 480, 310, '#fff', opacity=.10)
    cy = f.chin_y
    s.rect(462, cy - 6, 100, 90, '#7d8899', 10)
    for i in range(3):
        s.rect(456, cy + 14 + i * 20, 112, 9, '#5c6677', 4)
    for sx in (-1, 1):                                     # arms
        if c.hide == ('L' if sx < 0 else 'R'):
            continue
        q = G.bezier((512 + sx * 200, cy + 160), (512 + sx * 300, cy + 190), (512 + sx * 292, cy + 310))
        s.line(q, '#5c6677', 46)
        s.line(q, '#7d8899', 30, stroke_dasharray='5 15', stroke_linecap='butt')
    body = np.vstack([G.ellipse(512, 1010, 224, 1010 - cy - 66, a0=180, a1=360, n=80, power=3.2)])
    s.path(body, s.linear([sh_l, sh, sh_d], 300, 0, 740, 0))
    if c.spec.outfit == 'collar':
        for sx in (-1, 1):
            s.path(G.P((512 + sx * 4, cy + 128), (512 + sx * 84, cy + 62), (512 + sx * 128, cy + 92), (512 + sx * 82, cy + 162)), p.cloth, stroke=p.cloth, stroke_width=12, stroke_linejoin='round')
    s.circle(512, cy + 206, 31, '#dfe5ee', stroke=sh_d, stroke_width=6)
    s.circle(512, cy + 206, 19, led)
    s.circle(505, cy + 199, 6, '#fff', opacity=.8)
    for k, sx in (('L', -1), ('R', 1)):                    # ear dials
        x, y = f.at(sx * 1.06, .10)
        s.rect(x - 38, y - 62, 76, 124, '#7d8899', 26)
        s.rect(x - 25 + sx * 12, y - 44, 50, 88, led, 20)
    ax, ay = f.at(c.spec.hair_part[0] * .5, -1.55)
    s.line(G.P((ax, ay + 60), (ax, ay - 64)), '#5c6677', 13)
    s.circle(ax, ay - 76, 27, led)
    s.circle(ax, ay - 76, 44, led, opacity=.28)
    s.circle(ax - 8, ay - 84, 8, '#fff', opacity=.85)
    face = f.face(.06, temples=False)
    s.path(face, s.linear([sh_l, sh, sh_d], 280, 200, 760, 800))
    a, b_ = f.at(-.86, -.44), f.at(.86, 1.36)
    s.rect(a[0], a[1], b_[0] - a[0], b_[1] - a[1], '#1b2233', 74)
    s.rect(a[0] + 9, a[1] + 9, b_[0] - a[0] - 18, b_[1] - a[1] - 18, s.linear(['#26304a', '#151b2a'], y1=a[1], y2=b_[1]), 66)
    hs = [G.poly(h).intersection(G.poly(f.face(.07, temples=False))) for h in f.hair(.075, 100, .05)]
    for h in hs:                                           # head plate in your hairstyle
        s.path(h, p.cloth, filter=s.shadow(0, 8, 8, '#0b1020', .45))
        s.path(h.buffer(-9), s.linear([K.tweak(p.hair, dL=.14, C=.02, H=270), K.tweak(p.hair, dL=.02, C=.03, H=270)], y1=200, y2=560))
    glow = s.blur(9)
    for op, fl in ((.6, glow), (1, None)):
        with s.group(opacity=op, **({'filter': fl} if fl else {})):
            for k in 'LR':
                x, y, *_ = f.eye(k, -.18, .92)
                if c.blink:
                    s.line(arc(x, y + 8, 38, -20), led, 15)
                else:
                    s.rect(x - 25, y - 36, 50, 72, led, 24)
            x, y, w = f.mouth()
            if c.mouth or c.spec.mouth['smile'] > .2:
                s.path(f.lips(x, y - 18, w * .72, 44, .1), led, stroke=led, stroke_width=10, stroke_linejoin='round')
            else:
                s.line(G.P((x - 40, y), (x + 40, y)), led, 14)
    if not c.blink:
        for k in 'LR':
            x, y, *_ = f.eye(k, -.18, .92)
            s.circle(x + 8, y - 16, 8, '#fff', opacity=.9)
    for sx in (-1, 1):
        q = f.at(sx * .62, .74)
        for j in range(3):
            s.circle(q[0] - 15 + j * 15, q[1], 5.5, '#ff8d9a', opacity=.95)
    s.path(np.vstack([[a[0] + 40, b_[1] - 30], [a[0] + 150, a[1] + 20], [a[0] + 210, a[1] + 20], [a[0] + 100, b_[1] - 30]]), '#fff', opacity=.05)
    return s
