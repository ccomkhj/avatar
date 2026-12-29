"""Clean vector characters: calm, readable, built to work at 32 px."""
import numpy as np

from .. import color as K
from .. import geom as G
from .. import raster as R
from ..figure import Fig, arc, draw_brows, draw_bust, draw_ears, draw_glasses, draw_grin, inside, shine, strands, viseme
from ..svg import SVG
from . import style


def leaf(x, y, r, ang, w=.42):
    """Simple leaf pointing along ang (degrees)."""
    a = G.bezier((0, 0), (r * .45, -r * w * 1.3), (r, 0), n=20)
    b = G.bezier((r, 0), (r * .45, r * w * 1.3), (0, 0), n=20)
    p = np.vstack([a, b[1:-1]])
    t = np.radians(ang)
    return p @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) + [x, y]


def leafy(c):
    """Is the scene accent plant-like? Used to pick props that fit the photo."""
    return 95 < K.lch(c)[2] < 165


@style('soft-flat', 'Soft Flat', 'Clean characters', 'Calm flat shapes, one light source. The safe everyday avatar.')
def soft_flat(c):
    f = Fig(c.spec, cy=462, s=178, round=.35, down=.93, pose=c)
    p, s = f.pal, SVG()
    s.rect(0, 0, 1024, 1024, p.tint(.91, .055))
    s.circle(512, 500, 400, p.tint(.84, .09))
    draw_bust(s, f)
    draw_ears(s, f, inner=p.skin_d)
    face = f.face()
    s.path(face, p.skin)
    with s.group(clip_path=s.clip(face)):
        half = np.vstack([[512 - 30, 0], f.at(-.10, -.2), f.at(-.14, .62), f.at(-.02, .70), f.at(-.05, 2), [0, 1024], [0, 0]])
        s.path(half, p.skin_d, opacity=.38)
        for h in f.hair():
            s.path(h + [0, 20], p.skin_d, opacity=.8)
        for sx in (-1, 1):
            s.ell(*f.at(sx * .62, .56), 40, 27, p.blush, opacity=.55)
    for h in f.hair():
        s.path(h, p.hair)
        with s.group(clip_path=s.clip(h)):
            for q in strands(f, 8, (.42, .92)):
                s.path(G.taper(q, 2, 2, 11), p.hair_l, opacity=.75)
    draw_brows(s, f, thick=1.1)
    for k in 'LR':
        x, y, w, h = f.eye(k)
        if c.blink:
            s.line(arc(x, y, 26, -9), p.ink, 9)
        else:
            s.ell(x, y, 15, 19, p.ink)
            s.circle(x + 5, y - 7, 5, '#fff')
    x, y = f.at(.02, .6)
    s.line(G.bezier((x - 17, y - 4), (x, y + 14), (x + 19, y - 6)), p.skin_dd, 8)
    x, y, w = f.mouth()
    draw_grin(s, f, x, y - 22, w * .92, 52)
    return s


@style('toy-gloss', 'Glossy Toy', 'Clean characters', 'Rounded 3D-emoji feel: soft gradients, big friendly eyes.')
def toy_gloss(c):
    f = Fig(c.spec, cy=520, s=205, round=.72, down=.80, power=2.3, pose=c)
    p, s = f.pal, SVG()
    s.rect(0, 0, 1024, 1024, s.linear([K.from_lch(.93, .04, 255), K.from_lch(.80, .085, 275)]))
    bl, bl2 = s.blur(26), s.blur(9)
    b = f.bust(drop=.24, width=1.45, neck=.42, slope=.42)
    s.path(b['neck'], p.skin_d)
    s.path(b['torso'], s.linear([p.cloth_l, p.cloth_d], y1=840, y2=1024))
    s.path(b['chest'], s.linear([p.skin_dd, p.skin_d], y1=830, y2=940))
    for k in ('flapL', 'flapR'):
        if k in b:
            s.path(b[k], K.tweak(p.cloth_l, dL=.05), filter=s.shadow(0, 6, 7, '#000', .3))
    for k in 'LR':
        e = f.ear(k, 1.15)
        if e:
            s.ell(*e[:4], s.radial([p.skin_l, p.skin, p.skin_d], e[0], e[1] - 20, e[3] * 1.2), rot=e[4])
            s.ell(e[0], e[1] + 4, e[2] * .5, e[3] * .5, p.skin_dd, rot=e[4], opacity=.5, filter=bl2)
    face = f.face()
    s.path(face, s.radial([(0, p.skin_l), (.55, p.skin), (1, p.skin_d)], 500, 560, 330, 460, 470))
    with s.group(clip_path=s.clip(face)):
        for h in f.hair():
            s.path(h + [0, 26], p.skin_dd, opacity=.55, filter=s.blur(13))
        for sx in (-1, 1):
            s.ell(*f.at(sx * .62, .62), 66, 44, p.blush, opacity=.6, filter=bl)
        s.ell(*f.at(0, 1.62), 150, 34, p.skin_dd, opacity=.35, filter=bl)
    for h in f.hair(.05, 95, .035, soft=2):
        s.path(h, s.radial([(0, p.hair_ll), (.45, p.hair_l), (1, p.hair_d)], 560, 220, 420, 590, 190))
        with s.group(clip_path=s.clip(h)):
            for q in strands(f, 11, (.4, .98)):
                s.path(G.taper(q, 2, 2, 12), p.hair_d, opacity=.55, filter=s.blur(3))
            sh = shine(f, -78, -28, .66, .17)
            if sh is not None:
                s.path(sh, '#fff', opacity=.32, filter=s.blur(10))
    draw_brows(s, f, lift=.13, thick=1.45, ends=(.6, .8))
    for k, sx in (('L', -1), ('R', 1)):
        x, y, w, h = f.eye(k, 0, 1.02)
        if c.blink:
            s.line(arc(x, y + 6, 44, -17), p.ink, 13)
            continue
        rx, ry = 43, 45
        e = np.vstack([G.ellipse(x, y, rx, ry * .92, a0=180, a1=360, n=40, power=2.2), G.ellipse(x, y, rx, ry * .84, a0=0, a1=180, n=40, power=2.2)])
        s.path(e, '#fff')
        with s.group(clip_path=s.clip(e)):
            s.circle(x - sx * 2, y - 1, 40, s.radial([K.tweak(p.eye, L=.52, C=.10, H=58), K.tweak(p.eye, L=.27, C=.05)], x, y + 26, 48))
            s.circle(x - sx * 2, y - 3, 23, '#120e14')
            s.circle(x + 12, y - 16, 12, '#fff')
            s.circle(x - 14, y + 16, 6, '#fff', opacity=.75)
            s.ell(x, y - ry, rx * 1.15, 20, '#000', opacity=.25, filter=s.blur(6))
        s.path(G.taper(G.ellipse(x, y, rx, ry * .92, a0=190, a1=350, n=30, power=2.2), 6, 6, 13), p.ink)
    x, y = f.at(0, .60)
    s.ell(x, y, 40, 28, s.radial([(0, p.skin_l), (1, p.skin, 0)], x, y - 6, 40))
    s.path(G.taper(G.bezier((x - 26, y + 16), (x, y + 34), (x + 26, y + 16)), 3, 3, 10), p.skin_dd, opacity=.75)
    x, y, w = f.mouth()
    draw_grin(s, f, x, y - 14, w * .98, 62, .3)
    s.line(G.bezier((x - 34, y + 64), (x, y + 74), (x + 34, y + 64)), p.skin_dd, 7, opacity=.5)
    return s


@style('faceless', 'Quiet Silhouette', 'Clean characters', 'Barely-there features, tone on tone: hair, ears and collar do the talking.')
def faceless(c):
    f = Fig(c.spec, cy=455, s=182, round=.25, pose=c)
    p, s = f.pal, SVG()
    s.rect(0, 0, 1024, 1024, K.from_lch(.93, .022, 80))
    s.path(G.ellipse(512, 1024, 430, 830, a0=180, a1=360, n=80), p.tint(.80, .085))
    draw_bust(s, f)
    draw_ears(s, f, skin=p.skin)
    face = f.face()
    s.path(face, p.skin)
    with s.group(clip_path=s.clip(face)):
        for h in f.hair(.06):
            s.path(h + [16, 26], p.skin_d, opacity=.75)
    for h in f.hair(.06):
        s.path(h, p.hair)
    tone = K.mix(p.skin, p.skin_dd, .55)
    for k in 'LR':
        x, y, *_ = f.eye(k)
        s.line(arc(x, y, 25, -9), tone, 9) if c.blink else s.ell(x, y, 15, 17, tone)
    x, y, w = f.mouth()
    if c.mouth:
        draw_grin(s, f, x, y - 24, w * .75, 44, dark=p.skin_dd, tongue=tone, teeth=p.skin_l)
    else:
        s.line(arc(x, y - 22, w * .55, 15), tone, 9)
    return s


def sprig(s, p, sx, greens, r):
    """One plant beside the head. Which plant grows there depends on the main colour found behind the person."""
    L, C, H = K.lch(p.acc)
    kind = 'olive' if C < .045 else 'leaf' if 95 <= H < 175 else 'berry' if 45 <= H < 95 else 'bell' if 175 <= H < 325 else 'blossom'
    stem = G.bezier((512 + sx * 330, 1040), (512 + sx * 470, 640), (512 + sx * 350, 250), n=60)
    if kind == 'leaf':
        s.line(stem, greens[2], 8)
        for i in range(6, 58, 6):
            for sd in (-1, 1):
                s.path(leaf(*stem[i], 100 - i * .8, -90 + sd * 52 + sx * 5, .36), greens[r.integers(4)])
        s.path(leaf(*stem[-1], 70, -95, .36), greens[1])
        return
    sage = [K.from_lch(q, .055, 135) for q in (.60, .68, .75)]
    s.line(stem, sage[0], 7)
    petal, deep = p.tint(.74, .115), p.tint(.60, .125)
    for n, i in enumerate(range(6, 58, 5)):
        q, sd, z = stem[i], (-1) ** n, 1 - i / 130
        if kind == 'olive':
            for sd in (-1, 1):
                s.path(leaf(*q, 104 * z, -90 + sd * 34 + sx * 5, .20), sage[r.integers(3)])
            if n % 3 == 1:
                s.ell(q[0] + 22, q[1] + 20, 11, 15, deep, rot=-14)
            continue
        s.path(leaf(*q, 84 * z, -90 - sd * 50, .30), sage[r.integers(3)])
        e = q + np.array([sd * 58, -34]) * z
        s.line(G.bezier(q, (q[0] + sd * 34 * z, q[1] - 4), e, n=10), sage[0], 5)
        if kind == 'berry':
            for a, b, w in ((0, 0, 17), (sd * 22, 20, 14), (-sd * 6, 28, 13)):
                s.circle(e[0] + a * z, e[1] + b * z, w * z, deep if w == 14 else petal)
        elif kind == 'bell':
            s.path(G.spline([e + np.array(v) * z for v in ((0, -6), (15, 6), (17, 24), (25, 38), (8, 33), (0, 41), (-8, 33), (-25, 38), (-17, 24), (-15, 6))], 6, True),
                   (petal, deep)[n % 2])
        else:
            for a in np.radians(np.arange(0, 360, 72) + n * 20):
                s.circle(e[0] + np.cos(a) * 15 * z, e[1] + np.sin(a) * 15 * z, 13 * z, petal)
            s.circle(*e, 8 * z, deep)
    s.path(leaf(*stem[-1], 62, -95, .30), sage[1])


@style('storybook', 'Nordic Storybook', 'Clean characters', 'Dot eyes, rosy cheeks and printed grain, like a picture-book page.')
def storybook(c):
    f = Fig(c.spec, cy=500, s=165, round=.42, down=.80, power=2.15, w=1.08, pose=c)
    p, s = f.pal, SVG()
    bg = K.from_lch(.93, .03, 82)
    s.rect(0, 0, 1024, 1024, bg)
    r = np.random.default_rng(5)
    greens = [p.tint(.68, .10), p.tint(.76, .10), p.tint(.60, .085, 14), p.tint(.82, .08)]
    for sx in (-1, 1):                                   # two sprigs frame the head
        sprig(s, p, sx, greens, r)
    b = f.bust(drop=.16, slope=.34, width=1.25, neck=.33)
    s.path(b['neck'], p.skin_d)
    s.path(b['torso'], p.cloth)
    s.path(b['chest'], p.skin_d)
    for k in ('flapL', 'flapR'):
        if k in b:
            s.path(b[k], p.cloth_l)
    draw_ears(s, f, inner=p.skin_d, size=1.1)
    s.path(f.face(), p.skin)
    for sx in (-1, 1):
        s.circle(*f.at(sx * .60, .52), 42, p.blush, opacity=.62)
    for q in f.beard(.13):
        s.path(q, c.spec.beard['color'], opacity=.30 + .70 * c.spec.beard['strength'])
    for h in f.hair(.07, 90, .02):
        s.path(h, p.hair)
        with s.group(clip_path=s.clip(h)):
            for q in strands(f, 10, (.35, .97)):
                s.line(q, p.hair_l, 4, opacity=.85)
    draw_brows(s, f, lift=.08, thick=.9)
    deep = 2.5 if K.lch(p.skin)[0] < .52 else 0
    for k in 'LR':
        x, y, *_ = f.eye(k, -.06, .93)
        e = c.spec.eyes[k]
        tall = np.clip(12.5 + 26 * (e['h'] / e['w'] - .32), 10, 16.5)       # wide open or narrow, still a dot
        s.line(arc(x, y, 17, -8), '#120c0c' if deep else p.ink, 8 + deep) if c.blink else s.ell(x, y, np.clip(12.5 + 30 * (e['w'] - .40), 10.5, 14) + deep, tall + deep, '#120c0c' if deep else p.ink)
        if deep and not c.blink:                                             # dark eyes on deep skin need a catchlight to be seen
            s.circle(x + 4.5, y - 5.5, 4.2, '#fff6ea')
    n = c.spec.nose                                                      # the measured nose: how long, how wide
    x, y = f.at(0, np.clip(n['y'] - .19, .34, .62))
    v = np.clip(22 + 75 * (n['w'] - .50), 13, 36)
    s.path(G.taper(G.bezier((x - 4, y - 20), (x + v, y + 10), (x - 6, y + 12)), 6, 6), p.skin_dd)
    draw_glasses(s, f, -.06, .93)
    x, y, w = f.mouth()
    if c.mouth:
        draw_grin(s, f, x, y - 28, w * .68, 42, dark=inside(p, '#6d2f35'), line=K.tweak(p.lips, dL=-.12), lw=5)
    else:
        s.line(arc(x, y - 30, w * .62, 13 + 15 * np.clip(f.smile, 0, 1)), K.tweak(p.lips, dL=-.12), 9)
    im = R.flat(s.png())
    n = R.noise(1024, 1.6, 1) * .75 + R.noise(1024, 90, 2) * .12
    speck = R.clamp(R.noise(1024, 2.2, 9) - 1.9)[..., None]
    return R.clamp(im * (1 + n[..., None] * .045) + speck * .16)


@style('ink-doodle', 'Ink Doodle', 'Clean characters', 'Loose black pen on white with one spot colour. Great in documents.')
def ink_doodle(c):
    f = Fig(c.spec, cy=440, s=180, round=.3, down=.95, pose=c)
    p, s = f.pal, SVG()
    ink, w = '#1b1a1e', 13
    s.rect(0, 0, 1024, 1024, '#ffffff')
    s.path(G.wobble(G.ellipse(560, 520, 372, 360, n=120), 9, 14, 4), p.tint(.88, .12))
    o = lambda q, sd=0: G.wobble(G.resample(q, 160, True), 2.2, 7, sd)
    b = f.bust()
    s.path(b['neck'], '#fff', stroke=ink, stroke_width=w)
    s.path(o(b['torso']), '#fff', stroke=ink, stroke_width=w, stroke_linejoin='round')
    s.path(b['chest'], '#fff')
    ch = b['chest']
    s.line(ch, ink, w)
    if 'flapL' in b:
        s.line(b['placket'], ink, w * .8)
        for q in b['buttons']:
            s.circle(*q, 6, ink)
        for i, k in enumerate(('flapL', 'flapR')):
            s.path(o(b[k], i), ink, stroke=ink, stroke_width=w, stroke_linejoin='round')
    for k, sx in (('L', -1), ('R', 1)):
        e = f.ear(k, 1.05)
        if e:
            s.ell(*e[:4], '#fff', rot=e[4], stroke=ink, stroke_width=w)
            s.line(G.bezier((e[0] + sx * 6, e[1] - 22), (e[0] - sx * 14, e[1]), (e[0] + sx * 2, e[1] + 22)), ink, 7)
    s.path(o(f.face(), 2), '#fff', stroke=ink, stroke_width=w)
    for i, h in enumerate(f.hair(.035, 105, .01)):
        s.path(h, ink, stroke=ink, stroke_width=6, stroke_linejoin='round')
        with s.group(clip_path=s.clip(h)):
            for q in strands(f, 7, (.45, .9), 5):
                s.path(G.taper(q, 1, 1, 8), '#fff')
    draw_brows(s, f, ink, .02, thick=1.15)
    for k in 'LR':
        x, y, *_ = f.eye(k)
        s.line(arc(x, y + 6, 25, -12), ink, 11) if c.blink else s.ell(x, y, 11, 15, ink)
    x, y = f.at(.0, .3)
    s.line(G.wobble(G.bezier((x + 4, y - 18), (x - 34, y + 66), (x + 16, y + 58)), 1, 4, 1, False), ink, 10)
    x, y, w0 = f.mouth()
    draw_grin(s, f, x, y - 24, w0 * .95, 52, .22, dark=ink, tongue=None, tooth_h=.62, line=ink, lw=11)
    for sx in (-1, 1):
        q = f.at(sx * .6, .95)
        s.line(G.bezier((q[0], q[1] - 40), (q[0] + sx * 13, q[1] - 24), (q[0] + sx * 6, q[1] - 4)), ink, 8)
    return s


@style('bauhaus', 'Bauhaus Blocks', 'Clean characters', 'You, reduced to circles, quarters and bars. Reads like a logo.')
def bauhaus(c):
    sp = c.spec
    f = Fig(sp)
    p, s = f.pal, SVG()
    cream, red, _blue, yel = '#f3ead7', '#e4572e', '#1f4e79', '#f2b134'
    acc = p.tint(.74, .13)
    s.rect(0, 0, 1024, 1024, cream)
    s.rect(512, 0, 512, 1024, acc)
    s.circle(160, 170, 90, yel)
    X0, X1, top, eye, chin = 292, 732, 250, 470, 760
    w = X1 - X0
    s.path(G.P((512, 760), (110, 1024), (512, 1024)), p.cloth)            # torso: two triangles
    s.path(G.P((512, 760), (914, 1024), (512, 1024)), K.tweak(p.cloth, dL=.12))
    s.rect(432, 690, 160, 170, p.skin_d)
    s.path(G.P((432, 860), (592, 860), (512, 960)), p.skin_d)
    if sp.outfit == 'collar':
        s.path(G.P((400, 812), (512, 940), (392, 960)), yel)
        s.path(G.P((624, 812), (512, 940), (632, 960)), red)
    for k, x in (('L', X0), ('R', X1)):
        if sp.ears[k]['out'] > 0:
            s.circle(x, 520, 50, red if k == 'L' else p.skin_d)
    jaw = np.clip((np.array(sp.contour)[25] - .95) * 1.0, 0, .4)
    r = w / 2
    s.path(np.vstack([G.P((X0, top + 60), (512, top + 60)), G.ellipse(512, chin - r * .98, r, r, a0=90, a1=180, n=40, power=2 + jaw)]), p.skin)
    s.path(np.vstack([G.P((X1, top + 60), (512, top + 60)), G.ellipse(512, chin - r * .98, r, r, a0=90, a1=0, n=40, power=2 + jaw)]), p.skin_d)
    # hair: quarter discs that open where the real fringe opens
    px = 512 + np.clip(sp.hair_part[0], -.5, .5) * r
    if sp.hair:
        hy = 402
        a, b = px - X0 + 26, X1 + 26 - px
        # one real shape, so no hairlines show between the blocks when the SVG is scaled
        from shapely.geometry import Polygon, box
        from shapely.ops import unary_union
        quarter = lambda corner, *e, **k: Polygon(np.vstack([[corner], G.ellipse(*e, n=40, **k)])).buffer(0)
        long = 260 * sp.hair_long
        rx = px - X0 - 22                                  # the parting opens exactly at the sideburn
        cut = quarter((px, hy), px, hy, rx, 106, a0=180, a1=270).union(box(px - rx, hy - 1, px, hy + 2))
        s.path(np.vstack([[px + 2, hy], G.ellipse(px + 2, hy, rx + 6, 112, a0=180, a1=270, n=40)]), p.skin)
        left = quarter((px, hy), px, hy, a, 214, a0=180, a1=270).difference(cut)
        sweep = quarter((px, hy - 214), px, hy - 214, b, 250, a0=0, a1=90)
        right = unary_union([sweep, box(X1 - 22, hy - 214, X1 + 26, hy + 90 + long)])
        right = right.difference(quarter((X1 + 30, hy - 216), px, hy, b, 214, a0=360, a1=270))
        hair = unary_union([left, right, box(X0 - 26, hy - 1, X0 + 22, hy + 89 + long), box(px - 1, hy - 214, px + 1, hy - 108)])
        for g in getattr(hair, 'geoms', [hair]):
            if g.area > 50:
                s.path(np.array(g.exterior.coords), p.hair)
    for k, x in (('L', 412), ('R', 612)):
        s.rect(x - 48, eye - 44, 96, 17, p.hair)
        if c.blink:
            s.rect(x - 30, eye + 14, 60, 12, p.hair)
        else:
            s.path(G.ellipse(x, eye + 34, 32, 32, a0=180, a1=360), p.hair) if k == 'L' else s.circle(x, eye + 14, 26, p.hair)
    s.path(G.P((512, eye + 10), (512, 588), (474, 588)), red)
    mw = 44 + sp.mouth['w'] * 58
    if c.mouth:                                            # speaking: bars, half discs and circles
        a, b = dict(M=(50, 0), S=(60, 24), E=(52, 44), A=(58, 78), O=(36, 72), U=(22, 44))[c.mouth]
        if c.mouth == 'M':
            s.rect(512 - a, 646, 2 * a, 16, p.hair)
        elif c.mouth in 'OU':
            s.path(G.ellipse(512, 632 + b / 2, a, b / 2), p.hair)
            s.path(G.ellipse(512, 632 + b / 2, a, b / 2, a0=-90, a1=90), red)
        else:
            s.path(G.ellipse(512, 632, a, b, a0=0, a1=180), '#fffaf0' if c.mouth == 'S' else p.hair)
            s.path(np.vstack([[512, 632], G.ellipse(512, 632, a, b, a0=0, a1=90)]), red)
    elif sp.mouth['smile'] > .2:
        s.path(G.ellipse(512, 628, mw, mw * .8, a0=0, a1=180), '#fffaf0')
        s.path(np.vstack([[512, 628], G.ellipse(512, 628, mw, mw * .8, a0=0, a1=90)]), red)
    else:
        s.rect(512 - mw, 640, mw * 2, 20, red)
    return s


@style('paper-cut', 'Layered Paper', 'Clean characters', 'Stacked card with real drop shadows and a leafy frame.')
def paper_cut(c):
    f = Fig(c.spec, cy=505, s=152, round=.4, down=.9, pose=c)
    p, s = f.pal, SVG()
    sh = lambda d=8, b=9, o=.33: s.shadow(0, d, b, '#1a1206', o)
    s.rect(0, 0, 1024, 1024, p.tint(.95, .035))
    from shapely.geometry import box
    plane = G.P((-60, -60), (1084, -60), (1084, 1084), (-60, 1084))
    s.rect(0, 0, 1024, 1024, p.tint(.66, .105))
    for i, (r, L, C) in enumerate([(338, .76, .10), (392, .85, .075), (446, .94, .045)]):   # nested openings, nearest last
        hole = G.wobble(G.ellipse(512, 512, r, r, n=140), 7, 9, i + 2)
        s.path([plane, hole[::-1]], p.tint(L, C), fill_rule='evenodd', filter=sh(9, 11, .3))
    clip = s.clip(G.poly(G.ellipse(512, 512, 392, n=120)).union(box(60, 0, 964, 512)))
    with s.group(clip_path=clip):
        b = f.bust(slope=.42)
        s.path(b['neck'], p.skin_d, filter=sh())
        s.path(b['torso'], p.cloth, filter=sh())
        s.path(b['chest'], p.skin_d)
        for k in ('flapL', 'flapR'):
            if k in b:
                s.path(b[k], p.cloth_l, filter=sh(6, 6, .4))
        for q in b.get('buttons', [])[:1]:
            s.circle(*q, 7, p.tint(.85, .06), filter=sh(2, 2, .4))
    for k in 'LR':
        e = f.ear(k, 1.05)
        if e:
            s.ell(*e[:4], p.skin_d, rot=e[4], filter=sh(5, 6))
    s.path(f.face(), p.skin, filter=sh(9, 10, .35))
    for sx in (-1, 1):
        s.circle(*f.at(sx * .6, .58), 28, p.blush, filter=sh(2, 2, .2))
    for h in f.hair(.05, 100, .02):
        s.path(h, p.hair, filter=sh(8, 8, .45))
        g = G.poly(h).buffer(-.10 * f.s)
        for q in G.rings(g):
            s.path(G.smooth(q, 1.5) if len(q) > 12 else q, p.hair_l, filter=sh(3, 4, .35), opacity=.9)
    for k in 'LR':
        q, t = f.brow(k, .04, thick=1.2)
        s.path(G.taper(q, t * .7, t * .8, t * 1.1), p.brow, filter=sh(2, 2, .3))
        x, y, *_ = f.eye(k)
        if c.blink:
            s.path(G.taper(arc(x, y, 22, -8), 8), p.ink)
        else:
            s.circle(x, y, 15, p.ink, filter=sh(2, 2, .3))
            s.circle(x + 5, y - 5, 4.5, '#fff')
    x, y = f.at(0, .42)
    s.path(G.P((x + 2, y - 42), (x + 20, y + 24), (x - 18, y + 24)), p.skin_d, filter=sh(3, 3, .3), stroke=p.skin_d, stroke_width=8, stroke_linejoin='round')
    x, y, w = f.mouth()
    if c.mouth:
        g, teeth, tongue = viseme(c.mouth, x, y - 18, w * .95, 44)
        s.path(g, inside(p, '#5e2830'), filter=sh(-2, 2, .4))
        for q, col in ((tongue, '#d9706c'), (teeth, '#fffdf6')):
            if q is not None:
                s.path(q, col, filter=sh(1, 1.5, .3))
    else:
        s.path(f.lips(x, y - 18, w * .95, 44), '#fffdf6', filter=sh(-2, 2, .4))
    tones = [p.tint(.74, .12), p.tint(.64, .115), p.tint(.55, .1, 10), p.tint(.82, .11)]
    r = np.random.default_rng(3)
    for i, a in enumerate(np.linspace(18, 162, 15)):
        q = np.array([512 + 455 * np.cos(np.radians(a)), 520 + 440 * np.sin(np.radians(a))])
        s.path(leaf(*q, 190 + r.uniform(-30, 30), a + 180 + r.uniform(-34, 34), .3), tones[i % 4], filter=sh(6, 7, .38))
    return R.paper(R.flat(s.png()), .013, 5)


@style('chibi', 'Chibi Sticker', 'Clean characters', 'Big head, tiny body, die-cut border. Holds something from your photo.')
def chibi(c):
    f = Fig(c.spec, cy=412, s=205, round=.95, down=.66, up=.93, power=2.35, w=1.02, pose=c)
    p, s = f.pal, SVG()
    ln, lw = K.tweak(p.hair, L=.24, c=1.2), 9
    o = dict(stroke=ln, stroke_width=lw, stroke_linejoin='round', stroke_linecap='round')
    cy = f.chin_y
    # tiny body
    s.path(G.spline(G.P((452, cy + 120), (446, cy + 225), (505, cy + 228), (512, cy + 170), (519, cy + 228), (578, cy + 225), (572, cy + 120)), 6, True), K.tweak(p.cloth, dL=.13, C=.05, H=255), **o)
    for sx in (-1, 1):
        s.path(G.ellipse(512 + sx * 40, cy + 232, 44, 22, a0=180, a1=360), '#fffdf7', **o)
    if c.hide != 'L':
        s.line(G.bezier((434, cy + 50), (384, cy + 90), (398, cy + 140)), ln, 58)
        s.line(G.bezier((434, cy + 50), (384, cy + 90), (398, cy + 140)), p.cloth, 41)
        s.circle(398, cy + 150, 21, p.skin, **o)
    s.path(np.vstack([G.bezier((440, cy - 30), (414, cy + 60), (432, cy + 160)), G.bezier((592, cy + 160), (610, cy + 60), (584, cy - 30))]), p.cloth, **o)
    s.path(G.P((474, cy - 10), (550, cy - 10), (512, cy + 62)), p.skin_d)
    for sx in (-1, 1):
        s.path(np.array([(512 + sx * 32, cy - 10), (512 + sx * 8, cy + 54), (512 + sx * 56, cy + 66), (512 + sx * 82, cy)]), p.cloth_l, **o)
    # raised hand with prop
    hx, hy = 762, cy - 18
    if c.hide != 'R':
        s.line(G.bezier((590, cy + 44), (690, cy + 96), (742, cy + 20)), ln, 58)
        s.line(G.bezier((590, cy + 44), (690, cy + 96), (742, cy + 20)), p.cloth, 41)
    if c.hide == 'R':
        pass
    elif leafy(p.acc):
        for a, r, t in ((-120, 104, .66), (-28, 100, .8), (-75, 128, .74)):
            lf = G.wobble(leaf(hx, hy + 6, r, a, .5), 3, 1.6, int(r))
            s.path(lf, p.tint(t, .16), **o)
            e = np.radians(a)
            s.line(G.P((hx, hy), (hx + r * .7 * np.cos(e), hy + r * .7 * np.sin(e))), p.tint(.9, .12), 5)
    else:
        t = np.linspace(0, 2 * np.pi, 60)
        s.path(np.c_[hx + 10 + 3.6 * 16 * np.sin(t) ** 3, hy - 60 - 3.6 * (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))], p.acc, **o)
    if c.hide != 'R':
        s.circle(hx - 8, hy + 14, 24, p.skin, **o)
    # head
    for k in 'LR':
        e = f.ear(k, 1.0)
        if e:
            s.ell(*e[:4], p.skin, rot=e[4], **o)
            s.ell(e[0], e[1], e[2] * .45, e[3] * .5, p.skin_d, rot=e[4])
    face = f.face()
    s.path(face, p.skin, **o)
    with s.group(clip_path=s.clip(face)):
        for h in f.hair(.05, 100, .02):
            s.path(h + [0, 18], p.skin_d, opacity=.8)
    for h in f.hair(.05, 100, .03):
        s.path(h, p.hair, **o)
        with s.group(clip_path=s.clip(G.poly(h).buffer(-4))):
            for q in strands(f, 9, (.5, 1), 3):
                s.path(G.taper(q, 1, 1, 9), p.hair_d)
            for a0, a1 in ((-62, -34), (-74, -68)):
                sh = shine(f, a0, a1, .68, .13)
                if sh is not None:
                    s.path(sh, p.hair_ll, opacity=.75)
    draw_brows(s, f, p.hair, lift=.19, spread=.95, thick=.95)
    for k, sx in (('L', -1), ('R', 1)):
        x, y, *_ = f.eye(k, -.13, 1.03)
        if c.blink:
            s.line(arc(x, y + 6, 40, -19), ln, 12)
        else:
            s.ell(x, y, 39, 52, ln)
            s.ell(x, y + 14, 31, 34, K.tweak(p.eye, L=.45, C=.1))
            s.ell(x, y + 2, 20, 26, '#1a1216')
            s.circle(x + 13, y - 21, 14, '#fff')
            s.circle(x - 14, y + 23, 7, '#fff')
            s.path(G.taper(G.bezier((x - sx * 30, y - 42), (x + sx * 8, y - 64), (x + sx * 50, y - 28)), 5, 4, 15), ln)
        s.ell(x + sx * 34, y + 76, 33, 18, p.blush, opacity=.8)
    x, y = 512, f.at(0, .88)[1]
    draw_grin(s, f, x, y, 44, 38, .15, tooth_h=.4, line=ln, lw=8)
    # die-cut border
    im = s.png()
    from scipy.ndimage import distance_transform_edt as edt
    a = im[..., 3]
    d = edt(a < .5)
    rim = R.clamp(24.5 - d)
    from scipy.ndimage import binary_fill_holes
    rim = R.blur(binary_fill_holes(R.blur(rim, 6) > .5).astype(np.float32), 1.1)
    bg = R.canvas(K.from_lch(.89, .065, 62))
    y, xx = np.mgrid[0:1024, 0:1024]
    dots = R.clamp(13 - np.hypot((xx + (y // 64 % 2) * 32) % 64 - 32, y % 64 - 32))
    bg = R.over(bg, K.from_lch(.935, .04, 66), dots)
    bg = R.over(bg, '#2a3320', R.shadow(rim, 0, 10, 10) * .28)
    bg = R.over(bg, '#ffffff', rim)
    return R.over(bg, im[..., :3], a)


@style('app-icon', 'Icon Buddy', 'Clean characters', 'Your face is the tile. Extreme close-up, unmistakable at 24 px.')
def app_icon(c):
    f = Fig(c.spec, cy=560, s=372, round=.6, w=1.0, up=.86, down=.8, power=3.2, pose=c)
    p, s = f.pal, SVG()
    s.rect(0, 0, 1024, 1024, s.linear([p.skin_l, p.skin]))
    for sx in (-1, 1):
        s.circle(512 + sx * 318, 742, 88, p.blush, opacity=.55)
    for h in f.hair(.055, 95):
        g = G.poly(h).union(G.poly(G.P((-200, -300), (1224, -300), (1224, 150), (-200, 150))))
        for sx in (0, 1):                                # sideburns run off the tile
            x = 0 if sx == 0 else 1024
            edge = f.at(-.98 if sx == 0 else .98, 0)
            g = g.union(G.poly(G.P((x - 300, -100), (x + 300, -100), (x + 300, edge[1] - 10), (x - 300, edge[1] - 10))).intersection(G.poly(G.P((-300, -300), (edge[0], -300), (edge[0], 2000), (-300, 2000)) if sx == 0 else G.P((edge[0], -300), (1500, -300), (1500, 2000), (edge[0], 2000)))))
        g = g.buffer(-16).buffer(40).buffer(-24)
        s.path(g, p.hair)
        with s.group(clip_path=s.clip(g)):
            sh = shine(f, -88, -40, .5, .13)
            if sh is not None:
                s.path(sh, p.hair_l)
    for k in 'LR':
        q, t = f.brow(k, .10, thick=1.15)
        s.path(G.taper(q, t * .75, t * .85, t * 1.1), p.brow)
        x, y, *_ = f.eye(k, -.08)
        if c.blink:
            s.line(arc(x, y + 10, 52, -24), p.ink, 22)
        else:
            s.ell(x, y, 36, 47, p.ink)
            s.circle(x + 12, y - 17, 13, '#fff')
    x, y, w = f.mouth()
    draw_grin(s, f, 512, y - 40, w * .9, 100, .2)
    return s


@style('walker', 'Little Walker', 'Clean characters', 'Full-body editorial character out for a stroll.')
def walker(c):
    f = Fig(c.spec, cx=536, cy=236, s=74, round=.45, down=.9, pose=c)
    p, s = f.pal, SVG()
    s.rect(0, 0, 1024, 1024, K.from_lch(.945, .025, 75))
    s.circle(512, 470, 350, K.from_lch(.88, .075, 82))
    s.ell(520, 930, 330, 24, K.from_lch(.80, .06, 72))
    trou, shoe = K.tweak(p.cloth, L=.58, C=.055, H=250), '#fffaf0'

    def limb(pts, w, col, n=16):
        s.path(G.taper(G.spline(np.array(pts, float), n), *w), col)
    # back leg, back arm
    limb([(500, 610), (455, 730), (372, 872)], (96, 58, 74), K.tweak(trou, dL=-.09))
    s.path(G.spline(G.P((352, 850), (400, 880), (362, 918), (318, 908), (330, 876)), 8, True), K.tweak(shoe, dL=-.1))
    if c.hide != 'R':
        limb([(596, 408), (664, 488), (706, 572)], (62, 46, 54), p.cloth_d)
        s.circle(712, 586, 25, p.skin_d)
    # front leg
    limb([(556, 610), (628, 730), (628, 890)], (106, 60, 80), trou)
    s.path(np.vstack([G.bezier((594, 884), (596, 860), (660, 870)), G.bezier((660, 870), (690, 900), (738, 908)), G.P((740, 930), (594, 930))]), shoe)
    # torso
    s.path(np.vstack([G.bezier((478, 372), (424, 400), (436, 520), (444, 650), n=30), G.bezier((610, 650), (632, 520), (640, 400), (594, 372), n=30)]), p.cloth)
    s.path(G.P((510, 340), (566, 340), (574, 382), (540, 430), (502, 382)), p.skin_d)
    if c.spec.outfit == 'collar':
        s.path(G.P((505, 362), (538, 428), (490, 436), (474, 378)), p.cloth_l)
        s.path(G.P((571, 362), (541, 428), (590, 436), (604, 378)), p.cloth_l)
    # front arm carrying a plant
    if c.hide != 'L':
        s.path(G.P((430, 556), (518, 556), (506, 640), (442, 640)), '#e08a5b', stroke='#e08a5b', stroke_width=10, stroke_linejoin='round')
        for a, r, t in ((-150, 90, .62), (-30, 92, .7), (-118, 122, .72), (-62, 118, .64), (-90, 136, .8)):
            s.path(leaf(474, 562, r, a, .36), p.tint(t, .14))
        s.rect(426, 548, 96, 22, '#c9713f', 8)
        limb([(462, 412), (398, 510), (430, 606)], (66, 46, 56), p.cloth_l)
        s.circle(444, 606, 26, p.skin)
    # head
    draw_ears(s, f, inner=p.skin_d)
    s.path(f.face(), p.skin)
    for sx in (-1, 1):
        s.circle(*f.at(sx * .58, .55), 15, p.blush, opacity=.7)
    for h in f.hair(.05, 100, .02):
        s.path(h, p.hair)
    draw_brows(s, f, thick=1.2)
    for k in 'LR':
        x, y, *_ = f.eye(k)
        s.line(arc(x, y, 9, -4), p.ink, 5) if c.blink else s.circle(x, y, 7, p.ink)
    x, y = f.at(0, .55)
    s.line(G.bezier((x - 7, y), (x, y + 6), (x + 8, y - 1)), p.skin_dd, 4)
    x, y, w = f.mouth()
    draw_grin(s, f, x, y - 8, w * .85, 21, .2, tongue=None, tooth_h=.7)
    return s
