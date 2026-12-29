"""Things you could make with your hands: thread, glass, metal, sugar, tile."""
import cv2
import numpy as np
from . import style
from .. import color as K, geom as G, raster as R
from ..figure import Fig, draw_grin, draw_brows, arc, inside, strands, viseme
from ..svg import SVG, mask


MOUTH = ('mouth', 'tongue', 'teeth')


def parts(f, eps=.05, sharp=100, soft=0, bust=None, ears=1.0, brow=1.2, eye=(15, 19), mouth=(.92, 50), lift=0.0, grow=.0):
    """Ordered (name, geometry, colour) list: the figure as clean flat pieces."""
    p = f.pal
    if f.arm:
        from ..arms import arm_parts
        return arm_parts(p)
    b = f.bust(**(bust or {}))
    out = [('neck', G.poly(b['neck']).union(G.poly(b['chest'])), p.skin_d), ('torso', G.poly(b['torso']).difference(G.poly(b['chest'])), p.cloth)]
    for k in ('flapL', 'flapR'):
        if k in b:
            out.append((k, G.poly(b[k]), p.cloth_l))
    for k in 'LR':
        e = f.ear(k, ears)
        if e:
            out.append(('ear' + k, G.poly(G.ellipse(*e[:4], rot=e[4])), p.skin_d))
    out.append(('face', G.poly(f.face()), p.skin))
    for sx in (-1, 1):
        out.append(('cheek', G.poly(G.ellipse(*f.at(sx * .60, .55), .19 * f.s, .15 * f.s)), p.blush))
    x, y, w = f.mouth()
    if f.talk:
        g, teeth, tongue = viseme(f.talk, x, y - .11 * f.s, w * mouth[0], mouth[1])
        out += [(k, G.poly(q), col) for k, q, col in (('mouth', g, inside(p, '#5e2830')), ('tongue', tongue, '#d9706c'), ('teeth', teeth, '#fffdf6')) if q is not None]
    else:
        out.append(('mouth', G.poly(f.lips(x, y - .11 * f.s, w * mouth[0], mouth[1], .22)), '#fffdf6'))
    x, y = f.at(0, .55)
    out.append(('nose', G.poly(G.taper(G.bezier((x - .09 * f.s, y), (x, y + .10 * f.s), (x + .09 * f.s, y)), .045 * f.s, .045 * f.s, .07 * f.s)), p.skin_dd))
    for h in f.hair(eps, sharp, grow, soft):
        out.append(('hair', G.poly(h), p.hair))
    for k in 'LR':
        q, t = f.brow(k, .03 + lift, thick=brow)
        out.append(('brow', G.poly(G.taper(q, t * .7, t * .8, t * 1.1)), p.brow))
        x, y, *_ = f.eye(k, -.02)
        out.append(('eye', G.poly(G.taper(arc(x, y, eye[0] * 1.6, -eye[1] * .5), eye[0] * .7) if f.blink else G.ellipse(x, y, *eye)), p.ink))
    return out


def visible(ps, over=()):
    """Remove everything hidden under later pieces: transparent media need that."""
    small = {'cheek', 'eye', 'brow', 'nose', *MOUTH, *over}
    out, top = [], None
    for k, g, col in reversed(ps):
        out.append((k, g if top is None or k in small else g.difference(top), col))
        if k not in small:
            top = g if top is None else top.union(g)
    return out[::-1]


def disc(s, r, fill, **kw):
    return s.circle(512, 512, r, fill, **kw)


@style('embroidery', 'Embroidered Patch', 'Craft', 'Thousands of satin stitches on twill, with a merrowed edge.')
def embroidery(c):
    f = Fig(c.spec, cy=490, s=158, round=.45, down=.9, pose=c)
    p = f.pal
    n = 1024
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    im = R.canvas('#d9d2c5')                               # linen
    im *= (1 + .05 * np.sin(x * 2 * np.pi / 5)[..., None]) * (1 + .05 * np.sin(y * 2 * np.pi / 5)[..., None])
    im += R.noise(n, 3, 1)[..., None] * .016
    circ = mask(G.ellipse(512, 512, 432, n=160))
    im = R.over(im, '#2a2016', R.shadow(circ, 0, 12, 14) * .45)
    ps = [(k, mask(g), col) for k, g, col in parts(f, eye=(17, 21), brow=1.4)]
    if f.arm:
        circ = circ * 0 + 1
    else:
        ps = [('ground', mask(G.ellipse(512, 512, 412, n=160)), p.tint(.86, .085))] + ps
    ang = dict(ground=0, neck=90, torso=62, flapL=35, flapR=-35, face=78, cheek=20, mouth=90, teeth=90, tongue=0, nose=90, brow=70, eye=0, earL=20, earR=-20)
    # hair stitches follow the combing direction away from the crown
    px, top = f.map([c.spec.hair_part])[0][0], f.at(0, -1.75)[1]
    rng = np.random.default_rng(1)
    for k, m, col in ps:
        m = m * circ
        a = np.radians(ang.get(k, 0)) if k != 'hair' else np.arctan2(y - top + 60, (x - px) * 1.25)
        u = x * np.cos(a) + y * np.sin(a)                  # along the thread
        v = -x * np.sin(a) + y * np.cos(a)                 # across
        if k == 'hair':
            v, u = a * 205, np.hypot(x - px, y - top)
        fine = k in ('brow', 'eye', 'nose', *MOUTH)
        w = 5.2 if fine else 6.0
        i = np.floor(v / w)
        off = (np.sin(i * 12.9898) * 43758.5453) % 1
        L = 46.0
        t = (u / L + off) % 1
        across = np.cos((v / w - i - .5) * np.pi)          # round thread section
        ends = 1 if fine or k == 'cheek' else R.clamp(np.minimum(t, 1 - t) * L / 3.2)
        h = across * ((.78 + .22 * ends) if k in ('face', 'neck', 'earL', 'earR') else (.45 + .55 * ends))
        tint = 1 + ((off * 7.13) % 1 - .5) * .10
        sheen = np.clip(np.sin(t * np.pi), 0, 1) ** 2 * across ** 3
        shade = (.60 + .44 * h) * tint
        edge = R.clamp(R.blur(m, 5) * 2 - .9)              # padded satin rolls off at the edge
        layer = R.rgb(col) * (shade * (.80 + .20 * edge))[..., None] + (sheen * .13)[..., None]
        im = R.over(im, '#1a120c', R.shadow(m, 1, 4, 4) * .42 * circ)
        jag = R.clamp((R.blur(m, .8) + (rng.random() * 0 + (off - .5) * .5)) * 2.4 - .7) * (m > .02)
        im = R.over(im, layer, jag)
    if f.arm:
        return R.clamp(im)
    r, th = np.hypot(x - 512, y - 512), np.arctan2(y - 512, x - 512)
    v = (th * 432 / 7.5 + (r - 420) * .05)
    rope = np.cos((v - np.floor(v) - .5) * np.pi) * np.sqrt(np.clip(1 - ((r - 420) / 19) ** 2, 0, 1))
    m = R.clamp(19.5 - np.abs(r - 420))
    im = R.over(im, R.rgb(p.tint(.60, .12)) * (.55 + .6 * rope)[..., None], m)
    return R.clamp(im)


@style('felt', 'Felt Applique', 'Craft', 'Wool felt cut-outs, blanket-stitched by hand.')
def felt(c):
    f = Fig(c.spec, cy=505, s=172, round=.85, down=.78, up=.95, power=2.15, w=1.04, pose=c)
    p = f.pal
    n = 1024
    fuzz = R.noise(n, 2.2, 1) * .5 + R.noise(n, 7, 2, 3) * .5
    lines = np.zeros((n, n), np.float32)
    r = np.random.default_rng(7)
    for _ in range(5200):                                  # loose wool fibres
        a, l, q = r.uniform(0, 6.28), r.uniform(8, 26), r.uniform(0, n, 2)
        m = q + l * .5 * np.array([np.cos(a), np.sin(a)]) + r.normal(0, 3, 2)
        e = q + l * np.array([np.cos(a + .4), np.sin(a + .4)])
        cv2.polylines(lines, [np.int32(G.bezier(q, m, e, n=6) * 8)], False, float(r.choice([-1, 1])), 1, cv2.LINE_AA, 3)
    lines = R.blur(lines, .6)

    def wool(col, k=1.0):
        return R.clamp(R.rgb(col) * (1 + (fuzz * .045 + lines * .085) * k)[..., None])
    im = wool(K.from_lch(.80, .085, 350))
    b = dict(drop=.20, width=1.35, slope=.36, neck=.36)
    ps = parts(f, .07, 95, 3, bust=b, ears=1.1, eye=(17, 20), brow=1.25, grow=.02)
    order = [q for q in ps if q[0] not in ('eye', 'nose', 'brow', *MOUTH) or f.arm]
    stitch = SVG()

    def lay(im, g, col, lift=1.0):
        m = mask(g)
        m = R.clamp((R.blur(m, 1.3) + lines * .16 + fuzz * .05 - .5) * 3 + .5) * (R.blur(m, 5) > .02)
        im = R.over(im, '#2b1620', R.shadow(m, 2, 9 * lift, 8 * lift) * .42)
        inner = R.blur(m, 7)
        body = wool(col) * (.84 + .16 * R.clamp(inner * 2 - 1))[..., None]
        bev = np.gradient(R.blur(m, 3))
        body = body - ((bev[0] + bev[1]) * -1.1)[..., None] * .5
        return R.over(im, R.clamp(body), m)
    patch = G.poly(G.ellipse(512, 512, 432, power=2.6, n=120))
    im = lay(im, patch, p.tint(.90, .07))
    if f.arm:
        patch = G.poly(G.ellipse(512, 512, 900))

    def blanket(g, col, step=27, inset=11):
        for q in G.rings(g):
            k = max(int(G.length(q, True) / step), 6)
            pt = G.resample(q, k, True)
            t = np.roll(pt, -1, 0) - np.roll(pt, 1, 0)
            nn = np.c_[-t[:, 1], t[:, 0]] / np.maximum(np.hypot(*t.T), 1e-6)[:, None]
            if G.area(q) < 0:
                nn = -nn
            for a, d in zip(pt, nn):
                stitch.line(G.P(a - d * 1.5, a + d * inset), col, 4.2)
    if not f.arm:
        blanket(patch, K.from_lch(.62, .13, 350), 34, 19)
    for k, g, col in order:
        g = g.intersection(patch.buffer(-26)) if k in ('torso', 'neck') else g
        im = lay(im, g, col if k != 'cheek' else K.mix(p.blush, p.skin, .15), .5 if k == 'cheek' else 1)
        if k in ('hair', 'torso'):
            blanket(g, p.hair_ll if k == 'hair' else K.tweak(p.cloth, dL=.28), 30, 12)
        elif k == 'face':
            pass
    st = stitch.png()
    im = R.over(im, '#20121a', R.shadow(st[..., 3], 1, 2, 1.6) * .5)
    im = R.over(im, st[..., :3], st[..., 3])
    if f.arm:
        return R.clamp(im)
    t = SVG()                                              # floss features + shiny buttons
    x, y, w = f.mouth()
    if c.mouth:
        draw_grin(t, f, x, y - 30, w * .60, 40, dark=inside(p, '#5e2830'), teeth='#fff6ea', line=K.tweak(p.lips, dL=-.16, c=1.1), lw=7)
    else:
        t.line(arc(x, y - 32, w * .66, 27), K.tweak(p.lips, dL=-.16, c=1.1), 11, stroke_dasharray='20 5', stroke_linecap='butt')
    x, y = f.at(0, .50)
    t.ell(x, y, 17, 12, K.tweak(p.skin_dd, dL=.05))
    for k in 'LR':
        q, w = f.brow(k, .10, .95)
        t.line(q, p.brow, 12, stroke_dasharray='17 4', stroke_linecap='butt')
        x, y, *_ = f.eye(k, -.06)
        if c.blink:
            t.line(arc(x, y, 24, -10), p.ink, 10)
        else:
            t.circle(x, y, 20, t.radial(['#5a4a4c', '#17100f'], x, y, 24, x - 7, y - 9))
            t.ell(x - 6, y - 8, 6, 4.5, '#fff', rot=-30, opacity=.9)
    st = t.png()
    im = R.over(im, '#2b1620', R.shadow(st[..., 3], 1, 4, 3) * .5)
    return R.clamp(R.over(im, st[..., :3], st[..., 3]))


@style('stained-glass', 'Stained Glass', 'Craft', 'Leaded panes with light pouring through a radiating window.')
def stained_glass(c):
    from shapely.geometry import LineString, Polygon
    from shapely.ops import split
    f = Fig(c.spec, cy=492, s=172, round=.4, down=.92, pose=c)
    p = f.pal
    win = G.poly(np.vstack([G.ellipse(512, 470, 440, 440, a0=180, a1=360, n=90), [[952, 994], [72, 994]]]))
    panes = []

    def cut(g, lines, cols, seed):
        r = np.random.default_rng(seed)
        gs = [g]
        for ln in lines:
            nx = []
            for q in gs:
                try:
                    nx += [a for a in split(q, LineString(ln)).geoms if a.geom_type == 'Polygon']
                except Exception:
                    nx.append(q)
            gs = nx
        for i, q in enumerate(gs):
            if q.area > 60:
                panes.append((q, cols[int(r.integers(len(cols)))]))
    pieces = {}
    ps = [q for q in parts(f, .055, 100, ears=1.0) if q[0] not in ('cheek', 'eye', 'brow', 'nose', *MOUTH)]
    top = Polygon()
    res = []
    for k, g, col in reversed(ps):                         # visible part of every piece
        res.append((k, g.difference(top).intersection(win), col))
        top = top.union(g)
    ray = lambda a, x=512, y=470, r=1500: [(x, y), (x + r * np.cos(np.radians(a)), y + r * np.sin(np.radians(a)))]
    bgc = [K.from_lch(l, ch, h) for l, ch, h in ((.80, .13, 95), (.74, .13, 130), (.70, .11, 175), (.66, .12, 235), (.72, .14, 65), (.78, .11, 150))]
    ring = [G.ellipse(512, 470, 372, n=120), ]
    bg = win.difference(top)
    lines = [ray(a) for a in np.arange(-190, 12, 22.5)] + [np.vstack([q, q[:1]]) for q in ring]
    for g in getattr(bg, 'geoms', [bg]):
        cut(g, lines, bgc, 5)
    sk = [p.skin, K.tweak(p.skin, dL=.04), K.tweak(p.skin, dL=-.03, c=1.1)]
    for k, g, col in res:
        for q in getattr(g, 'geoms', [g]):
            if q.geom_type != 'Polygon':
                continue
            if k == 'face' and not f.arm:
                a, b_ = f.at(-1.4, .42), f.at(1.4, .42)
                nose = [f.at(0, -.7), f.at(-.03, .1), f.at(-.17, .60)]
                cut(q, [G.bezier(f.at(-1.4, .30), f.at(-.7, .62), f.at(-.17, .60)), G.bezier(f.at(1.4, .30), f.at(.7, .62), f.at(.17, .60)),
                        G.P(f.at(-.17, .60), f.at(.17, .60))[:],
                        G.bezier(f.at(-.17, .60), f.at(-.55, 1.0), f.at(-.45, 1.9)), G.bezier(f.at(.17, .60), f.at(.55, 1.0), f.at(.45, 1.9))], sk, 3)
            elif k == 'hair':
                hs = [q2 for q2 in strands(f, 7, (0, 1.0), 9)]
                cut(q, [np.vstack([h, h[-1:] + (h[-1:] - h[-3:-2]) * 9]) for h in hs], [p.hair_l, K.tweak(p.hair_l, dL=.05, c=1.3), p.hair, K.tweak(p.hair, dL=.05, c=1.5)], 2)
            elif k == 'torso':
                cl = [K.from_lch(.45, .10, 265), K.from_lch(.52, .11, 255), K.from_lch(.40, .10, 275)]
                cut(q, [ray(a, 512, 640) for a in (30, 52, 90, 128, 150)], cl, 4)
            else:
                cut(q, [], [K.from_lch(.62, .12, 250)] if k.startswith('flap') else [p.skin_d], 1)
    s = SVG()
    for q, col in panes:
        s.path(q, col)
    x, y, w = f.mouth()
    glass = s.png()
    a, im = glass[..., 3], R.flat(glass, '#000000')
    yy, xx = np.mgrid[0:1024, 0:1024].astype(np.float32)
    swirl = R.noise(1024, 55, 3, 3, 1.6, .8)
    im = im * (1 + .09 * swirl + .03 * R.noise(1024, 9, 4))[..., None]
    im = im * (.80 + .62 * np.exp(-(((xx - 420) / 420) ** 2 + ((yy - 330) / 460) ** 2)))[..., None]
    o = SVG()                                              # painted details fired onto the glass
    if f.arm:
        for k, g, _ in parts(f):
            if k == 'nose':
                o.path(g, '#1b1614')
    elif f.talk:
        draw_grin(o, f, x, y - 20, w * .92, 52, dark='#8a2f2c', tongue='#e88a6e', teeth='#fffbe9', line='#1b1614', lw=11)
    else:
        o.path(f.lips(x, y - 20, w * .92, 52, .2), '#fffbe9', stroke='#1b1614', stroke_width=11, stroke_linejoin='round')
    if not f.arm:
        draw_brows(o, f, '#2a1c18', .02, thick=1.25)
    for k in '' if f.arm else 'LR':
        ex, ey, *_ = f.eye(k, -.01)
        o.line(arc(ex, ey, 27, -11), '#1b1614', 11) if c.blink else o.ell(ex, ey, 16, 20, '#1b1614')
        if not c.blink:
            o.circle(ex + 5, ey - 7, 5, '#fff')
    d = o.png()
    im = R.over(im, d[..., :3], d[..., 3])
    ld = SVG()
    for q, _ in panes:
        ld.path(q, 'none', stroke='#fff', stroke_width=11, stroke_linejoin='round')
    ld.path(win, 'none', stroke='#fff', stroke_width=26)
    lead = ld.png()[..., 3]
    nrm = R.normals(R.blur(R.dome(lead, 7), 1.2) * .5, 1.0)
    df, sp = R.light(nrm, (-.5, -.7, .6), .35, .7, 16)
    metal = R.rgb('#4b4a50') * df[..., None] + sp[..., None] * .8
    light = R.blur(im * a[..., None], 38)
    wall = R.canvas('#26232b') * (1 + R.noise(1024, 5, 8, 2)[..., None] * .06) + light * .55
    im = R.over(wall, im, a)
    im = R.over(im, metal, lead)
    return R.clamp(im + light * .07)


@style('mosaic', 'Roman Mosaic', 'Craft', 'Hand-set stone tiles that follow the contours of your face.')
def mosaic(c):
    f = Fig(c.spec, cy=488, s=178, round=.35, down=.92, pose=c)
    p = f.pal
    n = 1024
    s = SVG()
    s.rect(0, 0, n, n, '#e8dcc3')
    for k, g, col in parts(f, .045, 100, eye=(20, 24), brow=1.6, mouth=(1.0, 58)):
        s.path(g.buffer(6) if k == 'mouth' and c.mouth == 'M' else g, col)
        if k == 'face' and not f.arm:
            sh = np.vstack([[0, 0], f.at(-.42, -1), f.at(-.55, .3), f.at(-.3, 1.2), f.at(0, 1.9), [0, 1100]])
            s.path(g.intersection(G.poly(sh)), p.skin_d)
            s.path(g.intersection(G.poly(G.ellipse(*f.at(.25, -.5), 90, 60))), p.skin_l)
        if k == 'hair':
            with s.group(clip_path=s.clip(g)):
                for q in strands(f, 9, (.3, 1), 5):
                    s.path(G.taper(q, 4, 6, 16), p.hair_ll)
    im = s.png()[..., :3]
    # rows of tesserae run parallel to the outlines: iso-lines of the distance to each region
    lab = np.zeros((n, n), np.int32)
    ps = parts(f, .045, 100, eye=(20, 24), brow=1.6, mouth=(1.0, 58))
    keep = [(k, g.buffer(6) if k == 'mouth' and c.mouth == 'M' else g, q) for k, g, q in ps if k not in ('cheek', 'nose')]
    for i, (k, g, _) in enumerate(keep):
        lab[mask(g) > .5] = i + 1
    from scipy.ndimage import distance_transform_edt as edt
    size = 17.0
    cen = []
    taken = np.zeros((n, n), np.uint8)
    out = R.canvas('#8d8272') * (1 + R.noise(n, 2.5, 6)[..., None] * .07)
    H = np.zeros((n, n), np.float32)
    for i in [*range(len(keep), 0, -1), 0]:
        m = lab == i
        if not m.any():
            continue
        d = edt(np.pad(m, 1))[1:-1, 1:-1].astype(np.float32) if i else edt(m).astype(np.float32)
        small = i and keep[i - 1][0] in ('eye', 'brow', *MOUTH)
        z = 12.0 if small else size
        dd = R.blur(d, 3)
        gy, gx = np.gradient(dd)
        for lv in np.arange(z * .5, d.max() + z, z):
            cs, _ = cv2.findContours((d > lv - .5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            for q in cs:
                q = q.reshape(-1, 2).astype(float)
                L = G.length(q, True) if len(q) > 2 else 0
                if L < z:
                    if len(q):
                        cen.append((*q.mean(0), 0, z * .8, i))
                    continue
                q = G.smooth(q, 2) if len(q) > 20 else q
                k = max(int(round(L / (z * 1.08))), 1)
                for x, y in G.resample(q, k, True):
                    xi, yi = int(np.clip(x, 0, n - 1)), int(np.clip(y, 0, n - 1))
                    cen.append((x, y, np.arctan2(gy[yi, xi], gx[yi, xi]), z, i))
    for x, y, a, z, i in cen:
        r = np.random.default_rng((int(x * 2), int(y * 2), 7))   # by place, so a tile never changes when another part moves
        a += r.normal(0, .05)
        w, h = z * r.uniform(.86, .96), z * r.uniform(.84, .92)
        q = np.array([(-w, -h), (w, -h), (w, h), (-w, h)]) / 2 + r.normal(0, .6, (4, 2))
        R_ = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        q = q @ R_ + [x, y]
        x0, y0, x1, y1 = int(q[:, 0].min()) - 1, int(q[:, 1].min()) - 1, int(q[:, 0].max()) + 2, int(q[:, 1].max()) + 2
        if x0 < 0 or y0 < 0 or x1 > n or y1 > n:
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, n), min(y1, n)
            if x1 <= x0 or y1 <= y0:
                continue
        t = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(t, [np.int32((q - [x0, y0]) * 16)], 1, shift=4)
        t = (t > 0) & (taken[y0:y1, x0:x1] == 0)
        if t.sum() < .45 * w * h:
            continue
        grow = cv2.dilate(t.astype(np.uint8), np.ones((3, 3), np.uint8))
        xi, yi = int(np.clip(x, 0, n - 1)), int(np.clip(y, 0, n - 1))
        col = im[yi, xi] * (1 + r.normal(0, .055)) + r.normal(0, .012, 3)
        out[y0:y1, x0:x1][t] = col
        H[y0:y1, x0:x1][t] = 1
        taken[y0:y1, x0:x1] |= grow
    hh = R.blur(H, 1.1) * 3 + R.noise(n, 6, 9) * .10 * H
    df, sp = R.light(R.normals(hh, .55), (-.55, -.75, 1.0), .45, .25, 12)
    return R.clamp(out * (df / .80)[..., None] + sp[..., None] * .35)


@style('icing', 'Iced Biscuit', 'Craft', 'Royal icing flooded onto a baked biscuit. Looks edible.')
def icing(c):
    f = Fig(c.spec, cy=500, s=172, round=.85, down=.80, power=2.15, w=1.03, pose=c)
    p = f.pal
    n = 1024
    b = dict(drop=.18, width=1.15, slope=.34, neck=.34, bottom=930)
    ps = parts(f, .07, 90, 4, bust=b, ears=1.1, eye=(16, 19), brow=1.4, grow=.02, mouth=(.8, 42))
    from shapely.ops import unary_union
    base = unary_union([g for _, g, _ in ps]).buffer(34).buffer(-6)
    m = mask(max(G.rings(base), key=lambda q: abs(G.area(q))))
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    im = R.canvas(K.from_lch(.88, .045, 200))              # gingham cloth
    ck = ((x // 64) % 2) * .5 + ((y // 64) % 2) * .5
    im = R.over(im, '#ffffff', 1 - ck * .8) * (1 + .02 * np.sin(x * 1.6) * np.sin(y * 1.6))[..., None]
    im = R.over(im, '#2b2a3a', R.shadow(m, 6, 18, 15) * .42)
    ht = R.blur(R.dome(m, 26), 3) + R.noise(n, 9, 2, 3) * .8 - R.clamp(R.noise(n, 12, 5) - 1.9) * 9
    df, sp = R.light(R.normals(ht, .55), (-.5, -.75, .9), .42, .15, 14)
    bake = R.blur(m, 20)[..., None]
    dough = R.rgb('#c98945') * (1 - bake) + R.rgb('#ebbd7b') * bake
    im = R.over(im, dough * (df * 1.12)[..., None] + sp[..., None] * .2, m)

    def ice(im, g, col, r=16, k=.62, lift=1.0):
        mm = R.blur(mask(g), 1.0)
        mm = R.clamp((mm - .5) * 3 + .5)
        im = R.over(im, '#4b2c12', R.shadow(mm, 1, 5 * lift, 5 * lift) * .40 * m)
        h = R.blur(R.dome(mm, r), 2.2)
        df, sp = R.light(R.normals(h, k), (-.5, -.75, .85), .52, .85, 46)
        base = R.rgb(col) * (df * 1.10)[..., None]
        return R.over(im, base + sp[..., None] * .75, mm)
    for k, g, col in ps:
        if k == 'cheek':
            continue
        col = dict(torso=K.tweak(p.cloth, dL=.12, c=2.2), flapL='#ffffff', flapR='#ffffff', face=K.tweak(p.skin, dL=.05)).get(k, col)
        g = g.buffer(-3) if k in ('torso', 'face', 'hair') else g
        im = ice(im, g, col, *(dict(eye=(12, .8), brow=(9, .8), nose=(7, .8), mouth=(12, .7), teeth=(8, .7), tongue=(8, .7)).get(k, (20, .55))), lift=.5 if k in ('eye', 'brow', 'nose', *MOUTH) else 1)
        if k == 'face' and not f.arm:
            for sx in (-1, 1):
                q = f.at(sx * .60, .55)
                a = np.exp(-(((x - q[0]) / 36) ** 2 + ((y - q[1]) / 28) ** 2)) * .75
                im = im * (1 - a[..., None] * (1 - R.rgb(p.blush) / np.maximum(R.rgb(K.tweak(p.skin, dL=.05)), .05)))
        if k == 'hair':                                    # piped strands
            for q in strands(f, 7, (.4, .95), 3):
                gg = G.poly(G.taper(q, 5, 5, 9)).intersection(g.buffer(-14))
                if not gg.is_empty:
                    im = ice(im, gg, p.hair_l, 6, .8, .4)
    b_ = f.bust(**b)
    if 'buttons' in b_ and not f.arm:
        for i in range(1):
            im = ice(im, G.poly(G.ellipse(512, min(b_['placket'][0][1] + 34, 912), 9)), p.tint(.80, .15), 9, .8, .5)
    return R.clamp(im)


@style('enamel-pin', 'Enamel Pin', 'Craft', 'Hard enamel in polished gold cloisons. The one people ask about.')
def enamel_pin(c):
    f = Fig(c.spec, cy=480, s=170, round=.6, down=.86, power=2.2, pose=c)
    p = f.pal
    n = 1024
    b = dict(drop=.26, width=1.32, slope=.40, neck=.42, bottom=1000)
    ps = parts(f, .06, 98, 1, bust=b, ears=1.05, eye=(16, 20), brow=1.3, mouth=(.92, 50))
    from shapely.ops import unary_union
    ring = G.poly(G.ellipse(512, 512, 398, n=200))
    head = unary_union([g for k, g, _ in ps if k in ('face', 'hair', 'earL', 'earR')])
    ps = [(k, g if k in ('face', 'hair', 'earL', 'earR', 'eye', 'brow', *MOUTH, 'nose', 'cheek') or f.arm else g.intersection(ring), col) for k, g, col in ps]
    body = unary_union([g for _, g, _ in ps]) if f.arm else ring.union(head)
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    im = R.canvas('#3c4a5e')                               # denim
    tw = np.sin((x + y) * 2 * np.pi / 9) * .5 + np.sin((x - y * .2) * 2 * np.pi / 4.2) * .22
    im = im * (1 + tw * .11 + R.noise(n, 3, 3, 2) * .05)[..., None]
    M = mask(body.buffer(12))
    im = R.over(im, '#0c1018', R.shadow(M, 10, 20, 15) * .65)
    s = SVG()
    s.path(body, p.tint(.84, .11))
    a0 = 0
    for i in range(0, 0 if f.arm else 24, 2):              # sunburst enamel
        a, e = np.radians(i * 15), np.radians(i * 15 + 15)
        s.path(ring.intersection(G.poly(G.P((512, 512), (512 + 900 * np.cos(a), 512 + 900 * np.sin(a)), (512 + 900 * np.cos(e), 512 + 900 * np.sin(e))))), p.tint(.76, .13))
    L = SVG()
    w = 7
    for k, g, col in ps:
        if k == 'cheek':
            s.path(g, K.mix(p.blush, p.skin, .2))
            continue
        s.path(g, dict(torso=K.tweak(p.cloth, dL=.03, c=1.8), flapL=K.tweak(p.cloth_l, dL=.06, c=1.8), flapR=K.tweak(p.cloth_l, dL=.06, c=1.8)).get(k, col))
    # metal lines, with later pieces hiding earlier ones
    vis, top = [], None
    for k, g, _ in reversed(ps):
        if k in ('cheek', 'nose') and not f.arm:
            continue
        vis.append((k, g if top is None else g.difference(top)))
        top = g if top is None else top.union(g)
    for k, g in vis:
        if k in ('eye', 'brow', 'teeth', 'tongue'):
            continue
        L.path(g, 'none', stroke='#fff', stroke_width=w, stroke_linejoin='round')
    for h in [] if f.arm else f.hair(.06, 98, 0, 1):
        with L.group(clip_path=L.clip(G.poly(h).buffer(-3))):
            for q in strands(f, 6, (.42, .98), 5):
                L.path(G.taper(q, 1, 5, 7), '#fff')
    x0, y0 = f.at(0, .55)
    if not f.arm:
        L.path(G.taper(G.bezier((x0 - 17, y0), (x0, y0 + 18), (x0 + 17, y0)), 5, 5, 8), '#fff')
    L.path(body, 'none', stroke='#fff', stroke_width=14 if f.arm else 26, stroke_linejoin='round')
    en = R.flat(s.png())
    metal = R.clamp(L.png()[..., 3])
    gloss = R.clamp(1 - np.abs((x * .75 + y) - 560 - 40 * np.sin(x / 160)) / 90) * .13 + R.clamp(1 - np.abs((x * .75 + y) - 800) / 26) * .09
    en = en * (.96 + .05 * R.noise(n, 220, 4))[..., None] + gloss[..., None]
    im = R.over(im, R.clamp(en), M)
    h = R.blur(R.dome(metal, 9), 1.3)
    nr = R.normals(h, .75)
    refl = nr[..., 0] * .55 + nr[..., 1] * .85
    ramp = np.interp(-refl, [-1, -.45, -.1, .12, .4, .75, 1], [.18, .34, .62, .80, 1.0, .62, .9]).astype(np.float32)
    gold = np.stack([np.interp(ramp, [0, .35, .7, 1], v) for v in ([.20, .62, .93, 1.0], [.10, .42, .74, .97], [.03, .14, .36, .82])], -1).astype(np.float32)
    im = R.over(im, '#201404', R.blur(metal, 3) * .32 * M)
    im = R.over(im, gold, metal)
    return R.clamp(im)
