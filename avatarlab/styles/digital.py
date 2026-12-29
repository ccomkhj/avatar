"""Screens, signs and abstractions."""
import cv2
import numpy as np
from . import style
from .craft import parts, MOUTH
from .paint import portrait, lip_box
from .. import color as K, geom as G, raster as R
from ..figure import Fig, draw_grin, arc, strands, shine, inside, viseme, VISEMES
from ..svg import SVG, mask

F = np.float32


@style('pixel', 'Pixel Hero', 'Digital & abstract', '32 x 32 game portrait with a limited palette and hand-placed features.')
def pixel(c):
    n = 32
    f = Fig(c.spec, cx=512, cy=496, s=234, round=.75, down=.80, up=.92, power=2.6)
    p = f.pal
    A = lambda g: cv2.resize(mask(g), (n, n), interpolation=cv2.INTER_AREA)
    im = np.zeros((n, n), int)
    pal = [p.tint(.80, .10), '#241a26', p.skin, p.skin_d, p.hair, p.hair_ll, p.cloth, p.cloth_l, '#ffffff', p.blush, K.tweak(p.skin, dL=.05), p.tint(.88, .08), '#8a3440', K.tweak(p.hair, dL=.06)]
    y, x = np.mgrid[0:n, 0:n]
    im[(x + y) % 8 < 4] = 11
    b = f.bust(drop=.16, width=1.45, slope=.32, neck=.38)
    body = A(b['torso']) > .5
    fig = body.copy()
    im[body] = 6
    m = A(b['bare']) > .5
    im[m] = 3
    fig |= m
    for k in ('flapL', 'flapR'):
        if k in b:
            m = A(b[k]) > .45
            im[m], fig = 7, fig | m
    face = A(f.face()) > .5
    for k in 'LR':
        e = f.ear(k, 1.0)
        if e:
            cx, cy = int(e[0] / 32), int(e[1] / 32)
            col = np.flatnonzero(face[cy])
            xx = col.min() - 1 if k == 'L' else col.max() + 1
            im[cy - 1:cy + 2, xx], fig[cy - 1:cy + 2, xx] = 3, True
    im[face], fig = 2, fig | face
    fx = np.flatnonzero(face[17])
    im[face & (x <= fx.min() + 1)] = 3
    hair = np.zeros((n, n), bool)
    for h in f.hair(.04, 100, .02):
        hair |= A(h) > .5
    drop = np.roll(hair, 1, 0) & face & ~hair
    im[drop] = 3
    im[hair], fig = 4, fig | hair
    im[hair & ((x * 3 + y * 5) % 11 == 0)] = 13
    if hair.any():
        q = shine(f, -80, -36, .62, .14)
        im[(A(q) > .30) & hair] = 5
    # features on the grid
    cx, ey = 16, 16
    dx = 4
    for sx in (0, 1):
        x0 = cx - dx - 1 if sx == 0 else cx + dx - 1
        if c.blink:
            im[ey + 1, x0:x0 + 2] = 1
        else:
            im[ey:ey + 3, x0:x0 + 2] = 1
            im[ey, x0 + 1] = 8
        im[ey - 2, (x0 - 1 if sx == 0 else x0):(x0 + 2 if sx == 0 else x0 + 3)] = 4
        im[ey + 4, x0 - 1:x0 + 1 if sx == 0 else x0 + 2] = 9
        if sx:
            im[ey + 4, x0 - 1:x0 + 3] = np.where(np.arange(4) < 2, im[ey + 4, x0 - 1:x0 + 3], 9)
            im[ey + 4, x0 - 1:x0 + 1] = 2
    im[ey + 3, cx - 1:cx + 1] = 3
    if c.mouth:                                            # rows of (half width, palette index)
        for i, (hw, q) in enumerate(dict(M=[(2, 12)], S=[(2, 8)], E=[(2, 8), (2, 12)], A=[(2, 8), (2, 12), (1, 12)], O=[(1, 12), (1, 12)], U=[(1, 12)])[c.mouth]):
            im[ey + 5 + i, cx - hw:cx + hw] = q
    elif c.spec.mouth['smile'] > .2:
        im[ey + 5, cx - 3:cx + 3] = 8
        im[ey + 6, cx - 2:cx + 2] = 12
        im[ey + 5, [cx - 4, cx + 3]] = 1
        im[ey + 4, [cx - 4, cx + 3]] = np.where(im[ey + 4, [cx - 4, cx + 3]] == 9, 9, 2)
    else:
        im[ey + 5, cx - 2:cx + 2] = 12
    out = cv2.dilate(fig.astype(np.uint8), np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)) > 0
    im[out & ~fig] = 1
    # inner outline between hair and face
    P_ = np.stack([R.rgb(q) for q in pal])
    return np.repeat(np.repeat(P_[im], 32, 0), 32, 1).astype(F)


@style('low-poly', 'Low-Poly Facets', 'Digital & abstract', 'The 478-point face mesh, folded into soft triangular facets.', 'photo')
def low_poly(c):
    from scipy.spatial import Delaunay
    im, m, lm = portrait(c, 1.02, 14, 4, .04)
    n = 1024
    p = Fig(c.spec).pal
    r = np.random.default_rng(3)
    y, x = np.mgrid[0:n, 0:n].astype(F)
    bg = R.canvas(p.tint(.86, .08))
    bg = R.over(bg, p.tint(.70, .12, 25), R.clamp((x + y) / 1900 - .1))
    per = R.clamp(m['person'])
    lab = K.rgb2lab(R.clamp(im))
    lab[..., 1:] *= 1.1
    skm = (m['skin'] + m['body'] > .5)[..., None]
    base = K.rgb2lab(R.rgb(p.skin))
    lab = np.where(skm, base + (lab - np.median(lab[skm[..., 0]], 0)) * [.72, .5, .5] + [.02, 0, 0], lab)
    im = R.over(bg, K.lab2rgb(lab).astype(F), (per > .5).astype(F))
    from ..analyze import EYE, LIP_OUT, LIP_IN, OVAL
    ids = set(OVAL) | set(LIP_OUT) | set(LIP_IN) | {1, 2, 4, 5, 6, 98, 327, 168, 9, 8, 151, 50, 280, 117, 346, 205, 425, 199, 175, 200, 104, 333, 101, 330, 36, 266, 187, 411, 214, 434, 48, 278, 197, 195, 122, 351}
    for e in EYE.values():
        ids |= {e['out'], e['inn'], *e['top'][1::2], *e['bot'][1::2], *e['brow_up'], *e['brow_lo']}
    pts = [] if c.arm else [lm[sorted(ids)]]
    for mm, k in ((m['person'], 46), (m['hair'], 34), (m['cloth'], 26), (m['skin'], 20)):
        cs, _ = cv2.findContours((mm > .5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for q in cs:
            if len(q) > 120:
                q = G.smooth(q.reshape(-1, 2), 1.5 if c.arm else 4)
                pts.append(G.resample(q, k, True))
    rnd = r.uniform(0, n, (900, 2))
    inside = m['hair'][rnd[:, 1].astype(int), rnd[:, 0].astype(int)] > .5
    pts.append(rnd[inside][:46])
    cl = m['cloth'][rnd[:, 1].astype(int), rnd[:, 0].astype(int)] > .5
    pts.append(rnd[cl][:22])
    pts.append(rnd[(per[rnd[:, 1].astype(int), rnd[:, 0].astype(int)] < .1)][:42])
    e = np.linspace(0, n, 6)
    pts.append(np.vstack([np.c_[e, 0 * e], np.c_[e, 0 * e + n], np.c_[0 * e, e], np.c_[0 * e + n, e]]))
    pts = np.clip(np.vstack(pts), 0, n)
    keep = []
    for q in pts:                                          # merge crowded points
        if not keep or np.min(np.hypot(*(np.array(keep) - q).T)) > 7:
            keep.append(q)
    pts = np.array(keep)
    tri = Delaunay(pts).simplices
    lab = K.rgb2lab(R.clamp(im))
    s = SVG()
    for t in tri:
        q = pts[t]
        x0, y0, x1, y1 = np.r_[np.floor(q.min(0)), np.ceil(q.max(0)) + 1].astype(int)
        mm = np.zeros((max(y1 - y0, 1), max(x1 - x0, 1)), np.uint8)
        cv2.fillPoly(mm, [np.int32(q - [x0, y0])], 1)
        reg = lab[y0:min(y1, n), x0:min(x1, n)]
        mm = mm[:reg.shape[0], :reg.shape[1]] > 0
        if not mm.any():
            continue
        v = np.median(reg[mm], 0)
        cen = q.mean(0)
        v[0] += .018 * np.sin(cen[0] * .021 + cen[1] * .034) + .020 * (1 - cen[1] / n)
        h = K.rgb2hex(K.lab2rgb(v))
        s.path(q, h, stroke=h, stroke_width=1.2, stroke_linejoin='round')
    if c.arm:
        return s
    u = abs(lm[454, 0] - lm[234, 0]) / 2                   # facetted eyes, brows and teeth
    for e in EYE.values():
        ring = lm[[e['out'], *e['top'][1::2], e['inn'], *e['bot'][::-1][1::2]]]
        cen = ring.mean(0)
        ring = cen + (ring - cen) * [1.06, 1.45]
        if c.blink:
            r_ = np.ptp(ring[:, 0]) / 2
            s.path(cen + (ring - cen) * [1.12, 1.25], p.skin_d)
            s.line(G.P(cen - [r_, -r_ * .06], cen - [r_ * .4, r_ * .16], cen + [r_ * .4, -r_ * .16], cen + [r_, r_ * .06]), '#2a1d1c', u * .034)
        else:
            s.path(ring, '#f6efe8')
            ix, iy = lm[e['iris']]
            with s.group(clip_path=s.clip(ring)):
                s.path(G.ellipse(ix, iy, u * .085, n=7), '#2a1d1c')
                s.path(G.ellipse(ix + u * .03, iy - u * .03, u * .026, n=3), '#ffffff')
            s.line(ring[:len(e['top'][1::2]) + 2], '#2a1d1c', u * .026)
        up, lo = lm[e['brow_up']], lm[e['brow_lo']]
        for a, b, cc, dL in ((up[:3], lo[:3], None, 0), (up[2:], lo[2:], None, .05)):
            s.path(np.vstack([a, b[::-1]]), K.tweak(p.brow, dL=dL))
    if c.mouth:                                            # same shapes, cut into a few straight edges
        g, teeth, tongue = viseme(c.mouth, *lip_box(lm))
        few = lambda q, k: G.resample(q, k, True)
        s.path(few(g, 12), '#5e2830', stroke=c.spec.lips, stroke_width=u * .045, stroke_linejoin='round')
        for q, col in ((tongue, '#c9645f'), (teeth, '#fffaf2')):
            if q is not None:
                s.path(few(q, 9), col)
    elif c.spec.mouth['teeth']:
        t = lm[LIP_IN]
        s.path(t, '#fffaf2')
        s.path(np.vstack([t[:6], t[5:6] + [0, 5]]), '#efe5dc')
    return s


@style('neon', 'Neon Sign', 'Digital & abstract', 'Bent-glass tubing glowing on a brick wall.')
def neon(c):
    f = Fig(c.spec, cy=478, s=186, round=.35, down=.93, pose=c)
    n = 1024
    y, x = np.mgrid[0:n, 0:n].astype(F)
    bw, bh = 128, 52
    row = np.floor(y / bh)
    u, v = (x + (row % 2) * bw / 2) % bw, y % bh
    col = np.floor((x + (row % 2) * bw / 2) / bw)
    rnd = (np.sin(row * 127.1 + col * 311.7) * 43758.5) % 1
    mort = R.blur(((u < 5) | (v < 5)).astype(F), 1.6)
    hgt = R.blur(1 - mort, 1.5) * 3 + R.noise(n, 7, 3, 3) * .35
    df, _ = R.light(R.normals(hgt, .8), (-.2, -.8, .8), .5)
    wall = R.canvas('#5a3f4a') * (.78 + .34 * rnd)[..., None] * (1 - mort * .45)[..., None] * df[..., None]
    warm, cool, white, acc = '#ff5a8a', '#38d6ff', '#fff1c9', K.from_lch(.86, .20, K.lch(f.pal.acc)[2])
    b = f.bust(drop=.40, width=1.75)
    if f.arm:
        from ..arms import neon_arm
        return neon_arm(warm, cool)
    T = []
    jaw = f.face(temples=False)
    lo = jaw[(jaw[:, 1] > f.at(0, .35)[1])]
    lo = lo[np.argsort(np.arctan2(lo[:, 1] - f.at(0, .25)[1], lo[:, 0] - 512))]
    T.append((lo, warm))
    for h in f.hair(.045, 105, .0, 1):
        T.append((np.vstack([h, h[:1]]), acc))
        for q in strands(f, 5, (.52, .92), 5):
            T.append((q, acc))
    for k, sx in (('L', -1), ('R', 1)):
        e = f.ear(k, 1.05)
        if e:
            T.append((G.ellipse(e[0], e[1], e[2] * 1.05, e[3], a0=(95 if sx < 0 else -95), a1=(275 if sx < 0 else 85), n=30), warm))
        q, _ = f.brow(k, .05)
        T.append((q, cool))
        ex, ey, *_ = f.eye(k, -.03)
        T.append((arc(ex, ey + 8, 26, -20) if not c.blink else arc(ex, ey, 26, 8), white))
        if 'flapL' in b:
            fl = b['flap' + k]
            T.append((np.vstack([fl, fl[:1]]), cool))
    nx, ny = f.at(0, .34)
    T.append((G.bezier((nx + 6, ny - 34), (nx - 34, ny + 56), (nx + 16, ny + 52)), warm))
    mx, my, w = f.mouth()
    g = f.lips(mx, my - 22, w * .95, 50, .20)
    T.append((np.vstack([g, g[:1]]), white))
    tor = b['torso']
    half = len(tor) // 2
    for q in (tor[:half], tor[half:]):
        T.append((q[(q[:, 1] < 1010)], cool))
    tubes, cols = SVG(), {}
    layers = {}
    for q, col in T:
        layers.setdefault(col, SVG()).line(G.smooth(G.resample(q, 160), 1.6, False), '#fff', 11)
    light, core, sh = np.zeros((n, n, 3), F), np.zeros((n, n, 3), F), np.zeros((n, n), F)
    for col, s in layers.items():
        a = s.png()[..., 3].astype(F)
        rgb = K.to_linear(R.rgb(col)).astype(F)
        inner = R.clamp(R.blur(a, 2.2) * 1.7 - .75)
        core = core * (1 - a[..., None]) + a[..., None] * (rgb * 1.0 + inner[..., None] * .95)
        light += (R.blur(a, 10)[..., None] * .55 + R.blur(a, 34)[..., None] * 1.0 + R.blur(a, 110)[..., None] * 1.5) * rgb
        sh = np.maximum(sh, a)
    wl = K.to_linear(R.clamp(wall)).astype(F)
    out = wl * .34 * (1 - R.shadow(sh, 9, 13, 5) * .5)[..., None] + wl * light * 5.2 + light * .13
    a = R.clamp(sh)[..., None]
    out = out * (1 - a) + core * a
    out = out + np.stack([R.blur(core[..., i] * sh, 7) for i in range(3)], -1) * .34
    out = K.to_srgb(1 - np.exp(-np.clip(out, 0, None) * 1.35)).astype(F)
    return R.clamp(out)


@style('one-line', 'Single Line', 'Digital & abstract', 'One continuous stroke, never lifting the pen.')
def one_line(c):
    f = Fig(c.spec, cy=458, s=186, round=.3, down=.95, pose=c)
    p = f.pal
    ink = '#23202a'
    at = f.at
    jaw = f.face(temples=False)
    b = f.bust(drop=.42)
    cen = f.at(0, .25)
    ang = lambda q: np.arctan2(q[:, 1] - cen[1], q[:, 0] - cen[0]) % (2 * np.pi)

    def jawseg(a0, a1, k=26):
        t = np.radians(np.linspace(a0, a1, k)) % (2 * np.pi)
        o = np.argsort(ang(jaw))
        return np.c_[np.interp(t, ang(jaw)[o], jaw[o, 0], period=2 * np.pi), np.interp(t, ang(jaw)[o], jaw[o, 1], period=2 * np.pi)]
    if c.spec.hair:                                        # split the hair outline at the two sideburns
        h = f.hair(.04, 108, 0, 1)[0]
        h = G.resample(h, 300, True)
        if G.area(h) < 0:
            h = h[::-1]
        low = h[:, 1] + 0
        L = int(np.argmax(np.where(h[:, 0] < 512, low, -1e9)))
        h = np.roll(h, -L, 0)
        Ri = int(np.argmax(np.where(h[:, 0] > 512, h[:, 1], -1e9)))
        outer, inner = h[:Ri + 1], h[Ri:]
        if outer[:, 1].min() > inner[:, 1].min():
            outer, inner = inner[::-1], outer[::-1]
    else:
        outer = f.scalp(.0)
        inner = outer[::-1] * [1, .2] + [0, .8 * at(0, -.9)[1]]
    n0 = f.chin_y
    s_ = f.s
    X = lambda u, v: np.array([512 + u * s_, n0 + v * s_])
    mx, my, w = f.mouth()
    y0 = my - 18
    mw, ma, mb = w, 30, 104                                # half width, dip of the upper and lower lip
    if c.mouth:
        a, b_ = VISEMES[c.mouth][:2]
        mw, ma, mb = w * a * 1.05, 14 - 44 * b_, 26 + 118 * b_
    loopy = lambda x, y, r, d=1, a0=0, turns=1.15: np.c_[x + r * np.cos(np.linspace(a0, a0 + d * turns * 2 * np.pi, 40)), y + r * np.sin(np.linspace(a0, a0 + d * turns * 2 * np.pi, 40))]
    ex, ey, *_ = f.eye('L', -.02)
    rx, ry, *_ = f.eye('R', -.02)
    bl = f.brow('L')[0]
    br = f.brow('R')[0]
    eR, eL = f.ear('R', 1.05), f.ear('L', 1.05)
    # a route a pen could take: shoulder > collar > jaw > ear > hair > fringe > brow/eye > nose > eye/brow > cheek > smile > chin > collar > shoulder
    route = [np.array([[-20, 1010]]), G.bezier(X(-2.3, 1.2), X(-1.9, .85), X(-.95, .52), n=12), G.bezier(X(-.80, .42), X(-.72, .05), X(-.50, .10), n=8),
             G.bezier(X(-.46, .30), X(-.40, .62), X(-.16, .72), n=8), G.bezier(X(-.30, .90), X(-.74, .72), X(-.60, .28), n=8), G.bezier(X(-.50, .0), X(-.52, -.22), jawseg(128, 128, 2)[0], n=8)]
    route.append(jawseg(135, 172, 12))
    if eL:
        route.append(G.ellipse(eL[0], eL[1], eL[2], eL[3], a0=80, a1=285, n=18))
    route += [outer[2:-2:6]]
    if eR:
        route.append(G.ellipse(eR[0], eR[1], eR[2], eR[3], a0=-105, a1=100, n=18))
    route += [jawseg(6, -6, 4), inner[4:-4:5]]
    eo, ei = (ex - 34, ey + 8), (ex + 32, ey + 6)
    ro, ri = (rx + 34, ry + 8), (rx - 32, ry + 6)
    lid = 42 if c.blink else -30
    route += [bl[::6], G.bezier(bl[-1] + [10, 12], (ex + 6, ey - 34), (ex - 44, ey - 8), n=7), G.bezier(eo, (ex, ey + lid), ei, n=10),
              G.bezier(at(-.10, .12), at(-.06, .30), at(-.17, .58), n=8), G.bezier(at(-.08, .70), at(.12, .70), at(.12, .56), n=8),
              G.bezier(at(.09, .30), at(.07, .0), br[-1] - [6, -10], n=7), br[::-1][::6], G.bezier(br[0] + [-4, 12], (rx + 8, ry - 34), (rx - 42, ry - 6), n=7),
              G.bezier(ri, (rx, ry + lid), ro, n=10), G.bezier(at(.84, .30), at(.90, .62), (mx + mw * 1.12, y0 - 14), n=9), G.bezier((mx + mw, y0), (mx, y0 + ma), (mx - mw, y0), n=16),
              G.bezier((mx - mw * .8, y0 + 26 * min(mb / 104, 1)), (mx, y0 + mb), (mx + mw * .95, y0 + 6), n=18), G.bezier((mx + mw * 1.1, y0 - 6), at(.92, .9), jawseg(38, 38, 2)[0], n=8),
              jawseg(44, 122, 24), G.bezier(X(-.35, -.02), X(-.1, .20), X(.36, .06), n=10), G.bezier(X(.52, .02), X(.50, .30), X(.18, .72), n=8), G.bezier(X(.30, .90), X(.74, .72), X(.62, .28), n=8),
              G.bezier(X(.66, .10), X(.80, .22), X(.86, .46), n=7), G.bezier(X(1.0, .54), X(1.9, .85), X(2.3, 1.2), n=12), np.array([[1050, 1010]])]
    pts = np.vstack(route)
    q = G.spline(pts, 10)
    q = G.smooth(G.resample(q, 2600), 5.5, False)
    s = SVG()
    s.rect(0, 0, 1024, 1024, K.from_lch(.955, .018, 85))
    s.path(G.wobble(G.ellipse(585, 440, 270, 300, n=120), 12, 16, 6), K.from_lch(.87, .075, 48))
    s.path(G.wobble(G.ellipse(395, 610, 170, 150, n=120), 9, 16, 9), p.tint(.86, .10))
    s.line(q, ink, 8.5)
    return s


@style('topographic', 'Topographic', 'Digital & abstract', 'Your facial relief as stacked elevation contours.')
def topographic(c):
    f = Fig(c.spec, cy=480, s=196, round=.0, pose=c)
    p = f.pal
    n = 1024
    # relief: inflated silhouettes + features measured from the face
    fig = {}
    face = G.poly(f.face())
    for nm, q in (('face', face), ('hair', None if not c.spec.hair else G.poly(np.vstack(f.hair(.04)[0:1])))):
        fig[nm] = mask(q) if q is not None else np.zeros((n, n), F)
    b = f.bust(drop=.40)
    body = mask(G.poly(b['torso']).union(G.poly(b['neck'])))
    head = R.clamp(fig['face'] + fig['hair'])
    y, x = np.mgrid[0:n, 0:n].astype(F)
    if f.arm:
        ps = {k: mask(g_) for k, g_, _ in parts(f)}
        body, fig = np.maximum(ps['torso'], ps['flapL']), dict(face=ps['face'], hair=ps['face'] * 0)
    H = R.blur(R.dome(R.clamp(body), 150), 12) * .55
    if f.arm:
        H, head = R.blur(R.dome(body, 60), 6) * 1.6 + R.blur(ps['flapL'], 4) * 16, body * 0
        H = np.maximum(H, (R.blur(R.dome(ps['face'], 46), 4) * 2.2 + 118) * ps['face'] - ps['nose'] * 14)
    H = np.maximum(H, R.blur(R.dome(head, 210), 9) * 1.0 + head * 70)
    H = H + R.blur(fig['hair'], 6) * 32
    u = f.s
    bump = lambda cx, cy, sx, sy, a: a * np.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))
    nx, ny = f.at(0, .46)
    H0 = H.copy()
    H += bump(nx, ny, .15 * u, .15 * u, 62) + bump(nx, f.at(0, .12)[1], .09 * u, .34 * u, 34)
    for sx in (-1, 1):
        H += bump(*f.at(sx * .56, .58), .24 * u, .20 * u, 26)
        H -= bump(*f.at(sx * .45, .0), .20 * u, .11 * u, 26)
        H += bump(*f.at(sx * .48, -.28), .27 * u, .07 * u, 26)
    mx, my, w = f.mouth()
    H += bump(mx, f.at(0, 1.38)[1], .22 * u, .15 * u, 26)
    lip = R.blur(mask(f.lips(mx, my - 26, w * 1.12, 66, .24)), 7)
    H -= lip * 20
    H = R.blur(H0 if f.arm else H, 2.0)
    hi = 262.0 if f.arm else float(H.max())
    L = 24
    q = H / hi * L
    lev = np.floor(q)

    def ramp(cols, lo_, hi_):
        lut = np.stack([K.rgb2lab(R.rgb(h)) for h in cols])
        t = np.clip((lev - lo_) / (hi_ - lo_), 0, 1) * (len(cols) - 1)
        i = np.clip(t.astype(int), 0, len(cols) - 2)
        return K.lab2rgb(lut[i] * (1 - (t - i))[..., None] + lut[i + 1] * (t - i)[..., None]).astype(F)
    im = ramp([K.from_lch(.86, .055, 205), K.from_lch(.72, .09, 235), K.from_lch(.55, .10, 262), K.from_lch(.44, .09, 272)], 0, 8)
    fm, hm = (R.blur(fig['face'], .8) > .5), (R.blur(fig['hair'], .8) > .5)
    sk_ = ramp([K.tweak(p.skin, dL=-.12, c=1.25), p.skin, K.tweak(p.skin, dL=.06), K.tweak(p.skin, dL=.13, c=.75)], L * .30, L * .97)
    hr_ = ramp([K.from_lch(.30, .06, 265), K.from_lch(.42, .08, 262), K.from_lch(.56, .09, 250)], L * .35, L * .95)
    im = np.where(fm[..., None], sk_, im)
    im = np.where(hm[..., None], hr_, im)
    gy, gx = np.gradient(q)
    gm = np.maximum(np.hypot(gx, gy), 1e-4)
    fr = np.abs(q - np.round(q)) / gm
    major = (np.round(q) % 4 == 0)
    ln = R.clamp((1.05 + major * .75) - fr + .5) * (q > .4)
    sh = np.zeros((n, n), F)                               # each layer casts a small shadow
    up = R.warp(lev.astype(F), np.full((n, n), -5.), np.full((n, n), -8.))
    sh = R.blur(R.clamp(up - lev), 3)
    im = im * (1 - sh * .26)[..., None]
    im = R.over(im, K.from_lch(.30, .06, 262), ln * .42)
    grid = np.maximum(R.clamp(1.1 - np.abs((x % 128) - 64)), R.clamp(1.1 - np.abs((y % 128) - 64))) * (q < .5)
    im = R.over(im, '#ffffff', grid * .5)
    if f.arm:
        return R.clamp(R.over(im, '#1c2440', ps['nose'] * .8))
    s = SVG()
    for kk in 'LR':
        ex, ey, *_ = f.eye(kk)
        s.line(arc(ex, ey, 25, -10), '#1c2440', 10) if c.blink else s.ell(ex, ey, 14, 18, '#1c2440')
        q_, t_ = f.brow(kk, .02)
        s.path(G.taper(q_, t_ * .5, t_ * .8, t_), '#1c2440')
    if c.mouth:
        draw_grin(s, f, mx, my - 20, w * .92, 48, dark='#1c2440', teeth='#ffffff', tongue='#c9645f', line='#1c2440', lw=5)
    else:
        s.path(f.lips(mx, my - 20, w * .92, 48, .22), '#ffffff', stroke='#1c2440', stroke_width=5, stroke_linejoin='round')
    d = s.png()
    return R.clamp(R.over(im, d[..., :3], d[..., 3]))


@style('confetti', 'Confetti Dots', 'Digital & abstract', 'Packed circles, small where detail matters. Stand back and it smiles.')
def confetti(c):
    f = Fig(c.spec, cy=478, s=192, round=.4, down=.92, pose=c)
    p = f.pal
    n = 1024
    s = SVG()
    s.rect(0, 0, n, n, p.tint(.90, .07))
    lab = np.zeros((n, n), int)
    ps = parts(f, .045, 100, eye=(3, 3), brow=.1, mouth=(.1, 3))
    for i, (k, g, col) in enumerate(ps):
        s.path(g, dict(torso=K.from_lch(.42, .08, 270), flapL=K.from_lch(.55, .10, 265), flapR=K.from_lch(.55, .10, 265), hair=K.tweak(p.hair, dL=.03)).get(k, col))
        if k != 'cheek':
            lab[mask(g) > .5] = i + 1
    ref = s.png()[..., :3]
    from scipy.ndimage import distance_transform_edt as edt
    e = np.zeros((n, n), bool)
    e[:-1] |= lab[1:] != lab[:-1]
    e[:, :-1] |= lab[:, 1:] != lab[:, :-1]
    d = edt(~e).astype(F)
    out = SVG()
    out.rect(0, 0, n, n, K.from_lch(.965, .012, 85))
    for k, g, col in ps:                                   # quiet under-colour keeps the silhouette whole
        if k in ('neck', 'torso', 'flapL', 'flapR', 'earL', 'earR', 'face', 'hair'):
            col = K.from_lch(.46, .08, 270) if k in ('torso', 'flapL', 'flapR') else K.tweak(p.hair, dL=.12) if k == 'hair' else p.skin_l
            out.path(g, K.mix(col, '#f8f4ec', .30))
    free = d.copy()                                        # room left at each pixel
    yy, xx = np.mgrid[0:n, 0:n].astype(F)
    rmax = np.where(lab == 0, 27, 17).astype(F)
    small = np.isin(lab, [i + 1 for i, q in enumerate(ps) if q[0] in ('eye', 'brow', 'nose', *MOUTH)])
    def place(px, py, rad, h):
        out.circle(px, py, rad - .8, h)
        np.minimum(free, np.hypot(xx - px, yy - py) - rad, out=free)
    for k in '' if f.arm else 'LR':                        # features first, so they always read
        ex, ey, *_ = f.eye(k)
        if c.blink:
            for q in G.resample(arc(ex, ey, 26, -10), 5):
                place(*q, 6.5, p.ink)
        else:
            place(ex, ey, 23, p.ink)
            out.circle(ex + 7, ey - 8, 6.5, '#fff')
        for q in G.resample(f.brow(k, .05)[0], 7):
            place(*q, 7.8, p.brow)
    mx, my, w = f.mouth()
    if c.mouth:
        g, teeth, _ = viseme(c.mouth, mx, my - 26, w * .95, 54)
        if c.mouth == 'M':
            for q in G.resample(arc(mx, my - 6, w * .55, 7), 7):
                place(*q, 7.2, '#a63d47')
        else:
            out.path(g, inside(f.pal, '#5e2830'))
            np.minimum(free, edt(mask(g) < .5) - 5, out=free)
            for q in G.resample(g, max(int(G.length(g, True) / 14.5), 8), True):
                place(*q, 7.4, '#a63d47')
            if teeth is not None:
                a, b_ = teeth[:, 0].min() + 14, teeth[:, 0].max() - 14
                for i in range(6):
                    place(a + (b_ - a) * i / 5, teeth[:, 1].min() + 13, 7.6, '#ffffff')
    elif not f.arm:
        for q in G.resample(arc(mx, my - 24, w * .92, 11), 10):
            place(*q, 9.5, '#ffffff')
        for q in G.resample(arc(mx, my - 4, w * .86, 31), 12):
            place(*q, 8.2, '#a63d47')
    for rad in (27, 21, 17, 13, 10, 7.5, 5.5, 4.0):
        pts = np.random.default_rng(int(rad * 10)).uniform(0, n, (int(5200 * (12 / rad) ** 1.3), 2))
        ok = (free[pts[:, 1].astype(int), pts[:, 0].astype(int)] >= rad) & (rmax[pts[:, 1].astype(int), pts[:, 0].astype(int)] >= rad)
        for px, py in pts[ok]:
            ix, iy = int(px), int(py)
            if free[iy, ix] < rad:
                continue
            col = K.rgb2lab(ref[iy, ix])
            sm = small[iy, ix]
            r = np.random.default_rng((ix, iy))            # by place: dots away from a moving part stay put
            col = col + np.r_[r.normal(0, .012 if sm else .032), r.normal(0, .004 if sm else .016, 2)]
            if lab[iy, ix] == 0:
                col = col + np.r_[0, r.normal(0, .012, 2)]
            h = K.rgb2hex(K.lab2rgb(col))
            out.circle(px, py, rad - .8, h)
            if rad > 9 and r.random() < .28:               # ringed dots
                out.circle(px, py, rad * .55, K.tweak(h, dL=.055))
            R0 = int(rad + 30)
            x0, x1, y0, y1 = max(ix - R0, 0), min(ix + R0, n), max(iy - R0, 0), min(iy + R0, n)
            w = free[y0:y1, x0:x1]
            np.minimum(w, np.hypot(xx[y0:y1, x0:x1] - px, yy[y0:y1, x0:x1] - py) - rad, out=w)
    return out
