"""Painting and printmaking."""
import cv2
import numpy as np

from .. import color as K
from .. import geom as G
from .. import raster as R
from ..figure import Fig, almond, arc, draw_almond_eyes, draw_brows, draw_bust, draw_ears, draw_grin, shine, strands, viseme
from ..svg import SVG, mask
from . import style
from .character import leaf
from .comic import tone
from .craft import MOUTH, parts, visible

F = np.float32


def lip_box(lm):
    """Mouth position from the landmarks, as viseme() arguments."""
    from ..analyze import LIP_OUT
    q = lm[LIP_OUT]
    w = np.ptp(q[:, 0]) / 2
    return q[:, 0].mean(), q[:, 1].min() + w * .14, w * .86, w * .60


def repose(im, lm, c):
    """Paint closed lids or a drawn speaking mouth over the pixels, before a style paints them."""
    from ..analyze import EYE, LIP_OUT
    u = abs(lm[454, 0] - lm[234, 0]) / 2
    at = lambda x, y: np.median(im[max(int(y) - 5, 0):int(y) + 6, max(int(x) - 5, 0):int(x) + 6].reshape(-1, 3), 0)
    y = np.arange(1024, dtype=F)[:, None, None]

    def cover(im, q, a, b, soft):
        """Fill q with a blend from the colour at a (above) to the colour at b (below)."""
        t = np.clip((y - a[1]) / (b[1] - a[1]), 0, 1)
        fill = (at(*a) * (1 - t) + at(*b) * t) * np.ones((1, 1024, 1), F)
        return R.over(im, fill.astype(F), R.blur(mask(q), soft))
    s = SVG()
    if c.blink:
        for e in EYE.values():
            q = lm[[*e['top'], *e['bot'], e['out'], e['inn']]]
            m, r = q.mean(0), np.ptp(q[:, 0]) / 2
            im = cover(im, G.ellipse(*m, r * 1.22, r * .74), m - [0, r * .80], m + [0, r * .95], u * .02)
            s.path(G.taper(arc(*m, r * .95, -r * .20), u * .012, u * .012, u * .036), '#2a1d1c')
    if c.mouth:
        q = lm[LIP_OUT]
        m = q.mean(0)
        r = np.ptp(q, axis=0) / 2
        im = cover(im, G.ellipse(*m, r[0] * 1.14, r[1] * 1.28, power=2.4), (m[0], m[1] - r[1] * 1.55), (m[0], m[1] + r[1] * 1.62), u * .03)
        g, teeth, tongue = viseme(c.mouth, *lip_box(lm))
        s.path(g, '#5a2226', stroke=c.spec.lips, stroke_width=u * .05, stroke_linejoin='round')
        for t, col in ((tongue, '#c9645f'), (teeth, '#fbf6ee')):
            if t is not None:
                s.path(t, col)
    d = s.png()
    return R.over(im, d[..., :3], d[..., 3]).astype(F)


def portrait(c, zoom=1.0, dy=0, smooth=2, lift=.0):
    """Photo pixels, evened out so painted styles look rested rather than gritty.
    Returns (rgb, masks dict) at 1024, optionally zoomed around the face."""
    if c.arm:
        from ..arms import arm_photo
        return arm_photo(c)
    ph = c.photo
    im = (ph.rgb * 255).astype(np.uint8)
    for _ in range(smooth):
        im = cv2.bilateralFilter(im, 9, 28, 9)
    im = im.astype(F) / 255
    lab = K.rgb2lab(im).astype(F)
    sk = (ph.skin + ph.body) > .5
    if sk.sum() > 500:                                    # soften one-sided shadows on skin
        L = lab[..., 0]
        w = R.blur(sk.astype(F), 45)
        low = R.blur(L * sk, 45) / np.maximum(w, .02)
        target = np.percentile(L[sk], 62)
        lab[..., 0] = np.where(sk, L + (target - low) * .55 + lift, L + lift)
        im = K.lab2rgb(lab).astype(F)
    A = np.float32([[zoom, 0, 512 - 512 * zoom], [0, zoom, 470 - 512 * zoom + dy]])
    t = lambda a: cv2.warpAffine(a.astype(F), A, (1024, 1024), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lm = np.c_[ph.lm[:, 0] * zoom + A[0, 2], ph.lm[:, 1] * zoom + A[1, 2]]
    im = t(im)
    if c.blink or c.mouth:
        im = repose(im, lm, c)
    return im, dict(hair=t(ph.hair), skin=t(ph.skin), body=t(ph.body), cloth=t(ph.cloth), person=t(ph.person)), lm


def feature_tone(T, lm, c):
    """Make eyes, brows and smile survive tonal reduction: redraw them from the
    landmarks into the tone map (0 = ink, 1 = paper)."""
    from ..analyze import EYE, LIP_IN, LIP_OUT
    if c.arm:
        return T
    s, spec = SVG(), c.spec
    P_ = lambda ids: lm[ids]
    u = abs(lm[454, 0] - lm[234, 0]) / 2
    for side, e in EYE.items():
        a = np.vstack([P_([e['out']]), P_(e['top'])[::1], P_([e['inn']])])
        a = a[np.argsort(a[:, 0])]
        b = np.vstack([P_([e['out']]), P_(e['bot']), P_([e['inn']])])
        b = b[np.argsort(b[:, 0])]
        up = a - np.c_[np.zeros(len(a)), np.sin(np.linspace(0, np.pi, len(a))) * u * .022]
        eye = np.vstack([up, b[::-1]])
        if c.blink:
            m, r = eye.mean(0), np.ptp(eye[:, 0]) / 2
            s.path(G.taper(arc(*m, r, -r * .22), u * .02, u * .02, u * .05), '#050505')
        else:
            s.path(eye, '#f4f4f4')
            with s.group(clip_path=s.clip(eye)):
                ix, iy = lm[e['iris'], :2]
                s.circle(ix, iy, u * .083, '#0a0a0a')
                s.circle(ix + u * .028, iy - u * .03, u * .022, '#ffffff')
            s.path(G.taper(G.spline(up, 6), u * .022, u * .022, u * .042), '#050505')
        br = (P_(e['brow_up']) + P_(e['brow_lo'])) / 2
        br = G.spline(br - [0, u * .01], 8)
        s.path(G.taper(br, u * .035, u * .06, u * .085), '#1c1c1c')
    inn = P_(LIP_IN)
    if c.mouth:
        g, teeth, _ = viseme(c.mouth, *lip_box(lm))
        s.path(g, '#101010', stroke='#101010', stroke_width=u * .02, stroke_linejoin='round')
        if teeth is not None:
            s.path(teeth, '#fdfdfd')
    else:
        s.path(P_(LIP_OUT), '#8a8a8a')
        if spec.mouth['open'] > .03:
            s.path(inn, '#fdfdfd' if spec.mouth['teeth'] else '#222', stroke='#202020', stroke_width=u * .02, stroke_linejoin='round')
        else:
            i = inn[np.argsort(inn[:, 0])]
            s.path(G.taper(G.smooth(G.resample(i, 30), 3, False), u * .015, u * .015, u * .035), '#202020')
        for a in (61, 291):
            s.circle(*lm[a], u * .022, '#202020')
    d = s.png()
    return T * (1 - d[..., 3]) + d[..., 0] * d[..., 3]


def orient(L, s=6):
    """Stroke direction: along edges, smoothed so strokes flow."""
    L = R.blur(L, 1.5)
    gx, gy = cv2.Sobel(L, cv2.CV_32F, 1, 0), cv2.Sobel(L, cv2.CV_32F, 0, 1)
    a, b, c = R.blur(gx * gx, s), R.blur(gy * gy, s), R.blur(gx * gy, s)
    return .5 * np.arctan2(2 * c, a - b) + np.pi / 2


@style('watercolour', 'Watercolour', 'Paint & print', 'Loose washes, blooms and darkened edges over a pencil sketch.')
def watercolour(c):
    f = Fig(c.spec, cy=470, s=176, round=.3, down=.93, pose=c)
    p = f.pal
    n = 1024
    grain = R.noise(n, 3, 4, 2)
    im = R.canvas('#fbf7ee') * (1 + grain * .012)[..., None]
    dx, dy = R.noise(n, 60, 1, 4) * 4.0, R.noise(n, 60, 2, 4) * 4.0

    def wash(im, m, col, dens=.9, edge=.55, bloom=.3, seed=0, soft=1.0):
        m = R.warp(m, dx, dy)
        m = R.blur(m, soft)
        inner = R.blur(m, 7)
        rim = R.clamp(m - inner) * 2.0
        d = m * (dens + bloom * R.noise(n, 120, seed + 20, 5) * .5 + rim * edge + grain * .045)
        ab = -np.log(np.clip(R.rgb(col), .02, .995))
        return im * np.exp(-ab * np.clip(d, 0, 2.2)[..., None])
    y, x = np.mgrid[0:n, 0:n].astype(F)
    blob = lambda cx, cy, r, sd: R.clamp((1 - np.hypot((x - cx) / r, (y - cy) / (r * .85)) + R.noise(n, 210, sd, 5) * .22) * 7)
    for cx, cy, r, col, sd in ((400, 420, 400, p.tint(.86, .10), 31), (690, 330, 290, p.tint(.84, .10, 45), 32), (650, 610, 330, p.tint(.88, .10, -40), 33)):
        im = wash(im, blob(cx, cy, r, sd), col, .75, .7, .7, sd, 1.4)
    ps = parts(f, .045, 105, eye=(14, 17), brow=1.05, mouth=(.92, 50))
    ps = visible(ps)
    fig = np.zeros((n, n), F)
    for k, g, _ in ps:
        fig = np.maximum(fig, mask(g.buffer(-2)))
    keep = R.warp(fig, dx, dy)
    im = R.over(im, R.canvas('#fbf7ee') * (1 + grain * .012)[..., None], keep * .93)
    fade = R.clamp((1010 - y + R.noise(n, 90, 77, 4) * 34) / 120)
    for i, (k, g, col) in enumerate(ps):
        if k in ('eye', *MOUTH):
            continue
        g = g.buffer(-2.2) if k not in ('nose', 'brow') else g
        m = mask(g)
        if k == 'face' and not f.arm:
            m = m * (1 - mask(G.poly(f.lips(f.mouth()[0], f.mouth()[1] - .11 * f.s, f.mouth()[2] * .92, 50, .22))))
        if k in ('torso', 'flapL', 'flapR', 'neck'):
            m = m * (fade if k == 'torso' else 1)
        if k == 'cheek':
            im = wash(im, R.blur(m, 15), p.blush, .55, 0, .1, i, 3)
        elif k == 'hair':
            sh = np.zeros((n, n), F)
            for a0, a1 in ((-84, -42),):
                q = shine(f, a0, a1, .66, .20)
                if q is not None:
                    sh = R.blur(mask(q), 5)
            im = wash(im, m * (1 - sh * .7), K.tweak(p.hair_l, dL=.12), .85, .8, .35, i)
            dk = m * R.clamp(.55 + R.noise(n, 46, 50, 3) * .5) * (1 - sh)
            im = wash(im, R.blur(dk, 2), K.tweak(p.hair, dL=.06), .75, .5, .4, i + 3)
        elif k == 'torso':
            im = wash(im, m, K.from_lch(.52, .07, 265), 1.1, .7, .45, i)
        elif k.startswith('flap'):
            im = wash(im, m, K.from_lch(.62, .06, 265), .9, .8, .5, i)
        else:
            im = wash(im, m, K.tweak(col, dL=.09), .85, .55, .16, i)
    # shadow glaze on one side of the face
    g = G.poly(np.vstack([f.at(-1.3, -.5), f.at(-.62, -.2), f.at(-.66, .5), f.at(-.38, 1.2), f.at(.15, 1.5), f.at(0, 1.9), f.at(-1.4, 1.9)])).intersection(G.poly(f.face()))
    if not f.arm:
        im = wash(im, R.blur(mask(g), 5), p.skin_d, .30, .25, .12, 60, 2)
    s = SVG()                                              # pencil + a few brush accents
    pc = K.from_lch(.38, .02, 60)
    jit = lambda q, sd: G.wobble(G.resample(q, 90), 1.7, 7, sd, False)
    if f.arm:
        for i, (k, g, _) in enumerate(ps):
            for q in G.rings(g):
                s.line(jit(q, i), K.tweak(p.skin_dd, dL=-.06) if k == 'nose' else pc, 3 if k == 'nose' else 1.9, opacity=.7)
        d = s.png()
        return R.clamp(R.over(R.clamp(im), d[..., :3], d[..., 3]))
    for i, q in enumerate([f.face(), *f.hair(.03, 110)]):
        for j in range(2):
            s.line(jit(q, i * 3 + j), pc, 1.7, opacity=.55)
    for i, q in enumerate(strands(f, 9, (.4, 1), 6)):
        s.line(jit(q, 40 + i), pc, 1.5, opacity=.5)
    b = f.bust()
    for i, k in enumerate(('flapL', 'flapR', 'placket')):
        if k in b:
            s.line(jit(b[k], 60 + i), pc, 1.7, opacity=.55)
    for k in 'LR':
        ex, ey, *_ = f.eye(k)
        if c.blink:
            s.line(arc(ex, ey, 24, -9), p.ink, 7)
        else:
            s.ell(ex, ey, 14, 18, p.ink, opacity=.92)
            s.circle(ex + 5, ey - 7, 4.6, '#fff')
    mx, my, w = f.mouth()
    if c.mouth:
        draw_grin(s, f, mx, my - .11 * f.s, w * .92, 50, dark='#7d3a3c', tongue='#dd8a80', teeth='#fdf8ee', line=K.tweak(p.lips, dL=-.18), lw=3.2)
    else:
        s.line(jit(f.lips(mx, my - .11 * f.s, w * .92, 50, .22), 80), K.tweak(p.lips, dL=-.18), 3.2, opacity=.8)
    im = R.clamp(im)
    r = np.random.default_rng(9)
    for i in range(26):                                    # splatter
        q, rad = r.normal(512, 330, 2), r.gamma(1.6, 2.6) + 1.5
        if fig[int(np.clip(q[1], 0, 1023)), int(np.clip(q[0], 0, 1023))] < .1:
            im = wash(im, mask(G.ellipse(*q, rad)), p.tint(.70, .13, r.choice([0, 45, -40])), .8, .4, .1, 3, .8)
    d = s.png()
    return R.clamp(R.over(im, d[..., :3], d[..., 3] * R.clamp(.86 + grain * .16)))


def sitter(c):
    """The softly shaded drawing that the gouache brush copies.
    -> rgb, masks, where fine brushes may go, where the finest may go."""
    if c.arm:
        im, m, _ = portrait(c)
        z = m['person'] > .5
        return im, m, z, z & (m['skin'] > .5)
    f = Fig(c.spec, cy=470, s=186, round=.08, pose=c)
    p, s = f.pal, SVG()
    draw_bust(s, f, width=2.0)
    draw_ears(s, f, inner=p.skin_dd)
    face = f.face()
    s.path(face, p.skin)
    x0, y0 = f.at(0, .5)
    with s.group(clip_path=s.clip(face)):
        s.path(np.vstack([f.at(-1.3, -1.2), f.at(-.70, -.7), f.at(-.62, .1), f.at(-.50, .75), f.at(-.20, 1.25), f.at(0, 1.7), f.at(-1.4, 1.9)]), p.skin_dd, opacity=.62, filter=s.blur(26))
        s.ell(*f.at(.40, -.45), 90, 100, p.skin_l, opacity=.8, filter=s.blur(30))
        for sx, op in ((-1, .30), (1, .42)):
            s.ell(*f.at(sx * .52, .50), 58, 46, p.blush, opacity=op, filter=s.blur(20))
            s.ell(*f.at(sx * .44, -.02), 60, 30, p.skin_d, opacity=.5, filter=s.blur(13))
        s.ell(*f.at(.55, .30), 44, 28, p.skin_l, opacity=.65, filter=s.blur(14))
        s.path(np.vstack([f.at(-.10, -.05), f.at(-.02, .0), f.at(-.01, .55), f.at(-.19, .58)]), p.skin_dd, opacity=.6, filter=s.blur(9))
        s.line(np.vstack([f.at(.03, .02), f.at(.04, .44)]), p.skin_l, 16, opacity=.8, filter=s.blur(6))
        s.ell(*f.at(0, 1.02), 70, 22, p.skin_d, opacity=.55, filter=s.blur(13))
        for h in f.hair(.035, 105):
            s.path(h + [-6, 24], p.skin_dd, opacity=.55, filter=s.blur(10))
    for h in f.hair(.03, 110, .02):
        s.path(h, p.hair)
        with s.group(clip_path=s.clip(h)):
            for i, q in enumerate(strands(f, 15, (.4, 1), 5)):
                s.path(G.taper(q, 4, 4, 20), (K.tweak(p.hair, L=.44, C=.05), p.hair_d, p.hair_l)[i % 3], opacity=.8, filter=s.blur(4))
    d = s.png()
    s = SVG()
    x, y = f.at(0, .57)
    s.path(G.taper(G.bezier((x - 27, y - 3), (x, y + 17), (x + 27, y - 3)), 4, 4, 9), p.skin_dd)
    draw_brows(s, f, p.brow, .03, thick=1.05, ends=(.4, .8))
    if c.blink:
        for k in 'LR':
            x, y, *_ = f.eye(k, -.02)
            s.path(G.taper(arc(x, y + 2, 37, 9), 5, 5, 11), '#2a1c1a')
    else:
        draw_almond_eyes(s, f, 1.5, lash='#2a1c1a', lw=9)
    x, y, w = f.mouth()
    draw_grin(s, f, x, y - 16, w * .80, 40, .24, dark='#6a2b2e', line=K.tweak(p.lips, dL=-.06), lw=7, teeth='#f6ede0')
    e = s.png()
    im, a = R.over(d[..., :3], e[..., :3], e[..., 3]).astype(F), np.maximum(d[..., 3], e[..., 3]).astype(F)
    hair = np.max([mask(h) for h in f.hair(.03, 110, .02)] or [np.zeros((1024, 1024), F)], 0)
    fc = mask(face) > .5
    det = SVG()                                            # the same area for every pose, so the brushwork around it holds still
    for k in 'LR':
        x, y, *_ = f.eye(k)
        det.ell(x, y, 66, 44, '#fff')
        q, tk = f.brow(k, .03)
        det.path(G.taper(q, tk * 2, tk * 2, tk * 2.4), '#fff')
    x, y, w = f.mouth()
    det.ell(x, y + 14, w * 1.15, 74, '#fff')
    det.ell(*f.at(0, .58), 44, 26, '#fff')
    return im, dict(person=a, hair=hair), fc, det.png()[..., 3] > .5


@style('gouache', 'Painted Portrait', 'Paint & print', 'A drawn portrait repainted stroke by stroke, coarse brush first.')
def gouache(c):
    im, m, face, detail = sitter(c)
    n = 1024
    p = Fig(c.spec).pal
    y, x = np.mgrid[0:n, 0:n].astype(F)
    bg = R.canvas(p.tint(.80, .09)) + (R.rgb(p.tint(.90, .08, -28)) - R.rgb(p.tint(.80, .09))) * R.clamp((900 - y) / 800 + R.noise(n, 240, 3, 3) * .18)[..., None]
    per = R.clamp(m['person'])
    im = R.over(bg, im, per)
    L = K.rgb2lab(im)[..., 0].astype(F)
    ang = orient(L, 7)
    ang_bg = .6 + R.noise(n, 260, 5) * .7
    ang = np.where(per > .4, ang, ang_bg)
    cv = R.canvas(p.tint(.62, .09)).copy()
    hgt = np.zeros((n, n), F)
    for rad, thr in ((30, .0), (15, .035), (8, .035), (4, .035), (2, .045)):
        r = np.random.default_rng(rad)
        ref = R.blur(im, rad * .55)
        err = np.abs(R.blur(cv, 1) - ref).sum(-1)
        step = max(int(rad * .95), 3)
        gy, gx = np.mgrid[step // 2:n:step, step // 2:n:step]
        pts = np.c_[gx.ravel(), gy.ravel()] + r.uniform(-step / 2, step / 2, (gx.size, 2))
        r.shuffle(pts)
        pts = np.clip(pts, 0, n - 1)
        jit = np.c_[r.normal(0, .028, len(pts)), r.normal(0, .010, (len(pts), 3)), r.uniform(.3, 1, len(pts))]   # fixed per stroke, whatever the pose
        xi, yi = pts.astype(int).T
        ok = err[yi, xi] > thr * 3
        if rad <= 8:
            ok &= (per[yi, xi] > .15)
        if rad <= 4:
            ok &= (face[yi, xi] > 0) | (m['hair'][yi, xi] > .3) | (err[yi, xi] > .28)
        if rad <= 2:
            ok &= detail[yi, xi] > 0
        for (px, py), jt in zip(pts[ok], jit[ok]):
            q, a0 = [(px, py)], None
            col = ref[int(py), int(px)]
            for _ in range(7 if rad > 2 else 4):
                a = ang[int(py), int(px)]
                if a0 is not None and np.cos(a - a0) < 0:
                    a += np.pi
                a0 = a
                px, py = px + np.cos(a) * rad * 1.1, py + np.sin(a) * rad * 1.1
                if not (0 <= px < n and 0 <= py < n) or np.abs(ref[int(py), int(px)] - col).sum() > .13:
                    break
                q.append((px, py))
            if len(q) < 2:
                q.append((q[0][0] + rad * .5, q[0][1]))
            q = np.int32(np.array(q) * 8)
            col = col * (1 + jt[0]) + jt[1:4]
            cv2.polylines(cv, [q], False, col.tolist(), int(rad * 1.7), cv2.LINE_AA, 3)
            cv2.polylines(hgt, [q], False, float(jt[4]), int(rad * 1.7), cv2.LINE_AA, 3)
    # bristle relief
    br = R.noise(n, 3, 8, 2)
    nr = R.normals(R.blur(hgt, 1.2) * 1.6 + br * .10, .5)
    df, sp = R.light(nr, (-.5, -.7, 1.3), .55, .10, 20)
    return R.clamp(cv * (df / .90)[..., None] + sp[..., None] * .25)


@style('riso', 'Risograph', 'Paint & print', 'Two spot inks, slightly misregistered, on uncoated stock.', 'photo')
def riso(c):
    im, m, lm = portrait(c, 1.0, 20, 4, .03)
    n = 1024
    y, x = np.mgrid[0:n, 0:n].astype(F)
    L = K.rgb2lab(R.clamp(im))[..., 0].astype(F)
    per = R.clamp(m['person'])
    sk = R.clamp(m['skin'] + m['body'])
    a, b = np.percentile(L[per > .5], [3, 97])
    T = R.clamp((L - a) / (b - a))
    T = feature_tone(R.blur(T, 1.2), lm, c)
    pink = '#ff5f6d'
    teal = '#1d6f6b' if K.lch(c.spec.accents[0])[2] > 90 else '#2a4b9b'
    # plate 1 (warm): sun disc + skin mid-tones, plate 2 (cool): shadows, hair, clothes
    sun = R.clamp(395 - np.hypot(x - 512, y - 430)) * (1 - per)
    p1 = sun * .92 + per * (sk * R.clamp(1.02 - T * .95) * .72 + (1 - sk) * .30 * (1 - T))
    band = R.clamp((y - 700) / 6) * (1 - per) * (.5 + .5 * np.sign(np.sin((y - 700) / 11)))
    p2 = per * (sk * R.clamp(.80 - T * 1.20) + (1 - sk) * R.clamp(1.06 - T * .8)) + band * .8
    dots = tone(n, 9, 75, R.clamp(p1), 1.6)
    p1 = np.where(sun > .5, p1, dots)
    grain = R.noise(n, 1.4, 5) * .5 + .5
    p2 = R.clamp((p2 - .28 * R.clamp(grain) - .02) * 3.4)
    reg = lambda a, dx, dy: np.roll(a, (dy, dx), (0, 1))
    speck = lambda sd: 1 - R.clamp(R.noise(n, 2.4, sd) - 2.15) * .9 - (R.noise(n, 130, sd + 1, 3) * .05).clip(0, .15)
    out = R.canvas('#f6f0e2') * (1 + R.noise(n, 3, 2, 2)[..., None] * .011)
    for pl, col, sd in ((reg(p1, 5, -4), pink, 21), (reg(p2, -2, 2), teal, 23)):
        t = R.clamp(pl * speck(sd))[..., None] * .94
        out = out * (1 - t + t * R.rgb(col))
    edge = R.clamp(np.minimum.reduce([x, y, n - x, n - y]) - 42)
    return R.over(R.canvas('#f6f0e2') * (1 + R.noise(n, 3, 2, 2)[..., None] * .011), out, edge)


@style('woodblock', 'Woodblock Print', 'Paint & print', 'Bokashi sky, rolling waves and brush-weight outlines on washi.')
def woodblock(c):
    f = Fig(c.spec, cy=490, s=172, round=.35, down=.95, pose=c)
    p, s = f.pal, SVG()
    n, ln = 1024, '#26262e'
    y, x = np.mgrid[0:n, 0:n].astype(F)
    grain = R.noise(n, 9, 3, 3, 9, .35)
    sky = R.canvas('#efe2c4')
    sky = R.over(sky, '#27476e', R.clamp((240 - y + grain * 7) / 240) ** 1.3 * .95)
    sky = R.over(sky, '#e6a58c', R.clamp((y - 420) / 330) * .55)
    s.circle(700, 330, 170, '#d3442f', opacity=.94)
    # waves
    for i, (yy, col) in enumerate(((760, '#7fa9b8'), (840, '#477c97'), (925, '#24507a'))):
        w, h = 190 - i * 8, 62
        for j in range(-1, 8):
            cx = j * w + (i % 2) * w / 2
            for k in range(4, 0, -1):
                r = w * .62 * k / 4
                s.path(G.ellipse(cx, yy + 60, r, r * .86, a0=180, a1=360, n=40), col if k % 2 == 0 else '#efe2c4', stroke=ln, stroke_width=3)
        s.rect(0, yy + 58, n, 90, col)
    ps = parts(f, .035, 108, bust=dict(drop=.38), brow=.95)
    cols = dict(neck=K.tweak(p.skin, dL=.03, c=.8), face=K.tweak(p.skin, dL=.07, c=.75), torso='#39415f', flapL='#b64a34', flapR='#b64a34', earL=K.tweak(p.skin, dL=.03, c=.8), earR=K.tweak(p.skin, dL=.03, c=.8), hair='#23222a')

    def contour(q, w=6, closed=True):
        q = G.resample(q, 220, closed)
        th = 1 + .55 * np.sin(np.linspace(0, 2 * np.pi, len(q)) * 2 + 1)
        t = np.gradient(q, axis=0)
        t /= np.maximum(np.hypot(*t.T), 1e-6)[:, None]
        nn = np.c_[-t[:, 1], t[:, 0]] * (w / 2 * th)[:, None]
        s.path([np.vstack([q + nn, (q - nn)[::-1]])], ln)
    for k, g, _ in ps:
        if k in ('cheek', 'nose', 'eye', 'brow', *MOUTH):
            if f.arm:
                s.path(g, ln)
            continue
        s.path(g, cols[k])
        if k == 'torso':                                   # seigaiha pattern on the cloth
            with s.group(clip_path=s.clip(g)):
                for r_ in range(9) if not f.arm else range(-16, -8):
                    for j in range(-1, 18):
                        q = (j * 66 + (r_ % 2) * 33, 830 + r_ * 24)
                        for rr in (30, 20, 10):
                            s.path(G.ellipse(*q, rr, a0=180, a1=360, n=18), '#39415f', stroke='#8794b8', stroke_width=2)
        for q in G.rings(g):
            contour(q)
    if f.arm:
        d = s.png()
        im = R.over(sky, d[..., :3], d[..., 3])
        return R.paper(1 - (1 - im) * (1 - .16 * R.clamp(grain * .5 + .2))[..., None], .012, 6, .8)
    for h in f.hair(.035, 108):
        with s.group(clip_path=s.clip(h)):
            for q in strands(f, 21, (.5, 1), 3):
                s.path(G.taper(q, 1, 1, 3.4), '#6c6a78')
    draw_brows(s, f, ln, .05, thick=.85, ends=(.15, .7))
    for k, sx in (('L', -1), ('R', 1)):
        ex, ey, w, h = f.eye(k)
        if c.blink:
            s.path(G.taper(arc(ex, ey, 32, 7), 2, 2, 7), ln)
            continue
        e, m_ = almond(ex, ey, 70, 24, sx, 6)
        s.path(e, '#fbf5e6')
        with s.group(clip_path=s.clip(e)):
            s.circle(ex, ey - 1, 13, ln)
        s.path(G.taper(e[:m_], 8, 3, 7), ln)
        s.path(G.taper(e[m_ + 2:-2], 2, 3), ln)
    a, b = f.at(.05, .08), f.at(.03, .58)
    s.path(G.taper(G.bezier(a, (a[0] + 34, b[1] - 6), (b[0] - 8, b[1] + 2)), 2, 4, 6), ln)
    s.path(G.taper(G.bezier((b[0] - 32, b[1] - 6), (b[0] - 38, b[1] + 6), (b[0] - 22, b[1] + 6)), 2, 2, 5), ln)
    mx, my, w = f.mouth()
    if c.mouth:
        draw_grin(s, f, mx, my - 20, w * .74, 36, dark='#5c2622', tongue='#c0533f', teeth='#fbf5e6', line='#a83a2c' if c.mouth != 'M' else ln, lw=5)
    else:
        s.path(f.lips(mx, my - 20, w * .74, 32, .3), '#fbf5e6', stroke=ln, stroke_width=4)
        s.path(G.taper(arc(mx, my - 20, w * .80, 9), 3, 3, 7), '#a83a2c')
    if not c.mouth:
        s.path(G.taper(arc(mx, my + 30, w * .30, 5), 1, 1, 5), ln)
    s.rect(70, 90, 74, 176, '#f4ead0', stroke=ln, stroke_width=4)      # sprig cartouche + seal
    s.path(G.taper(G.bezier((104, 254), (112, 180), (106, 108)), 5, 2, 4), ln)
    for i, (yy, sd) in enumerate(((228, 1), (206, -1), (182, 1), (160, -1), (138, 1), (122, -1))):
        s.path(leaf(108, yy, 27, -90 + sd * 52, .34), '#4c6b4a')
    s.rect(84, 282, 46, 46, '#c33b28', 5)
    s.line(G.P((96, 294), (96, 316), (118, 316), (118, 294)), '#f4ead0', 5)
    d = s.png()
    im = R.over(sky, d[..., :3], d[..., 3])
    ink = 1 - .16 * R.clamp(grain * .5 + .2) - .05 * R.clamp(R.noise(n, 2, 6) - .6)
    im = 1 - (1 - im) * ink[..., None]
    fr = R.clamp(np.minimum.reduce([x, y, n - x, n - y]) - 30)
    im = R.over(R.canvas('#f1e6cd'), im, fr)
    return R.paper(im, .012, 6, .8)


@style('pencil', 'Coloured Pencil', 'Paint & print', 'Layered hatching on toothy paper, warm and unhurried.')
def pencil(c):
    f = Fig(c.spec, cy=470, s=180, round=.35, down=.93, pose=c)
    p = f.pal
    n = 1024
    tooth = R.noise(n, 2.4, 3) * .6 + R.noise(n, 1.3, 4) * .5
    im = R.canvas('#faf6ec') * (1 + tooth * .012)[..., None]
    wob = lambda sd: R.noise(n, 180, sd) * .10
    y, x = np.mgrid[0:n, 0:n].astype(F)

    def hatch(ang, sd, pitch=6.5, curve=None):
        """Streaky directional strokes, 0..1."""
        a = np.radians(ang) + wob(sd) if curve is None else curve
        if curve is None:
            u, v = x * np.cos(a.mean()) + y * np.sin(a.mean()), -x * np.sin(a.mean()) + y * np.cos(a.mean())
            v = v + R.noise(n, 150, sd + 1) * 5
        else:
            u, v = curve
        i = np.floor(v / pitch)
        rnd = (np.sin(i * 12.9898 + sd) * 43758.5453) % 1
        t = (u / 95 + rnd * 3) % 1
        w = np.cos((v / pitch - i - .5) * np.pi) * (.45 + .55 * np.sin(t * np.pi)) * (.75 + .5 * rnd)
        return w

    def lay(im, m, col, ang, press=.75, sd=0, curve=None):
        h = hatch(ang, sd, curve=curve)
        a = R.clamp((h * .9 + press - .62 + tooth * .24) * 1.5) * R.warp(m, R.noise(n, 30, 9) * 1.6, R.noise(n, 30, 10) * 1.6)
        return im * (1 - a[..., None] * (1 - R.rgb(col)) * .93)
    halo = R.blur(R.clamp((1 - np.hypot((x - 512) / 430, (y - 500) / 420) + R.noise(n, 130, 5, 3) * .10) * 5), 6)
    fig = R.clamp(sum(mask(g) for _, g, _ in parts(f)))
    im = lay(im, halo * (1 - fig), p.tint(.82, .12), -48, .66, 1)
    im = lay(im, halo * (1 - fig) * R.clamp((y - 330) / 500), p.tint(.70, .12, 30), -62, .42, 2)
    top = f.at(0, -1.75)
    px = f.map([c.spec.hair_part])[0][0]
    comb = (np.hypot(x - px, y - top[1]) * .9, np.arctan2(y - top[1] + 60, (x - px) * 1.2) * 215)
    for i, (k, g, col) in enumerate(visible(parts(f, .04, 105, mouth=(.92, 50)))):
        m = mask(g)
        if k in ('eye', 'brow', 'nose', *MOUTH):
            continue
        if k == 'face':
            if not f.arm:
                m = m * (1 - mask(f.lips(f.mouth()[0], f.mouth()[1] - .11 * f.s, f.mouth()[2] * .92, 50, .22)))
            im = lay(im, m, K.tweak(p.skin, dL=.10), 58, .86, 11)
            im = lay(im, m, K.tweak(p.skin, dL=.07, H=68), 40, .30, 12)
            sd = R.blur(mask(np.vstack([f.at(-1.4, -1), f.at(-.6, -.6), f.at(-.62, .5), f.at(-.3, 1.2), f.at(.3, 1.55), f.at(.3, 2), f.at(-1.4, 2)])), 26) * m
            im = lay(im, sd, p.skin_d, 70, .42, 13)
        elif k == 'cheek':
            im = lay(im, R.blur(m, 12), K.tweak(p.blush, dL=.04), 35, .58, 14)
        elif k == 'hair':
            sh = R.blur(mask(shine(f, -86, -40, .66, .16)), 7) if c.spec.hair else 0
            im = lay(im, m, p.hair_ll, 0, .92, 15, comb)
            im = lay(im, m * (1 - sh * .8), p.hair, 0, .64, 16, comb)
            im = lay(im, m * (1 - sh), K.tweak(p.hair, dL=-.04), 0, .34, 17, comb)
        elif k == 'torso':
            im = lay(im, m * R.clamp((1005 - y) / 40), K.from_lch(.52, .06, 270), 62, .82, 18)
            im = lay(im, m * R.clamp((1005 - y) / 40), p.cloth, 48, .55, 19)
        else:
            im = lay(im, m, K.tweak(col, dL=.05), 50 + i * 13, .78, 20 + i)
            im = lay(im, m, K.tweak(col, dL=-.05), 70 + i * 13, .30, 30 + i)
    s = SVG()
    if f.arm:
        for i, (k, g, _) in enumerate(parts(f)):
            for q in G.rings(g):
                s.line(G.wobble(G.resample(q, 120, True), 1.2, 6, i), p.skin_dd if k == 'nose' else K.tweak(p.hair, dL=.06), 4, opacity=.75, closed=True)
        d = s.png()
        return R.clamp(R.over(im, d[..., :3], d[..., 3]))
    for i, q in enumerate([f.face(), *f.hair(.035, 108)]):
        s.line(G.wobble(G.resample(q, 120, True), 1.4, 6, i), K.tweak(p.hair, dL=.06), 4, opacity=.75, closed=True)
    b = f.bust()
    for k in ('flapL', 'flapR'):
        if k in b:
            s.line(b[k], p.cloth_d, 4, closed=True, opacity=.7)
    for k in 'LR':
        q, t = f.brow(k, .02, thick=1.05)
        for j in range(3):
            s.line(G.wobble(q + [0, (j - 1) * t * .28], 1.2, 5, j, False), p.brow, 6, opacity=.8)
        ex, ey, *_ = f.eye(k)
        if c.blink:
            s.line(arc(ex, ey, 25, -10), p.ink, 8)
        else:
            s.ell(ex, ey, 15, 19, p.ink)
            s.circle(ex + 5, ey - 7, 5.5, '#fff')
    nx, ny = f.at(0, .57)
    s.line(G.wobble(G.bezier((nx - 18, ny - 2), (nx, ny + 17), (nx + 20, ny - 4)), .8, 4, 2, False), p.skin_dd, 6)
    mx, my, w = f.mouth()
    if c.mouth:
        draw_grin(s, f, mx, my - .11 * f.s, w * .92, 50, dark='#7a3a3a', line=K.tweak(p.lips, dL=-.12), lw=6)
    else:
        s.line(f.lips(mx, my - .11 * f.s, w * .92, 50, .22), K.tweak(p.lips, dL=-.12), 6, closed=True)
    d = s.png()
    return R.clamp(R.over(im, d[..., :3], d[..., 3] * R.clamp(.80 + tooth * .32)))


@style('linocut', 'Linocut', 'Paint & print', 'One dark ink, chunky gouge marks radiating behind you.')
def linocut(c):
    f = Fig(c.spec, cy=480, s=182, round=.35, down=.93, pose=c)
    n = 1024
    p = f.pal
    ink, cream = K.from_lch(.30, .06, 160) if 90 < K.lch(p.acc)[2] < 170 else '#1d2440', '#f3ead6'
    s = SVG()                                              # white = carved away
    s.rect(0, 0, n, n, '#000')
    r = np.random.default_rng(4)
    for i in range(150):                                   # sunburst gouges
        a = i / 150 * 2 * np.pi + r.normal(0, .006)
        r0, r1 = 395 + r.uniform(-26, 26), 780
        q0, q1 = (512 + r0 * np.cos(a), 470 + r0 * np.sin(a)), (512 + r1 * np.cos(a), 470 + r1 * np.sin(a))
        s.path(G.taper(G.P(q0, q1), 3, 26 + r.uniform(-7, 5), 13), '#fff')
    ps = parts(f, .04, 105, brow=1.35, mouth=(1.0, 56))
    D = {k: g for k, g, _ in ps}
    W = lambda g, w=9: s.path(g, '#000', stroke='#fff', stroke_width=w, stroke_linejoin='round')
    if f.arm:
        s = SVG()
        s.rect(0, 0, n, n, '#000')
        W(D['torso'], 14)
        for i in range(34):
            x0 = 110 + i * 14
            s.path(G.taper(G.P((x0, 484 + 9 * (i % 3)), (x0 + 34, 500 + 9 * (i % 3))), 1, 2, 7), '#fff')
        s.path(D['face'], '#fff')
        s.path(D['nose'].buffer(1.5), '#000')
        W(D['flapL'], 10)
        blk = 1 - s.png()[..., 0]
        blk = R.clamp((R.blur(R.warp(blk, R.noise(n, 9, 6, 2) * 1.5, R.noise(n, 9, 7, 2) * 1.5), 1.4) - .5) * 4 + .5)
        return R.over(R.canvas(cream) * (1 + R.noise(n, 3, 2, 2)[..., None] * .012), ink, blk)
    W(D['torso'], 14)
    clip = s.clip(D['torso'])
    with s.group(clip_path=clip):                          # cloth texture
        for i in range(90):
            x0, y0 = r.uniform(80, 944), r.uniform(720, 1020)
            sx = np.sign(x0 - 512)
            s.path(G.taper(G.P((x0, y0), (x0 + sx * 16, y0 + 44)), 1, 2, 7), '#fff')
    s.path(D['neck'], '#fff')
    for k in ('flapL', 'flapR'):
        if k in D:
            W(D[k], 10)
    for k in ('earL', 'earR'):
        if k in D:
            s.path(D[k], '#fff')
            s.path(D[k].buffer(-17), '#000')
            s.path(D[k].buffer(-22), '#fff')
    s.path(G.poly(f.face()).buffer(7), '#000')
    face = G.poly(f.face()).buffer(-1)
    s.path(face, '#fff')
    # hatched shade on the left of the face and under the chin
    with s.group(clip_path=s.clip(face)):
        for i in range(34):
            yy = f.at(0, -.85)[1] + i * 15.5
            x0 = f.at(-1.1, 0)[0]
            L = 92 + 44 * np.sin(i / 33 * np.pi) + r.uniform(-14, 14) + max(0, i - 24) * 15
            s.path(G.taper(G.bezier((x0, yy - 12), (x0 + L * .5, yy + 6), (x0 + L, yy + 16)), 10, 1, 7), '#000')
    with s.group(clip_path=s.clip(D['neck'])):
        for i in range(11):
            yy = f.chin_y - 40 + i * 13
            s.path(G.taper(G.bezier((410, yy), (512, yy + 62), (614, yy)), 8, 8, 8 - i * .5), '#000')
    for h in f.hair(.04, 105):
        s.path(h, '#000', stroke='#fff', stroke_width=5)
        with s.group(clip_path=s.clip(G.poly(h).buffer(-9))):
            for sd, k in ((3, 23), (8, 16)):
                for q in strands(f, k, (.38, .98), sd):
                    s.path(G.taper(G.wobble(q, 1.6, 5, sd, False), 1, 2, 6.5), '#fff')
    for k, g, _ in ps:
        if k == 'brow':
            s.path(g, '#000')
        if k == 'eye':
            s.path(g if c.blink else g.buffer(4), '#000')
            if not c.blink:
                q = g.centroid
                s.circle(q.x + 7, q.y - 8, 7, '#fff')
    x0, y0 = f.at(.0, .28)
    s.path(G.taper(G.bezier((x0 + 10, y0 - 34), (x0 + 42, y0 + 62), (x0 - 12, y0 + 60)), 2, 5, 11), '#000')
    if c.mouth:
        s.path(D['mouth'], '#000', stroke='#000', stroke_width=4, stroke_linejoin='round')
        if 'teeth' in D:
            s.path(D['teeth'].buffer(-3), '#fff')
    else:
        s.path(D['mouth'], '#fff', stroke='#000', stroke_width=13, stroke_linejoin='round')
    for sx in (-1, 1):
        a, b = f.at(sx * .54, .78), f.at(sx * .60, 1.08)
        s.path(G.taper(G.bezier(a, (b[0] + sx * 12, (a[1] + b[1]) / 2), b), 2, 2, 9), '#000')
    blk = 1 - s.png()[..., 0]
    dx, dy = R.noise(n, 9, 6, 2) * 1.5, R.noise(n, 9, 7, 2) * 1.5     # knife-cut irregularity
    blk = R.clamp((R.blur(R.warp(blk, dx, dy), 1.4) - .5) * 4 + .5)
    y, x = np.mgrid[0:n, 0:n].astype(F)
    ed = np.minimum.reduce([x, y, n - x, n - y]) + R.noise(n, 26, 8, 2) * 2
    blk = blk * R.clamp(ed - 46)
    chat = R.clamp(R.noise(n, 12, 9, 2, 3) - 2.15) * R.clamp(ed - 46)       # stray ridges
    salt = R.clamp(R.noise(n, 2.2, 10) * .6 + R.noise(n, 60, 11) * .30 - 1.30)
    im = R.canvas(cream) * (1 + R.noise(n, 3, 2, 2)[..., None] * .012)
    y2 = R.over(im, K.mix(p.acc, cream, .35), R.clamp(400 - np.hypot(x - 512, y - 470)) * (1 - R.clamp(mask(face) + mask(D['neck']))) * .85)
    return R.clamp(R.over(y2, ink, R.clamp(blk * (1 - salt * .85) + chat)))


@style('screenprint', 'Screenprint Poster', 'Paint & print', 'Your photo cut into five flat inks with smooth stencil edges.', 'photo')
def screenprint(c):
    im, m, lm = portrait(c, 1.04, 26, 5, .03)
    n = 1024
    p = Fig(c.spec).pal
    per, sk = R.clamp(m['person']), R.clamp(m['skin'] + m['body'])
    L = R.blur(K.rgb2lab(R.clamp(im))[..., 0].astype(F), 3.2)
    fine = K.rgb2lab(R.clamp(im))[..., 0].astype(F)
    hull = np.zeros((n, n), np.uint8)
    from ..analyze import EYE, LIP_OUT
    for ids in [LIP_OUT] + [e['top'] + e['bot'] + e['brow_up'] + e['brow_lo'] for e in EYE.values()]:
        cv2.fillPoly(hull, [cv2.convexHull(np.int32(lm[ids]))], 1)
    h = R.blur(cv2.dilate(hull, np.ones((9, 9))).astype(F), 5)
    L = L * (1 - h) + R.blur(fine, 1.5) * h
    q = L[(sk > .5) & (hull == 0)]
    t = np.percentile(q, [2, 14, 46, 84]) if len(q) > 500 else [.3, .5, .65, .8]
    ft = feature_tone(np.full((n, n), -1.0), lm, c)         # crisp eyes, brows and lips
    rng_ = (np.percentile(q, 1) - .06, np.percentile(q, 97)) if len(q) > 500 else (.2, .9)
    L = np.where(ft > -.5, rng_[0] + np.clip(ft, 0, 1) * (rng_[1] - rng_[0]), L)
    inks = [K.from_lch(.24, .05, 265), K.from_lch(.46, .09, 230), K.from_lch(.66, .15, 38), K.from_lch(.80, .11, 68), '#fbeed3']
    y, x = np.mgrid[0:n, 0:n].astype(F)
    out = R.canvas(p.tint(.84, .12))
    for i in range(18):                                    # rays
        a = np.radians(i * 20)
        out = R.over(out, p.tint(.90, .09), mask(G.P((512, 470), (512 + 1400 * np.cos(a), 470 + 1400 * np.sin(a)), (512 + 1400 * np.cos(a + .175), 470 + 1400 * np.sin(a + .175)))))

    def edge(v):
        v = R.blur(v.astype(F), 2.6)
        return R.clamp((v - .5) * 5 + .5)
    out = R.over(out, '#fbeed3', edge(cv2.dilate((per > .5).astype(np.uint8), cv2.getStructuringElement(2, (27, 27)))))
    out = R.over(out, inks[0], edge(per > .5))
    for i in range(4):
        out = R.over(out, inks[i + 1], edge((L > t[i]) & (sk > .5)))
    hr, cl = m['hair'] > .5, m['cloth'] > .5
    for reg, qs in ((hr, (62, 90)), (cl, (70, 94))):
        if reg.sum() > 800:
            a, b = np.percentile(L[reg], qs)
            out = R.over(out, inks[1], edge((L > a) & reg))
            out = R.over(out, p.tint(.72, .12), edge((L > b) & reg) * (.9 if reg is hr else .0))
    lip = np.zeros((n, n), np.uint8)
    from ..analyze import LIP_IN
    cv2.fillPoly(lip, [np.int32(lm[LIP_IN])], 1)
    if c.mouth and not c.arm:
        teeth = viseme(c.mouth, *lip_box(lm))[1]
        if teeth is not None:
            out = R.over(out, '#fffaf0', edge(mask(teeth) > .5))
    elif c.spec.mouth['teeth'] and not c.arm:
        out = R.over(out, '#fffaf0', edge(lip > 0))
    im = 1 - (1 - out) * (1 - R.clamp(R.noise(n, 2.2, 3) - 1.7) * .35)[..., None]
    fr = R.clamp(np.minimum.reduce([x, y, n - x, n - y]) - 38)
    return R.paper(R.over(R.canvas('#fbf5e6'), im, fr), .010, 4)


@style('engraving', 'Banknote Engraving', 'Paint & print', 'Swelling guilloche lines carry all the shading, like currency.', 'photo')
def engraving(c):
    im, m, lm = portrait(c, 1.0, 26, 3, .05)
    n = 1024
    k = 2
    N = n * k
    per = R.clamp(m['person'])
    L = R.blur(K.rgb2lab(R.clamp(im))[..., 0].astype(F), 1.2)
    a, b = np.percentile(L[per > .5], [2, 96])
    T = R.clamp((L - a) / (b - a)) ** .85
    sk = R.clamp(m['skin'] + m['body'])
    T = T * (1 - sk) + sk * R.clamp(T * 1.0 + .0) * .93
    T = feature_tone(T, lm, c)
    y, x = np.mgrid[0:N, 0:N].astype(F) / k
    up = lambda q: cv2.resize(q.astype(F), (N, N), interpolation=cv2.INTER_CUBIC)
    zx = np.zeros((n, n), F)                               # relief bends the lines around the head
    cx, cy = lm[:, 0].mean(), lm[:, 1].mean()
    X, Y = np.mgrid[0:n, 0:n][::-1].astype(F)
    zx = np.sqrt(np.clip(1 - ((X - cx) / 300) ** 2 - ((Y - cy) / 400) ** 2, 0, 1)) * 46 + R.blur(T, 9) * 16
    Tu, Z = up(T), up(R.blur(zx, 4))
    P = 6.2
    v1 = (y + Z + 6 * np.sin(x / 90)) / P
    l1 = np.abs(v1 - np.floor(v1) - .5) * 2                # 0 on the line
    w1 = np.interp(Tu, [0, .5, .93, 1], [.98, .60, .13, .0]).astype(F)
    A = R.clamp((w1 - l1) * P * k * .5 + .5) * (w1 > .02)
    v2 = (x * .82 - y * .57 + Z * .7) / P
    l2 = np.abs(v2 - np.floor(v2) - .5) * 2
    w2 = np.interp(Tu, [0, .30, .52, 1], [.62, .36, 0, 0]).astype(F)
    A = np.maximum(A, R.clamp((w2 - l2) * P * k * .5 + .5) * (w2 > .02))
    A = A * up(per)
    out_ = up(R.clamp(np.abs(R.blur(per, 1.2) - .5) < .22)) * .7
    A = np.maximum(A, out_)
    th, r = np.arctan2(y - 500, x - 512), np.hypot(x - 512, y - 500)     # rosette background
    ros = np.zeros((N, N), F)
    for j in range(5):
        rr = 395 + j * 19 + 24 * np.sin(th * (12 + j * 2) + j)
        ros = np.maximum(ros, R.clamp(1.3 - np.abs(r - rr) * k * .7))
        rr = 395 + j * 19 + 24 * np.sin(th * (12 + j * 2) + j + np.pi)
        ros = np.maximum(ros, R.clamp(1.3 - np.abs(r - rr) * k * .7))
    v3 = (y + 3 * np.sin(x / 26)) / 9
    fine = R.clamp(1 - np.abs(v3 - np.floor(v3) - .5) * 9 * k * .55) * (r < 384)
    bgm = (1 - up(per))
    dn = lambda q: cv2.resize(q, (n, n), interpolation=cv2.INTER_AREA)
    H = K.lch(Fig(c.spec).pal.acc)[2]
    ink = K.from_lch(.34, .075, 158 if 90 < H < 170 else 250)
    out = R.canvas('#f2f0df') * (1 + R.noise(n, 3, 2, 2)[..., None] * .010)
    glow = R.clamp(1.1 - np.hypot(X - 512, Y - 500) / 560)
    out = R.over(out, K.from_lch(.88, .06, 130 if 90 < H < 170 else 230), glow * .8)
    out = R.over(out, K.mix(ink, '#f2f0df', .35), dn((np.maximum(ros * .9, fine * .55)) * bgm))
    return R.clamp(R.over(out, ink, dn(A)))
