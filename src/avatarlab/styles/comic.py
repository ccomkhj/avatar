"""Comics and animation."""
import numpy as np

from .. import color as K
from .. import geom as G
from .. import raster as R
from ..figure import Fig, almond, arc, draw_brows, draw_bust, draw_ears, draw_grin, shine, strands
from ..svg import SVG, mask
from . import style


@style('anime-film', 'Summer Anime Film', 'Comics & animation', 'Cel shading over a painted sky. Warm, nostalgic, a little cinematic.')
def anime_film(c):
    f = Fig(c.spec, cy=512, s=186, round=.45, down=.86, power=2.05, pose=c)
    p, s = f.pal, SVG()
    # painted sky and meadow
    y, x = np.mgrid[0:1024, 0:1024] / 1024
    sky = np.stack([np.interp(y, [0, .75], [a, b]) for a, b in zip(R.rgb('#4f9fe0'), R.rgb('#cdeefb'))], -1).astype(np.float32)
    n = R.noise(1024, 210, 11, 6, 1.5, 1)
    puff = R.clamp((n - .35 + 1.5 * np.exp(-((y - .60) / .17) ** 2) - .85) * 2.4)
    sh = R.clamp((R.noise(1024, 210, 11, 6, 1.5, 1) - R.warp(n, np.full((1024, 1024), -18.), np.full((1024, 1024), 26.))) * .9 + .25)
    sky = R.over(sky, R.rgb('#ffffff') * (1 - sh[..., None]) + R.rgb('#b9d3ee') * sh[..., None], puff)
    hill = R.clamp((y - .80 - .035 * np.sin(x * 5 + 1) - .008 * R.noise(1024, 14, 3)) * 160)
    g = R.over(R.canvas(p.tint(.66, .14)), p.tint(.80, .15), R.clamp(R.noise(1024, 26, 8, 3, 1.8) * .5 + .25))
    bg = R.over(sky, g, hill)
    ln = K.from_lch(.27, .05, 40)
    o = dict(stroke=ln, stroke_width=4.5, stroke_linejoin='round')
    b = draw_bust(s, f, line=ln, lw=4.5, drop=.33, width=1.7, neck=.42)
    with s.group(clip_path=s.clip(G.poly(b['torso']).difference(G.poly(b['chest'])))):
        s.path(G.P((330, 1100), (430, 880), (380, 820), (100, 900), (100, 1100)), p.cloth_d, opacity=.8)
    draw_ears(s, f, inner=p.skin_d, line=ln, lw=4.5)
    face = f.face()
    s.path(face, p.skin_l, **o)
    with s.group(clip_path=s.clip(face)):
        s.path(np.vstack([f.at(-1.2, -1), f.at(-.80, -.2), f.at(-.72, .6), f.at(-.42, 1.18), f.at(.1, 1.52), f.at(.2, 2), f.at(-1.4, 2)]), p.skin_d, opacity=.55)
        for h in f.hair(.035, 105):
            s.path(h + [-6, 22], p.skin_d, opacity=.9)
        for sx in (-1, 1):
            q = f.at(sx * .60, .52)
            s.ell(*q, 46, 22, p.blush, opacity=.42, filter=s.blur(9))
            for i in range(3):
                s.line(G.P((q[0] - 14 + i * 12, q[1] + 7), (q[0] - 8 + i * 12, q[1] - 7)), K.tweak(p.blush, dL=-.1), 3, opacity=.6)
    for h in f.hair(.03, 112, .03):
        s.path(h, p.hair_l, **o)
        with s.group(clip_path=s.clip(h)):
            s.path(h + [-26, 30], p.hair, opacity=.9)
            for q in strands(f, 13, (.45, 1), 7):
                s.path(G.taper(q, 1, 1, 13), p.hair_d)
            for a0, a1 in ((-80, -50), (-44, -35)):
                q = shine(f, a0, a1, .66, .11)
                if q is not None:
                    s.path(q, K.tweak(p.hair, L=.60, C=.05), opacity=.85)
        s.line(h, ln, 4.5, closed=True)
    draw_brows(s, f, p.hair, .06, thick=.75, ends=(.3, .9))
    iris = K.tweak(p.eye, L=.50, C=.095, H=52)
    for k, sx in (('L', -1), ('R', 1)):
        x, y, *_ = f.eye(k, -.05, 1.0)
        if c.blink:
            s.path(G.taper(arc(x, y + 10, 42, 13), 4, 4, 11), ln)
            continue
        e, n = almond(x, y + 4, 88, 45, sx, 3)
        s.path(e, '#fff')
        with s.group(clip_path=s.clip(e)):
            s.ell(x, y, 27, 36, s.linear([K.tweak(iris, L=.25), iris, K.tweak(iris, L=.74)], y1=y - 34, y2=y + 34))
            s.ell(x, y - 2, 12, 17, '#160d10')
            s.rect(x - 60, y - 44, 120, 24, ln, opacity=.28)
            s.ell(x + 12, y - 14, 9, 11, '#fff')
            s.circle(x - 11, y + 16, 5, '#fff', opacity=.9)
        s.path(G.taper(e[:n] - [0, 1], 13, 5, 11), ln)
        s.path(G.taper(G.bezier((x + sx * 34, y - 38), (x, y - 58), (x - sx * 34, y - 34)), 2, 2, 4), ln, opacity=.7)
        s.path(G.taper(G.bezier((x + sx * 30, y + 26), (x, y + 36), (x - sx * 14, y + 33)), 3, 2), ln, opacity=.6)
    x, y = f.at(0, .55)
    s.path(G.P((x - 3, y - 8), (x + 9, y + 8), (x - 8, y + 9)), p.skin_dd, opacity=.85)
    x, y, w = f.mouth()
    draw_grin(s, f, x, y - 18, w * .72, 38, .22, tooth_h=.36, dark='#8c3a3c', line=ln, lw=4)
    im = s.png()
    out = R.over(bg, im[..., :3], im[..., 3])
    glow = R.blur(out, 34)
    return R.clamp(1 - (1 - out) * (1 - glow * .13))


def tone(n, pitch, ang, dark, soft=1.2):
    """Halftone dots: `dark` in 0..1 -> ink coverage mask."""
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    a = np.radians(ang)
    u, v = (x * np.cos(a) + y * np.sin(a)) / pitch, (-x * np.sin(a) + y * np.cos(a)) / pitch
    d = np.hypot(u - np.floor(u) - .5, v - np.floor(v) - .5) * pitch
    r = np.sqrt(R.clamp(dark) / np.pi) * pitch * 1.06
    return R.clamp((r - d) / soft + .5) * (dark > .01)


@style('manga', 'Manga Ink', 'Comics & animation', 'Black, white and screentone with focus lines.')
def manga(c):
    f = Fig(c.spec, cy=490, s=190, round=.35, down=.93, power=1.95, pose=c)
    s, ln = SVG(), '#111'
    o = dict(stroke=ln, stroke_width=6, stroke_linejoin='round')
    b = f.bust(drop=.38, width=1.8, neck=.46)
    s.path(b['torso'], '#fff', **o)
    s.path(b['bare'], '#fff', **o)
    if 'flapL' in b:
        s.line(b['placket'], ln, 5)
        for k in ('flapL', 'flapR'):
            s.path(b[k], '#fff', **o)
    draw_ears(s, f, skin='#fff', line=ln, lw=6)
    for k, sx in (('L', -1), ('R', 1)):
        e = f.ear(k)
        if e:
            s.path(G.taper(G.bezier((e[0] + sx * 8, e[1] - 24), (e[0] - sx * 10, e[1] - 4), (e[0] + sx * 2, e[1] + 24)), 2, 2, 6), ln)
    s.path(f.face(), '#fff', **o)
    for h in f.hair(.028, 115, .03):
        s.path(h, ln, **o)
        with s.group(clip_path=s.clip(h)):
            for q in strands(f, 17, (.5, .98), 4):
                s.path(G.taper(q, 1, 1, 6), '#fff')
            for a0, a1 in ((-82, -44),):
                q = shine(f, a0, a1, .72, .10)
                teeth = q.copy()
                teeth[1:-1:2] = (teeth[1:-1:2] * 1.0 + np.array([[0, 9]]))
                s.path(teeth, '#fff')
    draw_brows(s, f, ln, .05, thick=.95, ends=(.2, .95))
    for k, sx in (('L', -1), ('R', 1)):
        x, y, *_ = f.eye(k, -.02)
        if c.blink:
            s.path(G.taper(arc(x, y + 8, 42, 11), 3, 3, 11), ln)
            continue
        e, n = almond(x, y + 2, 88, 37, sx, 5)
        with s.group(clip_path=s.clip(e)):
            s.circle(x, y - 2, 27, ln)
            s.path(G.ellipse(x, y + 12, 17, 9, a0=0, a1=180), '#fff')
            s.circle(x + 10, y - 11, 9, '#fff')
        s.path(G.taper(e[:n], 15, 5, 11), ln)
        s.path(G.taper(e[n + 2:n + 14], 2, 5), ln)
        s.path(G.taper(G.bezier((x + sx * 38, y - 34), (x, y - 50), (x - sx * 32, y - 28)), 2, 2, 5), ln)
    x, y = f.at(.0, .40)
    s.path(G.taper(G.bezier((x + 8, y - 26), (x + 27, y + 34), (x - 8, y + 34)), 1, 3, 6), ln)
    x, y, w = f.mouth()
    if c.mouth:
        draw_grin(s, f, x, y - 22, w * .80, 42, dark=ln, tongue=None, teeth='#fff', line=ln, lw=6)
    else:
        s.path(f.lips(x, y - 22, w * .86, 44, .22), '#fff', **o)
        s.line(G.bezier((x - w * .6, y + 14), (x, y + 32), (x + w * .6, y + 14)), ln, 3)
        s.path(G.taper(G.bezier((x - 24, y + 50), (x, y + 57), (x + 24, y + 50)), 1, 1, 6), ln)
    im = s.png()
    a, L = im[..., 3], im[..., :3].mean(-1)
    out = np.ones((1024, 1024), np.float32)
    # focus lines
    y, x = np.mgrid[0:1024, 0:1024].astype(np.float32)
    th, r = np.arctan2(y - 500, x - 512), np.hypot(x - 512, y - 500)
    rr = np.random.default_rng(8)
    k = 230
    j = (((th + np.pi) / (2 * np.pi)) * k)
    i = j.astype(int) % k
    start = rr.uniform(400, 560, k)[i]
    wid = rr.uniform(.15, .75, k)[i]
    out *= 1 - R.clamp((wid * R.clamp((r - start) / 260) - np.abs(j % 1 - .5) * 2) * 6)
    m = lambda q: mask(q)
    fig = np.where(a > 0, L, 1)
    torso = m(G.poly(b['torso']).difference(G.poly(b['chest'])).difference(G.poly(b.get('flapL', b['neck'][:3]))).difference(G.poly(b.get('flapR', b['neck'][:3]))))
    fig = fig * (1 - torso * tone(1024, 11, 45, np.full((1024, 1024), .58, np.float32)))
    skin = m(f.face())
    hair = sum(m(h) for h in f.hair(.028, 115, .03)) if c.spec.hair else np.zeros_like(skin)
    drop = sum(m(h + [-10, 30]) for h in f.hair(.028, 115)) if c.spec.hair else np.zeros_like(skin)
    edge = m(np.vstack([f.at(-1.3, -.3), f.at(-.78, -.1), f.at(-.70, .6), f.at(-.4, 1.2), f.at(.1, 1.5), f.at(0, 2), f.at(-1.4, 2)]))
    neck = m(G.poly(b['neck']).union(G.poly(b['chest'])).difference(G.poly(f.face()))) * m(f.face() + [0, 52]) * m(G.P((0, 0), (1024, 0), (1024, 1000), (0, 1000)))
    sh = R.clamp(np.maximum(np.maximum(drop, edge) * skin * (1 - R.clamp(hair)), neck))
    fig = fig * (1 - sh * tone(1024, 9, 45, np.full((1024, 1024), .24, np.float32)))
    halo = R.clamp(R.blur(a, 9) * 4)
    out = out * (1 - halo) + halo
    out = out * (1 - a) + fig * a
    return np.repeat(out[..., None], 3, 2)


@style('rubber-hose', '1930s Cartoon', 'Comics & animation', 'Pie-cut eyes, white gloves and film grain.')
def rubber_hose(c):
    f = Fig(c.spec, cy=432, s=182, round=.95, down=.72, power=2.1, w=1.02, pose=c)
    s = SVG()
    ink, mid, lt = '#191512', '#8f8576', '#efe6d2'
    o = dict(stroke=ink, stroke_width=11, stroke_linejoin='round', stroke_linecap='round')
    s.rect(0, 0, 1024, 1024, '#cfc4ac')
    for i in range(16):
        a, b_ = np.radians(i * 22.5), np.radians(i * 22.5 + 11.2)
        s.path(G.P((512, 500), (512 + 1000 * np.cos(a), 500 + 1000 * np.sin(a)), (512 + 1000 * np.cos(b_), 500 + 1000 * np.sin(b_))), '#ddd3bd')
    s.circle(512, 500, 372, lt)
    cy = f.chin_y - 34
    for sx in (-1, 1):                                   # hose arms
        if c.hide == ('L' if sx < 0 else 'R'):
            continue
        pts = G.bezier((512 + sx * 88, cy + 96), (512 + sx * 235, cy + 80), (512 + sx * 262, cy + 200), (512 + sx * 176, cy + 206))
        if sx > 0:
            pts = G.bezier((600, cy + 96), (730, cy + 190), (808, cy + 90), (806, cy - 20))
        s.line(pts, ink, 32)
        gx, gy = pts[-1]
        if sx > 0:                                       # waving glove
            for dx, dy, r in ((-36, -44, 74), (0, -60, 90), (34, -46, 78)):
                s.line(G.P((gx, gy - 26), (gx + dx, gy - 26 + dy)), ink, 47)
            s.line(G.P((gx, gy - 14), (gx - 54, gy - 14)), ink, 43)
            s.circle(gx, gy - 24, 45, ink)
            for dx, dy, r in ((-36, -44, 74), (0, -60, 90), (34, -46, 78)):
                s.line(G.P((gx, gy - 26), (gx + dx, gy - 26 + dy)), '#fffaf0', 27)
            s.line(G.P((gx, gy - 14), (gx - 54, gy - 14)), '#fffaf0', 23)
            s.circle(gx, gy - 24, 35, '#fffaf0')
            for dx in (-12, 0, 12):
                s.line(G.P((gx + dx, gy - 34), (gx + dx, gy - 16)), ink, 5)
        else:
            s.circle(gx + 6, gy, 38, '#fffaf0', **o)
    s.path(np.vstack([G.bezier((436, cy + 20), (414, cy + 130), (430, 1060)), G.bezier((594, 1060), (610, cy + 130), (588, cy + 20))]), ink, **o)
    s.path(G.P((512, cy + 120), (440, cy + 72), (438, cy + 168)), lt, **o)          # bow tie
    s.path(G.P((512, cy + 120), (584, cy + 72), (586, cy + 168)), lt, **o)
    s.circle(512, cy + 120, 18, mid, **o)
    draw_ears(s, f, skin=lt, inner='#cbbfa8', size=1.25, line=ink, lw=11)
    s.path(f.face(), lt, **o)
    for h in f.hair(.06, 100, .03):
        s.path(h, ink, **o)
        with s.group(clip_path=s.clip(h)):
            for a0, a1 in ((-70, -30), (-82, -76)):
                q = shine(f, a0, a1, .72, .14)
                if q is not None:
                    s.path(q, '#e9dfca')
    for k, sx in (('L', -1), ('R', 1)):
        x, y = 512 + sx * 72, f.cy + 4
        q, t = f.brow(k, .28, .92, .95)
        s.path(G.taper(q, t * .5, t * .7, t * 1.1), ink)
        if c.blink:
            s.line(arc(x, y + 20, 42, -24), ink, 13)
            continue
        s.ell(x, y, 47, 65, '#fffdf6', **o)
        px, py = x + 4, y + 14
        s.path(np.vstack([[px, py], G.ellipse(px, py, 27, 42, a0=-22, a1=292, n=50)]), ink)
    x, y = f.at(0, .62)
    s.ell(x, y, 31, 23, ink)
    s.ell(x + 9, y - 8, 8, 5, '#fffdf6')
    x, y, w = f.mouth()
    y += 9
    draw_grin(s, f, x, y - (12 if c.mouth else 4), w * (.95 if c.mouth else 1.22), 52 if c.mouth else 74, .35, dark=ink, tongue=mid, teeth='#fffdf6', tooth_h=.32, line=ink, lw=10)
    for sx in () if c.mouth else (-1, 1):
        s.line(G.bezier((x + sx * (w * 1.22 - 9), y - 22), (x + sx * (w * 1.22 + 15), y - 10), (x + sx * (w * 1.22 + 8), y + 10)), ink, 9)
    im = R.flat(s.png())
    im = R.blur(im, .9) + (R.noise(1024, 1.5, 2)[..., None] * .035 + R.noise(1024, 300, 3)[..., None] * .012)
    r = np.random.default_rng(4)
    d = SVG()
    for _ in range(12):
        x, y = r.uniform(0, 1024, 2)
        d.line(G.wobble(G.bezier((x, y), (x + r.uniform(-20, 20), y + 20), (x + r.uniform(-9, 9), y + r.uniform(20, 60))), 1.5, 3, int(x), False), '#fff', 1.6)
    im = R.over(im, '#fff8e8', d.png()[..., 3] * .6)
    y, x = np.mgrid[-1:1:1024j, -1:1:1024j]
    return R.clamp(im * (1 - .30 * np.clip(x * x + y * y - .55, 0, 1.4))[..., None])


@style('pop-art', 'Pop Art Halftone', 'Comics & animation', 'Sixties comic print: Ben-Day dots, primaries and a burst.')
def pop_art(c):
    f = Fig(c.spec, cy=475, s=188, round=.25, down=.95, pose=c)
    ln, W = '#15131c', 11
    yel, red, blue = '#ffd23f', '#ef3e46', '#2a7de1'
    p = f.pal
    b = f.bust(drop=.40)
    y, x = np.mgrid[0:1024, 0:1024].astype(np.float32)
    # background: sun rays + fading dots
    s = SVG()
    s.rect(0, 0, 1024, 1024, '#35b6e6')
    n = 14
    t = np.linspace(0, 2 * np.pi, n * 2, endpoint=False)
    rr = np.where(np.arange(n * 2) % 2, 400, 610)
    s.path(np.c_[512 + rr * np.cos(t + .1), 470 + rr * np.sin(t + .1)], yel, stroke=ln, stroke_width=W, stroke_linejoin='miter')
    im = R.flat(s.png())
    r = np.hypot(x - 512, y - 470)
    im = R.over(im, '#ffffff', tone(1024, 26, 30, R.clamp((560 - r) / 420) * .55) * (mask(np.c_[512 + rr * np.cos(t + .1), 470 + rr * np.sin(t + .1)]) > .9))
    o = dict(stroke=ln, stroke_width=W, stroke_linejoin='round')
    s = SVG()
    s.path(b['torso'], blue, **o)
    s.path(b['bare'], '#fff', **o)
    if 'flapL' in b:
        s.line(b['placket'], ln, 8)
        for q in b['buttons']:
            s.circle(*q, 9, yel, stroke=ln, stroke_width=5)
        for k in ('flapL', 'flapR'):
            s.path(b[k], blue, **o)
    draw_ears(s, f, skin='#fff', line=ln, lw=W)
    s.path(f.face(), '#fff', **o)
    base = s.png()
    skin = mask(G.poly(b['neck']).union(G.poly(b['chest'])).union(G.poly(f.face()))) * (base[..., :3].min(-1) > .95)
    for k in 'LR':
        e = f.ear(k)
        if e:
            skin = np.maximum(skin, mask(G.ellipse(*e[:4], rot=e[4])) * (base[..., :3].min(-1) > .95))
    warm = K.from_lch(np.clip(K.lch(p.skin)[0] + .10, .6, .95), .085, 62)
    fill = R.over(base[..., :3], warm, skin)
    lx = f.at(-.15, 0)[0]
    shade = R.clamp((lx - x) / 260) * .55 + .10
    fill = R.over(fill, K.from_lch(K.lch(p.skin)[0] - .10, .15, 40), tone(1024, 15, 45, shade) * skin)
    im = R.over(im, fill, base[..., 3])
    s = SVG()
    for h in f.hair(.03, 112, .02):
        s.path(h, ln, **o)
        with s.group(clip_path=s.clip(G.poly(h).buffer(-6))):
            for q in strands(f, 9, (.42, .98), 6):
                s.path(G.taper(q, 1, 2, 15), blue)
    draw_brows(s, f, ln, .02, thick=1.3)
    for k, sx in (('L', -1), ('R', 1)):
        x0, y0, w, h = f.eye(k)
        if c.blink:
            s.line(arc(x0, y0 + 5, 36, -12), ln, 11)
            continue
        e, n = almond(x0, y0, w * 1.2, h * 1.75, sx, 4)
        s.path(e, '#fff')
        with s.group(clip_path=s.clip(e)):
            s.circle(x0, y0 - 2, 19, ln)
            s.circle(x0 + 7, y0 - 8, 6, '#fff')
        s.path(G.taper(e[:n], 13, 6, 12), ln)
        s.path(G.taper(e[n + 2:-2], 2, 4), ln)
    x0, y0 = f.at(0, .3)
    s.path(G.taper(G.bezier((x0 + 14, y0 - 30), (x0 + 48, y0 + 62), (x0 - 10, y0 + 60)), 3, 4, 10), ln)
    x0, y0, w = f.mouth()
    draw_grin(s, f, x0, y0 - 24, w * .98, 60, .22, dark=ln, tongue=red, tooth_h=.6, line=ln, lw=9)
    top = s.png()
    im = R.over(im, top[..., :3], top[..., 3])
    return R.clamp(R.paper(im, .012, 4))


@style('saturday', 'Saturday Morning', 'Comics & animation', 'Bouncy TV-cartoon shapes: bulging eyes, bean nose, giant grin.')
def saturday(c):
    f = Fig(c.spec, cy=440, s=172, round=.8, down=1.0, up=.92, power=2.6, w=.98, pose=c)
    p, s = f.pal, SVG()
    ln, W = '#2a1d2e', 12
    o = dict(stroke=ln, stroke_width=W, stroke_linejoin='round', stroke_linecap='round')
    s.rect(0, 0, 1024, 1024, '#7b5cd6')
    r = np.random.default_rng(12)
    for i in range(30):
        s.circle(r.uniform(0, 1024), r.uniform(0, 1024), r.uniform(14, 62), '#8d70e3')
    b = f.bust(drop=.22, width=1.15, slope=.28, neck=.30)
    s.path(b['torso'], K.tweak(p.cloth, dL=.06, c=1.6), **o)
    s.path(b['bare'], p.skin_d, **o)
    for k in ('flapL', 'flapR'):
        if k in b:
            s.path(b[k], K.tweak(p.cloth_l, dL=.1, c=1.6), **o)
    draw_ears(s, f, skin=p.skin, size=1.35, line=ln, lw=W)
    for k, sx in (('L', -1), ('R', 1)):
        e = f.ear(k, 1.35)
        if e:
            s.line(G.bezier((e[0] + sx * 10, e[1] - 26), (e[0] - sx * 14, e[1] - 4), (e[0] + sx * 6, e[1] + 22)), ln, 8)
    s.path(f.face(), p.skin, **o)
    for h in f.hair(.07, 100, .05):
        s.path(h, p.hair, **o)
        with s.group(clip_path=s.clip(h)):
            q = shine(f, -66, -34, .72, .13)
            if q is not None:
                s.path(q, p.hair_ll)
    x, y, w = f.mouth()
    draw_grin(s, f, x, y - 34, w * 1.25, 112, .20, dark='#7a1f3d', tongue='#ff7f8f', tooth_h=.36, line=ln, lw=W)
    for sx in () if c.mouth else (-1, 1):
        q = (x + sx * (w * 1.25), y - 34)
        s.line(G.bezier((q[0] - sx * 6, q[1] - 14), (q[0] + sx * 16, q[1] - 4), (q[0] + sx * 10, q[1] + 16)), ln, 9)
    for k, sx in (('L', -1), ('R', 1)):
        x, y = 512 + sx * 61, f.cy + 6
        if c.blink:
            s.ell(x, y, 62, 66, p.skin, **o)
            s.line(arc(x, y + 16, 50, 9), ln, 10)
        else:
            s.ell(x, y, 62, 66, '#ffffff', **o)
            s.circle(x - sx * 12, y + 5, 25, ln)
            s.circle(x - sx * 12 + 9, y - 5, 8, '#fff')
        q, t = f.brow(k, .30, .86, 1.5)
        s.path(G.taper(q, t * .7, t * .8, t * 1.05), p.hair_l, stroke=ln, stroke_width=6)
    s.path(G.spline(G.P((492, f.cy + 58), (548, f.cy + 62), (562, f.cy + 96), (524, f.cy + 116), (482, f.cy + 96)), 8, True), K.tweak(p.skin, dL=.02, c=1.15), **o)
    return s
