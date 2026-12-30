"""Turn a style into a puppet: one still plus the few small pieces that move.

    base      the avatar at rest (its usual smile)
    blink     a patch with both eyes closed
    mouth     patches for rest, M, S, E, A, O, U, all with the same outline so
              that any one of them can replace any other
    arm       a cut-out arm, its shoulder, and the angles at which it points
    hide      for characters who already have arms: a patch without that arm

Everything lives in two images per avatar (base + atlas) and a little JSON, so
the browser player and the video exporter show exactly the same thing."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import sdf as D
from .arms import PIXEL_WAYS, X0, Y0, sprite
from .figure import VISEMES

F = np.float32
SIZE = 768
DRAWN = 1024                                              # every pose is drawn at this size and then reduced to SIZE
WAYS = ('left', 'upleft', 'up', 'upright', 'right')

# How each style points. from: 'below' = the forearm slides up in front of the chest,
# 'side' = the character's own arm lifts from the shoulder. Pivots in 1024-canvas pixels.
BELOW = dict(kind='below', scale=1.0, right=(215, 1130, -24), upright=(640, 1150, -58), up=(835, 1160, -91))


def below(k=1.0, x=0, y=0, clip=None, **kw):
    """The standard gesture shrunk by k around the point where the figure stands."""
    o = {w: (512 + (BELOW[w][0] - 512) * k + x, 1130 + (BELOW[w][1] - 1130) * k + y, BELOW[w][2]) for w in ('right', 'upright', 'up')}
    return dict(BELOW, scale=k, clip=clip, **{**o, **kw})


def side(x, y, scale, right=-8, upright=-38, up=-64, hide='R', dx=0, **kw):
    """dx moves the shoulder outwards when the arm goes up, to keep the hand off the face.
    left = (x, y): the other shoulder, when the figure is not symmetrical."""
    return dict(kind='side', scale=scale, right=(x, y, right), upright=(x + dx / 2, y, upright), up=(x + dx, y, up), hide=hide, **kw)


PLACE = {
    'embroidery': below(.78, 0, -165, ('circle', 512, 512, 410)),
    'enamel-pin': below(.74, 0, -180, ('circle', 512, 512, 384)),
    'paper-cut': below(.80, 0, -140, ('circle', 512, 520, 392)),
    'felt': below(.84, 0, -130, ('rect', 92, 92, 932, 918, 200)),
    'stained-glass': below(.95, 0, -45, ('rect', 80, 40, 944, 974, 0)),
    'woodblock': below(.95, 0, -40, ('rect', 32, 32, 992, 986, 0)),
    'riso': below(.95, 0, -40, ('rect', 44, 0, 980, 980, 0)),
    'screenprint': below(.95, 0, -40, ('rect', 40, 40, 984, 984, 0)),
    'linocut': below(.95, 0, -40, ('rect', 46, 46, 978, 978, 6)),
    'icing': below(.78, 0, -60),
    'app-icon': dict(BELOW, scale=.72, right=(470, 1110, -21), upright=(740, 1130, -62), up=(890, 1170, -91)),
    'bear-hood': below(.95, 10, -70, hide='L'),
    'robot': below(.95, 10, -110, hide='L'),
    'chibi': side(590, 660, 1.0, dx=44),
    'walker': side(588, 412, 1.0, up=-72, left=(560, 440), left_up=-24, left_hide='R'),
    'rubber-hose': side(590, 722, .70),
    'vinyl': side(650, 690, .62, dx=60),
    'amigurumi': side(640, 745, .64, dx=80),
    'peg-doll': side(640, 730, .95, hide=None, dx=20),
    'paper-cube': side(690, 775, .74, upright=-22, up=-46, dx=50, left=(392, 800)),
    'leaf-sprite': side(560, 775, .95, dx=60),
    'cat-self': side(615, 850, .72, dx=60),
}


def _fit(im, size):
    im = np.asarray(im, F)
    return im if im.shape[0] == size else cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA if im.shape[0] > size else cv2.INTER_CUBIC)


def _flat(im):
    return im[..., :3] * im[..., 3:] + (1 - im[..., 3:]) if im.shape[2] == 4 else im


def _region(diffs, keep=.16, focus=False, limit=None):
    """Soft mask of where something moves: the blobs that carry most of the change.
    focus: ignore ripples (a tile or a wash that shifted) away from the feature itself.
    limit: (y, side) keeps the mask above (-1) or below (+1) that line."""
    d = np.max([np.abs(a).max(-1) for a in diffs], 0)
    z = d.shape[0] / SIZE
    m = cv2.dilate((cv2.blur(d, (3, 3)) > .05).astype(np.uint8), np.ones((9, 9), np.uint8))
    n, lab = cv2.connectedComponents(m)
    if n < 2:
        return None
    e = np.bincount(lab.ravel(), d.ravel() ** 2, n)
    e[0] = 0
    ok = np.isin(lab, np.flatnonzero(e > e.max() * keep))
    if focus:
        core = ok & (cv2.GaussianBlur(d, (0, 0), 2) > .15 * np.percentile(d[ok], 99))
        y, x = np.where(core)
        (x0, x1), (y0, y1) = np.percentile(x, [.5, 99.5]), np.percentile(y, [.5, 99.5])
        px, py = .16 * (x1 - x0) + 8 * z, .50 * (y1 - y0) + 12 * z
        yy, xx = np.mgrid[0:d.shape[0], 0:d.shape[1]]
        ok &= (xx > x0 - px) & (xx < x1 + px) & (yy > y0 - py) & (yy < y1 + py)
        if limit:
            ok &= (yy - limit[0]) * limit[1] > 5 * z
    a = cv2.GaussianBlur(cv2.dilate(ok.astype(F), np.ones((7, 7), np.uint8)), (0, 0), 2.2)
    return a


def _box(a, pad=2):
    y, x = np.where(a > .004)
    n = a.shape[0]
    return max(int(x.min()) - pad, 0), max(int(y.min()) - pad, 0), min(int(x.max()) + pad + 1, n), min(int(y.max()) + pad + 1, n)


def build(style, ctx, size=SIZE, still=None):
    """-> dict(base, patches {name: rgba}, meta). still = the finished picture, if you already have it at DRAWN px.
    At any other size it differs a little everywhere, and what moves could not be told from the rest."""
    from .styles import Ctx
    pose = lambda **k: Ctx(ctx.spec, ctx.photo, **k)
    place = PLACE.get(style.id, BELOW)
    hides = ('L', 'R') if place.get('hide') else ()
    poses = {'blink': dict(blink=True), **{v: dict(mouth=v) for v in VISEMES}, **{f'hide{h}': dict(hide=h) for h in hides}}
    solid = style.fn.__module__.endswith('.solid')

    def shot(**k):
        return _fit(style.render(pose(**k), DRAWN)[0], size)

    def part(k, b):
        """3D: trace only box b of pose k and lay it over the base."""
        D.WINDOW = tuple(v / size for v in b)
        try:
            w = shot(**poses[k])
        finally:
            D.WINDOW = None
        m, e = base.copy(), 8 if D.DRAFT else 5            # the rim of a window is not antialiased: leave it out
        i = [v + s if 0 < v < size else v for v, s in zip(b, (e, e, -e, -e))]
        m[i[1]:i[3], i[0]:i[2]] = w[i[1]:i[3], i[0]:i[2]]
        return m

    def rough():
        """All poses of a 3D style; the other mouths move where the open one does."""
        out = {k: shot(**q) for k, q in poses.items() if k not in VISEMES or k == 'A'}
        r = _region([out['A'] - base])
        b = _box(r, int(size * .06)) if r is not None else (0, 0, size, size)
        return {k: out[k] if k in out else part(k, b) for k in poses}
    base = shot() if still is None else _fit(still, size)
    if solid and not D.DRAFT:                              # trace only the parts that move
        D.DRAFT = True
        try:
            fine, base = base, shot()
            soft = {k: _region([v - base]) for k, v in rough().items()}
        finally:
            D.DRAFT, base = False, fine
        got = {k: base if soft[k] is None else part(k, _box(soft[k], 14)) for k in poses}
    elif solid:
        got = rough()
    else:
        got = {k: shot(**q) for k, q in poses.items()}
    flat = _flat(base)
    got = {k: _flat(v) for k, v in got.items()}
    patches, meta = {}, dict(id=style.id, name=style.name, size=size)

    def patch(name, im, a):
        x0, y0, x1, y1 = _box(a)
        patches[name] = np.dstack([im, a])[y0:y1, x0:x1]
        return [x0, y0]
    # eyes and mouth never share a pixel, so blinking and talking can overlap in time
    dy = {k: np.max([np.abs(got[v] - flat).max(-1) for v in vs], 0) ** 2 for k, vs in (('eyes', ['blink']), ('lips', list(VISEMES)))}
    e, l = (np.cumsum(v.sum(1)) / max(v.sum(), 1e-6) for v in dy.values())
    at = lambda c, *q: [int(np.searchsorted(c, v)) for v in q]
    (e0, e1, e2), (l0, l1, l2) = at(e, .01, .5, .9985), at(l, .004, .5, .99)
    under, above = min(e2, e1 + 1.8 * (e1 - e0) + 4), max(l0, l1 - 1.8 * (l2 - l1) - 4)     # lower edge of the eyes, upper edge of the mouth
    mid = (under + above) / 2
    eyes = _region([got['blink'] - flat], .15, True, (mid, -1))
    a = _region([got[v] - flat for v in VISEMES], .10, True, (mid, 1))
    if eyes is not None and a is not None:                 # where soft edges still meet, the stronger one has it
        eyes, a = eyes * ((eyes > a) | (a < .004)), a * ((a >= eyes) | (eyes < .004))
        eyes, a = eyes * (a < .004), a * (eyes * (a < .004) < .004)
    if eyes is not None:
        meta['blink'] = patch('blink', got['blink'], eyes)
    if a is not None:
        for v in ('rest', *VISEMES):
            meta['mouth'] = patch(v, flat if v == 'rest' else got[v], a)
    for h in hides:
        a = _region([got[f'hide{h}'] - flat], .02)
        if a is not None:
            meta.setdefault('hide', {})[h] = patch(f'hide{h}', got[f'hide{h}'], a)
    # the arm: cropped, scaled to how large it is shown, with its elbow marked
    k = place['scale'] * size / 1024
    q = size / 1024
    arm = dict(kind=place['kind'], ways={})
    pixel = style.id == 'pixel'
    if pixel:
        arm['kind'] = 'pixel'
        names = PIXEL_WAYS
        ims = {w: sprite(ctx, style.id, w) for w in names}
        k = q
    else:
        ims = {'arm': sprite(ctx, style.id)}
    for w, im in ims.items():
        n = max(int(round(1024 * k)), 8)
        pre = np.dstack([im[..., :3] * im[..., 3:], im[..., 3:]])
        pre = cv2.resize(pre, (n, n), interpolation=cv2.INTER_NEAREST if pixel else cv2.INTER_AREA)
        im = np.dstack([pre[..., :3] / np.maximum(pre[..., 3:], 1e-3), pre[..., 3]])
        x0, y0, x1, y1 = _box(im[..., 3])
        patches[w if not pixel else f'arm-{w}'] = im[y0:y1, x0:x1]
        arm['at'] = arm.get('at', {})
        arm['at'][w if not pixel else f'arm-{w}'] = [round(X0 * k - x0, 1), round(Y0 * k - y0, 1)] if not pixel else [-x0, -y0]
    r1 = lambda v: round(float(v), 1)
    for w in ('right', 'upright', 'up'):
        x, y, deg = (0, 0, 0) if pixel else place[w]
        h = place.get('hide')
        if h and place['kind'] == 'below':                 # reaching across uses the other arm
            h = 'L' if w == 'right' else 'R'
        flip = {'L': 'R', 'R': 'L'}.get(h)
        name = f'arm-{w}' if pixel else 'arm'
        arm['ways'][w] = [name, r1(x * q), r1(y * q), deg, 0, h]
        if w != 'up':                                      # mirrored for the other side
            lx, ly = place.get('left', (1024 - x, y))
            arm['ways'][w.replace('right', 'left')] = [name, r1(lx * q), r1(ly * q), place.get('left_up', deg) if w == 'upright' else deg, 1, place.get('left_hide', flip)]
    meta['arm'] = arm
    if place.get('clip'):
        meta['clip'] = [place['clip'][0], *[r1(v * q) for v in place['clip'][1:]]]
    return dict(base=base, patches=patches, meta=meta)


def pack(patches, width=1024):
    """Shelf-pack the pieces into one RGBA sheet. -> sheet, {name: [x, y, w, h]}."""
    items = sorted(patches.items(), key=lambda t: -t[1].shape[0])
    width = max(width, max(p.shape[1] for _, p in items) + 4)
    x = y = 2
    row, pos = 0, {}
    for k, p in items:
        h, w = p.shape[:2]
        if x + w + 2 > width:
            x, y, row = 2, y + row + 2, 0
        pos[k] = [x, y, w, h]
        x, row = x + w + 2, max(row, h)
    out = np.zeros((y + row + 2, width, 4), F)
    for k, p in items:
        x, y, w, h = pos[k]
        out[y:y + h, x:x + w] = p
    return out, pos


def save(rig, folder):
    """Write <id>.webp, <id>-parts.webp and <id>.json."""
    from PIL import Image
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sheet, pos = pack(rig['patches'])
    im8 = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype('uint8'))
    i = rig['meta']['id']
    im8(rig['base']).save(folder / f'{i}.webp', quality=95, method=5)
    im8(sheet).save(folder / f'{i}-parts.webp', quality=95, alpha_quality=97, method=5, exact=True)
    meta = dict(rig['meta'], base=f'{i}.webp', parts=f'{i}-parts.webp', cells=pos)
    (folder / f'{i}.json').write_text(json.dumps(meta, separators=(',', ':')))
    return meta
