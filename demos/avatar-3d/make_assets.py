"""Draws the pictures of the 3D page from invented people, with avatarlab's own code.

    python demos/avatar-3d/make_assets.py
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from avatarlab import load, rig, sdf
from avatarlab import raster as R
from avatarlab.demo import demo_spec
from avatarlab.figure import Fig
from avatarlab.styles import Ctx, character
from avatarlab.svg import SVG

HERE = Path(__file__).resolve().parent
SRC = HERE / 'page' / 'src'
sys.path.insert(0, str(HERE.parents[1] / 'scripts'))
from make_docs_images import PEOPLE  # noqa: E402

LAYERS = ('paper', 'plants', 'body', 'head', 'hair', 'face', 'glasses')
STYLES = ('soft-flat', 'ink-doodle', 'paper-cut', 'chibi', 'clay', 'anime-film', 'pop-art', 'amigurumi', 'watercolour', 'stained-glass',
          'pixel', 'embroidery', 'neon', 'vinyl', 'robot')


def grain():
    n = R.noise(1024, 1.6, 1) * .75 + R.noise(1024, 90, 2) * .12
    return n[..., None], R.clamp(R.noise(1024, 2.2, 9) - 1.9)[..., None]


def layers(ctx):
    """The storybook drawing, cut where one layer ends and the next begins. -> {name: rgba}"""
    seen, cuts, keep = [], [], {}

    class Sheet(SVG):
        def __init__(self, *a):
            super().__init__(*a)
            seen.append(self)

    def cut(name):
        cuts.append((len(seen[0].body), name))

    def before(name, f):
        def g(*a, **k):
            if name not in [c[1] for c in cuts]:
                cut(name)
            return f(*a, **k)
        return g

    def after(name, f):
        def g(*a, **k):
            out = f(*a, **k)
            cut(name)
            return out
        return g
    hair = Fig.hair                                       # also asked for by the ears: only the drawn one starts the layer
    hooks = [(character, 'sprig', before('plants', character.sprig)), (Fig, 'bust', before('body', Fig.bust)), (character, 'draw_ears', before('head', character.draw_ears)),
             (Fig, 'hair', lambda f, *a, **k: (a[:1] == (.07,) and cut('hair'), hair(f, *a, **k))[1]), (character, 'draw_brows', before('face', character.draw_brows)),
             (character, 'draw_glasses', before('glasses', after('face2', character.draw_glasses))), (character, 'SVG', Sheet)]
    for o, k, v in hooks:
        keep[o, k] = getattr(o, k)
        setattr(o, k, v)
    try:
        load()['storybook'].fn(ctx)
    finally:
        for (o, k), v in keep.items():
            setattr(o, k, v)
    s, (n, speck), out = seen[0], grain(), {}
    cuts = [(0, 'paper'), *cuts, (len(s.body), None)]
    for name in LAYERS:
        one = SVG()
        one.defs = s.defs
        one.body = [e for (a, k), (b, _) in zip(cuts, cuts[1:]) if (k or '').rstrip('2') == name for e in s.body[a:b]]
        im = np.asarray(one.png(), np.float32)
        out[name] = np.dstack([R.clamp(im[..., :3] * (1 + n * .045) + speck * .16), im[..., 3]])
    return out


def save(a, name, size=None, q=90):
    im = Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype('uint8'))
    if size:
        im = im.resize((round(im.width * size / im.height), size), Image.LANCZOS)
    im.save(SRC / name, quality=q, method=6)


def main():
    SRC.mkdir(parents=True, exist_ok=True)
    book = load()
    story, who = book['storybook'], [Ctx(demo_spec(**p)) for p in PEOPLE]
    for k, im in layers(who[0]).items():
        save(im, f'layer-{k}.webp', 900)
    r = rig.build(story, who[0], 1024)
    m = r['meta']
    print({k: v for k, v in m.items() if k in ('mouth', 'blink', 'arm')})
    for k in ('M', 'S', 'E', 'A', 'O', 'U', 'blink', 'arm'):
        p = r['patches'][k]
        print(k, p.shape)
        save(p, f'part-{k}.webp')
    for i in (1, 2, 5, 6):
        save(np.asarray(story.render(who[i], 768)[0])[..., :3], f'person-{i}.webp', 512)
    # the presenter stands without paper behind them: only what is not paper or plants stays
    host = layers(who[3])
    a = 1 - np.prod([1 - host[k][..., 3] for k in LAYERS[2:]], 0)
    q = rig.build(story, who[3], 1024)
    q['base'] = np.dstack([q['base'][..., :3], a])
    rig.save(q, SRC)
    print('host', json.dumps(q['meta'])[:300])
    f = Fig(who[0].spec, cy=500, s=165, round=.42, down=.80, power=2.15, w=1.08, pose=who[0])      # the same figure as in `storybook`
    step = lambda q, n: np.round(np.asarray(q)[::max(len(q) // n, 1)], 1).tolist()
    p = PEOPLE[0]
    shape = dict(head=step(f.face(), 60), hair=[step(h, 90) for h in map(ring, f.hair(.07, 90, .02))], skin=p['skin'], hairColor=p['hair_color'], cloth=p['cloth'])
    (SRC / 'shape.js').write_text(f'window.SHAPE = {json.dumps(shape)};\n')
    with Pool(4) as pool:
        pool.map(other, STYLES, 1)


def ring(h):
    return np.array(h.exterior.coords) if hasattr(h, 'exterior') else np.asarray(h[0] if isinstance(h, list) else h)


def other(name):
    sdf.DRAFT = True                                      # shown 320 px small
    save(np.asarray(load()[name].render(Ctx(demo_spec(**PEOPLE[0])), 640)[0])[..., :3], f'style-{name}.webp', 320, 84)


if __name__ == '__main__':
    main()
