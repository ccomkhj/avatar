"""Command line: avatarlab photo.jpg -o out/"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from multiprocessing import get_context
from pathlib import Path

from . import __version__
from .extras import BEARDS, GLASSES

DEFAULT_STYLE = 'storybook'


def _save(im, path):
    import numpy as np
    from PIL import Image
    a = (np.asarray(im) * 255 + .5).astype('uint8')
    if a.shape[2] == 4 and a[..., 3].min() == 255:
        a = a[..., :3]
    pil = Image.fromarray(a)
    pil.save(path)
    return pil


def _circle(pil, path):
    from PIL import Image, ImageDraw
    n = pil.width
    m = Image.new('L', (n * 2, n * 2), 0)
    ImageDraw.Draw(m).ellipse((0, 0, n * 2 - 1, n * 2 - 1), fill=255)
    out = pil.convert('RGBA')
    out.putalpha(m.resize((n, n), Image.LANCZOS))
    out.save(path)


_state = {}


def _init(spec, photo, draft, threads=1):
    from . import sdf
    from .styles import load
    load()
    sdf.DRAFT, sdf.THREADS = draft, threads
    _state['data'] = (spec, photo)


def _job(sid, out, size, animate, circle, motion):
    from .styles import REGISTRY, Ctx
    t = time.time()
    st, (spec, photo) = REGISTRY[sid], _state['data']
    ctx = Ctx(spec, photo)
    im, svg = st.render(ctx, size)
    pil = _save(im, out / f'{sid}.png')
    files = [f'{sid}.png']
    if svg:
        (out / f'{sid}.svg').write_text(svg)
        files.append(f'{sid}.svg')
    if circle:
        _circle(pil, out / f'{sid}-circle.png')
        files.append(f'{sid}-circle.png')
    if motion:
        from . import rig
        rig.save(rig.build(st, ctx, still=im if size == rig.DRAWN else None), out / 'rig')
        files += [f'rig/{sid}{e}' for e in ('.webp', '-parts.webp', '.json')]
        if animate:
            from .dub import loop
            loop(out / 'rig', sid, out / f'{sid}.webp')
            files.append(f'{sid}.webp')
    return sid, files, time.time() - t


def build(photo_path, out, styles=None, size=1024, jobs=None, animate=False, circle=False, draft=False, motion=True, glasses='auto', beard='auto', log=print):
    """Render styles for one photo. Returns (spec, {style id: [files]}, {style id: error}).
    `glasses` and `beard`: 'auto' follows the photo, or one of the kinds in extras.py."""
    from . import extras, sdf
    from .analyze import analyze
    from .styles import load
    reg = load()
    ids = list(reg) if not styles else styles
    bad = [s for s in ids if s not in reg]
    if bad:
        raise KeyError(f'unknown style: {", ".join(bad)} (see --list)')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    spec, photo = analyze(photo_path)
    extras.choose(spec, glasses, beard)
    for w in spec.warnings:
        log(f'note: {w}')
    spec.save(out / 'spec.json')
    done, errors = {}, {}

    def collect(sid, result):
        try:
            _, done[sid], dt = result()
            log(f'  {sid:<16}{dt:5.1f}s')
        except Exception as e:                            # one broken style must not sink the batch
            errors[sid] = f'{type(e).__name__}: {e}'
            log(f'  {sid:<16}failed: {errors[sid]}')

    args = (out, size, animate, circle, motion or animate)
    n = min(jobs or os.cpu_count() or 1, len(ids))
    if n == 1:
        before = sdf.DRAFT, sdf.THREADS
        _init(spec, photo, draft, threads=jobs or os.cpu_count() or 1)
        try:
            for s in ids:
                collect(s, partial(_job, s, *args))
        finally:
            sdf.DRAFT, sdf.THREADS = before
    else:                                                 # spawn: the face models have started threads, which must not be forked
        with ProcessPoolExecutor(n, mp_context=get_context('spawn'), initializer=_init, initargs=(spec, photo, draft)) as ex:
            fs = {ex.submit(_job, s, *args): s for s in ids}
            for f in as_completed(fs):
                collect(fs[f], f.result)
    done = {s: done[s] for s in ids if s in done}
    if motion or animate:
        from .gallery import write
        write(out, [reg[s] for s in done], done)
    return spec, done, errors


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ['dub']:
        from .dub import main as dub
        return dub(argv[1:])
    ap = argparse.ArgumentParser('avatarlab', description='Turn one photo into a 2D avatar that blinks, talks and points. Runs entirely on this machine.',
                                 epilog='To make a talking video: avatarlab dub OUT STYLE voice.mp3 -o talk.mp4')
    ap.add_argument('photo', nargs='?', help='a photo with one clearly visible, roughly frontal face')
    ap.add_argument('-o', '--out', default='out', help='output folder (default: out)')
    ap.add_argument('-s', '--styles', default=DEFAULT_STYLE, help=f'comma-separated style ids, or "all" (default: {DEFAULT_STYLE})')
    ap.add_argument('--size', type=int, default=1024, help='PNG size in pixels (default: 1024)')
    ap.add_argument('--animate', action='store_true', help='also write a looping animated WebP: blink, talk, point')
    ap.add_argument('--still', action='store_true', help='pictures only: skip the moving parts and the gallery page (faster)')
    ap.add_argument('--glasses', choices=GLASSES, default='auto', help='follow the photo (auto) or decide yourself')
    ap.add_argument('--no-glasses', dest='glasses', action='store_const', const='none', default='auto', help=argparse.SUPPRESS)      # 1.0
    ap.add_argument('--no-beard', dest='beard', action='store_const', const='none', default='auto', help=argparse.SUPPRESS)
    ap.add_argument('--beard', choices=BEARDS, default='auto', help='follow the photo (auto) or decide yourself')
    ap.add_argument('--circle', action='store_true', help='also write circular, transparent cut-outs')
    ap.add_argument('--draft', action='store_true', help='fast, lower-resolution 3D styles')
    ap.add_argument('-j', '--jobs', type=int, help='parallel workers (default: all cores)')
    ap.add_argument('--version', action='version', version=f'avatarlab {__version__}')
    ap.add_argument('--list', action='store_true', help='list the styles and exit')
    a = ap.parse_args(argv)
    if a.list:
        from .styles import load
        fam = None
        for s in load().values():
            if s.family != fam:
                fam = s.family
                print(f'\n{fam}')
            print(f'  {s.id:<16}{s.name:<22}{s.blurb}')
        return 0
    if not a.photo:
        ap.error('give a photo, or --list')
    from .analyze import NoFace
    try:
        _, done, errors = build(a.photo, a.out, None if a.styles == 'all' else [s.strip() for s in a.styles.split(',')], a.size, a.jobs, a.animate, a.circle, a.draft, not a.still,
                                glasses=a.glasses, beard=a.beard)
    except (NoFace, KeyError, FileNotFoundError) as e:
        print(f'error: {e.args[0] if e.args else e}', file=sys.stderr)
        return 1
    print(f'{len(done)} avatar{"s" * (len(done) != 1)} -> {Path(a.out) if a.still and not a.animate else Path(a.out) / "index.html"}')
    return 1 if errors else 0
