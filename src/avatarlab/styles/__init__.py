"""Style registry. Each style is one function: Ctx -> SVG or float RGB(A) array."""
from __future__ import annotations

from dataclasses import dataclass

from ..svg import SVG

REGISTRY = {}


@dataclass
class Ctx:
    spec: object
    photo: object = None
    blink: bool = False
    mouth: str | None = None     # None = resting smile, else a key of figure.VISEMES
    arm: bool = False            # draw only the pointing arm (see arms.py)
    hide: str | None = None      # 'L' / 'R': leave out that arm, because it is pointing


@dataclass
class Style:
    id: str
    name: str
    family: str
    blurb: str
    fn: object
    source: str = 'spec'     # 'spec' = drawn from measurements, 'photo' = painted from pixels

    def render(self, ctx, size=1024):
        import cv2
        import numpy as np
        r = self.fn(ctx)
        svg = None
        if isinstance(r, SVG):
            svg, r = str(r), r.png(size)
        r = np.asarray(r, np.float32)
        if r.shape[0] != size:
            r = cv2.resize(r, (size, size), interpolation=cv2.INTER_AREA if r.shape[0] > size else cv2.INTER_CUBIC)
        return np.clip(r, 0, 1), svg


def style(id, name, family, blurb, source='spec'):
    def deco(fn):
        REGISTRY[id] = Style(id, name, family, blurb, fn, source)
        return fn
    return deco


def load():
    from importlib import import_module
    for m in ('character', 'comic', 'solid', 'craft', 'paint', 'digital', 'alter'):
        import_module(f'{__name__}.{m}')
    return REGISTRY
