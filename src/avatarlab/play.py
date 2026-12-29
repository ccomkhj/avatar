"""Pose a saved puppet: the same steps, in the same order, as player/avatar.js."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

F = np.float32


def ease(t):
    """Soft start, tiny overshoot, settle."""
    t = min(max(t, 0.0), 1.0)
    return 1 + 2.2 * (t - 1) ** 3 + 1.2 * (t - 1) ** 2


class Puppet:
    def __init__(self, folder, sid):
        from PIL import Image
        folder = Path(folder)
        self.m = m = json.loads((folder / f'{sid}.json').read_text())
        rd = lambda f: np.asarray(Image.open(folder / f).convert('RGBA'), F) / 255
        base, sheet = rd(m['base']), rd(m['parts'])
        self.base = base[..., :3] * base[..., 3:] + (1 - base[..., 3:])
        self.cells = {k: sheet[y:y + h, x:x + w] for k, (x, y, w, h) in m['cells'].items()}
        n = m['size']
        self.clip = None
        if 'clip' in m:
            from PIL import ImageDraw
            c, im = m['clip'], Image.new('L', (n * 4, n * 4), 0)
            d, q = ImageDraw.Draw(im), [v * 4 for v in m['clip'][1:]]
            if c[0] == 'circle':
                d.ellipse((q[0] - q[2], q[1] - q[2], q[0] + q[2], q[1] + q[2]), fill=255)
            else:
                d.rounded_rectangle(q[:4], q[4], fill=255)
            self.clip = np.asarray(im.resize((n, n), Image.LANCZOS), F) / 255

    def _put(self, im, name, at, a=1.0):
        p, (x, y) = self.cells[name], at
        h, w = p.shape[:2]
        al = p[..., 3:] * a
        im[y:y + h, x:x + w] = im[y:y + h, x:x + w] * (1 - al) + p[..., :3] * al

    def frame(self, mouth='rest', prev=None, mix=1.0, blink=0.0, way=None, t=1.0, poke=0.0):
        """mouth/prev/mix cross-fade two mouth shapes; t in 0..1 raises the arm; poke -1..1 jabs it."""
        im, m = self.base.copy(), self.m
        arm = m['arm']['ways'].get(way) if way and t > 0 else None
        if arm and arm[5] and arm[5] in m.get('hide', {}):
            self._put(im, 'hide' + arm[5], m['hide'][arm[5]], min(t * 5, 1))
        if 'mouth' in m:
            if prev and mix < 1:
                self._put(im, prev, m['mouth'])
            if mouth != 'rest' or prev:
                self._put(im, mouth, m['mouth'], mix)
        if blink and 'blink' in m:
            self._put(im, 'blink', m['blink'], blink)
        if arm:
            self._arm(im, arm, t, poke)
        return im

    def _arm(self, im, arm, t, poke):
        name, x, y, deg, flip, _ = arm
        n, kind = self.m['size'], self.m['arm']['kind']
        p, (ax, ay) = self.cells[name], self.m['arm']['at'][name]
        e, a = ease(t), 1.0
        if kind == 'pixel':                               # whole grid steps only
            y += round((1 - e) * 16) * n / 32
            x += (-1 if flip else 1) * round(poke * .6) * n / 32
            deg = 0
        elif kind == 'below':
            r, d = np.radians(deg), (1 - e) * n * .75 - poke * n * .012
            x, y = x - np.cos(r) * d * (-1 if flip else 1), y - np.sin(r) * d
        else:
            deg, a = deg + (1 - e) * (78 - deg), min(t * 5, 1)
            r = np.radians(deg)
            x, y = x + np.cos(r) * poke * n * .008 * (-1 if flip else 1), y + np.sin(r) * poke * n * .008
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        M = np.array([[c, -s, 0], [s, c, 0]], F)
        if flip:
            M[0] *= -1
        M[:, 2] = np.array([x, y]) - M[:, :2] @ [ax, ay]
        pre = np.dstack([p[..., :3] * p[..., 3:], p[..., 3:]])
        w = cv2.warpAffine(pre, M, (n, n), flags=cv2.INTER_NEAREST if kind == 'pixel' else cv2.INTER_LINEAR) * a
        if self.clip is not None:
            w = w * self.clip[..., None]
        im[:] = im * (1 - w[..., 3:]) + w[..., :3]
