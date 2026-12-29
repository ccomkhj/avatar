"""Pixel-level helpers: procedural materials, lighting and compositing."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from . import color as K


def rgb(h):
    return K.hex2rgb(h).astype(np.float32)


def noise(n=1024, scale=8, seed=0, octaves=1, sx=1.0, sy=1.0):
    """Smooth value noise, zero mean, unit variance."""
    r = np.random.default_rng(seed)
    out, a = np.zeros((n, n), np.float32), 1.0
    for _ in range(octaves):
        h, w = int(np.clip(n / scale / sy + 3, 4, n)), int(np.clip(n / scale / sx + 3, 4, n))
        out += a * cv2.resize(r.normal(size=(h, w)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
        scale, a = max(scale / 2, 1), a * .5
    return (out - out.mean()) / out.std()


def blur(a, s):
    return cv2.GaussianBlur(np.asarray(a, np.float32), (0, 0), s) if s > 0 else a


def over(dst, src, a):
    """Composite colour/array src on dst with mask a (all float)."""
    src = rgb(src) if isinstance(src, str) else src
    a = a[..., None] if a.ndim == 2 else a
    return dst * (1 - a) + src * a


def flat(im, bg='#ffffff'):
    """RGBA -> RGB over a background."""
    return over(np.broadcast_to(rgb(bg), im[..., :3].shape), im[..., :3], im[..., 3])


def canvas(c, n=1024):
    return np.ones((n, n, 3), np.float32) * rgb(c)


def warp(im, dx, dy):
    n = im.shape[0]
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    return cv2.remap(im.astype(np.float32), x + dx.astype(np.float32), y + dy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def normals(h, k=1.0):
    gy, gx = np.gradient(h.astype(np.float32))
    v = np.dstack([-gx * k, -gy * k, np.ones_like(h)])
    return v / np.linalg.norm(v, axis=2, keepdims=True)


def dome(mask, r):
    """Height field that rises like a pillow from the mask edge over r pixels."""
    d = np.clip(ndi.distance_transform_edt(mask > .5) / r, 0, 1)
    return np.sqrt(np.clip(1 - (1 - d) ** 2, 0, 1)) * r


def light(n, direction=(-.5, -.75, .8), amb=.35, spec=0., shine=30):
    l = np.array(direction, float)
    l /= np.linalg.norm(l)
    d = np.clip(n @ l, 0, 1)
    h = l + [0, 0, 1]
    h /= np.linalg.norm(h)
    return amb + (1 - amb) * d, spec * np.clip(n @ h, 0, 1) ** shine


def shadow(mask, dx=0, dy=10, s=12):
    return blur(np.roll(mask, (int(dy), int(dx)), (0, 1)), s)


def paper(im, amt=.03, seed=3, fibre=.5):
    g = noise(im.shape[0], 2, seed) * (1 - fibre) + noise(im.shape[0], 5, seed + 1, 2) * fibre
    return np.clip(im + g[..., None] * amt, 0, 1)


def clamp(x):
    return np.clip(x, 0, 1)
