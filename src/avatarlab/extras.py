"""Glasses and facial hair, read from the photo with two very small linear models.

No network, no API: `extras.npz` holds about 2,000 numbers. Glasses are judged by
the edges around the eyes, facial hair by colour and texture of the lower face
compared with the same person's cheeks. The beard model still sees shadows on dark
skin as hair more easily, so it needs stronger evidence there (`find_beard`)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import color as K

W, H = 64, 40
KINDS = ('full', 'goatee', 'moustache', 'none')
CENTRE = [164, 0, 18, 200, 199, 175, 152]
PAIRS = [(37, 267), (39, 269), (40, 270), (92, 322), (165, 391), (167, 393), (186, 410), (57, 287), (43, 273), (106, 335), (182, 406), (204, 424),
         (194, 418), (211, 431), (210, 430), (212, 432), (214, 434), (169, 394), (170, 395), (171, 396), (140, 369), (136, 365), (150, 379), (149, 378),
         (176, 400), (148, 377), (172, 397), (138, 367), (192, 416), (135, 364), (215, 435), (58, 288), (213, 433)]
CHEEK = [50, 280, 101, 330, 36, 266, 205, 425, 117, 346, 4, 195]
HAIRY = dict(moustache=[(165, 391), (167, 393)], goatee=[(200, 199), (194, 418), (201, 421)], full=[(200, 199), (170, 395), (169, 394), (194, 418), (210, 430)])


@lru_cache(1)
def _weights():
    with np.load(Path(__file__).parent / 'extras.npz') as z:
        return {k: z[k].astype(np.float32) for k in z.files}


def eye_patch(rgb, lm):
    """Upright grey 64 x 40 patch with the eyes at fixed spots. rgb: float 0..1."""
    lm = np.asarray(lm)[:, :2]
    a, b = lm[[33, 133, 160, 144, 158, 153]].mean(0), lm[[263, 362, 387, 373, 385, 380]].mean(0)
    m, d = (a + b) / 2, b - a
    s = np.hypot(*d)
    u = d / s
    v = np.array([-u[1], u[0]])
    g = np.asarray(rgb, np.float32) @ np.array([.299, .587, .114], np.float32)
    k = s / 30
    if k > 1.3:
        g = cv2.GaussianBlur(g, (0, 0), k * .45)
    A = cv2.getAffineTransform(np.float32([m, m + u * s, m + v * s]), np.float32([[31.5, 15], [61.5, 15], [31.5, 45]]))
    return cv2.warpAffine(g, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def edges(g, c=4, n=8):
    """Histogram of edge directions per cell, each cell compared with its neighbours."""
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    m, a = np.hypot(gx, gy), (np.arctan2(gy, gx) % np.pi) / np.pi * n
    i, f = np.floor(a).astype(int) % n, a - np.floor(a)
    o = np.stack([cv2.resize((m * ((i == k) * (1 - f) + ((i + 1) % n == k) * f)).astype(np.float32), (W // c, H // c),
                             interpolation=cv2.INTER_AREA) for k in range(n)], -1)
    e = o.sum(-1)
    e = cv2.GaussianBlur(e, (3, 3), 1) + .25 * e.mean() + .004
    return np.sqrt(o / e[..., None]).ravel()


class _Face:
    """The aligned photo at 256 px with colour and fine texture at every landmark."""
    def __init__(self, rgb, lm):
        z = 256 / rgb.shape[0]
        self.rgb = cv2.resize(np.asarray(rgb, np.float32), (256, 256), interpolation=cv2.INTER_AREA) if z != 1 else np.asarray(rgb, np.float32)
        lab = K.rgb2lab(self.rgb.astype(float)).astype(np.float32)
        L = lab[..., 0]
        self.lab, self.soft = lab, cv2.GaussianBlur(lab, (0, 0), 1.6)
        self.tex = cv2.GaussianBlur(np.abs(L - cv2.GaussianBlur(L, (0, 0), 1.6)), (0, 0), 2.) * 4
        self.q = np.clip(np.round(np.asarray(lm)[:, :2] * z).astype(int), 0, 255)
        self.ref = np.median([self.at(i) for i in CHEEK], 0)

    def at(self, i):
        x, y = self.q[i]
        return np.r_[self.soft[y, x], self.tex[y, x]]

    def lower(self):
        d = lambda i: (self.at(i) - self.ref) / [max(self.ref[0], .25), .1, .1, .1]
        return np.concatenate([d(i) for i in CENTRE] + [(d(a) + d(b)) / 2 for a, b in PAIRS])


def glasses_score(rgb, lm):
    w = _weights()
    g = eye_patch(rgb, lm)
    return float(np.mean([(edges(q) - w['g_mean']) @ w['g_w'] + w['g_b'][0] for q in (g, g[:, ::-1].copy())]))


def beard_scores(face):
    """-> probability for each of KINDS."""
    w = _weights()
    z = (face.lower() - w['b_mean']) / w['b_std'] @ w['b_w'].T + w['b_b']
    e = np.exp(z - z.max())
    return e / e.sum()


def find_glasses(rgb, lm, face=None):
    if glasses_score(rgb, lm) < .25:
        return {}
    face = face or _Face(rgb, lm)
    q, L = face.q, face.lab[..., 0]
    skin = float(face.ref[0])
    gap = np.hypot(*(q[263] - q[33]))
    eyes = [np.mean([q[i] for i in e], 0) for e in ((33, 133), (263, 362))]
    lens = np.median([np.median(L[int(y + gap * .07):int(y + gap * .13), int(x - gap * .10):int(x + gap * .10)]) for x, y in eyes])
    dark = bool(lens < skin * .62)
    rim = []                                                       # the darkest spot under each eye is the lower rim
    for x, y in eyes:
        for dx in np.linspace(-.12, .12, 7):
            c = int(np.clip(x + dx * gap, 0, 255))
            col = L[int(y + gap * .12):int(y + gap * .34), c]
            rim.append((int(np.argmin(col) + y + gap * .12), c, float(np.median(col) - col.min())))
    contrast = float(np.median([r[2] for r in rim])) / max(skin, .3)
    thick = float(np.clip((contrast - .05) / .22, 0, 1))
    l, c, h = K.lch(K.rgb2hex(K.lab2rgb(np.median([face.lab[y, x] for y, x, _ in rim], 0))))
    if dark or thick > .35:
        colour = K.from_lch(np.clip(l - .12, .20, .42), min(c, .07), h)
    else:                                                          # wire frame: silver or gold, always darker than the skin
        colour = K.from_lch(np.clip(skin - .30, .34, .50) if skin > .52 else .74, .055 if c > .055 else .02, 75)
    return dict(color=colour, thick=round(thick, 2), dark=dark)


def find_beard(rgb, lm, face=None):
    face = face or _Face(rgb, lm)
    p = beard_scores(face)
    if p[3] > .15 + .27 * np.clip((face.ref[0] - .42) / .30, 0, 1):
        return {}
    kind = KINDS[int(np.argmax(p[:3]))]
    lab = np.array([face.at(i)[:3] for pr in HAIRY[kind] for i in pr])
    skin = face.ref[:3]
    l, c, h = K.lch(K.rgb2hex(K.lab2rgb(np.median(lab, 0))))
    diff = float(np.linalg.norm(np.median(lab, 0) - skin))
    strength = float(np.clip((diff - .04) / .13, .25, 1))          # stubble lets the skin through
    dark = l < skin[0]
    colour = K.from_lch(np.clip(l - .06, .22, .42) if dark and l < .55 else np.clip(l - (.08 if dark else -.06), .30, .88), min(c, .09) if 20 < h < 85 else min(c, .015), np.clip(h, 30, 72))
    return dict(kind=kind, color=colour, strength=round(strength, 2))


def find(rgb, lm):
    face = _Face(rgb, lm)
    return find_glasses(rgb, lm, face), find_beard(rgb, lm, face)
