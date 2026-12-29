"""Perceptual colour handling. Everything palette-related happens in OKLCH so
that 'a bit darker' or 'a bit warmer' means the same thing for every skin tone."""
from __future__ import annotations

import numpy as np

_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])
_M1i, _M2i = np.linalg.inv(_M1), np.linalg.inv(_M2)


def to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(c, 0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def rgb2lab(rgb):
    """sRGB in 0..1 -> OKLab."""
    return np.cbrt(to_linear(rgb) @ _M1.T) @ _M2.T


def lab2rgb(lab):
    return np.clip(to_srgb((np.asarray(lab, float) @ _M2i.T) ** 3 @ _M1i.T), 0, 1)


def hex2rgb(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255


def rgb2hex(rgb):
    return '#%02x%02x%02x' % tuple(int(round(float(v) * 255)) for v in np.clip(rgb, 0, 1))


def lch(h):
    L, a, b = rgb2lab(hex2rgb(h))
    return float(L), float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)) % 360)


def from_lch(L, C, H):
    """OKLCH -> hex; chroma is reduced until the colour fits in sRGB."""
    L, C = float(np.clip(L, 0, 1)), max(float(C), 0.0)
    r = np.radians(H)
    for _ in range(40):
        lab = np.array([L, C * np.cos(r), C * np.sin(r)])
        lin = (lab @ _M2i.T) ** 3 @ _M1i.T
        if lin.min() > -1e-4 and lin.max() < 1.0001:
            break
        C *= 0.94
    return rgb2hex(lab2rgb(lab))


def tweak(h, dL=0.0, c=1.0, dH=0.0, L=None, C=None, H=None):
    l0, c0, h0 = lch(h)
    return from_lch(l0 + dL if L is None else L, c0 * c if C is None else C, h0 + dH if H is None else H)


def mix(a, b, t):
    return rgb2hex(lab2rgb(rgb2lab(hex2rgb(a)) * (1 - t) + rgb2lab(hex2rgb(b)) * t))


def ink_on(h):
    """Readable dark or light ink for a background."""
    return '#1f1d24' if lch(h)[0] > 0.6 else '#fffaf2'
