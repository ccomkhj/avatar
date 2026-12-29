"""Colour, geometry and the small 3D renderer."""
import numpy as np

from avatarlab import color as K
from avatarlab import geom as G
from avatarlab import sdf


def test_colour_round_trip():
    for h in ('#000000', '#ffffff', '#d39672', '#be1144', '#2c2c39'):
        assert K.from_lch(*K.lch(h)) == h


def test_geometry():
    c = G.ellipse(0, 0, 10, n=200)
    assert abs(abs(G.area(c)) - np.pi * 100) < 1
    assert len(G.resample(c, 50, True)) == 50


def test_raymarcher_sphere():
    im = sdf.render(lambda p: (sdf.sphere(p, (0, 0, 0), 1.0), np.zeros(len(p), np.int16)), [dict(color='#ff0000')], 64, bg=('#0000ff', '#0000ff'), threads=1)
    assert im[32, 32, 0] > .5 > im[32, 32, 2] and im[2, 2, 2] > .9
