"""An invented face. Lets tests and docs run without anybody's photo."""
import numpy as np

from . import geom as G
from .analyze import PY, SKULL_TOP, FaceSpec


def demo_spec(hair='short', outfit='collar', smile=0.8, **kw):
    th = np.radians(np.arange(0, 360, 2))
    chin = 1.62
    b = np.where(np.sin(th) > 0, chin - PY, PY - SKULL_TOP)
    contour = (np.abs(np.cos(th)) ** 2.2 + (np.abs(np.sin(th)) / b) ** 2.2) ** (-1 / 2.2)
    outline = {
        'short': [(-1.08, .10), (-1.22, -.55), (-1.05, -1.25), (-.45, -1.68), (.25, -1.72), (.90, -1.40), (1.20, -.75), (1.10, .10),
                  (.98, -.30), (.80, -.72), (.45, -.62), (.20, -.90), (-.15, -.66), (-.60, -.60), (-.95, -.30)],
        'long': [(-1.15, 2.0), (-1.38, .60), (-1.30, -.70), (-.80, -1.55), (0, -1.76), (.80, -1.55), (1.30, -.70), (1.38, .60), (1.15, 2.0),
                 (.92, 1.30), (1.0, .20), (.70, -.75), (.05, -1.10), (-.70, -.75), (-1.0, .20), (-.92, 1.30)],
        'none': None}[hair]
    hairs = [] if outline is None else [G.smooth(G.resample(G.spline(outline, 14, True), 420, True), 2).round(4).tolist()]
    vis = dict(top=-.2, bottom=.6, out=0.0 if hair == 'long' else .18)
    eye = dict(y=0.0, w=.38, h=.13, tilt=4.0)
    line = [(.82, -.20), (.74, -.27), (.61, -.31), (.43, -.30), (.21, -.25)]
    base = dict(
        contour=contour.round(4).tolist(), chin=chin,
        eyes=dict(L=dict(eye, x=-.45), R=dict(eye, x=.45)),
        brows=dict(L=dict(line=[(-x, y) for x, y in line], t=.075), R=dict(line=line, t=.075)),
        nose=dict(y=.66, w=.52, tip=.50),
        mouth=dict(y=.95, corner_y=.87, w=.86, smile=smile, open=.15 if smile > .3 else .01, full=.10, teeth=smile > .3),
        ears=dict(L=dict(vis), R=dict(vis)), hair=hairs, hair_tips=[], hair_part=[.18, -1.0], hair_long=hair == 'long',
        outfit=outfit, neck_v=.9, skin='#c68a63', hair_color='#5b3424', brow_color='#4a2c20', lips='#a65a56', eye_color='#4a3524',
        cloth='#2f6f73', accents=['#e8a33d'])
    base.update(kw)
    return FaceSpec(**base)
