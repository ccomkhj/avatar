"""A deliberately tiny SVG writer plus the local rasteriser (resvg)."""
from __future__ import annotations
import base64, io
import numpy as np
from PIL import Image


def f(v):
    return ('%.2f' % v).rstrip('0').rstrip('.')


def d(p, closed=True):
    p = np.asarray(p, float)
    return 'M' + 'L'.join(f'{f(x)} {f(y)}' for x, y in p) + ('Z' if closed else '')


class SVG:
    def __init__(self, size=1024):
        self.size, self.body, self.defs, self._n = size, [], [], 0

    def uid(self, k='i'):
        self._n += 1
        return f'{k}{self._n}'

    def raw(self, s):
        self.body.append(s)
        return self

    @staticmethod
    def attrs(kw):
        return ''.join(f' {k.rstrip("_").replace("_", "-")}="{f(v) if isinstance(v, (int, float)) else v}"'
                       for k, v in kw.items() if v is not None)

    def path(self, p, fill='none', closed=True, **kw):
        """p: points, a list of rings, a shapely geometry, or raw path data."""
        from .geom import rings
        if hasattr(p, 'geom_type'):
            gs = [q for q in getattr(p, 'geoms', [p]) if q.geom_type == 'Polygon']
            data = ''.join(d(np.array(r.coords)[:-1]) for q in gs for r in [q.exterior, *q.interiors])
            kw.setdefault('fill_rule', 'evenodd')
        elif isinstance(p, str):
            data = p
        elif isinstance(p, list):
            data = ''.join(d(q, closed) for q in p)
        else:
            data = d(p, closed)
        if data:
            self.raw(f'<path d="{data}" fill="{fill}"{self.attrs(kw)}/>')
        return self

    def line(self, p, stroke, w, **kw):
        kw.setdefault('stroke_linecap', 'round')
        kw.setdefault('stroke_linejoin', 'round')
        return self.path(p, 'none', closed=kw.pop('closed', False), stroke=stroke, stroke_width=w, **kw)

    def circle(self, x, y, r, fill, **kw):
        return self.raw(f'<circle cx="{f(x)}" cy="{f(y)}" r="{f(r)}" fill="{fill}"{self.attrs(kw)}/>')

    def ell(self, x, y, rx, ry, fill, rot=0, **kw):
        if rot:
            kw['transform'] = f'rotate({f(rot)} {f(x)} {f(y)})'
        return self.raw(f'<ellipse cx="{f(x)}" cy="{f(y)}" rx="{f(rx)}" ry="{f(ry)}" fill="{fill}"{self.attrs(kw)}/>')

    def rect(self, x, y, w, h, fill, r=0, **kw):
        return self.raw(f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{f(r)}" fill="{fill}"{self.attrs(kw)}/>')

    # -- paint servers -----------------------------------------------------
    def _stops(self, stops):
        n = len(stops)
        o = []
        for i, s in enumerate(stops):
            s = s if isinstance(s, tuple) else (i / max(n - 1, 1), s)
            o.append(f'<stop offset="{f(s[0])}" stop-color="{s[1]}"' + (f' stop-opacity="{f(s[2])}"' if len(s) > 2 else '') + '/>')
        return ''.join(o)

    def linear(self, stops, x1=0, y1=0, x2=0, y2=1024):
        i = self.uid('l')
        self.defs.append(f'<linearGradient id="{i}" gradientUnits="userSpaceOnUse" x1="{f(x1)}" y1="{f(y1)}" x2="{f(x2)}" y2="{f(y2)}">{self._stops(stops)}</linearGradient>')
        return f'url(#{i})'

    def radial(self, stops, cx=512, cy=512, r=512, fx=None, fy=None, sy=1.0):
        i = self.uid('r')
        t = f' gradientTransform="translate(0 {f(cy * (1 - sy))}) scale(1 {f(sy)})"' if sy != 1 else ''
        self.defs.append(f'<radialGradient id="{i}" gradientUnits="userSpaceOnUse" cx="{f(cx)}" cy="{f(cy)}" r="{f(r)}" fx="{f(cx if fx is None else fx)}" fy="{f(cy if fy is None else fy)}"{t}>{self._stops(stops)}</radialGradient>')
        return f'url(#{i})'

    def blur(self, s):
        i = self.uid('b')
        self.defs.append(f'<filter id="{i}" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="{f(s)}"/></filter>')
        return f'url(#{i})'

    def shadow(self, dx=0, dy=8, s=10, color='#000', op=0.3):
        i = self.uid('s')
        self.defs.append(f'<filter id="{i}" x="-40%" y="-40%" width="180%" height="180%"><feDropShadow dx="{f(dx)}" dy="{f(dy)}" stdDeviation="{f(s)}" flood-color="{color}" flood-opacity="{f(op)}"/></filter>')
        return f'url(#{i})'

    def clip(self, p):
        i = self.uid('c')
        t = SVG(self.size).path(p, '#fff').body[0] if not isinstance(p, SVG) else ''.join(p.body)
        self.defs.append(f'<clipPath id="{i}">{t}</clipPath>')
        return f'url(#{i})'

    class _Group:
        def __init__(self, s, a): self.s, self.a = s, a
        def __enter__(self): self.s.raw(f'<g{self.a}>'); return self.s
        def __exit__(self, *_): self.s.raw('</g>')

    def group(self, **kw):
        return SVG._Group(self, self.attrs(kw))

    def __str__(self):
        n = self.size
        return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {n} {n}" width="{n}" height="{n}">'
                f'<defs>{"".join(self.defs)}</defs>{"".join(self.body)}</svg>')

    def embed(self, arr, x=0, y=0, w=None, h=None, **kw):
        b = io.BytesIO()
        Image.fromarray(arr).save(b, 'PNG')
        u = base64.b64encode(b.getvalue()).decode()
        return self.raw(f'<image x="{f(x)}" y="{f(y)}" width="{f(w or arr.shape[1])}" height="{f(h or arr.shape[0])}" xlink:href="data:image/png;base64,{u}"{self.attrs(kw)}/>')

    def png(self, size=1024):
        """-> float RGBA array in 0..1 (straight alpha)."""
        return rasterise(str(self), size)


def rasterise(svg, size=1024):
    import resvg_py
    b = resvg_py.svg_to_bytes(svg_string=svg, width=size, height=size, skip_system_fonts=True)
    return np.asarray(Image.open(io.BytesIO(bytes(b))).convert('RGBA'), float) / 255


def mask(p, size=1024, scale=1.0):
    """Anti-aliased 0..1 mask for a shape given in 1024-space."""
    s = SVG(1024).path(p, '#fff')
    return s.png(size)[..., 3]
