"""Writes a self-contained review page next to the rendered avatars."""
import json
from pathlib import Path
from PIL import Image

# Good first choices: read well at 24 px, wear well over months of daily use.
START_HERE = ['soft-flat', 'toy-gloss', 'ink-doodle', 'chibi', 'vinyl', 'amigurumi', 'enamel-pin', 'riso', 'bear-hood', 'leaf-sprite']


def write(out, styles, files, px=720):
    out = Path(out)
    g = out / 'gallery'
    g.mkdir(exist_ok=True)
    data = []
    for i, s in enumerate(styles, 1):
        blink = f'{s.id}-blink.png' in files[s.id]
        for k in ('', '-blink') if blink else ('',):
            Image.open(out / f'{s.id}{k}.png').convert('RGB').resize((px, px), Image.LANCZOS).save(g / f'{s.id}{k}.webp', quality=86, method=5)
        data.append(dict(id=s.id, i=i, n=s.name, f=s.family, b=s.blurb, k=int(blink), r=int(s.id in START_HERE)))
    html = (Path(__file__).parent / 'gallery.html').read_text()
    (out / 'index.html').write_text(html.replace('/*DATA*/[]', json.dumps(data)))
