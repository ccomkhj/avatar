"""Writes the review page: every avatar live, with its blink, talk and point controls."""
import base64
import json
import shutil
from pathlib import Path

HERE = Path(__file__).parent
# Good first choices: read well at 24 px, wear well over months of daily use.
START_HERE = ['soft-flat', 'toy-gloss', 'ink-doodle', 'chibi', 'vinyl', 'amigurumi', 'enamel-pin', 'riso', 'bear-hood', 'leaf-sprite']


def write(out, styles, files=None):
    out = Path(out)
    data = []
    for i, s in enumerate(styles, 1):
        m = json.loads((out / 'rig' / f'{s.id}.json').read_text())
        data.append(dict(id=s.id, i=i, n=s.name, f=s.family, b=s.blurb, r=int(s.id in START_HERE), m=m))
    voice = base64.b64encode((HERE / 'player' / 'hello.mp3').read_bytes()).decode()
    html = (HERE / 'gallery.html').read_text().replace('/*VOICE*/', voice).replace('/*DATA*/[]', json.dumps(data, separators=(',', ':')))
    (out / 'index.html').write_text(html)
    shutil.copy(HERE / 'player' / 'avatar.js', out / 'avatar.js')
